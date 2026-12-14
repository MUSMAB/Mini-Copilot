"""AST rules for common beginner patterns (long if/elif chains, nested loops, etc.)."""

import ast
import warnings
from dataclasses import dataclass

IF_CHAIN_MIN = 4  # branches that compare one name to constants before we flag the chain


@dataclass
class Finding:
    rule: str
    line: int
    message: str
    suggestion: str


def find_patterns(source: str) -> list[Finding]:
    """Run all AST rules over the source, ordered by line. Returns [] if it does not parse.

    Rules (each one reports at the line of the construct it flags):
      if_chain                 an if/elif chain of 4 or more comparing one name to constants
      range_len                for i in range(len(x))
      list_membership_in_loop  `v in some_list` inside a loop or comprehension, where some_list
                               is a list literal or a name that is only ever assigned list literals
      nested_same_iterable     a for loop inside a for loop over the same name (reported at the inner loop)
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the code being checked may have e.g. "\d" in a plain string
            tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return []
    visitor = _PatternVisitor(_list_names(tree))
    visitor.visit(tree)
    return sorted(visitor.findings, key=lambda f: (f.line, f.rule))


def count_if_chain(node: ast.If) -> int:
    """Length of an if/elif/elif... chain starting at node."""
    length, cur = 1, node
    while len(cur.orelse) == 1 and isinstance(cur.orelse[0], ast.If):
        cur = cur.orelse[0]
        length += 1
    return length


def _is_constant(node: ast.expr) -> bool:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        node = node.operand  # -1
    return isinstance(node, ast.Constant)


def _compared_name(test: ast.expr) -> str | None:
    """The name in `x == 3` or `3 == x`, otherwise None."""
    if not (isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq)):
        return None
    left, right = test.left, test.comparators[0]
    if isinstance(left, ast.Name) and _is_constant(right):
        return left.id
    if isinstance(right, ast.Name) and _is_constant(left):
        return right.id
    return None


def _constant_chain(node: ast.If) -> tuple[str | None, int]:
    """The name compared by the first branch, and how many branches in a row compare it to a constant."""
    name = _compared_name(node.test)
    if name is None:
        return None, 0
    run, cur = 1, node
    while len(cur.orelse) == 1 and isinstance(cur.orelse[0], ast.If):
        cur = cur.orelse[0]
        if _compared_name(cur.test) != name:
            break
        run += 1
    return name, run


def _is_range_len(node: ast.expr) -> bool:
    """True for range(len(x)) with exactly one argument at each level."""
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "range"):
        return False
    if len(node.args) != 1 or node.keywords:
        return False
    inner = node.args[0]
    return (
        isinstance(inner, ast.Call)
        and isinstance(inner.func, ast.Name)
        and inner.func.id == "len"
        and len(inner.args) == 1
    )


def _list_names(tree: ast.AST) -> set[str]:
    """Names that are only ever assigned list literals.

    A name that is also a parameter, a loop variable or assigned anything else is left out, so
    the rule stays quiet when it cannot tell what the name holds. Scopes are not told apart.
    """
    only_lists: dict[str, bool] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            bindings = [(target, node.value) for target in node.targets]
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            bindings = [(node.target, node.value)]
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.comprehension)):
            bindings = [(node.target, None)]
        elif isinstance(node, ast.arg):
            only_lists[node.arg] = False
            continue
        else:
            continue
        for target, value in bindings:
            plain = isinstance(target, ast.Name)
            for name in ast.walk(target):
                if isinstance(name, ast.Name) and isinstance(name.ctx, ast.Store):
                    only_lists[name.id] = only_lists.get(name.id, True) and plain and isinstance(value, ast.List)
    return {name for name, ok in only_lists.items() if ok}


class _PatternVisitor(ast.NodeVisitor):
    def __init__(self, list_names: set[str]):
        self.list_names = list_names
        self.findings: list[Finding] = []
        self.loop_depth = 0  # how many loops or comprehensions we are inside, in the current scope
        self.for_iters: list[str | None] = []  # iterable name of each enclosing for loop
        self.elifs: set[int] = set()  # ids of If nodes that are the elif of an earlier If

    def _add(self, rule: str, node: ast.AST, message: str, suggestion: str) -> None:
        self.findings.append(Finding(rule, node.lineno, message, suggestion))

    # --- if/elif chains -------------------------------------------------

    def visit_If(self, node: ast.If) -> None:
        if len(node.orelse) == 1 and isinstance(node.orelse[0], ast.If):
            self.elifs.add(id(node.orelse[0]))
        if id(node) not in self.elifs and count_if_chain(node) >= IF_CHAIN_MIN:
            name, run = _constant_chain(node)
            if run >= IF_CHAIN_MIN:
                self._add(
                    "if_chain",
                    node,
                    f"{run} branches in a row compare `{name}` to a constant.",
                    f"Replace the chain with a dict lookup, e.g. {{...}}.get({name}, default).",
                )
        self.generic_visit(node)

    # --- loops ----------------------------------------------------------

    def visit_For(self, node: ast.For) -> None:
        if _is_range_len(node.iter):
            seq = ast.unparse(node.iter.args[0].args[0])
            self._add(
                "range_len",
                node,
                f"Looping over range(len({seq})) just to index into it.",
                f"Use `for i, item in enumerate({seq}):`, or loop over `{seq}` directly if you do not need the index.",
            )
        name = node.iter.id if isinstance(node.iter, ast.Name) else None
        if name is not None and name in self.for_iters:
            self._add(
                "nested_same_iterable",
                node,
                f"A loop over `{name}` inside another loop over `{name}` is likely O(n^2).",
                "Check that the inner loop is needed; a set or dict lookup, or itertools.combinations, often replaces it.",
            )
        self.visit(node.iter)  # evaluated once, before the loop runs
        self.loop_depth += 1
        self.for_iters.append(name)
        for stmt in node.body:
            self.visit(stmt)
        self.for_iters.pop()
        self.loop_depth -= 1
        for stmt in node.orelse:
            self.visit(stmt)

    visit_AsyncFor = visit_For

    def visit_While(self, node: ast.While) -> None:
        self.loop_depth += 1  # the test runs on every pass too
        self.visit(node.test)
        for stmt in node.body:
            self.visit(stmt)
        self.loop_depth -= 1
        for stmt in node.orelse:
            self.visit(stmt)

    def _visit_comprehension(self, node: ast.expr) -> None:
        first, *rest = node.generators
        self.visit(first.iter)  # the first iterable is evaluated once
        self.loop_depth += 1
        for cond in first.ifs:
            self.visit(cond)
        for gen in rest:
            self.visit(gen.iter)
            for cond in gen.ifs:
                self.visit(cond)
        for part in ([node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]):
            self.visit(part)
        self.loop_depth -= 1

    visit_ListComp = visit_SetComp = visit_GeneratorExp = visit_DictComp = _visit_comprehension

    def _new_scope(self, node: ast.AST) -> None:
        """A function or class body is not part of the loop it happens to be defined in."""
        saved = self.loop_depth, self.for_iters
        self.loop_depth, self.for_iters = 0, []
        self.generic_visit(node)
        self.loop_depth, self.for_iters = saved

    visit_FunctionDef = visit_AsyncFunctionDef = visit_Lambda = visit_ClassDef = _new_scope

    # --- list membership -------------------------------------------------

    def visit_Compare(self, node: ast.Compare) -> None:
        if self.loop_depth:
            for op, right in zip(node.ops, node.comparators):
                if not isinstance(op, (ast.In, ast.NotIn)):
                    continue
                if isinstance(right, ast.List):
                    what = "a list literal"
                elif isinstance(right, ast.Name) and right.id in self.list_names:
                    what = f"the list `{right.id}`"
                else:
                    continue
                self._add(
                    "list_membership_in_loop",
                    node,
                    f"Membership test against {what} inside a loop scans it on every pass.",
                    "Build a set once before the loop and test against that: membership is then O(1).",
                )
        self.generic_visit(node)
