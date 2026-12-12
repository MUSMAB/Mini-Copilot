# Hand check of the code-analysis findings on real code

This page records how we checked, by hand, a random sample of what the four analysis rules (`backend/mini_copilot/analysis/patterns.py`) flag in real code. It supports Section 7.3 of [report.md](report.md) and the code-analysis item in the README.

## What we did

1. We ran `find_patterns` over all 2,409 `.py` files in `data/raw` (the ten dataset projects, before cleaning). It reported **189 findings**: 149 `range_len`, 28 `list_membership_in_loop`, 7 `nested_same_iterable` and 5 `if_chain`, in 118 files.
2. We drew **20 findings at random with seed 329, 5 per rule**. Twenty findings over four rules is 5 each, and `if_chain` has exactly 5 findings, so every `if_chain` finding is in the sample. The other three rules were sampled from their own findings.
3. We opened each location in `data/raw`, read the surrounding code, and answered two questions.

The sample was drawn with this code, run with `.venv/bin/python` (3.13). The findings are sorted by file path, then line, then rule, and the rules are taken in alphabetical order.

```python
import random
import sys
from pathlib import Path

sys.path.insert(0, "backend")
from mini_copilot.analysis.patterns import find_patterns

raw = Path("data/raw")
found = []
for path in sorted(raw.rglob("*.py")):
    text = path.read_text(encoding="utf-8", errors="replace")
    for f in find_patterns(text):
        found.append((f.rule, path.relative_to(raw).as_posix(), f.line))
found.sort(key=lambda x: (x[1], x[2], x[0]))

rng = random.Random(329)
sample = []
for rule in ("if_chain", "list_membership_in_loop", "nested_same_iterable", "range_len"):
    sample += rng.sample([x for x in found if x[0] == rule], 5)
```

### The two questions

- **Correct?** Is the rule's message true of the code? For example, `range_len` says the loop uses `range(len(x))` "just to index into it", so it is correct only if the loop really indexes `x`. A correct finding is a **true positive**. An incorrect one is a **false positive**.
- **Useful?** Would the suggested change be a sensible thing to do here? We say no if the change would not fit the code (the list grows inside the loop, the bodies are long, the index is needed anyway), would change what the code does, or would gain nothing. This is our judgement, and we ask it because a correct finding can still be unhelpful.

One person judged each location once. The check was not blind and nobody checked our answers.

## The 20 findings

Locations are relative to `data/raw/`.

| # | Rule | Location | What the code does | Correct? | Useful? | Why |
|---:|---|---|---|---|---|---|
| 1 | `if_chain` | `httpie__cli/httpie/manager/tasks/plugins.py:228` | Compares `action` with `'install'`, `'upgrade'`, `'uninstall'` and `'list'`; each branch calls a different method (`list()` takes no arguments) | yes | no | A lookup table would need wrappers for the different calls, and an unknown action would behave differently (today `status` is left unset) |
| 2 | `if_chain` | `Textualize__rich/rich/markdown.py:605` | Compares `node_type` with six constants (`"text"`, `"hardbreak"`, `"softbreak"`, `"link_open"`, `"html_inline"`, `"link_close"`), then a different test; several branches run many lines | yes | no | Each branch would need its own handler function |
| 3 | `if_chain` | `psf__requests/src/requests/help.py:48` | Compares `implementation` with `"CPython"`, `"PyPy"`, `"Jython"`, `"IronPython"`, then `else` | yes | no | The PyPy branch reads `sys.pypy_version_info`, which only exists on PyPy, so a table of plain values would fail on CPython |
| 4 | `if_chain` | `Textualize__rich/rich/containers.py:129` | Compares `justify` with `"left"`, `"center"`, `"right"` and `"full"`; each branch is a loop with its own padding rule | yes | no | The branches are loops, not values |
| 5 | `if_chain` | `Textualize__rich/rich/box.py:129` | Compares `level` with `"head"`, `"row"`, `"mid"` and `"foot"`; each branch assigns the same four variables | yes | yes | One table from the level to the four values would be shorter |
| 6 | `list_membership_in_loop` | `TheAlgorithms__Python/graphs/graph_adjacency_matrix.py:503` | `edge not in more_random_edges and edge not in random_edges` inside `for edge in edges` | yes | no | `more_random_edges` grows inside the loop and its items are lists, which cannot go in a set, so "build a set before the loop" does not work |
| 7 | `list_membership_in_loop` | `TheAlgorithms__Python/data_structures/stacks/postfix_to_infix_conversion.py:36` | `item not in ["+", "-", "*", "/", "^"]` inside `for item in postfix_expression` | yes | no | Five short strings; a set gains nothing worth the change |
| 8 | `list_membership_in_loop` | `TheAlgorithms__Python/data_structures/binary_tree/lowest_common_ancestor.py:87` | `parent[i][u] not in [0, parent[i][v]]` inside a `for` loop | yes | no | A list of two items; two comparisons are as clear and a set gains nothing |
| 9 | `list_membership_in_loop` | `psf__requests/src/requests/cookies.py:306` | `cookie.domain not in domains` while building the list `domains`, which is returned in order | yes | no | The list grows in the loop and its order matters, so it would need a second set kept next to it, not a set built before the loop |
| 10 | `list_membership_in_loop` | `TheAlgorithms__Python/ciphers/diffie.py:26` | `val in li`, where `li` is a list that is appended to in the loop and used only for this test | yes | yes | `li` can simply be a set, which removes the repeated scan |
| 11 | `nested_same_iterable` | `TheAlgorithms__Python/maths/entropy.py:79` | `for ch0 in my_alphas:` then `for ch1 in my_alphas:` to build every two-letter sequence | yes | no | Every pair is needed; `itertools.product` would only change the style |
| 12 | `nested_same_iterable` | `TheAlgorithms__Python/data_structures/disjoint_set/disjoint_set.py:137` | A test that compares every pair of nodes | yes | no | Every pair is needed |
| 13 | `nested_same_iterable` | `TheAlgorithms__Python/project_euler/problem_087/sol1.py:37` | `for prime2 in primes` inside `for prime1 in primes` (first of two findings in one triple loop) | yes | no | The problem sums three prime powers, so three loops over the primes are the algorithm |
| 14 | `nested_same_iterable` | `TheAlgorithms__Python/project_euler/problem_087/sol1.py:41` | `for prime3 in primes` inside the other two (second finding in the same triple loop) | yes | no | Same as 13 |
| 15 | `nested_same_iterable` | `python-attrs__attrs/tests/strategies.py:34` | `for outer in lc:` then `for inner in lc:` to build the names `aa` to `zz` | yes | no | Every pair is needed |
| 16 | `range_len` | `TheAlgorithms__Python/cellular_automata/nagel_schrekenberg.py:73` | `for cell in range(len(cells))`, only to read `cells[cell]` | yes | yes | `for cell in cells:` does the same |
| 17 | `range_len` | `TheAlgorithms__Python/maths/primelib.py:124` | `for i in range(len(begin_list))` with an inner `range(i + 1, len(begin_list))` that edits later items | yes | no | The index is needed for the inner range, so `enumerate` gains nothing |
| 18 | `range_len` | `TheAlgorithms__Python/data_structures/hashing/hash_map.py:130` | `for _ in range(len(self._buckets))` repeats once per bucket and never reads an item | **no** | no | The loop does not index the list, so the message ("just to index into it") is wrong |
| 19 | `range_len` | `TheAlgorithms__Python/project_euler/problem_022/sol2.py:34` | `for i in range(len(name))` reading `name[i]` and using `i + 1` | yes | yes | `enumerate(name, 1)` fits exactly |
| 20 | `range_len` | `TheAlgorithms__Python/neural_network/convolution_neural_network.py:173` | `for i in range(len(data))`, only to read `data[i]` | yes | yes | `for item in data:` does the same |

## Results

| Rule | Findings in `data/raw` | Checked | Correct (true positives) | Useful |
|---|---:|---:|---:|---:|
| `if_chain` | 5 | 5 | 5 of 5 | 1 of 5 |
| `list_membership_in_loop` | 28 | 5 | 5 of 5 | 1 of 5 |
| `nested_same_iterable` | 7 | 5 | 5 of 5 | 0 of 5 |
| `range_len` | 149 | 5 | 4 of 5 | 3 of 5 |
| **Overall** | **189** | **20** | **19 of 20 (95%)** | **5 of 20 (25%)** |

**Precision, meaning the share of findings that are true positives:** 100% for `if_chain`, `list_membership_in_loop` and `nested_same_iterable`, 80% for `range_len`, and 95% overall (19 of 20). The 95% confidence interval for 19 of 20 (Wilson) is 76% to 99%. For a rule that was right 5 of 5, the lower end of that interval is 57%, and for `range_len` (4 of 5) the interval is 38% to 96%, so the per-rule figures are rough.

## What this tells us

- **The rules are accurate about what they report.** In 19 of 20 locations the message described the code correctly. The one false positive is a `range(len(x))` loop that never indexes `x`. The rule could skip a loop whose variable is never used, or is named `_`.
- **A correct finding is often not a useful one.** Only 5 of 20 were worth acting on. Every `nested_same_iterable` finding in the sample was an all-pairs loop that the algorithm needs. For `list_membership_in_loop` the advice "build a set before the loop" often does not fit, because the list is built inside the loop. `range_len` was the most useful rule (3 of 5).
- **These numbers are rough.** The sample is small (5 per rule), 13 of the 20 locations are in TheAlgorithms/Python (a collection of short educational algorithms), and two findings (13 and 14) come from one file. The sample is 5 per rule, not in proportion to the findings, and `range_len` is 149 of the 189 findings, so the 95% is not a precision over all 189.
- **We measured precision only.** We did not look for places the rules miss, so there is no recall.
- Before this check we had looked at only two of the flagged locations. This check replaces that.
