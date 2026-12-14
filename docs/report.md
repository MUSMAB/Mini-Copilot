# Mini Copilot: Predicting the Next Token of Python Code

- Course: COSC 329, final project (option "Mini Copilot")
- Team: Prashaant Mudgala, Muhammad Mustafa
- Repository: https://github.com/MUSMAB/Mini-Copilot
- README: [../README.md](../README.md)
- Original plan: [plan.md](plan.md)

## Summary of findings

The best model is the filtered hybrid: the word 10-gram (backoff) and the AST model combined by rank fusion with `w = 0.55`, with suggestions that break the syntax removed. In 5-fold cross-validation it has top1 0.4474 ± 0.0124, top5 0.7111 ± 0.0116 and edit distance 0.5178 ± 0.0113. On the held-out test set it has top1 0.4417, top5 0.7073 and edit distance 0.5211. It is the best of the five models on all three metrics in both, and the five models rank the same on the test set as in cross-validation.

- The word 10-gram guesses the first suggestion better than the AST model (top1 0.4123 against 0.3680, ahead in every fold). The AST model fills the list of five better (top5 0.6597 against 0.6294) and gives more legal first suggestions (valid 0.9725 against 0.9186). The character n-gram is behind at n = 10 (top1 0.3739, top5 0.5718), but its top1 is still rising, so its best order is probably higher.
- Most of the n-gram gain comes in the first three to five orders (word top1 0.0706 at n = 1, 0.3605 at n = 3, 0.4123 at n = 10), and after about n = 7 the differences are smaller than the spread between folds. Interpolated backoff beats add-k at every order from 2 to 10, most of all on top5 (0.6294 against 0.5699 at n = 10).
- Combining the two models beats both. The hybrid at `w = 0.55` has a top1 of 0.4321, above both parents, and its top5 reaches 0.7139 at `w = 0.3`. Dropping suggestions that break the syntax then raised top1 in all five folds, by between 0.0134 and 0.0179 (mean +0.0153), and by 0.0135 on the test set. The filter's valid score of 1.0 proves nothing, because the filter and the valid metric use the same check, and the filter returned an empty list for 0.35% of the CV questions.
- In the editor, one person typed the same program of about 20 lines once with the AST model and once with the filtered hybrid. The acceptance rate was 72.7% (8 of 11 popups) for the AST model and 45.2% (14 of 31) for the filtered hybrid, and every accepted suggestion was at rank 1. The AST model felt better for symbols and keyword arguments, the filtered hybrid for names, but one session per model is an observation and not a test. The four code-analysis rules caught 12 of 12 labelled snippets (which we wrote together with the rules), and 19 of 20 random findings on real code were correct, but only 5 were worth acting on.
- The main caveats: we split by file and not by project, about half of the targets are easy punctuation, and the AST model never suggests a string or number literal (9.3% of the targets), so its top5 cannot exceed about 0.907.

## 1. Introduction

### 1.1 What code completion is

When a programmer types code, an editor can suggest what comes next, the way a phone keyboard suggests the next word. Tools such as GitHub Copilot do this with very large neural networks. In this project we build a much smaller version for Python.

A few words we use throughout:

- Token: the smallest meaningful piece of code, such as `for`, `count`, `==`, `(` or `"hello"`.
- Context: all the code typed before the cursor.
- Target: the token that really comes next in the original file.
- Suggestion list: the ranked tokens a model returns, best first. We ask for 5.

### 1.2 Our question

The simplest model counts. It looks at the last few tokens, finds the same few tokens in the training code, and suggests whatever most often followed them. This is an n-gram model. It knows nothing about Python.

A second kind of model reads the structure of the code. Python has a grammar, so after `for i` only `in` makes sense, whatever the variable is called. A model that builds a syntax tree of the typed code can use that.

Our question is: does knowing the structure of the code beat simply counting? We build both, compare them fairly on the same data, combine them, and put the best one in a small editor.

### 1.3 The models we compare

| Model | What it looks at | How it ranks | Code |
|---|---|---|---|
| Word n-gram, n = 1 to 10 | The last n-1 tokens | Smoothed counts (add-k or interpolated backoff) | `backend/mini_copilot/models/ngram.py` |
| Char n-gram, n = 1 to 10 | The last n-1 characters | Beam search over characters, smoothed counts | same file |
| AST model | The syntax slot the cursor is in, plus names used in this file | Counts per slot, blended with Witten-Bell weights | `models/ast_model.py` |
| Hybrid | Both lists above | Weighted reciprocal-rank fusion | `models/hybrid.py` |
| Filtered hybrid | The hybrid's list, minus suggestions that break the syntax | Hybrid order, invalid ones removed | `models/hybrid_filtered.py` |

### 1.4 Research questions

1. How does accuracy change as the context grows from 1 to 10 tokens (or characters), and when does more context stop helping?
2. Does the AST model beat the n-gram, and does combining them beat both?
3. Which model do we choose using cross-validation and a held-out test set, and how does it feel to use in an editor?

### 1.5 What the assignment asked and where we answer it

| Requirement | Where |
|---|---|
| At least 10 projects in one language, 70/30 split, smoothing for unseen words | Section 2 and Section 3.2 |
| Letter n-gram, n = 1 to 10 | Sections 3.4 and 5.1 |
| Word n-gram, n = 1 to 10 | Sections 3.2, 3.3 and 5.2 |
| AST model with an error-tolerant parser, truncation, syntax-compliance check | Sections 3.5 and 3.6 |
| Accuracy and edit distance | Section 4.2 |
| Interpret results and pick the best model | Sections 5.7 and 8 |
| 5-fold CV for each n-gram, the AST model, and one hybrid | Sections 4.3 and 5 |
| Best model in an editor showing the top 5, swap a second model, report the experience | Section 6 |

## 2. Dataset

### 2.1 The ten projects

We use ten public Python projects, each pinned to one exact commit so that everyone trains on identical code. The list and the full commit hashes are in `data/dataset.json`. `scripts/download_dataset.py` downloads them into `data/raw/`, keeping only `.py` files.

The numbers come from `data/dataset.json` (project, commit, number of `.py` files) and `data/processed/splits.json` (what was skipped and kept). Appendix A shows how the right-hand columns were computed.

| Project | Commit | `.py` files | Empty | Unparsable | Kept | Train | Test | Lines in kept files |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| TheAlgorithms/Python | 6e03a48 | 1,608 | 229 | 21 | 300 (cap) | 210 | 90 | 33,282 |
| psf/requests | 3c7baaa | 37 | 1 | 0 | 36 | 25 | 11 | 12,032 |
| pallets/flask | 49943b5 | 83 | 3 | 0 | 80 | 56 | 24 | 18,392 |
| pallets/click | 2247b35 | 91 | 5 | 0 | 86 | 60 | 26 | 30,378 |
| pallets/jinja | 5ef7011 | 60 | 1 | 0 | 59 | 41 | 18 | 22,875 |
| Textualize/rich | 9d8f9a3 | 213 | 2 | 0 | 211 | 147 | 64 | 51,866 |
| encode/httpx | b5addb6 | 60 | 3 | 0 | 57 | 39 | 18 | 17,753 |
| tqdm/tqdm | 9cf5a12 | 68 | 2 | 0 | 66 | 46 | 20 | 9,028 |
| python-attrs/attrs | c8bb9bf | 56 | 0 | 0 | 56 | 39 | 17 | 21,026 |
| httpie/cli | 5b604c3 | 133 | 9 | 0 | 124 | 86 | 38 | 19,002 |
| **Total** | | **2,409** | **255** | **21** | **1,075** | **749** | **326** | **235,634** |

The licenses are MIT, Apache-2.0, BSD-3-Clause and MPL-2.0 / MIT (see `data/dataset.json`).

### 2.2 Cleaning

`scripts/make_splits.py` applies these rules:

1. Only `.py` files are downloaded.
2. Empty files are skipped (255 files; mostly empty `__init__.py` files).
3. Files that Python's own `ast.parse` rejects are skipped (21 files, all in TheAlgorithms; the list is in `splits.json`).
4. TheAlgorithms/Python is capped at 300 files, because with 1,358 usable files it would otherwise make up most of the data. The files are shuffled first (seed 329), so the 300 are a random sample.

After cleaning, 1,075 files remain.

### 2.3 The 70/30 split and the five folds

Inside each project the usable files are shuffled with seed 329 and cut 70/30. The 70% (749 files, 69.7%) is the training set. The 30% (326 files, 30.3%) is the held-out test set. Both come from the same ten projects.

The five cross-validation folds are made only from the 749 training files, dealt round robin inside each project so that every fold has a mix of projects. The fold sizes are 154, 150, 149, 149 and 147 files (`splits.json`).

The test files never touch cross-validation. We use cross-validation to choose n, the smoothing method and the hybrid weight. If the test files were used for those choices, the test score would be a score on data we had already tuned to, and it would stop being an honest estimate. `scripts/make_splits.py` checks before writing that no test file appears in a fold.

An earlier version of the folds also contained the test files. We fixed this, and every number in this report comes from the fixed folds (`notes.txt` section 2.2).

### 2.4 A limitation of the split

We split by file inside each project, not by project. Other files of the same project are therefore in the training data when we test on a file. They share class names, helper functions, imports and coding style, and some files in TheAlgorithms are near copies of each other. This probably makes our accuracy higher than it would be on a project the models have never seen, and it matters most for names. The n-gram, which copies exact contexts, probably benefits most, and the AST model's in-file name tracking benefits less. The ranking of the models may be less affected than the absolute levels, but we have not tested that. We did not measure the size of this effect; a split by project (for example, leave one project out) would. TheAlgorithms/Python also makes up 300 of the 1,075 files (27.9%), so the models lean towards short educational algorithm code.

## 3. Method

### 3.1 Tokenization

Word tokens (`parsing/tokenizer.py`). We use Python's own `tokenize` module.

| Kept | Dropped |
|---|---|
| Names, keywords, numbers, operators, brackets | Comments |
| Strings (each string is one token) | Blank-line markers (`NL`) |
| `NEWLINE` and `INDENT` tokens, used as context so the model can learn that a block follows a colon | The encoding and end markers |

`DEDENT` tokens have empty text and `NGramModel` removes them. `NEWLINE` and `INDENT` are used as context but never suggested, and they are never test targets (`simulate.py`).

Half-typed code is fine: if `tokenize` fails, we keep the tokens it read before the error.

On Python 3.12 and later, `tokenize` splits an f-string into pieces. For example `f"hi {name}!"` becomes `f"`, `hi `, `{`, `name`, `}`, `!` and `"`. The test-question maker (`simulate.py`) counts the whole f-string as one target. The word n-gram therefore never suggests a whole f-string as one token, so those targets are always misses for it. In our questions, 29 of the 14,665 targets (0.2%) are f-strings (the count is in Appendix C), so this is a small effect. The AST model never suggests literals at all (Section 3.5), and the character model keeps a prefixed string such as `f"hi"` as one token (tested in `test_string_prefix_stays_in_the_token`), so it is not affected in the same way.

Char tokens. Every character is a token, including spaces and newlines.

### 3.2 N-gram training and smoothing

Training is counting (`NGramModel.train`). For every position in every training file, and for every history length from 0 to n-1, we add one to the count of "this token followed this history". Files are counted separately, so the end of one file is never the context for the start of the next. After counting, we store the total for each history so that prediction does not have to re-add them.

Notation: `c(h, w)` is how many times token `w` followed history `h`. `N(h)` is the total of `c(h, w)` over all `w`. `V` is the vocabulary size plus one extra slot for unknown tokens. `k` is the smoothing amount (1.0 in all our runs).

Smoothing is needed because most long histories never occurred in training. Without smoothing, every unseen pair would get probability zero. The extra slot in `V` reserves probability for tokens we have not seen. (In practice a model can only suggest tokens it has seen, so the unknown slot affects the probabilities of seen tokens rather than adding new suggestions.)

Add-k uses only the longest history (up to n-1 tokens) that was seen in training:

```
P(w | h) = ( c(h, w) + k ) / ( N(h) + k * V )
```

If no history of length 1 or more was seen, it falls back to the empty history, which gives add-k unigram probabilities.

Interpolated backoff builds the estimate up from short histories to long ones. Let `h_j` be the last j tokens of the context.

```
P_0(w)       = ( c(w) + k ) / ( N + k * V )                          (no context)
P_j(w | h_j) = ( c(h_j, w) + k * P_{j-1}(w | h_{j-1}) ) / ( N(h_j) + k )
```

for j = 1 up to n-1. A history that was never seen is skipped. The shorter estimate acts as k pseudo-observations for the longer one. With k = 1, a history seen once gives half its weight to the longer context and half to the shorter one. A history seen 99 times gives 99% of its weight to the longer context. The model therefore trusts a long context only as much as it has evidence for it.

To keep prediction fast, at each history length we only consider the 80 most common next tokens, and we score the union of those sets.

### 3.3 Word prediction and prefix completion

`NGramModel._word_predict` returns the k candidates with the highest probability, ties broken alphabetically. Whitespace tokens are never returned.

If the context ends in a name, that name may be unfinished (for example `pri`). In that case the model also scores words that would finish it: words that start with the typed prefix, judged by the context before the prefix. For each such word it keeps the better of the two scores. This lets `pri` produce `print`.

### 3.4 Character n-gram and its beam search

The character model uses the same counting and smoothing, with characters as tokens. A suggestion must still be a whole token, so we build one character at a time with a beam search: we keep only the 30 most promising partial tokens (the beam is `max(16, 6 * k)`, which is 30 for k = 5) and stop after 28 new characters. At each step a partial token is extended with the likeliest next characters (the 18 most common at each context length).

A small state machine (`_char_step` in `ngram.py`) decides when a token is finished: a name ends at a delimiter, an operator ends when it cannot grow into a longer operator (`=` can become `==`, but not `=a`), and a string ends at its closing quote. A newline before any token is a dead end. If the context ends in a name, the typed part is the start of the beam, so the model can either finish the word or end it and begin the next token.

An earlier version of this search had four bugs, listed in `notes.txt` Part 3 and covered by tests in `backend/tests/test_ngram_char.py`. All four are fixed, and the results in `experiments/results/char/` come from the fixed search.

Finished tokens are ranked by their total log probability, including the probability of the character that ends the token, so the model must also believe the token ends where it ends. Section 8.6 explains why we do not divide by the length.

Known limitation: triple-quoted strings are not handled. For example `"""x"""` comes back as `""`.

### 3.5 The AST model

The AST model (`models/ast_model.py`, `parsing/tolerant_parser.py`) asks "what slot of the code is the cursor in?" instead of "what were the last words?"

1. Repair the typed code. Code being typed is almost always broken. The tolerant parser appends just enough fake text to make it parse: it closes open brackets, adds a placeholder `_` for a missing operand, adds `pass` for a missing block body, and adds an `except: pass` for an open `try`. This is the "fill in the missing syntax" step of the assignment.
2. Parse with tree-sitter. It keeps working on broken code and marks the broken part as an error instead of failing. We keep only the tokens that were really typed (those that end before the cut) and discard the fake ones.
3. Describe each token. Each token is stored with its node type, its enclosing node types (up to 4 levels), the statements it sits inside, the number of open brackets, and its role in its parent.
4. Label the next token. Keywords and punctuation keep their text (`if`, `(`, `:`). Every name becomes `<name>`, every number `<number>`, every string `<string>`. This lets the model learn that a name follows `def` without caring which name.
5. Context keys. For the token before the cursor we build a list of keys from most specific to most general (for example: token type plus its parent types, then only its type). There are three families: L (inside a line), B (first line of a new block) and N (start of a line that lines up with an earlier statement, which is how the model knows `else`, `elif` or `except` can follow a body).
6. Counting. For every key we count which label came next. Names are also counted by their text, and names seen fewer than 2 times are dropped.
7. Witten-Bell blending. To predict, we look up all keys of the context and blend their counts from the most general to the most specific. For a key with total count `N` and `T` different next labels:

```
lambda = N / (N + T)
blended = (1 - lambda) * (estimate from the more general keys) + lambda * (count / N)
```

A key that has seen many different continuations (large T) trusts itself less and leans on the more general keys. This is the smoothing for this model.

8. Choosing names. When the model expects a name, that probability is split: 60% to names already used in this file, 40% to names seen in training. Names in the file are weighted higher if they are recent (the weight halves every 80 tokens) or if they followed the same kind of token before. After a dot only attribute names count. If the file has no usable names, all of the mass goes to training names.
9. Half-typed words. If the context ends in a word, we mix in words that would finish it. The unfinished share is 0.2 if the word is known or already in the file, and 0.6 if not.
10. Strings and comments. Inside an open string or comment the model suggests nothing.

By design, the model never suggests a string or number literal. The labels `<string>` and `<number>` are dropped when the suggestion list is built, because the model has no way to say which string or number to write. In our questions 1,358 of the 14,665 targets (9.3%) are strings or numbers.

### 3.6 The syntax check (validity)

The assignment asks us to check a prediction for syntax compliance. `completes_to_valid_python(context, suggestion)` appends the suggestion to the context (adding a space if two name characters would touch), fills in the missing syntax with the tolerant parser, and asks Python's own `ast.parse` whether the result is legal. The valid score is the share of first suggestions that pass. It is computed only over questions where the model returned at least one suggestion.

### 3.7 The hybrid and the filter

Hybrid (weighted reciprocal-rank fusion). `HybridModel` asks the n-gram and the AST model for their top 15, and gives each token a score:

```text
score(token) = w * (1 / rank in the n-gram list) + (1 - w) * (1 / rank in the AST list)
```

A token missing from a list contributes 0 for that list. The tokens are sorted by score (ties alphabetically) and the top k are returned. `w` is the n-gram weight. We use the word 10-gram as the n-gram.

We initially developed the hybrid using a **55:45 weighting**, giving 55% weight to the word 10-gram and 45% to the AST model. This gave slightly more importance to the n-gram's stronger top-1 predictions while still benefiting from the AST model's higher top-5 accuracy and syntax awareness.

This formula has a useful property. A token ranked first by the n-gram scores at least `w`. Any other token scores at most `(1 - w) + w/2` (first in the AST list, second in the n-gram list), which is `1 - w/2`. So if `w > 2/3`, the n-gram's first pick can never be beaten. By the same argument, if `w < 1/3`, the AST model's first pick can never be beaten. The hybrid's top-1 prediction should therefore equal one parent's top-1 prediction at these extremes. We use this as a check on the weight sweep in Section 5.4.

Filtered hybrid. `FilteredHybridModel` is the original plan's "drop suggestions that break the syntax" combination. It asks the hybrid for 30 candidates, keeps the first k that pass the validity check of Section 3.6, and returns them in the hybrid's order. If none pass, it returns nothing rather than a suggestion that breaks the syntax.

After comparing different weights and smoothing methods using five-fold cross-validation, we retained our original **55:45 weighting**, using interpolated backoff smoothing for the word 10-gram. We then applied syntax filtering to create our final selected model, the **filtered hybrid**. Section 5.4 presents the weight comparisons, while Section 8.4 discusses why we retained this configuration.

### 3.8 The editor

The editor (`frontend/server.py` and `frontend/index.html`) is a single web page served by a FastAPI server. We chose this instead of the planned React and CodeMirror editor to keep it in one file with no build step.

At start-up the server trains the word 10-gram (backoff) and the AST model on the 749 training files, which takes about 10 seconds, and builds the filtered hybrid from them: the rank-fusion hybrid with `w = 0.55`, wrapped in the syntax filter of Section 3.7. The three model buttons are labelled Word 10-gram, AST and Hybrid (filtered). In the logs the filtered hybrid has the model id `hybrid`.

The endpoints are `GET /` (the page), `GET /api/models`, `POST /api/suggest` (top 5 for each requested model, with latency and a "parses" flag per suggestion), `POST /api/analyze` (the code-analysis findings) and `POST /api/log` (event logging).

A popup with the top 5 appears at the cursor. A model switcher changes the active model, a side panel shows a second model's suggestions at the same cursor (shared suggestions in bold), the status bar shows latency and what the tolerant parser filled in, and a "This session" panel shows accepted suggestions, average rank, keystrokes saved and dismissed popups. Up and Down pick, Tab or Enter accept, Alt+1 to Alt+5 jump to a row, Esc closes.

When the cursor is in the middle of a word (the prefix is `pri`), the editor also asks the model what it predicts at the start of that word, keeps the candidates that begin with the typed prefix (`print`, `private`, ...) in the model's order and puts them first. The rest of the five is filled with what the model predicts for the full context (`(`, `,`, ...). The exception: for the filtered hybrid, the question about the start of the word goes to the unfiltered hybrid inside it, with 200 candidates. The syntax filter only looks at the top 30 candidates, and in our measurement (Section 6.4) that cut the recall of half-typed identifiers. The prediction for the full context stays filtered. This means the editor's list is not identical to the list used in cross-validation.

Each event is appended to `experiments/editor_logs/{session}.csv` with the columns `timestamp, session, model, event, rank, text, prefix`. The events are `shown` (a popup opened), `accepted` (with the rank and text) and `dismissed` (the popup was closed with Esc or by typing a symbol). `scripts/summarize_editor_logs.py` turns these files into a table. The page opens on the word 10-gram, so every session starts with one `shown` row for that model before the person picks another model. The script can leave those rows out with `--exclude-model ngram`.

### 3.9 The analysis rules

`analysis/patterns.py` walks Python's own syntax tree (`ast`) and reports four beginner patterns. Each finding has a rule name, a line, a message and a suggested fix. Section 7 gives the rules and the evaluation. The editor shows the findings in a "Common patterns" panel half a second after the last keystroke. If the code does not parse yet, the server first completes it with the tolerant parser.

### 3.10 Training cost

Training is counting. There is no gradient descent and no random starting point, so training is a single pass over the training files. The AST model's full 5-fold cross-validation takes about 2 minutes (`notes.txt` section 2.3) and a word 10-gram setting about 10 minutes (order 7 with backoff took 590 s). The character n-gram took 818 s for order 1 and 2,771 s for order 3 when the orders ran one after another, and 4,507 s for order 10 when they ran at the same time (`experiments/results/char/char_cv_summary_backoff.csv`). The hybrid sweep took 583 s summed over its folds (`experiments/results/hybrid_sweep/run.log`), the held-out test run (five models trained on 749 files, 6,429 questions scored) took 28 min 57 s, and the editor starts in about 10 s.

These times include prediction, not only training, and other jobs were running on the same laptop for some of them. Orders 4 to 10 of the character model shared the computer with each other, so their times are longer than a single run would take. The README lists every command with its time.

## 4. Experimental setup

### 4.1 How a test question is made


We use `evaluation/simulate.py` to simulate code completion by truncating a Python file at different token positions. For each file, the script identifies eligible tokens, excluding comments, layout tokens and the first token, and randomly selects up to 20 positions.

At each selected position, the code before the token becomes the **context**, while the actual next token in the original file becomes the **target**. The model receives only the context and produces up to five ranked suggestions. We then compare these suggestions with the target using the evaluation metrics described in Section 4.2.

We use a fixed random seed based on `"329:" + the file length` to make the sampled questions reproducible. All models are evaluated on the same questions for a fair comparison. Across the five cross-validation folds, this produced **14,665 questions**, distributed as 3,022, 2,886, 2,944, 2,894 and 2,919 questions respectively (`experiments/results/hybrid_sweep/run.log`). An f-string is treated as one target token regardless of Python version.

### 4.2 The four metrics

| Metric | Meaning | Better |
|---|---|---|
| **top1** | Share of questions where the first suggestion equals the target | higher |
| **top5** | Share of questions where the target is anywhere in the 5 suggestions | higher |
| **edit distance** | Normalized Levenshtein distance between the first suggestion and the target: the number of single-character changes divided by the longer length, so 0 means identical and 1 means nothing in common. No suggestion counts as an empty string | lower |
| **valid** | Share of first suggestions that keep the code legal (Section 3.6). Computed only over questions where a suggestion was returned | higher |

Top1, top5 and edit distance count every question, so a model that returns nothing is penalized. Valid skips those questions. This matters for the filtered hybrid.

### 4.3 Cross-validation

We use five-fold cross-validation to evaluate each model. In each fold, we train a fresh model on the other four folds (approximately 600 files) and evaluate it on the remaining fold (approximately 150 files), using the test questions described in Section 4.1. This process is repeated five times, so every training-set file is used for validation exactly once.

For each evaluation metric, we report the **mean and standard deviation (SD) across the five folds**. The mean represents the model's average performance across the folds, while the SD measures how much its performance varies between them. A smaller SD indicates more consistent results across the five validation sets, whereas a larger SD indicates greater variation.

We calculate the population standard deviation using `statistics.pstdev` (dividing by 5), as implemented in `evaluation/cross_validation.py`. Because we have only five folds, the SD provides a descriptive measure of variation rather than a precise estimate of uncertainty or statistical significance.

All models are evaluated using the same data splits and test questions, allowing us to compare their performance fairly.

### 4.4 Held-out test procedure

After the models and settings are chosen with cross-validation, `scripts/run_test_eval.py` trains each chosen model once on all 749 training files and scores it once on the 326 test files, with the same question rule and metrics. The script refuses to overwrite an existing result unless asked to. It writes `experiments/results/test_set/test_set.json` and `test_set.csv`. We scored five models: the character n-gram at its best CV order (n = 10), the word 10-gram with backoff, the AST model, the hybrid (backoff, `w = 0.55`) and the filtered hybrid. A test score is a single number, so it has no standard deviation.

### 4.5 Seeds and software

The split seed and the question seed are both 329. We use Python 3.13 and the package versions pinned in `requirements.txt` (including `tree-sitter==0.27.0` and `tree-sitter-python==0.25.0`).

## 5. Results

All numbers are mean ± standard deviation over the 5 folds unless stated.

### 5.1 Character n-gram

From `experiments/results/char/char-{n}gram_backoff_cv.json` (one file per order), run with `scripts/run_char_cv.py`. Backoff smoothing, k = 1.0, 20 questions per file.

| n | top1 | top5 | edit distance | valid |
|---:|---|---|---|---|
| 1 | 0.0002 ± 0.0002 | 0.0046 ± 0.0007 | 0.9590 ± 0.0016 | 0.5283 ± 0.0078 |
| 2 | 0.0954 ± 0.0054 | 0.2371 ± 0.0077 | 0.8948 ± 0.0061 | 0.3472 ± 0.0115 |
| 3 | 0.1456 ± 0.0050 | 0.3521 ± 0.0024 | 0.8349 ± 0.0049 | 0.5540 ± 0.0096 |
| 4 | 0.2068 ± 0.0051 | 0.4449 ± 0.0070 | 0.7594 ± 0.0062 | 0.7238 ± 0.0092 |
| 5 | 0.2470 ± 0.0075 | 0.4911 ± 0.0067 | 0.7054 ± 0.0127 | 0.7613 ± 0.0076 |
| 6 | 0.2928 ± 0.0075 | 0.5222 ± 0.0073 | 0.6596 ± 0.0070 | 0.8101 ± 0.0085 |
| 7 | 0.3214 ± 0.0092 | 0.5427 ± 0.0070 | 0.6318 ± 0.0094 | 0.8286 ± 0.0091 |
| 8 | 0.3421 ± 0.0094 | 0.5570 ± 0.0096 | 0.6121 ± 0.0098 | 0.8392 ± 0.0071 |
| 9 | 0.3580 ± 0.0097 | 0.5633 ± 0.0096 | 0.5978 ± 0.0093 | 0.8429 ± 0.0093 |
| 10 | **0.3739 ± 0.0084** | **0.5718 ± 0.0073** | **0.5814 ± 0.0090** | **0.8548 ± 0.0068** |

Order 1 has no context at all, so it always makes the same guess: the most common next character. Its top1 is therefore almost 0. Its valid score (0.5283) is higher than order 2's (0.3472) even though it is far worse at guessing the right token. Valid measures whether the code stays legal, not whether the guess was right, so a model can score well on it by guessing something harmless. We did not investigate this further.

The curve has not flattened by n = 10. Order 10 is the best order on all four metrics. The top1 gain from one order to the next shrinks, from +0.0458 (order 5 to 6) to +0.0159 (order 8 to 9), and is +0.0159 again from order 9 to 10. That last gain is positive in all five folds (between +0.0078 and +0.0199) and is larger than one standard deviation of the scores (0.0084 to 0.0097), so it is not noise. Top5 rises more slowly (+0.0085 from 9 to 10, also positive in every fold), and valid rises from 0.8429 to 0.8548. The best order is therefore probably above 10, and we did not find it, because the assignment stops at n = 10. Ten characters are only about two to three tokens of context. We use n = 10 for the character model in the rest of the report because it is the best order we have. The per-fold gains come from the `folds` lists in the JSON files.

### 5.2 Word n-gram

These are the two tables in `notes.txt` section 2.6 (same folds and questions as every other result, k = 1.0). Appendix B says why we use the notes and not the earlier JSON files. A cross-check: the backoff n = 10 row (top1 0.4123 ± 0.0160, valid 0.9186 ± 0.0043) equals the hybrid sweep at `w = 0.8`, where the fusion returns the n-gram's first pick.

Backoff

| n | top1 | top5 | edit distance | valid |
|---:|---|---|---|---|
| 1 | 0.0706 ± 0.0025 | 0.3456 ± 0.0075 | 0.9293 ± 0.0026 | 0.3452 ± 0.0120 |
| 2 | 0.2480 ± 0.0060 | 0.5271 ± 0.0065 | 0.7191 ± 0.0050 | 0.8582 ± 0.0085 |
| 3 | 0.3605 ± 0.0113 | 0.6113 ± 0.0098 | 0.6008 ± 0.0121 | 0.9056 ± 0.0056 |
| 4 | 0.3900 ± 0.0114 | 0.6209 ± 0.0103 | 0.5721 ± 0.0123 | 0.9150 ± 0.0043 |
| 5 | 0.4027 ± 0.0130 | 0.6260 ± 0.0115 | 0.5586 ± 0.0139 | 0.9172 ± 0.0036 |
| 6 | 0.4064 ± 0.0135 | 0.6274 ± 0.0123 | 0.5542 ± 0.0140 | 0.9181 ± 0.0043 |
| 7 | 0.4100 ± 0.0143 | 0.6294 ± 0.0120 | 0.5509 ± 0.0148 | 0.9182 ± 0.0043 |
| 8 | 0.4113 ± 0.0148 | 0.6294 ± 0.0121 | 0.5494 ± 0.0153 | 0.9185 ± 0.0043 |
| 9 | 0.4121 ± 0.0154 | 0.6294 ± 0.0122 | 0.5487 ± 0.0157 | 0.9186 ± 0.0043 |
| 10 | 0.4123 ± 0.0160 | 0.6294 ± 0.0122 | 0.5485 ± 0.0161 | 0.9186 ± 0.0043 |

Add-k

| n | top1 | top5 | edit distance | valid |
|---:|---|---|---|---|
| 1 | 0.0706 ± 0.0025 | 0.3456 ± 0.0075 | 0.9293 ± 0.0026 | 0.3452 ± 0.0120 |
| 2 | 0.2463 ± 0.0058 | 0.5177 ± 0.0064 | 0.7207 ± 0.0049 | 0.8531 ± 0.0092 |
| 3 | 0.3556 ± 0.0125 | 0.5852 ± 0.0085 | 0.6077 ± 0.0132 | 0.8652 ± 0.0069 |
| 4 | 0.3850 ± 0.0129 | 0.5812 ± 0.0112 | 0.5793 ± 0.0138 | 0.8737 ± 0.0053 |
| 5 | 0.3971 ± 0.0153 | 0.5781 ± 0.0117 | 0.5664 ± 0.0161 | 0.8763 ± 0.0045 |
| 6 | 0.4001 ± 0.0152 | 0.5736 ± 0.0135 | 0.5625 ± 0.0157 | 0.8769 ± 0.0041 |
| 7 | 0.4037 ± 0.0162 | 0.5723 ± 0.0126 | 0.5591 ± 0.0164 | 0.8771 ± 0.0043 |
| 8 | 0.4055 ± 0.0165 | 0.5708 ± 0.0127 | 0.5573 ± 0.0168 | 0.8774 ± 0.0044 |
| 9 | 0.4059 ± 0.0167 | 0.5704 ± 0.0130 | 0.5569 ± 0.0170 | 0.8775 ± 0.0045 |
| 10 | 0.4059 ± 0.0171 | 0.5699 ± 0.0132 | 0.5569 ± 0.0172 | 0.8776 ± 0.0046 |

At n = 1 there is no context to back off from, so the two methods give identical numbers. For every n from 2 to 10, backoff is better than add-k on top1, top5 and valid.

![Top1 against n](img/ngram_top1_by_n.png)

![Top5 against n](img/ngram_top5_by_n.png)

*Figures 1 and 2. Top1 and top5 against n for the word n-gram (backoff and add-k) and the character n-gram (orders 1 to 10), with the AST model as a reference band. Bars are one standard deviation across folds.*

### 5.3 AST model

From `experiments/results/ast_cv.json`, run with `scripts/run_ast_cv.py`.

| Fold | top1 | top5 | edit distance | valid |
|---:|---|---|---|---|
| 0 | 0.3805 | 0.6678 | 0.5845 | 0.9739 |
| 1 | 0.3711 | 0.6518 | 0.5960 | 0.9702 |
| 2 | 0.3645 | 0.6542 | 0.5998 | 0.9749 |
| 3 | 0.3607 | 0.6648 | 0.6032 | 0.9762 |
| 4 | 0.3631 | 0.6598 | 0.6031 | 0.9675 |
| **Mean ± std** | **0.3680 ± 0.0072** | **0.6597 ± 0.0061** | **0.5973 ± 0.0069** | **0.9725 ± 0.0032** |

The AST model's standard deviations are about half those of the word n-gram at high n (for top1, 0.0072 against 0.0160 for the 10-gram).

### 5.4 Hybrid weight sweep

From `experiments/results/hybrid_sweep/hybrid_sweep_summary.csv`, made by `scripts/run_hybrid_sweep.py`. The sweep caches each fold's predictions of the word 10-gram (add-k and backoff) and the AST model, and scores every weight with the real `HybridModel`. At `w = 0.55` with add-k it reproduced `experiments/results/hybrid_cv.json` exactly (the script checks this after every fold and prints `REPRODUCED hybrid_cv.json`).

Backoff n-gram + AST

| w | top1 | top5 | edit distance | valid |
|---:|---|---|---|---|
| 0.3 | 0.3680 ± 0.0072 | 0.7139 ± 0.0114 | 0.5973 ± 0.0069 | 0.9725 ± 0.0032 |
| 0.4 | 0.3890 ± 0.0043 | 0.7128 ± 0.0114 | 0.5781 ± 0.0046 | 0.9708 ± 0.0031 |
| 0.5 | 0.4293 ± 0.0091 | 0.7097 ± 0.0117 | 0.5384 ± 0.0087 | 0.9616 ± 0.0029 |
| 0.55 | 0.4321 ± 0.0124 | 0.7072 ± 0.0115 | 0.5327 ± 0.0118 | 0.9480 ± 0.0021 |
| 0.6 | 0.4193 ± 0.0141 | 0.7038 ± 0.0118 | 0.5439 ± 0.0139 | 0.9281 ± 0.0038 |
| 0.7 | 0.4123 ± 0.0160 | 0.6897 ± 0.0104 | 0.5485 ± 0.0161 | 0.9186 ± 0.0043 |
| 0.8 | 0.4123 ± 0.0160 | 0.6802 ± 0.0117 | 0.5485 ± 0.0161 | 0.9186 ± 0.0043 |

Add-k n-gram + AST

| w | top1 | top5 | edit distance | valid |
|---:|---|---|---|---|
| 0.3 | 0.3680 ± 0.0072 | 0.7116 ± 0.0107 | 0.5973 ± 0.0069 | 0.9725 ± 0.0032 |
| 0.4 | 0.4092 ± 0.0082 | 0.7060 ± 0.0122 | 0.5583 ± 0.0084 | 0.9707 ± 0.0022 |
| 0.5 | 0.4360 ± 0.0111 | 0.6913 ± 0.0122 | 0.5331 ± 0.0106 | 0.9223 ± 0.0056 |
| 0.55 | 0.4330 ± 0.0149 | 0.6880 ± 0.0122 | 0.5317 ± 0.0147 | 0.9018 ± 0.0044 |
| 0.6 | 0.4154 ± 0.0161 | 0.6831 ± 0.0118 | 0.5487 ± 0.0163 | 0.8844 ± 0.0049 |
| 0.7 | 0.4059 ± 0.0171 | 0.6601 ± 0.0099 | 0.5569 ± 0.0172 | 0.8776 ± 0.0046 |
| 0.8 | 0.4059 ± 0.0171 | 0.6452 ± 0.0100 | 0.5569 ± 0.0172 | 0.8776 ± 0.0046 |

Sanity check of the sweep. At `w = 0.3`, top1, edit distance and valid equal the AST model's numbers in Section 5.3 to four decimals (0.3680, 0.5973, 0.9725). At `w = 0.7` and `w = 0.8`, they equal the word 10-gram's (backoff: 0.4123, 0.5485, 0.9186; add-k: 0.4059, 0.5569, 0.8776). This is what the thresholds of Section 3.7 predict, so it is evidence that the sweep code is correct.

![Hybrid weight sweep](img/hybrid_weight_sweep.png)

*Figure 3. Top1, top5 and valid of the backoff hybrid against the n-gram weight w. The star marks the filtered hybrid at w = 0.55. The dotted lines are the thresholds 1/3 and 2/3 of Section 3.7. Source: `hybrid_sweep_summary.csv`.*

### 5.5 Filtered against unfiltered hybrid

From `hybrid_backoff_w0.55.json` and `hybrid_backoff_w0.55_filtered.json` in `experiments/results/hybrid_sweep/`.

| Model (backoff, w = 0.55) | top1 | top5 | edit distance | valid |
|---|---|---|---|---|
| Hybrid | 0.4321 ± 0.0124 | 0.7072 ± 0.0115 | 0.5327 ± 0.0118 | 0.9480 ± 0.0021 |
| Hybrid + syntax filter | **0.4474 ± 0.0124** | 0.7111 ± 0.0116 | **0.5178 ± 0.0113** | 1.0000 ± 0.0000 |

Both models were tested on exactly the same questions in each fold, so the right comparison is a paired one, fold by fold:

| Fold | 0 | 1 | 2 | 3 | 4 | Mean |
|---|---:|---:|---:|---:|---:|---:|
| top1, filtered minus unfiltered | +0.0179 | +0.0146 | +0.0149 | +0.0155 | +0.0134 | +0.0153 |
| top5, filtered minus unfiltered | +0.0096 | +0.0055 | -0.0020 | +0.0055 | +0.0010 | +0.0039 |
| edit distance, filtered minus unfiltered | -0.0175 | -0.0148 | -0.0136 | -0.0156 | -0.0130 | -0.0149 |

Top1 improved in all five folds, by between 0.0134 and 0.0179 (mean +0.0153). The standard deviation of a score shows how much it moves between folds, not how uncertain a difference between two models is when they share the same folds. The five paired differences have a standard deviation of only 0.0015, while the top1 scores themselves have 0.0124: some folds are harder than others, which affects both models alike and cancels in a paired comparison. So the gain is consistent and not noise. Edit distance (lower is better) improved in every fold too. Top5 improved on average but not in every fold, so we treat the top5 change as small. The mechanism is that invalid tokens had been taking the first slot in some questions, and the filter lets the next valid candidate move up.

The valid score of 1.0000 is not an independent measurement. The filter removes every suggestion that fails the validity check, and the valid metric is that same check, so the filtered model scores 1.0 by construction. We do not use it as evidence. The evidence is the paired gain above.

Empty suggestions. The filter can return an empty list. A question with an empty list counts as a miss for top1, top5 and edit distance, and is skipped by valid. In a separate run over the five folds that counted the empty lists (its output is not saved in a result file), the filtered hybrid returned an empty list for 52 of the 14,665 questions (0.35%). Per fold the share is 0.36%, 0.42%, 0.24%, 0.10% and 0.65%. If an empty list is counted as an invalid answer, the valid score is 0.9965 ± 0.0018 and not 1.0000. So the filter is almost never silent, but the 1.0000 above leaves out the questions where it was. We did not measure the empty share on the test set.

### 5.6 Models side by side

The CV means from Sections 5.1 to 5.5.

| Model | top1 | top5 | edit distance | valid |
|---|---|---|---|---|
| Char n-gram, backoff (best order: n = 10) | 0.3739 ± 0.0084 | 0.5718 ± 0.0073 | 0.5814 ± 0.0090 | 0.8548 ± 0.0068 |
| Word n-gram, n = 10, backoff | 0.4123 ± 0.0160 | 0.6294 ± 0.0122 | 0.5485 ± 0.0161 | 0.9186 ± 0.0043 |
| AST model | 0.3680 ± 0.0072 | 0.6597 ± 0.0061 | 0.5973 ± 0.0069 | 0.9725 ± 0.0032 |
| Hybrid, backoff, w = 0.55 | 0.4321 ± 0.0124 | 0.7072 ± 0.0115 | 0.5327 ± 0.0118 | 0.9480 ± 0.0021 |
| Hybrid + syntax filter, backoff, w = 0.55 | **0.4474 ± 0.0124** | 0.7111 ± 0.0116 | **0.5178 ± 0.0113** | 1.0000 (by construction) |

The character n-gram has the lowest top5 (0.5718) and the lowest valid score (0.8548) of the five. On top1 and edit distance it is ahead of the AST model (0.3739 against 0.3680, and 0.5814 against 0.5973), and the top1 gap is smaller than the spread between folds. Its top1 is still rising at n = 10.

![Model comparison](img/model_comparison.png)

*Figure 4. Top1, top5 and valid of the best model of each kind. Source: the tables above.*

A paired comparison of top1 across folds, using the same questions in each fold (the n-gram's per-fold top1 is taken from the `w = 0.8` sweep file, which equals the n-gram's top1 exactly):

| Comparison (top1) | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Mean |
|---|---:|---:|---:|---:|---:|---:|
| Word 10-gram minus AST | +0.0381 | +0.0118 | +0.0571 | +0.0487 | +0.0658 | +0.0443 |
| Hybrid (w = 0.55) minus word 10-gram | +0.0182 | +0.0305 | +0.0200 | +0.0128 | +0.0178 | +0.0199 |
| Filtered hybrid minus word 10-gram | +0.0361 | +0.0450 | +0.0350 | +0.0283 | +0.0312 | +0.0351 |

Each of these differences is positive in every fold.

### 5.7 Test-set results and the best model

From `experiments/results/test_set/test_set.json` (and `test_set.csv`), written by `scripts/run_test_eval.py`. Each model was trained once on all 749 training files and scored once on the 326 held-out files (6,429 questions, 28 min 57 s in total). The CV rows repeat the means from Sections 5.1 to 5.6. A test score is one number, so it has no standard deviation.

| Model | Set | top1 | top5 | edit distance | valid |
|---|---|---|---|---|---|
| Char n-gram, n = 10, backoff | CV | 0.3739 ± 0.0084 | 0.5718 ± 0.0073 | 0.5814 ± 0.0090 | 0.8548 ± 0.0068 |
| | **Test** | 0.3718 | 0.5729 | 0.5849 | 0.8549 |
| Word n-gram, n = 10, backoff | CV | 0.4123 ± 0.0160 | 0.6294 ± 0.0122 | 0.5485 ± 0.0161 | 0.9186 ± 0.0043 |
| | **Test** | 0.4153 | 0.6287 | 0.5433 | 0.9149 |
| AST model | CV | 0.3680 ± 0.0072 | 0.6597 ± 0.0061 | 0.5973 ± 0.0069 | 0.9725 ± 0.0032 |
| | **Test** | 0.3584 | 0.6517 | 0.6067 | 0.9675 |
| Hybrid, backoff, w = 0.55 | CV | 0.4321 ± 0.0124 | 0.7072 ± 0.0115 | 0.5327 ± 0.0118 | 0.9480 ± 0.0021 |
| | **Test** | 0.4282 | 0.7056 | 0.5341 | 0.9437 |
| Hybrid + syntax filter, backoff, w = 0.55 | CV | 0.4474 ± 0.0124 | 0.7111 ± 0.0116 | 0.5178 ± 0.0113 | 1.0000 (by construction) |
| | **Test** | **0.4417** | **0.7073** | **0.5211** | 1.0000 (by construction) |

The order of the five models is the same on the test set as in cross-validation on all four metrics. Section 8.8 compares the two sets in detail.

The best model. Our choice, made from cross-validation before the test set was scored, is the filtered hybrid with a backoff word 10-gram and `w = 0.55`, for these reasons:

- It has the highest top1 (0.4474) and the lowest edit distance (0.5178) in cross-validation.
- Its top5 (0.7111) is within about 0.003 of the best top5 in the sweep (0.7139, the unfiltered hybrid at `w = 0.3`), far less than one standard deviation (0.0116).
- It never suggests something that breaks the syntax, which is guaranteed by the filter.
- Its top1 is above the unfiltered hybrid's in all five folds (mean gain +0.0153, Section 5.5, our main evidence for the filter), above the word 10-gram's in all five folds (mean gain +0.0351, Section 5.6) and above the AST model's in all five folds.
- It is also the best model on the held-out test set, on top1 (0.4417), top5 (0.7073) and edit distance (0.5211). Its top1 on the test set is above the unfiltered hybrid's by 0.0135, which is close to the CV gain of +0.0153. The test set gives one comparison and not five, so we use it as a confirmation and not as a second proof.

The price is that it can return fewer than five suggestions, or none (52 of the 14,665 CV questions, 0.35%, Section 5.5; we did not measure the share on the test set), and it does more work per keystroke (roughly three times as long as the word 10-gram in our timing, 33.2 ms against 11.2 ms at a half-typed word, still far below 100 ms, Section 6.3). If the editor only needs the best coverage of a list of 5, the unfiltered hybrid at a low weight is a reasonable alternative.

## 6. Editor and coding experience

### 6.1 What the editor does

Section 3.8 describes the editor. To start it, run `.venv/bin/python frontend/server.py` and open http://127.0.0.1:8000.

![The editor with the Hybrid (filtered) model](img/editor.png)

*Figure 5. The editor with the Hybrid (filtered) model active, after the program of Section 6.2 was typed up to `return i` on its last line. The popup at the cursor shows `items`, `isinstance`, `int`, `item` and `iter`, and the AST model's top 5 in the panel on the right is the same five.*

The editor offers three models: Word 10-gram, AST and Hybrid (filtered), and it opens on the word 10-gram. The hybrid is the filtered hybrid of Section 3.7, our best model from cross-validation. When the cursor is in the middle of a word, the completions of the typed prefix come from the unfiltered hybrid inside it.

### 6.2 The two-model comparison

We compared the AST model and the Hybrid (filtered). We chose the AST model as the second model because it is the syntax-aware one, and it has the better top5 of the two single models (0.6597 against 0.6294 for the word 10-gram, Section 5.6). One person typed the same program twice, once with each model, switching the model with the model switcher. The program is about 20 lines (Figure 5 shows it): the imports `import os` and `from collections import Counter`; `count_words(path)`, which opens the file, loops over its lines and over `line.split()`, counts each word with `counts[word] += 1` on a `Counter`, and returns the counter; `top_words(path, k=5)`, which calls `count_words(path)` and returns something from the counts; and `top_items(counts, k)`, which calls `sorted(counts.items(), key=lambda x: x[1], reverse=True)` and returns the result. The AST session was typed first, then the Hybrid (filtered) session. Each popup that opens, each accepted suggestion (with its rank) and each dismissal is logged to `experiments/editor_logs/`. The table below is the output of `scripts/summarize_editor_logs.py --markdown --exclude-model ngram`. The acceptance rate is accepted divided by shown.

| Model | Sessions | Shown | Accepted | Dismissed | Acceptance rate | Mean accepted rank | Accepted at rank 1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| AST | 1 | 11 | 8 | 4 | 72.7% | 1.00 | 100.0% |
| Hybrid (filtered) | 1 | 31 | 14 | 12 | 45.2% | 1.00 | 100.0% |

We left out the one `shown` row for the word 10-gram that each file starts with. That leaves 80 events: 23 for the AST session and 57 for the Hybrid (filtered) session.

The logs cover only part of the program. Neither has rows for the imports or `count_words`, and the AST log ends at `counts.items` (its last accepted row is `items`), with no rows for `key`, `lambda`, `reverse` or `return`.

- The two sessions logged different numbers of events (23 and 57), so we compare rates and not counts. Every accepted suggestion was at rank 1 in both sessions, so the mean rank of 1.00 says nothing about the quality of the lower rows.
- A popup is counted as `shown` when it opens and is not counted again while it stays open. The first accepted AST suggestion (`split`) has no AST `shown` row before it, probably because the popup that was open then had been opened by the word 10-gram when the page loaded. Without that acceptance the AST rate would be 7 of 10 (70.0%). A popup that closes because of a click, a scroll or the Enter key is not counted as dismissed, so shown is usually larger than accepted plus dismissed. The log records which model was active at the moment of each event, so switching models mid-session splits the counts correctly.
- This is one person, one session per model, and one task. The Hybrid (filtered) session was typed after the AST session, so the person knew the task better the second time. Two sessions cannot show that one model is better, and we make no claim of that kind. The word 10-gram was not part of the comparison; its only rows are the two page-load rows we left out.

These are the impressions of the person who typed, written after the two sessions. They are not measurements.

- The AST model predicted keyword arguments such as `reverse` more accurately, and it gave suggestions more often, because its list also contained brackets, square brackets, colons and other symbols. For a variable or function name that is unique in the file, it usually had the right one after we had typed one to three letters.
- The filtered hybrid was better at names: variables, and the words that come after a `.` or an `=`. It offered fewer symbols such as `(` and `[`. After `reverse` in `sorted(..., reverse=True)` it suggested only `=`, which is the one valid next token there. The log has the matching row: `=` accepted at rank 1 with the prefix `reverse`.
- The logs cannot confirm these impressions. The AST log has no row for `key`, `lambda` or `reverse`, and the number of popups (11 for AST and 31 for the filtered hybrid) depends on how we typed in each session, so we treat "more often" as an impression.

Section 8.9 connects these impressions to the offline metrics.

### 6.3 Latency

The status bar of the editor, and the `latency_ms` field of every `/api/suggest` response, show how long the active model took for one request. Each row is 20 calls on the running server with a 30-line snippet, timed by the client, so the times include the HTTP round trip (not saved in a result file). The AST model was not timed separately.

| Cursor position | Model | Median | Max |
|---|---|---:|---:|
| In the middle of a word (`counts.ite`) | Word 10-gram | 11.2 ms | 27.1 ms |
| | Hybrid (filtered) | 33.2 ms | 38.9 ms |
| Right after a dot | Word 10-gram | 7.1 ms | 7.3 ms |
| | Hybrid (filtered) | 19.5 ms | 19.9 ms |

All values are well under the roughly 100 ms at which typing starts to feel laggy. The filtered hybrid takes roughly three times as long as the word 10-gram, because it runs both models, asks each for 30 candidates and runs the validity check on candidates until it has five that pass.

### 6.4 Half-typed words and the filter

Completing a half-typed word (`ite` becomes `items`) is a different question from the next token. The right word is usually among the candidates that begin with the typed letters, and an identifier rarely breaks the syntax, so the filter has little to remove. But the filter only looks at the first 30 candidates, and the right word is sometimes further down the list. We counted, for 196 half-typed identifiers, whether the true word is in the top 5 (not saved in a result file):

| Version | Recall of the true word in the top 5 |
|---|---:|
| Unfiltered hybrid | 84.2% |
| Filtered hybrid, pool of 30 | 70.9% |
| Final editor (filtered for the next token, unfiltered hybrid for the half-typed word) | 82.7% |

This is why the editor's mid-word completions skip the filter. The final editor is a little below the unfiltered hybrid (82.7% against 84.2%), and we did not look into why. Cross-validation never exercises this path, because it asks for whole next tokens.

### 6.5 What is missing

- One token at a time. The editor suggests a single token. It does not complete several tokens or whole lines.
- Ranking by names in the user's own file. Only the AST model ranks names by whether they were used earlier in the file. The word 10-gram does not, so a name we defined a few lines earlier gets no boost in its list (a cache model, Section 8.10).
- Symbols are not worth suggesting one at a time. Typing `(` or `=` is one key press, and accepting it with Tab is also one key press, plus a look at the list, so by the page's own count a one-character suggestion saves 0 keystrokes. A symbol suggestion only pays off if accepting it brings more with it (a multi-token suggestion) or if there is a quicker way to accept it.
- No outside users. The editor has been used by the team only, and the comparison of Section 6.2 is one person and one task.
- The planned React and CodeMirror editor was replaced by a single HTML page, so it has no syntax highlighting library, no multi-file support and no undo history beyond what the browser gives a text area.
- The editor's list is not identical to the list used in cross-validation (the prefix rule and its exception, Section 3.8).

## 7. Code analysis

The extra feature of the project is a small analyzer that reads Python code and points out common beginner patterns. It does not run the code or give a style score.

### 7.1 The rules

`analysis/patterns.py`, using Python's `ast` module:

| Rule | What it flags | Suggestion |
|---|---|---|
| `if_chain` | An if/elif chain of 4 or more branches that compare one name to constants | Use a dictionary lookup |
| `range_len` | `for i in range(len(x))` | Use `enumerate(x)` or loop over `x` directly |
| `list_membership_in_loop` | `v in some_list` (or `not in`) inside a loop or comprehension, where the list is a list literal or a name that is only ever assigned list literals | Build a set before the loop |
| `nested_same_iterable` | A `for` loop inside a `for` loop over the same name, reported at the inner loop | Check that the inner loop is needed |

The planned complexity estimate (`analysis/complexity.py`) and the wrapper for Ruff and Radon (`analysis/static_checks.py`) are not built. Both files say so and raise `NotImplementedError`. The panel in the editor and the `/api/analyze` endpoint expose the four rules.

### 7.2 Evaluation on labelled snippets

`scripts/eval_analysis.py` scores the rules on 16 short snippets in `backend/tests/data/analysis_snippets/`: 3 for each rule (12 in total) and 4 clean ones.

| Result | Count |
|---|---|
| Snippets with one issue caught | 12 of 12 (3 of 3 for each rule) |
| Snippets with one issue missed | 0 |
| False alarms (any finding on a clean snippet, or any extra finding) | 0 |

This is weak evidence. The snippets were written together with the rules, by the same people, so the rules were shaped to catch exactly these snippets. Twelve positive and four negative examples are too few to estimate how often the rules are right on code they were not written for. The unit tests in `test_patterns_rules.py` (23 tests) are better at showing that the rules ignore the cases they should ignore.

### 7.3 Scan of real code

We ran `find_patterns` over all 2,409 `.py` files in `data/raw` (the files of the ten dataset projects, before cleaning).

| Rule | Findings |
|---|---:|
| `range_len` | 149 |
| `list_membership_in_loop` | 28 |
| `nested_same_iterable` | 7 |
| `if_chain` | 5 |
| Files with at least one finding | 118 of 2,409 |

That is 189 findings. A scan shows that the rules run on real code without crashing, but not that what they flag is right, so we checked a random sample of them (Section 7.4). We have not measured how many problems the rules miss, so there is no recall.

### 7.4 Check of 20 findings

We drew 20 of the 189 findings at random (seed 329, 5 per rule; all 5 `if_chain` findings are in the sample), opened each in `data/raw`, and judged two things: is the rule's message correct about the code (a true positive), and would the suggested change be useful. The full list, with the code seen and the reason for each answer, is in [analysis_handcheck.md](analysis_handcheck.md).

| Rule | Findings | Checked | Correct (true positives) | Useful |
|---|---:|---:|---:|---:|
| `if_chain` | 5 | 5 | 5 of 5 | 1 of 5 |
| `list_membership_in_loop` | 28 | 5 | 5 of 5 | 1 of 5 |
| `nested_same_iterable` | 7 | 5 | 5 of 5 | 0 of 5 |
| `range_len` | 149 | 5 | 4 of 5 | 3 of 5 |
| **Overall** | **189** | **20** | **19 of 20 (95%)** | **5 of 20 (25%)** |

Precision (the share of findings that are true positives) is 95% overall, with a 95% confidence interval of 76% to 99%, and 80% for `range_len` (the interval for 4 of 5 is 38% to 96%). The one false positive is a `range(len(x))` loop that never indexes `x`. This is better evidence than the snippet score of Section 7.2, because this is code the rules were not written for. But correct is not the same as useful: only 5 of 20 findings were worth acting on. Every `nested_same_iterable` finding was an all-pairs loop that the algorithm needs, and the advice "build a set before the loop" often does not fit because the list is built inside the loop. `range_len` was the most useful rule.

The sample is small, 13 of the 20 locations are in TheAlgorithms/Python, two findings come from one file, the sample is not in proportion to the findings (`range_len` is 149 of 189), and one person judged each location once, without a second check. We did not check for missed problems.

### 7.5 Known weaknesses

The rules are heuristics. `range(len(x))` is flagged even when the index is really needed for a second list. A loop over the same list inside a loop over that list is sometimes meant (all pairs). A chain of four comparisons is sometimes the clearest way to write something. The list-membership rule does not tell scopes apart, so it can mix up two variables that share a name in different functions, and it stays quiet when it cannot tell what a name holds.

## 8. Discussion

Most results were what we expected. More context helps until the counts get too sparse, interpolated backoff beats add-k, the AST model keeps the code legal more often and the n-gram makes the better first guess, combining them beats both, and the held-out test set agrees with cross-validation. A few things surprised us. Add-k gets worse on top5 as n grows (Section 8.2). The character model's valid score is higher at n = 1 than at n = 2 (Section 5.1). We do not know why the add-k and backoff hybrids differ more on valid than on top1 (Section 8.4). And the AST model had the higher acceptance rate in the editor even though the filtered hybrid scores better offline (Section 8.9). The rest of this section explains each result with ideas from the course (the Markov assumption, bias and variance, sparsity and smoothing) and ends with what we would change.

### 8.1 The effect of n, and why it flattens

An n-gram model makes the Markov assumption: the next token depends only on the last n-1 tokens, and everything earlier is ignored. The choice of n is a trade-off between bias and variance.

- A small n has high bias. The model ignores context that matters. At n = 1 there is no context at all, so the model suggests the same common tokens everywhere: top1 is 0.0706 (backoff). At n = 3 the model sees two tokens, and top1 rises to 0.3605.
- A large n has high variance. A long context is specific, so the model has seen it only a few times, and the estimate rests on very few counts.

This is the problem of sparsity. The number of possible contexts grows exponentially with n, while the training data stays the same (749 files; the 1,075 kept files hold 235,634 lines). Most contexts of seven tokens that appear in a test file never appeared in training. In those cases the model falls back to a shorter context anyway, so a larger n adds little. Long contexts only help where code repeats exactly, such as imports and boilerplate.

The numbers fit this. With backoff, top1 goes from 0.3605 (n = 3) to 0.4027 (n = 5) to 0.4123 (n = 10), and top5 from 0.6113 to 0.6260 to 0.6294. Most of the gain is in the first few orders. The differences after n = 7 are far smaller than the spread between folds: n = 7 and n = 10 have top1 of 0.4100 ± 0.0143 and 0.4123 ± 0.0160, a gap of 0.0023, so we cannot say that n = 10 is better than n = 7. We use n = 10 because it is never worse. A smaller n such as 7 would do about as well and keep fewer counts in memory.

### 8.2 Why add-k top5 falls with n while backoff keeps improving

With add-k the top5 reaches its best at n = 3 (0.5852) and then slowly falls to 0.5699 at n = 10. With backoff it keeps rising, from 0.6113 to 0.6294. At n = 10 the gap between the two is 0.0064 on top1, but 0.0595 on top5 and 0.0410 on valid.

From reading `ngram.py`, the likely reason is that add-k trusts only the longest context it has seen. Suppose a nine-token context was seen once, followed by one particular token. Add-k then gives that token a high probability. Every candidate that did not follow this exact context gets the same small probability, because add-k adds the same k to each. These candidates all tie, and ties are broken alphabetically, so the second to fifth places of the list are filled by alphabetical order and not by what the shorter, better-supported contexts say. The first suggestion is still reasonable, which is why top1 hardly changes, but the rest of the list is poor, which is why top5 and valid suffer. (We did not count how often this happens.)

Backoff uses the shorter context's estimate as a starting point for the longer one, so unseen candidates are still ordered by the shorter contexts. It also weighs the long context by how often it was seen. Backoff is therefore a way to keep the benefit of long contexts without paying for their variance, which is why its curve flattens instead of falling.

### 8.3 Why the AST model wins on top5 and validity, and the n-gram wins on top1

The two models fail in different ways.

The AST model knows the grammar. After `for i` it expects `in`, whatever the variable is called, and it lists the tokens that can legally follow. That gives a wide and well-ordered list (top5 0.6597 against 0.6294 for the 10-gram) and a high rate of legal suggestions (0.9725 against 0.9186). It also needs little data: when we trained it on about 30% fewer files (after the fold fix of Section 2.3), its top1 stayed at 0.3680 and its top5 at 0.6597 (`notes.txt` section 2.5). But it blurs identity: every name is one label, so choosing *which* name relies on a few rules (names in this file, names seen in training). It cannot copy a long exact idiom the way an n-gram can. And it never suggests a string or number literal. In our questions, 852 targets are strings and 506 are numbers out of 14,665 (`notes.txt` section 2.4), which is 9.3%. So the AST model can never be right on about 9% of questions, and its top5 can be at most about 0.907. Part of its top1 gap to the n-gram may come from this ceiling and not from a lack of structural knowledge. The n-gram can propose literals that are common in context, and the hybrid can take them from the n-gram's list.

The n-gram knows nothing about grammar, but it sees the exact last tokens. Code is repetitive, so the exact words before the cursor are often a very strong clue. This is why its first guess is better (top1 0.4123 against 0.3680). It can also suggest literals that are common in context. But it has no sense of structure, so it sometimes proposes a token that cannot legally come next (valid 0.9186), and its 5-token list is less complete.

F-strings are a smaller case. On Python 3.12 and later the word n-gram sees an f-string as several tokens, so it cannot be right on the 29 of 14,665 questions (0.2%) whose target is one (Appendix C). The AST model and the hybrid cannot get these questions either, so the ranking of the models does not change.

The paired comparison in Section 5.6 shows that the n-gram's top1 lead holds in every fold. Since each model is right in places where the other is not, combining them should help. This is the motivation for the hybrid, and the results support it: the hybrid's top5 at `w = 0.3` is 0.7139, higher than both models (0.6597 and 0.6294), and its top1 at `w = 0.55` (0.4321) is higher than both models' top1.

### 8.4 What the weight sweep shows

The sweep (Section 5.4) shows two things.

1. Top1 and top5 pull in different directions. Top1 peaks at `w` between 0.5 and 0.55 (0.4293 and 0.4321 with backoff) and falls on both sides. Top5 is highest at low `w` (0.7139 at 0.3) and falls steadily as the n-gram gets more weight (0.6802 at 0.8). Valid falls the same way, from 0.9725 to 0.9186. The n-gram's weight buys a better first guess and the AST model's weight buys better coverage and legality, and a single `w` cannot maximize both.
2. Backoff and add-k give about the same top1 but different validity. At `w = 0.55`, top1 is 0.4321 with backoff and 0.4330 with add-k, but valid is 0.9480 against 0.9018. We have not worked out why valid differs more than top1. It is in line with the add-k 10-gram's own lower valid (0.8776 against 0.9186), which the hybrid partly inherits.

The best `w` is not sharply defined. Between `w = 0.5` and `w = 0.6` the top1 changes by at most 0.0128 (backoff), about one standard deviation. We chose `w = 0.55` because it is the best top1 in the sweep for backoff.

### 8.5 The filter

The filter turns a small amount of knowledge about syntax into a gain in top1. In some questions the hybrid's first suggestion breaks the syntax, so it cannot be the target (the target is a real token from a file that parses), and removing it lets the next candidate take the first slot. Section 5.5 has the paired evidence. A legal token is not necessarily the right one, though (`)` is often legal and wrong), and the filter can return nothing: this happened for 52 of the 14,665 questions (0.35%), which makes the valid score 0.9965 ± 0.0018 and not 1.0000.

### 8.6 Character against word, and the length-normalization failure

The character model solves a harder problem. It has to spell the token one character at a time, and it has to decide where the token ends. It also sees much less: order n looks at n-1 characters, so a character 10-gram sees about nine characters, which may be two or three tokens. This is why a character model needs a much larger n than a word model to reach the same context. The results show this: at n = 4 the character model has top1 0.2068, against 0.3900 for the word model (backoff) at n = 4, at n = 3 it has 0.1456 against 0.3605, and at n = 2 it has 0.0954 against 0.2480.

With all ten orders, the gap narrows but does not close. At n = 10 the character model has top1 0.3739 against 0.4123 for the word 10-gram, and top5 0.5718 against 0.6294 (backoff). The word curves are flat from about n = 5 to 7, while the character curve is still rising at n = 10 (Section 5.1), so the best character order may be above 10. Comparing by tokens of context is fairer. Ten characters are only about two to three tokens (a rough figure), and the word 3-gram and 4-gram, which see two and three tokens, have top1 0.3605 and 0.3900. The character 10-gram's top1 (0.3739) lies between them, so for the same amount of context the character model is about as good at its first guess, and it needs a much larger n to see as many tokens. Its top5 (0.5718) is lower than the word 3-gram's (0.6113) and 4-gram's (0.6209), so its list of five is weaker than its first guess. We did not run orders above 10, so these are observations and not conclusions.

Each extra character multiplies the probability by a number below 1, so the total probability of a token falls as it gets longer. That favours short tokens (this was the fourth bug of the original search). The obvious fix, dividing the log probability by the length, removed the penalty entirely. In our 100-sample check it made the beam produce runaway tokens such as `importighlight_line_nu`, because a long string of individually likely characters now scored well. What worked was to score the total log probability, including the probability of the end-of-token character. A token is now ranked by how likely it is that this exact token occurs and ends there. A long token must be supported by its characters and by the model's belief that it ends, and a short token must likewise justify stopping early.

### 8.7 The target mix: why accuracy overstates name prediction

The targets of our questions are 47.6% brackets, commas, dots, colons and operators, 32.8% names, 10.3% keywords, 5.8% strings and 3.5% numbers (`notes.txt` section 2.4). These are easy tokens to guess for a model that knows the grammar. More than half of the questions are not about names.

A top1 of 0.4474 therefore does not mean that the model guesses what the programmer will call a variable 45% of the time. For comparison, a model that was right on every punctuation and operator question and wrong on everything else would reach a top1 of 0.476. We have no accuracy per category, so we cannot say how well each model does on names. That is the most useful extra measurement to make.

### 8.8 Cross-validation against the test set

Section 5.7 gives the scores. The table below gives, for each model, the test score minus the CV mean, with the same gap in CV standard deviations in brackets.

| Model | top1 | top5 | edit distance | valid |
|---|---|---|---|---|
| Char n-gram, n = 10 | -0.0022 (-0.3) | +0.0011 (+0.1) | +0.0035 (+0.4) | +0.0001 (+0.0) |
| Word n-gram, n = 10, backoff | +0.0030 (+0.2) | -0.0007 (-0.1) | -0.0052 (-0.3) | -0.0037 (-0.9) |
| AST model | -0.0096 (-1.3) | -0.0079 (-1.3) | +0.0093 (+1.3) | -0.0050 (-1.6) |
| Hybrid, w = 0.55 | -0.0039 (-0.3) | -0.0016 (-0.1) | +0.0014 (+0.1) | -0.0043 (-2.0) |
| Hybrid + syntax filter | -0.0057 (-0.5) | -0.0038 (-0.3) | +0.0033 (+0.3) | 0 (by construction) |

A negative gap is worse for top1, top5 and valid. A positive gap is worse for edit distance.

The test set agrees with cross-validation. Every score is within 0.01 of its CV mean, and the order of the five models is the same on all four metrics. The filtered hybrid is still the best model on top1, top5 and edit distance. Its top1 gain over the unfiltered hybrid is +0.0135 on the test set, against +0.0153 on average in cross-validation, and its edit distance gain is -0.0129 against -0.0149. The filter's top5 gain is smaller on the test set (+0.0017 against +0.0039), and we already called the top5 change small. So the conclusions of Sections 5.5 and 5.7 do not depend on the folds we chose.

Why we expected a small gap. The test files come from the same ten projects, so there is no change of distribution. The models used for the test are trained on 749 files instead of about 600, which should help slightly. But n, `w` and the filter were chosen because they were best on the CV folds, so the CV number of the chosen configuration is a little optimistic (the maximum of several noisy scores). The top1 of the chosen filtered hybrid is 0.0057 lower on the test set, and four of the five models are lower on top1, which is the direction this effect predicts. The word 10-gram is the exception (+0.0030).

The AST model drops the most. Its gaps are 1.3 to 1.6 CV standard deviations, against 0.9 or less for the word 10-gram, the character model and the filtered hybrid. Two cautions. The AST model has the smallest fold-to-fold spread of the models (0.0072 on top1), so the same gap looks bigger in standard deviations. And with one test score per model, a score near 0.4 on 6,429 questions has a standard error of about 0.006 even if the questions were independent, and questions from the same file are not, so the real uncertainty is larger. The AST model's top1 gap of 0.0096 is therefore not clearly more than noise.

If the drop is real, one possible reason is that the AST model gains little or nothing from more training data (training it on about 30% fewer files left its scores unchanged, `notes.txt` section 2.5), while the word n-gram gains a little (its top1 and edit distance are a little better on the test set). This fits the result that the word 10-gram is further ahead of the AST model on the test set (top1 +0.0569, from 0.4153 and 0.3584) than in cross-validation (+0.0443 on average, Section 5.6). We did not test this explanation, and the test files may simply be a little harder for the AST model.

### 8.9 Offline metrics against the editor experience

The editor comparison (Section 6.2) is one person typing one task, so it gives observations and not a test. It still shows that what cross-validation rewards and what felt helpful do not line up exactly. In the editor, the AST model had the higher acceptance rate (72.7% against 45.2%), while offline the filtered hybrid is the better model on top1, top5 and edit distance. The sessions are too small to say that the difference in rates is real, but the two views do not rank the models the same way.

For the AST model, the numbers fit a simple story. It has the best top5 of the single models (0.6597) and first suggestions that are almost always valid (0.9725). Its training labels turn every name into one class, `<name>` (Section 3.5), so what it learns best is structure: what kind of token fits in this slot, which means brackets, colons, keywords and keyword arguments. This matches our impression that it was helpful for punctuation and for keyword arguments such as `reverse`, and that its list also contained brackets, square brackets and colons.

For the filtered hybrid, the numbers fit a similar story. It has the best top1 (0.4474 in cross-validation, 0.4417 on the test set). A name that is in both lists collects a score from each in the rank fusion (Section 3.7), so when the n-gram and the AST model agree on a name, it moves up. The syntax filter then drops the symbols that would not parse at that point. This matches our impression that it was better at names (variables, and the words after `.` and `=`), that it offered fewer symbols such as `(` and `[`, and that after `reverse` it suggested only `=`, the one valid next token. We did not measure accuracy for each kind of token (Section 8.7), so this is an explanation that fits what we saw and not a test of it.

A narrower list can feel less helpful. The filtered hybrid's list is narrower because it removes symbols that would not parse. For punctuation that can feel worse, since a symbol is faster to type than to pick from a list. The metrics count a right `(` and a right name the same, but in the editor only the name saves typing. So a model with a better top1 can still feel less helpful for the tokens people type fastest.

Other differences between the two views.

- Cross-validation asks for one token at a random position in a file. The editor shows a popup only after a name prefix, a dot, a space or an opening bracket, and puts completions of the typed prefix first. The two questions are not the same.
- In both sessions every accepted suggestion was at rank 1, so in this use top1 mattered more to us than top5, even though the hybrid's top5 is its strongest number.
- Latency matters in an editor and not in the offline table. It was not a problem: at a half-typed word the median for the filtered hybrid was 33.2 ms, against 11.2 ms for the word 10-gram.
- Acceptance depends on how often a useful suggestion is shown and on how much the programmer trusts the popup, which no offline metric measures.

**Which model was better overall?** In our limited editor sessions, the AST model felt more helpful for punctuation and Python syntax and had a higher suggestion-acceptance rate. However, the filtered hybrid was more useful for variable and function names and consistently achieved better top1, top5 and edit distance in cross-validation and on the held-out test set. We therefore selected the **filtered hybrid as our preferred overall model**, while recognizing that the AST model may provide a better experience for syntax-heavy coding tasks. A larger user study involving multiple programmers and different coding tasks would be needed to determine which model offers the better coding experience consistently.

### 8.10 How to improve

- Different parameter settings. We never tuned the smoothing amount (k is 1.0 in every run), the candidate pools (80 words per history length, 18 characters per step), the beam width or the filter's pool of 30, and the character model should be run above n = 10.
- Kneser-Ney smoothing. It estimates how likely a word is to appear in a *new* context, instead of how common it is. This should fix the case where a frequent word is suggested in contexts where it never occurs. We used add-k and interpolated backoff instead.
- A cache model for names in the file. A name used a few lines earlier is very likely to be used again. The AST model already does this, and the n-gram does not. A cache would give the n-gram the same advantage.
- A hybrid weight per context type. The sweep shows that the AST model is better in some situations (at the start of a block, after a keyword) and the n-gram in others. A weight chosen per situation, using held-out data, should beat one global `w`.
- A split by project, with more and more varied data. A leave-one-project-out evaluation would measure the leakage of Section 2.4, and ten projects, one of them capped at 300 files, is a small and educational-heavy sample.
- Per-category metrics. Report top1 and top5 separately for punctuation, names, keywords, strings and numbers.
- A small neural model. A recurrent or transformer model can use a longer context without the sparsity problem of counting.

## 9. Testing

### 9.1 Unit tests

The tests in `backend/tests/` run with `cd backend && PYTHONPATH=. ../.venv/bin/python -m pytest -q`. 169 tests pass in about 1.5 seconds. Each test file and what it covers:

| Test file | What it covers |
|---|---|
| `test_tokenizer.py` | Word and character tokens, truncated and junk input |
| `test_simulate.py` | Test-question maker: cut positions, seeds, f-strings, broken files |
| `test_metrics.py` | Edit distance, top1 and top5 |
| `test_tolerant_parser.py` | Repair of half-typed code, typed tokens, validity check |
| `test_ngram.py` | Word and character n-gram counts, prediction, smoothing fallback, all orders |
| `test_ngram_char.py` | The character beam search fixes |
| `test_ast_model.py` | Syntax-slot predictions (`else` after `if`, `in` after a loop target, and so on) |
| `test_hybrid.py` | Rank fusion |
| `test_hybrid_filtered.py` | The syntax filter |
| `test_patterns.py`, `test_patterns_rules.py`, `test_patterns_snippets.py` | The analysis rules, their edge cases and the 16 labelled snippets |
| `test_server.py`, `test_server_analyze.py` | The editor server: models, suggestions, event log, analysis endpoint |
| `test_server_hybrid.py` | The editor's hybrid is the filtered one; half-typed words use the unfiltered hybrid inside it |
| `test_run_char_cv.py` | The character sweep script: the summary CSV is rebuilt from the order JSONs |
| `test_summarize_editor_logs.py` | The editor-log summary script, including `--exclude-model` |

The test data is in `backend/tests/data/analysis_snippets/` (16 labelled snippets for the analysis rules). The dataset is described in Section 2.

### 9.2 The testing criteria

| Criterion | Test | Where reported |
|---|---|---|
| Code works | All unit tests pass | Section 9.1 |
| Model quality | 5-fold CV: mean ± std of top1, top5, normalized edit distance and syntax validity | Section 5 |
| Final scores | Each chosen model trained on all 749 training files and scored once on the 326 held-out files | Section 5.7 |
| Code analysis | Caught, missed and false alarms on labelled snippets, a scan of real code, and a check of 20 findings (precision per rule) | Section 7 |
| Refactors change nothing | Golden-prediction check: top-5 predictions of six models on 100 fixed questions compared byte for byte with a saved file | Section 9.3 |
| Editor | Acceptance rate, mean accepted rank and latency, with the AST model and the filtered hybrid, plus our written impressions | Section 6 |

### 9.3 Determinism

Reruns give the same numbers, because every random choice is seeded (the split and the questions both use seed 329).

- The AST model was run twice and gave identical numbers (`notes.txt` section 2.3).
- The hybrid sweep reproduced `experiments/results/hybrid_cv.json` exactly, checked fold by fold to 1e-9 (`experiments/results/hybrid_sweep/run.log`: `REPRODUCED hybrid_cv.json`).
- The sweep's endpoints reproduce the AST model and the n-gram exactly (Section 5.4), which is a second, independent check of the evaluation code.
- Golden-prediction check. `scripts/golden_check.py` trains the word 3-gram and 10-gram (add-k and backoff), the AST model and the hybrid on the first 60 files of fold 1, asks each for its top 5 on 100 fixed questions, and compares every prediction byte for byte with `experiments/golden/golden_before.json`, which was recorded before the refactoring. We ran `.venv/bin/python -I scripts/golden_check.py --compare` for this report and it printed `GOLDEN OK`, so the predictions of these six models are unchanged, including by the edit to `ngram.py` made for the character model (cached context totals), which the word models also run through. It takes about 8 seconds.

## 10. Limitations

- Split by file, not by project. Names from the same project are in both training and test files, which probably inflates accuracy (Section 2.4). We did not try a split by project, so we do not know by how much.
- Ten projects, one language. One of the ten (TheAlgorithms/Python) is a collection of short educational algorithms. Nothing here says how the models would do on other languages or on private code.
- One token at a time, and no learned representation. The models predict a single next token, not whole expressions or lines, and counting cannot generalize to similar but different contexts.
- The AST model never suggests literals. 1,358 of the 14,665 targets (9.3%) are strings or numbers, so its top5 cannot exceed about 0.907 (Section 8.3). F-strings are a smaller case (Section 3.1).
- Character model. Triple-quoted strings are not handled, its sweep is slow, and its top1 is still rising at n = 10, so the best order is probably above the largest one we ran.
- The filtered hybrid can return fewer than five suggestions, or none. This happened for 0.35% of the CV questions (52 of 14,665; not measured on the test set). Its valid score is 1.0 by construction, and 0.9965 ± 0.0018 if an empty list counts as invalid. The valid check is also weak: it tells us that the code can still parse, not that the suggestion is useful.
- Five folds. The standard deviations come from only 5 numbers, and the choices of n and `w` were made on the same folds that we report. We also did not measure accuracy for each kind of token (Section 8.7).
- The editor has been tried by the team only, and its first start trains both models (about 10 seconds). The comparison is one person, one task and one session for each model, with the AST session typed first. The latency and mid-word recall figures are not saved in a result file. Completing a half-typed word skips the syntax filter (Section 6.4), so the editor's list is not the list that cross-validation scores.
- The analysis rules are heuristics with known false positives (Section 7.5). The snippet evaluation is weak evidence (Section 7.2), the sample of 20 findings on real code is small (Section 7.4), and we did not measure recall.

## 11. Conclusion

We built a Python next-token predictor in four forms (character n-gram, word n-gram, AST model and hybrid), evaluated them with 5-fold cross-validation on ten real projects, and put the best one in a browser editor.

Most of the gain from a longer context comes in the first three to five orders. After n of about 5 to 7 the curves are flat, and the differences between orders are smaller than the spread between folds, which sparsity explains. Interpolated backoff is better than add-k at every order from 2 to 10, and the gap is largest in the top5 and valid scores.

On its own, the AST model is better than the word 10-gram on top5 (0.6597 against 0.6294) and on validity (0.9725 against 0.9186), and worse on top1 (0.3680 against 0.4123). The two models fail in different ways, and combining them beats both: the best hybrid weight gives a top1 of 0.4321 and a top5 up to 0.7139. Dropping the suggestions that break the syntax adds a further 0.0153 of top1, and the gain appears in all five folds (from +0.0134 to +0.0179).

Our choice from cross-validation is the filtered hybrid (top1 0.4474 ± 0.0124, top5 0.7111 ± 0.0116, edit distance 0.5178 ± 0.0113). On the held-out test set it is also the best model (top1 0.4417, top5 0.7073, edit distance 0.5211), and the order of all five models is the same as in cross-validation. In the editor (one person, one task, compared with the AST model) the filtered hybrid was better at names, the AST model felt more helpful for punctuation and keyword arguments, and the acceptance rates were 45.2% for the filtered hybrid and 72.7% for the AST model. So the offline metrics and the editor experience do not rank the two models the same way.

The structure of code is worth using, but its main value in our results comes from combining it with counting. The most important caveats are that we split by file, that about half of the targets are easy punctuation, that the AST model cannot suggest literals, and that the editor comparison is a single session for each model. Our character model is the one result that is not finished: its top1 is still rising at n = 10, so its best order is probably higher.

## 12. Measurements without a result file

Some numbers in this report come from checks whose output we did not save in a result file in the repository, so a reader cannot check them against a file. They are listed here.

| Number | Where it is used | What it is |
|---|---|---|
| Latency: word 10-gram 11.2 ms median and 27.1 ms max at a half-typed word (`counts.ite`), 7.1 and 7.3 ms right after a dot; Hybrid (filtered) 33.2 and 38.9 ms, and 19.5 and 19.9 ms | Section 6.3 | 20 calls for each row on the running server, timed by the client. The AST model was not timed separately |
| Recall of the true word in the top 5 for 196 half-typed identifiers: unfiltered hybrid 84.2%, filtered with a pool of 30 70.9%, final editor 82.7% | Sections 3.8 and 6.4 | A check of the three versions whose output was not saved |
| Empty lists of the filtered hybrid: 52 of 14,665 CV questions (0.35%; per fold 0.36%, 0.42%, 0.24%, 0.10%, 0.65%); valid with empty lists counted as invalid 0.9965 ± 0.0018 | Sections 5.5, 5.7 and 8.5 | A run of the filtered hybrid over the five folds that counted the empty lists |
| Test-set run: 28 min 57 s for 6,429 questions | Sections 3.10 and 5.7 | The wall time of `scripts/run_test_eval.py` |
| The word 10-gram with backoff, re-run with the final code on 11 December, reproduces the tables of `notes.txt` section 2.6 exactly | Section 5.2 and Appendix B | A re-run whose output was not saved in a result file |

The two editor logs, the screenshot and every other number in the tables come from files in the repository.

## 13. References

1. Jurafsky, D. and Martin, J. H. *Speech and Language Processing*, 3rd edition (draft), chapter 3, "N-gram Language Models". https://web.stanford.edu/~jurafsky/slp3/
2. Hindle, A., Barr, E. T., Su, Z., Gabel, M. and Devanbu, P. (2012). On the Naturalness of Software. *Proceedings of the 34th International Conference on Software Engineering (ICSE)*.
3. tree-sitter, an incremental parsing library, and tree-sitter-python, its Python grammar. https://tree-sitter.github.io/tree-sitter/
4. The Python standard library modules `tokenize` and `ast`. https://docs.python.org/3/library/
5. The ten dataset projects, each at the commit pinned in `data/dataset.json`: TheAlgorithms/Python, psf/requests, pallets/flask, pallets/click, pallets/jinja, Textualize/rich, encode/httpx, tqdm/tqdm, python-attrs/attrs, httpie/cli (all on GitHub).

## Appendix A: how the dataset table was computed

The columns "Empty", "Unparsable", "Kept", "Train", "Test" and "Lines in kept files" in Section 2.1 come from this snippet, run from the repo root with `.venv/bin/python` after `scripts/download_dataset.py`.

```python
import json
from pathlib import Path

splits = json.load(open("data/processed/splits.json"))
projects = json.load(open("data/dataset.json"))["projects"]
raw = Path("data/raw")

for project in projects:
    key = project["name"].replace("/", "__")
    files = sorted((raw / key).rglob("*.py"))
    empty = sum(1 for f in files if not f.read_text(encoding="utf-8", errors="replace").strip())
    unparsable = sum(1 for p in splits["skipped_unparsable"] if p.startswith(key + "/"))
    train = [p for p in splits["train"] if p.startswith(key + "/")]
    test = [p for p in splits["test"] if p.startswith(key + "/")]
    lines = 0
    for p in train + test:
        text = (raw / p).read_text(encoding="utf-8", errors="replace")
        lines += text.count("\n") + (1 if text and not text.endswith("\n") else 0)
    print(project["name"], len(files), empty, unparsable, len(train) + len(test), len(train), len(test), lines)
```

The totals match `splits.json` (255 empty files skipped, 21 unparsable, 749 train and 326 test files).

## Appendix B: earlier word and character result files

Earlier runs of the word and character n-grams left JSON and CSV files in `experiments/results/`, and we deleted them. The word n-gram runs for add-k and backoff wrote to the same file names, so they overwrote each other, and the character files came from the character beam search before the four fixes of Section 3.4. The word n-gram numbers in this report come from the tables in `notes.txt` section 2.6. We re-ran the word 10-gram with backoff with the final code on 11 December, and it matched those tables exactly. The hybrid sweep at `w = 0.8`, which was also run with the final code, reproduces the same row. The fixed character results are in `experiments/results/char/`.

## Appendix C: how the f-string count was computed

The counts in Sections 3.1 and 8.3 (14,665 questions, 852 string targets, 29 of them f-strings) come from this snippet, run from the repo root with `.venv/bin/python`.

```python
import re
import sys

sys.path.insert(0, "backend")
from mini_copilot.data.loader import load_splits, read_source
from mini_copilot.evaluation.simulate import make_samples

string_start = re.compile(r'^([A-Za-z]{0,2})("""|\'\'\'|"|\')')
questions = strings = fstrings = 0
for fold in load_splits()["folds"]:
    for path in fold:
        for context, target in make_samples(read_source(path), 20):
            questions += 1
            m = string_start.match(target)
            if m:
                strings += 1
                fstrings += "f" in m.group(1).lower()
print(questions, strings, fstrings)   # 14665 852 29
```
