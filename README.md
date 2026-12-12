# Mini Copilot

Mini Copilot is a small code-completion tool for Python, built for the COSC 329 final project (option "Mini Copilot"). It learns from ten real Python projects and, as you type, suggests the next token (a word, name, operator or bracket). We build four kinds of predictor and compare them fairly on the same data: a **letter n-gram**, a **word n-gram**, an **AST model** that reads the structure of the code with an error-tolerant parser, and a **hybrid** of the best n-gram with the AST model. The best one runs in a browser editor that shows the top 5 suggestions at the cursor. An extra feature points out common beginner patterns in the code you type.

The question behind the project is: **does knowing the structure of code help a model guess better than just counting which words follow which?**

- Full report: [docs/report.md](docs/report.md)
- Original plan: [docs/plan.md](docs/plan.md)
- Course: COSC 329
- Repository: https://github.com/MUSMAB/Mini-Copilot

## 1. Team and who did what

The roles below come from the git history (`git log`).

| Team member | Work |
|---|---|
| Prashaant Mudgala (git author "PrashaantM") | Project structure; dataset list, download script and split script; tokenizer; error-tolerant parser and AST model; test-question maker, metrics and cross-validation engine; AST cross-validation run; browser editor (`frontend/`) with event logging; fix of the character n-gram beam search and its sweep script; syntax-filtered hybrid; hybrid weight sweep; held-out test script; code-analysis rules, their hand check and the editor's analysis panel; golden-prediction check; pinned dependencies; notes, charts, editor-log summary and these documents |
| Muhammad Mustafa (git author "Muhammad Mustafa", GitHub account MUSMAB) | Word and character n-gram predictors (`models/ngram.py`) and their n-gram cross-validation script; the corrected folds that keep test files out of cross-validation; the hybrid model (`models/hybrid.py`) and its 5-fold cross-validation run |

## 2. Project status

The original plan is in [docs/plan.md](docs/plan.md). The table sets each planned item against what we built. "Done" means the code and its results exist. The Tests column names the unit tests in `backend/tests/` for the item, or says n/a when the item is data, a script or a document that we check through its results.

| Planned | Status | Tests | Note |
|---|---|---|---|
| 10 pinned Python projects, TheAlgorithms capped at 300 files, 70/30 split, 5 folds on the 70% only | Done | n/a (the split script checks its own output; no unit test) | `data/dataset.json`, `scripts/download_dataset.py`, `scripts/make_splits.py`, `data/processed/splits.json`: 749 train files and 326 test files |
| Letter n-gram, n = 1 to 10, with smoothing | Done | `test_ngram_char.py`, `test_ngram.py`, `test_run_char_cv.py` | The model is fixed (4 bugs, `notes.txt` Part 3, `backend/tests/test_ngram_char.py`) and all 10 orders are cross-validated in `experiments/results/char/`. Order 10 is the best, and its top1 is still rising, so the best order may be above 10 |
| Word n-gram, n = 1 to 10 | Done | `test_ngram.py`, `test_tokenizer.py` | Add-k and interpolated backoff; sweeps in `notes.txt` section 2.6 |
| Planned Kneser-Ney or Stupid Backoff smoothing, `<UNK>` token | Not done (deviation) | n/a (not built) | We used add-k and interpolated backoff instead. Unseen words get a reserved slot in the vocabulary size |
| AST model with tree-sitter, error-tolerant parser and syntax check | Done | `test_ast_model.py`, `test_tolerant_parser.py` | `models/ast_model.py`, `parsing/tolerant_parser.py` |
| Hybrid: n-gram top 20 filtered by the AST syntax check | Done (two ways) | `test_hybrid.py`, `test_hybrid_filtered.py` | Weighted reciprocal-rank fusion (`models/hybrid.py`) and a syntax-filtered wrapper (`models/hybrid_filtered.py`), swept over weights by `scripts/run_hybrid_sweep.py` |
| Pick the best model, score it once on the 30% test set | Done | n/a for `run_test_eval.py` (it has no unit test); the question maker and metrics it uses are in `test_simulate.py` and `test_metrics.py` | `scripts/run_test_eval.py` scored five models once on the 326 test files (`experiments/results/test_set/`). The filtered hybrid is the best on top1, top5 and edit distance, as in cross-validation (Section 9) |
| React, TypeScript and CodeMirror editor with top 5 and a model switcher | Partly done (deviation) | `test_server.py`, `test_server_hybrid.py` (the HTML page itself has no test) | A single HTML and JavaScript page served by FastAPI (`frontend/`), with a model switcher, a side-by-side compare panel, live session stats and event logging to `experiments/editor_logs/`. Its hybrid is the syntax-filtered hybrid; completing a half-typed word uses the unfiltered hybrid inside it (see `top_five` in `frontend/server.py`). It has no CodeMirror or React |
| Try the editor with two models, record the experience and the acceptance rate | Done (small) | `test_summarize_editor_logs.py`, `test_server.py` (event log) | AST against Hybrid (filtered): one person, one program of about 20 lines, one session each (`experiments/editor_logs/`). `scripts/summarize_editor_logs.py` computes the rates; the results and our impressions are in Section 7(e) and `docs/report.md` Section 6 |
| Code-analysis extra: AST rules for beginner patterns, Ruff and Radon, evaluated on 15 to 20 snippets | Partly done | `test_patterns.py`, `test_patterns_rules.py`, `test_patterns_snippets.py` | 4 AST rules in `analysis/patterns.py` (long if/elif chain, `range(len(x))`, list membership in a loop, nested loops over the same list), an analysis panel in the editor, 16 snippets and `scripts/eval_analysis.py`. A hand check of 20 findings on real code is in `docs/analysis_handcheck.md`. The complexity estimate and the Ruff and Radon wrapper are not built (out of scope) |
| `/suggest` and `/analyze` API | Done | `test_server.py`, `test_server_analyze.py`, `test_server_hybrid.py` | The endpoints are `/api/suggest` and `/api/analyze` (plus `/api/models` and `/api/log`) in `frontend/server.py`. The old empty API stub in `backend/mini_copilot/api/` was removed |
| Documentation: README, report, charts | Done | n/a | This file, `docs/report.md`, `scripts/make_charts.py`, `docs/img/` |

**Other changes from the plan** (they are not rows of the table above):

- **Libraries.** The plan listed scikit-learn, pandas and NumPy. We do not use them. The folds, the metrics and the statistics are plain Python (Section 5 lists what we do use).
- **Test files were kept.** The plan said to drop test files. We kept them: 342 of the 1,075 kept files are test files. We counted a kept file as a test file when its path has a folder named `test` or `tests`, or its file name is `test_*.py` or `*_test.py`, using the file lists in `data/processed/splits.json`.
- **Docstrings were not stripped and duplicates were not removed.** The plan said to strip comments and docstrings and to remove duplicate files. We did neither. The word tokenizer drops comments, but docstrings stay in the files as string tokens, and we did not look for duplicate files.
- **Cut points.** The plan said about 2,000 random cut points per fold. We cut each test file at up to 20 random places, which gives about 2,900 questions per fold (14,665 over the five folds).

## 3. Known bugs and limitations

- **The character model does not handle triple-quoted strings.** For example `"""x"""` comes back as `""`.
- **The character sweep is slow.** One order took from 818 s (order 1) to 4,507 s (order 10) (`experiments/results/char/char_cv_summary_backoff.csv` and `run*.log`). Orders 4 to 10 ran at the same time and shared the computer, so their times are longer than a single run. You can run orders in separate processes (Section 6); the summary CSV is rebuilt from every order JSON in the folder.
- **The best character order is probably above 10.** Its top1 rises at every order up to 10 (+0.0159 from 9 to 10, positive in all five folds), and the assignment stops at 10. Ten characters are only about two to three tokens of context.
- **The filtered hybrid can return no suggestion.** If no candidate passes the syntax check it returns an empty list instead of an invalid suggestion. This happened for 52 of 14,665 CV questions (0.35%; measured by hand, not saved in a result file). Counting those as invalid, its valid score is 0.9965 ± 0.0018 and not 1.0000. We did not measure the share on the test set.
- **In the editor, a half-typed word skips the syntax filter.** The filter only looks at the top 30 candidates and cut the recall of half-typed identifiers, so completions of the typed prefix come from the unfiltered hybrid inside the filtered one. On 196 half-typed identifiers, the true word was in the top 5 for 84.2% (unfiltered hybrid), 70.9% (filtered, pool of 30) and 82.7% (final editor). Cross-validation does not exercise this path.
- **`scripts/make_splits.py` gives a different split on Python 3.11 and 3.14.** Never rerun it. Python 3.12 and 3.13 reproduce the committed `splits.json` exactly, which is why the split is committed.
- **The editor trains its models on first start** (about 10 seconds) before it answers.
- **The analysis rules are heuristics with known false-positive cases.** For example `range(len(x))` is flagged even when the loop never indexes `x`, and a nested loop over the same list is sometimes meant (all pairs). In a hand check of 20 findings on real code, 19 were correct but only 5 were worth acting on (`docs/analysis_handcheck.md`).
- **The AST model never suggests a string or number literal.** 1,358 of our 14,665 test questions (9.3%) have one as the target, so its top5 cannot exceed about 0.907.
- **F-strings and the word n-gram.** On Python 3.12 and later the tokenizer splits an f-string into pieces, but the test questions treat a whole f-string as one target, so the word n-gram cannot get those targets right. It affects 29 of the 14,665 questions (0.2%).
- **`scripts/run_ngram_cv.py` cannot choose the level.** It always runs all 20 settings (word and character), and its add-k and backoff runs overwrite each other's JSON files in `experiments/results/`. For the word n-gram results we use the tables in `notes.txt` section 2.6 (see `docs/report.md`, Appendix B).
- **We split by file, not by project**, so names from the same project appear in both training and test files. This probably makes accuracy higher than it would be on a new project.
- **`notes.txt` is an early work log.** It keeps the record of the first cross validation runs (sections 2.2 to 2.6, which this README and the report cite) and the four character model bugs (Part 3). This README and the report are the current description of the project.

## 4. Setup

You need `git` and an internet connection for the data download. Everyone uses the same Python (3.13) and the same package versions, so the numbers match on every computer. The tool `uv` installs Python 3.13 for you.

```bash
# 1. Install uv once (macOS: brew install uv, other systems: see the uv documentation)
brew install uv

# 2. From the top folder of the repo, make the environment (Python 3.13, folder .venv)
uv venv --python 3.13 .venv

# 3. Install the pinned packages
uv pip install --python .venv/bin/python -r requirements.txt

# 4. Download the ten projects at their pinned commits into data/raw (needs internet)
.venv/bin/python scripts/download_dataset.py
```

Do not run `scripts/make_splits.py`. The split (`data/processed/splits.json`) is already committed, so everyone has the same train, test and folds.

On Windows, use `.venv\Scripts\python` instead of `.venv/bin/python`. All commands below are run from the top folder of the repo. Use only the `.venv` Python: the system Python may be a different version and some results depend on it.

## 5. Libraries

The models are our own counting code, so there is no machine-learning library. The pinned versions are in `requirements.txt`.

| Library | Version | What we use it for |
|---|---|---|
| tree-sitter | 0.27.0 | Parses Python code, including half-typed code, into a syntax tree for the AST model (`parsing/tolerant_parser.py`). It marks the broken part instead of failing |
| tree-sitter-python | 0.25.0 | The Python grammar that tree-sitter uses |
| FastAPI | 0.168.0 | The editor's server and its endpoints `/api/suggest`, `/api/analyze`, `/api/models` and `/api/log` (`frontend/server.py`) |
| uvicorn | 0.56.0 | Runs the FastAPI app when you start `frontend/server.py` |
| pydantic | 2.14.4 | Checks the request bodies of the API (the request classes in `frontend/server.py`) |
| pytest | 9.2.0 | Runs the unit tests in `backend/tests/` |
| httpx | 0.29.0 | The HTTP client behind FastAPI's `TestClient`, used by the editor-server tests. We do not import it ourselves |
| matplotlib | 3.11.2 | Draws the charts in `docs/img/` (`scripts/make_charts.py`). Only needed for the charts |
| `tokenize` (standard library) | Python 3.13 | Splits code into word tokens (`parsing/tokenizer.py`) and finds the tokens that the test questions ask for (`evaluation/simulate.py`) |
| `ast` (standard library) | Python 3.13 | Python's own parser. It is the syntax check for "valid" (`parsing/tolerant_parser.py`), the base of the analysis rules (`analysis/patterns.py`) and how `scripts/make_splits.py` skips files that do not parse |
| `collections` (standard library) | Python 3.13 | `Counter` and `defaultdict` hold the n-gram counts (`models/ngram.py`) and the AST model's counts (`models/ast_model.py`) |

Everything else we import is the standard library too, for example `json`, `csv`, `statistics` and `random`.

## 6. How to run

Run times are approximate. Where a time is from a file in the repo, the file is named.

| What | Command | Time | Output |
|---|---|---|---|
| Unit tests | `cd backend && PYTHONPATH=. ../.venv/bin/python -m pytest -q` | about 2 seconds (1.4 s on our last run) | pass count |
| AST model, 5-fold CV | `PYTHONPATH=backend .venv/bin/python scripts/run_ast_cv.py` | about 2 minutes (`notes.txt` 2.3) | `experiments/results/ast_cv.json` |
| Word and character n-grams, 5-fold CV, all 20 settings | `.venv/bin/python scripts/run_ngram_cv.py --smoothing backoff` (or `add-k`) | about 10 minutes per word setting, much longer per character setting (`notes.txt` 2.3) | `experiments/results/{level}-{n}gram_cv.json` and `ngram_cv_summary.csv` (overwrites earlier ones) |
| Character n-gram sweep | `.venv/bin/python scripts/run_char_cv.py` or `... --orders 4 5 6` | 818 s, 1,018 s, 2,771 s and 3,304 s for orders 1 to 4, up to 4,507 s for order 10 (`experiments/results/char/char_cv_summary_backoff.csv`, `run*.log`); hours for all 10 | `experiments/results/char/char-{n}gram_backoff_cv.json` and `char_cv_summary_backoff.csv` |
| Hybrid, 5-fold CV (add-k, w = 0.55) | `PYTHONPATH=backend .venv/bin/python scripts/run_hybrid_cv.py` | not timed | `experiments/results/hybrid_cv.json` |
| Hybrid weight sweep and filtered hybrid | `.venv/bin/python scripts/run_hybrid_sweep.py` | about 20 minutes on a MacBook Air (the per-fold times in `hybrid_sweep/run.log` add up to 583 s) | `experiments/results/hybrid_sweep/` |
| Held-out test set, final models, run once | `.venv/bin/python scripts/run_test_eval.py --char-n 10 --word-n 10 --word-smoothing backoff --hybrid-weight 0.55 --hybrid-filtered` | 28 min 57 s (measured by hand, not saved in a result file) | `experiments/results/test_set/test_set.json` and `.csv` |
| Golden-prediction check (did a change alter any prediction?) | `.venv/bin/python -I scripts/golden_check.py --compare` | about 8 seconds | `GOLDEN OK` or `GOLDEN CHANGED` |
| Charts | `.venv/bin/python scripts/make_charts.py` | a few seconds | `docs/img/*.png` |
| Code-analysis evaluation | `.venv/bin/python scripts/eval_analysis.py` | a few seconds | printed table |
| Editor-log summary | `.venv/bin/python scripts/summarize_editor_logs.py --markdown --exclude-model ngram` (`--dir DIR` for another folder) | instant | printed table |
| Editor | `.venv/bin/python frontend/server.py`, then open http://127.0.0.1:8000 | about 10 s to start | browser page |

Notes on the commands:

- `run_ast_cv.py` and `run_hybrid_cv.py` need `PYTHONPATH=backend`. The other scripts add it themselves.
- `--max-samples` must stay at 20 (the default) for results that can be compared with the rest.
- `run_char_cv.py` skips an order whose JSON file already exists (use `--overwrite` to redo one), so you can start orders in separate terminals, for example `--orders 5`, `--orders 6`. The summary `char_cv_summary_backoff.csv` is rebuilt from every order JSON in the folder, so it is complete once all orders are done.
- `run_hybrid_sweep.py` and `run_test_eval.py` refuse to overwrite existing result files unless you pass `--overwrite`. `run_test_eval.py` should be run once, after the models and settings are chosen with cross-validation. The best character order from the sweep is 10.
- Every random choice uses a fixed seed (329), so rerunning a command gives the same numbers.

**Using the editor.** Type Python in the page. A popup with the top 5 suggestions appears at the cursor after a word prefix, a dot, a space or an opening bracket. Keys: Up and Down pick, Tab or Enter accept, Alt+1 to Alt+5 jump to a row, Esc closes. The buttons at the top switch the active model, and the side panels show a second model's suggestions, the common-pattern findings, and your session stats. Each popup, acceptance and dismissal is logged to `experiments/editor_logs/`.

## 7. Testing

### (a) Unit tests

All unit tests must pass. At the time of writing: **169 passed**.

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

### (b) Model quality

5-fold cross-validation on the 749 training files. For each fold we train a fresh model on the other four folds and test on the held-out fold with about 2,900 questions (14,665 in total). Each question cuts a file right before a token: the code before the cut is the context and the token is the target. Every model gets the same folds and questions. We report the mean ± standard deviation over the 5 folds of:

- **top1:** share of questions where the first suggestion is the target (higher is better).
- **top5:** share where the target is among the 5 suggestions (higher is better).
- **edit distance:** normalised Levenshtein distance between the first suggestion and the target, from 0 (identical) to 1 (nothing in common) (lower is better).
- **valid:** share of first suggestions that keep the code legal. We add the suggestion to the typed code, fill in the missing syntax, and ask Python's own parser whether it accepts the result. Only questions where the model returned a suggestion count (higher is better).

### (c) Final scores on the held-out 30%

After the models and settings were chosen with cross-validation, each final model was trained once on all 749 training files and scored once on the 326 test files (6,429 questions) with `scripts/run_test_eval.py`. The scores are in Section 9 and in `experiments/results/test_set/test_set.json`. Every score is within 0.01 of its CV mean, and the order of the five models is the same as in cross-validation. The AST model drops the most (top1 -0.0096, about 1.3 CV standard deviations), which is about the size of the noise in a single test score (`docs/report.md` Section 8.9).

### (d) Code analysis

`scripts/eval_analysis.py` scores the rules on 16 snippets (12 with one issue, 4 clean): 12 of 12 caught, 0 missed, 0 false alarms. The snippets were written together with the rules, so this is weak evidence. A scan of all 2,409 files in `data/raw` flagged 149 `range_len`, 28 `list_membership_in_loop`, 7 `nested_same_iterable` and 5 `if_chain` findings in 118 files. We then checked **20 of them by hand** (random, seed 329, 5 per rule, listed in [docs/analysis_handcheck.md](docs/analysis_handcheck.md)). Precision (findings whose message was correct about the code): `if_chain` 5 of 5, `list_membership_in_loop` 5 of 5, `nested_same_iterable` 5 of 5, `range_len` 4 of 5, **19 of 20 overall (95%)**. Only 5 of the 20 were worth acting on. The sample is small and one person judged it.

### (e) Editor

Two sessions, one person, the same program of about 20 lines typed by hand once with each model (`experiments/editor_logs/`). The program is `import os` and `from collections import Counter`, then `count_words(path)` (opens a file, loops over its lines and `line.split()`, counts with `counts[word] += 1` on a `Counter`, returns it), `top_words(path, k=5)` (calls `count_words(path)` and returns something from the counts) and `top_items(counts, k)` (`sorted(counts.items(), key=lambda x: x[1], reverse=True)`, returns the result). The logged tokens fit this program, but neither log has rows for the imports or `count_words`, and the AST log has none for `key`, `lambda`, `reverse` or `return` (`docs/report.md` Section 6.2). Output of `scripts/summarize_editor_logs.py --markdown --exclude-model ngram` (each file starts with one stray `shown` row for the default word 10-gram, which we left out):

| Model | Sessions | Shown | Accepted | Dismissed | Acceptance rate | Mean accepted rank | Accepted at rank 1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| AST | 1 | 11 | 8 | 4 | 72.7% | 1.00 | 100.0% |
| Hybrid (filtered) | 1 | 31 | 14 | 12 | 45.2% | 1.00 | 100.0% |

The sessions logged 23 and 57 events, so compare rates and not counts. This is one person and one task, so it shows observations and not a result. Our impressions: the AST model was more accurate for keyword arguments such as `reverse` and for symbols (brackets, colons), and usually had a unique variable or function name after 1 to 3 letters. The filtered hybrid was better at names (variables, and the words after `.` and `=`) and offered fewer symbols; after `reverse` it suggested only `=`. The full discussion, and what the editor is missing, is in `docs/report.md` Sections 6 and 8.10. The screenshot `docs/img/editor.png` shows the Hybrid (filtered) popup at `return i` (`items`, `isinstance`, `int`, `item`, `iter`, all marked as parsing), with the AST panel on the right showing the same five.

Suggestion latency (measured by hand on the running server, 30-line snippet, 20 calls each, timed by the client so it includes the HTTP round trip, not saved in a result file; the AST model was not timed separately):

| Cursor position | Model | Median | Max |
|---|---|---:|---:|
| In the middle of a word (`counts.ite`) | Word 10-gram | 11.2 ms | 27.1 ms |
| | Hybrid (filtered) | 33.2 ms | 38.9 ms |
| Right after a dot | Word 10-gram | 7.1 ms | 7.3 ms |
| | Hybrid (filtered) | 19.5 ms | 19.9 ms |

All of these are well under the roughly 100 ms at which typing feels laggy.

### (f) Golden-prediction check

Before and after a refactor, we check that no prediction changed. `scripts/golden_check.py` trains the word 3-gram and 10-gram (add-k and backoff), the AST model and the hybrid on the first 60 files of fold 1, asks each for its top 5 on 100 fixed questions, and compares every prediction byte for byte with `experiments/golden/golden_before.json`, which was recorded from the code on `main` before the changes of this branch.

```bash
.venv/bin/python -I scripts/golden_check.py --compare        # prints GOLDEN OK, or GOLDEN CHANGED and exits with 1
.venv/bin/python -I scripts/golden_check.py --out my_run.json   # just record a new file
```

It takes about 8 seconds. It detects change only; it says nothing about quality. Only record a new `golden_before.json` on purpose, when predictions are meant to change.

### Where the data and results are

| What | Where |
|---|---|
| The ten projects and their pinned commits | `data/dataset.json` |
| Downloaded code (git-ignored) | `data/raw/` |
| Train and test lists and the 5 folds | `data/processed/splits.json` |
| Cross-validation results | `experiments/results/` (`ast_cv.json`, `hybrid_cv.json`, `hybrid_sweep/`, `char/`) |
| Word n-gram sweep tables | `notes.txt` section 2.6 |
| Held-out test results | `experiments/results/test_set/` |
| Editor session logs | `experiments/editor_logs/` |
| Golden-prediction reference | `experiments/golden/golden_before.json` |
| Hand check of analysis findings | `docs/analysis_handcheck.md` |
| Charts and the editor screenshot | `docs/img/` |

## 8. File structure and the features it implements

| Feature | Files | Results |
|---|---|---|
| Data: 10 pinned projects, cleaning, 70/30 split, 5 folds | `data/dataset.json`, `scripts/download_dataset.py`, `scripts/make_splits.py`, `backend/mini_copilot/data/loader.py` | `data/processed/splits.json` |
| Tokenizing and tolerant parsing | `backend/mini_copilot/parsing/tokenizer.py`, `parsing/tolerant_parser.py` | none |
| Test questions, metrics and cross-validation | `backend/mini_copilot/evaluation/simulate.py`, `metrics.py`, `cross_validation.py` | none |
| Letter n-gram | `backend/mini_copilot/models/ngram.py`, `scripts/run_char_cv.py` | `experiments/results/char/` |
| Word n-gram | `backend/mini_copilot/models/ngram.py`, `scripts/run_ngram_cv.py` | `notes.txt` section 2.6 |
| AST model | `backend/mini_copilot/models/ast_model.py`, `parsing/tolerant_parser.py`, `scripts/run_ast_cv.py` | `experiments/results/ast_cv.json` |
| Hybrid and filtered hybrid | `backend/mini_copilot/models/hybrid.py`, `hybrid_filtered.py`, `scripts/run_hybrid_cv.py`, `scripts/run_hybrid_sweep.py` | `experiments/results/hybrid_cv.json`, `experiments/results/hybrid_sweep/` |
| Final test-set score | `scripts/run_test_eval.py` | `experiments/results/test_set/` |
| Editor and API | `frontend/server.py`, `frontend/index.html` | `experiments/editor_logs/` |
| Editor-log summary | `scripts/summarize_editor_logs.py` | printed table |
| Code analysis | `backend/mini_copilot/analysis/patterns.py` (rules), `complexity.py` and `static_checks.py` (not built), `scripts/eval_analysis.py` | `backend/tests/data/analysis_snippets/`, `docs/analysis_handcheck.md` |
| Tests and golden check | `backend/tests/`, `scripts/golden_check.py` | pass count in Section 7, `experiments/golden/golden_before.json` |
| Charts, report and notes | `scripts/make_charts.py`, `docs/report.md`, `notes.txt` | `docs/img/` |

```
Mini-Copilot/
  README.md                 this file
  notes.txt                 work log and the word n-gram tables
  requirements.txt          pinned packages
  .python-version           3.13
  data/
    dataset.json            the 10 projects and their commits
    processed/splits.json   train, test and fold lists (committed)
    raw/                    downloaded code (git-ignored)
  scripts/                  download, split, run_*_cv, run_hybrid_sweep, run_test_eval,
                            eval_analysis, golden_check, make_charts, summarize_editor_logs
  backend/
    mini_copilot/
      data/                 loader.py
      parsing/              tokenizer.py, tolerant_parser.py
      models/               base.py, ngram.py, ast_model.py, hybrid.py, hybrid_filtered.py
      evaluation/           simulate.py, metrics.py, cross_validation.py
      analysis/             patterns.py (built), complexity.py, static_checks.py (stubs)
    tests/                  unit tests, and data/analysis_snippets/
  frontend/                 server.py, index.html
  experiments/
    results/                CV results (ast_cv.json, hybrid_cv.json, hybrid_sweep/, char/, ...)
    editor_logs/            one CSV per editor session
    golden/                 golden_before.json (reference for golden_check.py)
  docs/
    report.md               the full report
    analysis_handcheck.md   the 20 hand-checked analysis findings
    img/                    charts and the editor screenshot
```

## 9. Results at a glance

**5-fold cross-validation** means ± standard deviation. Sources: `experiments/results/ast_cv.json`, `experiments/results/hybrid_sweep/hybrid_sweep_summary.csv`, `notes.txt` section 2.6 and `experiments/results/char/`.

| Model | top1 | top5 | edit distance | valid |
|---|---|---|---|---|
| Letter n-gram, n = 10, backoff | 0.3739 ± 0.0084 | 0.5718 ± 0.0073 | 0.5814 ± 0.0090 | 0.8548 ± 0.0068 |
| Word n-gram, n = 10, backoff | 0.4123 ± 0.0160 | 0.6294 ± 0.0122 | 0.5485 ± 0.0161 | 0.9186 ± 0.0043 |
| AST model | 0.3680 ± 0.0072 | 0.6597 ± 0.0061 | 0.5973 ± 0.0069 | 0.9725 ± 0.0032 |
| Hybrid, backoff, w = 0.55 | 0.4321 ± 0.0124 | 0.7072 ± 0.0115 | 0.5327 ± 0.0118 | 0.9480 ± 0.0021 |
| **Hybrid + syntax filter, backoff, w = 0.55** | **0.4474 ± 0.0124** | 0.7111 ± 0.0116 | **0.5178 ± 0.0113** | 1.0000 (guaranteed by the filter) |

**Held-out test set** (trained on 749 files, scored once on 326 files, 6,429 questions; one score each, so no standard deviation). Source: `experiments/results/test_set/test_set.json`.

| Model | top1 | top5 | edit distance | valid |
|---|---|---|---|---|
| Letter n-gram, n = 10, backoff | 0.3718 | 0.5729 | 0.5849 | 0.8549 |
| Word n-gram, n = 10, backoff | 0.4153 | 0.6287 | 0.5433 | 0.9149 |
| AST model | 0.3584 | 0.6517 | 0.6067 | 0.9675 |
| Hybrid, backoff, w = 0.55 | 0.4282 | 0.7056 | 0.5341 | 0.9437 |
| **Hybrid + syntax filter, backoff, w = 0.55** | **0.4417** | **0.7073** | **0.5211** | 1.0000 (guaranteed by the filter) |

The filtered hybrid is the model we chose, and it is the best model on top1, top5 and edit distance in both tables. The order of the five models is the same on the test set as in cross-validation on every metric. Its valid score is 1 by construction, so it is not an independent measurement (counting its 52 empty lists out of 14,665 CV questions as invalid gives 0.9965 ± 0.0018). The main evidence for the filter is the paired comparison with the unfiltered hybrid on the same questions: top1 rose in **all five folds**, by between 0.0134 and 0.0179 (mean +0.0153, and the five differences vary by only 0.0015 against 0.0124 for the scores themselves). On the test set the gain is +0.0135. The letter n-gram's top1 is still rising at n = 10, so its best order may be higher.

The full results, the discussion and the limitations are in [docs/report.md](docs/report.md).
