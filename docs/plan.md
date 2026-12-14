# Original project plan

This is the planning document we wrote before building the project. It is unchanged except for this heading and the removal of the internal setup notes ("Next steps"). The README's Project status table maps each planned feature to what we built, and lists where we changed the plan.

Project: mini copilot


Tech Stack:
Tech Stack → Python + TypeScript + React
AI/backend server → Python (FastAPI)
Models (n-gram, AST, hybrid) and code analysis → Python
Frontend / code editor → React + TypeScript + CodeMirror


Related APIs:
- Python ast: Parse Python code and identify structures such as loops, conditionals, functions, and nested logic. Also used to check that a predicted completion is valid Python (ast.parse).


- Tree-sitter: Error-tolerant parser for incomplete code while typing, so the AST model can still make predictions when the code has syntax errors.


- Python collections (Counter/dict): Our own character and word n-gram models (n = 1 to 10) with Kneser-Ney or Stupid Backoff smoothing and an <UNK> token for unseen words. (Scikit-learn has no n-gram language model or smoothing, so we only use its KFold helper for 5-fold cross validation.)


- Pandas and NumPy: Will be used to clean the dataset and calculate accuracy, edit distance, and model performance statistics (mean and standard deviation across folds).


- Levenshtein edit distance (our own metrics.py, or rapidfuzz): Measures how far a suggestion is from the expected word, normalized by the longer word's length.


- Ruff: Finds code smells and common programming mistakes (fast enough to run while typing).


- Radon: Measures cyclomatic complexity for the code analysis feature.


- FastAPI: Will build the Python backend for the predictions (/suggest) and code analysis results (/analyze).


- React and TypeScript: Will be used for the code editor interface with the top 5 predictions and targeted feedback.


- CodeMirror: will highlight syntax and show the autocomplete dropdown in the code editor


- Pytest: Will be used to test the prediction models and AST analysis.


- OpenAI API (stretch goal only, check with instructor first): Could generate longer explanations. The main version uses rule-based explanations.


Weekly project plan


- week 7: project selection
- Week 8: Set up the repo, add the 10 Python code projects (pinned commits), preprocess the dataset, and make the 70/30 split and 5 folds.
- Week 9: Train character and word n-gram models (n = 1 to 10) and evaluate them with 5-fold cross validation using accuracy and edit distance. Start setting up tree-sitter.
- Week 10: Implement the AST-based predictions and evaluate them on the test set. Start the code analysis rules in parallel.
- Week 11: Develop the hybrid n-gram and AST model; compare results and select the best model. Finish and test the code analysis rules.
- Week 12: Build the React code editor with the top 5 predictions, integrate the selected models with a model switcher, and add the code analysis feedback panel.
- Week 13: Test the editor with 2 models, compare coding experiences, analyze results, write the report and prepare the final presentation.


Who does what:
- Person 1: dataset, n-gram models, evaluation and cross validation
- Person 2: tree-sitter, AST model, text editor
- Both: hybrid model, code analysis feature, report and presentation




10 project dataset:


All 10 are open-source Python projects with permissive licenses, each pinned to a specific commit (listed in data/dataset.json) so our results are reproducible. Counts are .py files only. Total: about 2,400 files and 354,000 lines.

1. TheAlgorithms/Python (https://github.com/TheAlgorithms/Python), MIT, 1,608 files, 151,916 lines. Short algorithm files written by students and hobbyists, closest to the code our users will type. Lots of loops, conditionals and recursion.
2. psf/requests (https://github.com/psf/requests), Apache-2.0, 37 files, 12,032 lines. Clean, widely read library code.
3. pallets/flask (https://github.com/pallets/flask), BSD-3-Clause, 83 files, 18,392 lines. Web framework code with decorators and classes.
4. pallets/click (https://github.com/pallets/click), BSD-3-Clause, 91 files, 30,378 lines. CLI library, lots of function arguments and option handling.
5. pallets/jinja (https://github.com/pallets/jinja), BSD-3-Clause, 60 files, 22,875 lines. Template engine with a lexer/parser, different vocabulary from the others.
6. Textualize/rich (https://github.com/Textualize/rich), MIT, 213 files, 51,866 lines. Modern, heavily type-hinted code.
7. encode/httpx (https://github.com/encode/httpx), BSD-3-Clause, 60 files, 17,753 lines. Async/await code, which the others mostly lack.
8. tqdm/tqdm (https://github.com/tqdm/tqdm), MPL-2.0 / MIT, 68 files, 9,028 lines. Small utility library, iterator-heavy.
9. python-attrs/attrs (https://github.com/python-attrs/attrs), MIT, 56 files, 21,026 lines. Classes, dunder methods, metaprogramming.
10. httpie/cli (https://github.com/httpie/cli), BSD-3-Clause, 133 files, 19,002 lines. Application code (not a library) with a CLI and plugins.


This is what instructions say:
Find at least 10 projects of code in the same language for you to download as a dataset (document your sources!). (Note: this is a tiny dataset, so be careful of seeing new words that was never in the training model by using a smoothing technique.) Organize the code so that you have a training set (70%) and a testing set (30%).


Steps
(1) Train a letter n-gram model and vary n from 1 to 10


(2) Train a word n-gram and vary n from 1 to 10, 


(3) Get the abstract syntax tree (AST) of the programming language.
Then have these models make word prediction based on what the user is typing in a coding context.


(Tricky: An AST parser will barf if the code has a syntax error. You will need to simulate the prediction experiment by feeding it the full file, truncating it to a word prediction context, use an error-tolerant parser to fill in the missing syntax tokens, then check for syntax compliance for the prediction.) 


(4) Report on the accuracies of these models -- what metrics will you use? Even if a prediction is not perfect, is there a way to measure edit distance between what it is supposed to be versus what the suggestion is?


(5) Interpret the results and explain which is best for your purpose.


(6) Incorporate the best model as part of a text editor (any basic editor will do) to interactively demonstrate how the word predictions work while you are coding. What is the experience like? What else is missing?


Deliverables:
* Define accuracy and edit distance as two metrics
A "word" is one Python token from Python's tokenize module (identifier, keyword, operator, number or string). Comments are dropped. The letter n-gram generates characters until it reaches a token boundary, so it also predicts a whole word and is scored the same way.
Accuracy: Top-1 accuracy (the first suggestion is the correct next word) and top-5 accuracy (the correct word is anywhere in the 5 suggestions the editor shows).
Edit distance: Levenshtein distance between the top-1 suggestion and the correct word, divided by the length of the longer of the two. 0 means identical, 1 means nothing in common. Averaged over all test points.

* Use 5-fold cross-validation to train and test your n-gram models
How? We hold out 30% of the files as the final test set. The other 70% is split into 5 folds. Each n-gram model (word and letter, n = 1 to 10, 20 models total) is trained on 4 folds and tested on the 5th, 5 times. For each test, we cut files at about 2,000 random points (fixed seed so every model gets the same points), give the model the code before the cut, and compare its prediction with the real next word. The best n-gram, the AST model and the hybrid are then compared on the 30% test set.
Data Cleaning / pre-processing? Keep only .py files. Cap TheAlgorithms/Python at 300 files (it is 43% of all lines and would dominate training). Drop test files (tests/ folders and test_*.py, mostly repetitive asserts). Strip comments and docstrings. Remove duplicate files. Words seen only once in training become <UNK>.

* show the results of each n-gram model in the 5-fold setting
Average results for each metric with standard deviation: 

* show the results for the AST model
Results:

* Consider 1 way to combine your best n-gram model with the AST model as context to make better predictions, explain how you combine the two approaches and include those results of this hybrid model, identify the best model (explain your choice).
Define the approaches: The n-gram models predict the next word from the previous n-1 words or characters. The AST model parses the truncated code with tree-sitter, finds the node type at the cursor (for example inside an import, after def, inside call arguments, after a dot), and ranks words by how often they appear in that same context in the training data. Each candidate is checked by filling in the missing syntax and running ast.parse; invalid ones are dropped.
How to combine them: Take the best n-gram model's top 20 suggestions, remove any that fail the AST syntax check or don't fit the node type at the cursor, and keep the top 5.
What is the best model…

* incorporate the best model into a text editor and try out the coding experience, swap in another model of your choice and try that out, make sure to design the text editor to present the top 5 suggestions while you type and code, report on your experiment setup and results, then include your final text editor experience with the 2 models you tried out and document the experience (which model is better and why).
We will also track how often the user picks one of the top 5 suggestions (acceptance rate) for each model.
Results…

Something we want to add: 
In addition to predicting code, 
the system would analyze a student's code and errors to identify potential programming misconceptions or concepts they are struggling with. Based on this analysis, the system would provide targeted explanations and better solutions. Like if a student is using 100 if-statements, it will give them a solution to use a for loop. Or if a student searches a sorted list one item at a time, it will suggest binary search.

Patterns we will detect (from the AST):
   * Long if/elif chains comparing one variable to constants → suggest a dict or a loop
   * x in some_list inside a loop → suggest a set
   * Nested loops over the same list → flag as likely O(n²)
   * Linear search over sorted data → suggest bisect (O(log n))
   * for i in range(len(x)) → suggest enumerate
   * Repeated near-identical statements → suggest a loop or function
Each pattern has a short written explanation and an example of the better solution.

Tools we can use for this:
AST analysis (same tool as the copilot so it is reusable): 
   * Python ast module for parsing Python code and detecting structures such as nested if statements, loops, functions, and repeated patterns.
Complexity analysis: 
   * AST-based rules for the patterns above (likely O(n²), O(n), etc.). Detecting complexity in general is not possible, so we only flag these known patterns.
   * Radon for cyclomatic complexity.
Data analysis: 
   * Same tools as in mini copilot
Code quality / static analysis: 
   * Ruff for detecting code smells and common mistakes.
Error analysis to identify recurring mistakes:
   * Python traceback
   * interpreter errors
   * combined with AST analysis
How we will evaluate it:
   * Write 15 to 20 small student-style code snippets that each contain one known issue, plus some clean snippets. Report how many issues the rules catch and how many false alarms they raise.
