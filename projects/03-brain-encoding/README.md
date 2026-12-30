# Project 3: predicting brain responses from a language model

Take a language model's internal activity for a sentence, fit a linear map, and predict how a person's brain responds to the same sentence. This is called an **encoding model**. The method is simple. Knowing what a good score means is the hard part, and it is what this project practises.

- **Part A** learns the method on a clean dataset: 1,000 sentences and the brain's language network (Tuckute et al., 2024).
- **Part B** takes a 2026 result, that a model's activity predicts brain responses during *reasoning* (Xiao et al., 2026), reproduces it, and asks how much of it survives stricter checks.

You will write five short functions. The data loading, model extraction, plots and tests are done.

## What to do, in order

Run every command from the repository root.

1. **Read [`PRIMER.md`](PRIMER.md).**

2. **Fill in the five `TODO` blocks in [`starter/brain_encoding.py`](starter/brain_encoding.py).** After each one, run the tests. `-x` stops at the first failure, which is the next thing to fix:

   ```sh
   NEURO_IMPL=starter uv run pytest projects/03-brain-encoding -q -x
   ```

   | TODO | Function | What it is |
   |---|---|---|
   | 1 | `column_correlations` | The score: one correlation per voxel |
   | 2 | `cross_validated_scores` | Fit on some stimuli, score on others |
   | 3 | `leave_one_group_out` | Splits that hold out a whole run or task |
   | 4 | `shuffle_within` | The shuffle behind a permutation null |
   | 5 | `choose_layer_from_others` | Pick a layer without looking at the data you score |

3. **Draw your figures.** They go to `figures/starter/`, so the reference figures stay intact. This takes under a minute and needs no data, because the scores are saved in `tables/`:

   ```sh
   NEURO_IMPL=starter uv run python projects/03-brain-encoding/support/encoding_figures.py
   ```

   Figure 1 runs all your functions except the layer choice, which is used in Figure 7.

4. **Before reading [`RESULTS.md`](RESULTS.md)**, look at Figures 3 to 8 and write two sentences on each of these. Does this model's activity predict brain responses to the reasoning problems? Does it predict anything that simple facts about the problems do not? Then compare.

5. **Compare your code with [`solution/brain_encoding.py`](solution/brain_encoding.py).**

## Recomputing the scores (optional)

You need this only for exercises 3 and 4, or to check the tables yourself.

1. **Get the data.** Neither dataset is in this repository.

   - *Sentences:* open <https://osf.io/ru38b>, download the folder `data` (about 28 MB), and unzip it to `data/brain/tuckute2024-data/data/`. No licence is stated there, so do not redistribute it.
   - *Reasoning* (47 MB, MIT licence):

     ```sh
     git clone --depth 1 https://github.com/pkuxmq/Brain-guided_LLM data/brain/xiao2026
     ```

2. **Extract the activations.** The first run downloads GPT2-XL (6.4 GB) and Qwen2-1.5B-Instruct (3.1 GB) to `data/hf-cache/`. The results take 0.8 GB in `data/brain/activations/`. Use `a` or `b` to do one part only:

   ```sh
   uv run python projects/03-brain-encoding/support/extract_activations.py b
   ```

3. **Score everything.** On a laptop with 11 cores, allow about 20 minutes for `a` and well over an hour for `b`, most of it for the shuffles. This **overwrites `tables/`**. With `NEURO_IMPL=starter` it uses your functions and writes to `figures/starter/tables/` instead; add `--tables projects/03-brain-encoding/figures/starter/tables` to the figure command to draw them.

   ```sh
   VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python projects/03-brain-encoding/support/run_analyses.py b
   ```

## Checking your work

- All tests should pass with `NEURO_IMPL=starter`. On the untouched starter, 16 fail and 2 pass. One test needs the reasoning data and is skipped if you do not have it.
- The tests use small made-up datasets where the right answer is known. A planted signal must be found, noise must score about zero, and noise shared within a group must fool shuffled folds but not whole-group folds.
- Your Figures 1 and 7 should look the same as those in [`figures/`](figures/). The others come straight from the saved tables.

To test the reference solution, or to redraw its figures:

```sh
uv run pytest projects/03-brain-encoding -q
uv run python projects/03-brain-encoding/support/encoding_figures.py
```

## Exercises

Put your experiments in a new file, `starter/explore.py`, that starts like this:

```python
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "support"))
import brain_encoding as be
import encoding_data as data
import numpy as np
```

Write down your prediction before you run each one.

1. **How long must a session be to leak?** Copy `demo_leakage` from `support/encoding_figures.py` and change the number of stimuli per session: 1, 2, 5, 10, 20, always 100 stimuli in all. Average the median voxel over ten seeds. How do shuffled folds and whole sessions held out compare? *Check: about 0.00, 0.27, 0.54, 0.63 and 0.60 with shuffled folds, and within 0.02 of zero for whole sessions of 5 or more. Pairs are enough to leak.*

2. **How good is the best of many useless layers?** Make `L` layers of pure noise (36 stimuli, 30 features) and noise responses (20 voxels). Score each layer by its median voxel, keep the best, and average that over 40 seeds, for `L` = 1, 5, 20 and 56. *Check: about 0.02, 0.07, 0.14 and 0.16.* Real layers resemble their neighbours, so 56 of them are not 56 separate tries. Find the matching null for the real model in Figure 7. Is it higher or lower than yours?

3. **How much data does the method need?** (Needs the sentence data and GPT2-XL activations.) Take layer 22 and keep only 50, 100, 200, 400 or all 800 sentences of each training set, with the same test sets. *Check: about 0.14, 0.22, 0.27, 0.32 and 0.37.* Part B trains on 28 problems of one type. What does that say about a low score there?

4. **One word against 1,536 features.** (Needs the reasoning data.) Predict the deduction responses from a single column, `problems["is_negated"]`, which is 1 when the conclusion contains a negation. Do it within each problem type, averaging over a few fold seeds. *Check: about 0.09 for both types, no worse than the language model.* Now correlate that column with `words` inside the transitive problems. *Check: exactly 1.* What new problems would you write to pull wording and reasoning apart?

5. **Plan the follow-up.** Only `tables/part_b_scores.csv` is needed. After removing wording, participants' scores in the deduction regions have a standard deviation of about 0.06. Suppose the true average is 0.04. Simulate studies with 10, 20, 40 and 80 people and count how often `scipy.stats.wilcoxon` gives p < 0.05. *Check: about 0.4, 0.7, 0.95 and 1.0.* What does that say about reading "not significant" with ten people? And what does the simulation leave out, given that every person sees the same 70 problems?

## Files

| Path | What it is |
|---|---|
| `PRIMER.md` | The concepts, and what to read |
| `starter/` | The version you complete |
| `solution/` | The reference version |
| `support/encoding_data.py` | Loads both datasets from `data/` |
| `support/extract_activations.py` | Runs the language models once and saves their activity |
| `support/fast_ridge.py` | The same ridge regression as yours, rearranged to run thousands of times |
| `support/run_analyses.py` | Every split, baseline, region and shuffle; writes `tables/` |
| `support/encoding_figures.py` | Draws the figures from `tables/` |
| `tables/` | Scores only: no brain data and no sentences |
| `tests/` | Checks on the behaviour of either version |
| `figures/` | Figures from the reference version |
| `RESULTS.md` | What the figures show, what survives, and what is still open |
