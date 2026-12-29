# Project 4: does help from an AI change what you can do without it?

Reanalyse three public randomised experiments by Liu and colleagues ([arXiv 2604.04721](https://arxiv.org/abs/2604.04721)). People solved fraction or reading problems, some with an AI assistant. Then the assistant was taken away and everyone solved three more alone. You will estimate the effect, compare it with the paper, and see how much the answer depends on choices made by the analyst.

You will write six short functions. The loading, regressions, plots and tests are done.

## What to do, in order

Run every command from the repository root.

1. **Get the data.** It has no stated licence, so it is not included here. Clone it into `data/`, which git ignores, and do not copy anything from it into this folder:

   ```sh
   git clone https://github.com/graliuce/ai_assistance_experiments data/persistence-trials/repo
   ```

2. **Read [`PRIMER.md`](PRIMER.md).**

3. **Fill in the six `TODO` blocks in [`starter/persistence_analysis.py`](starter/persistence_analysis.py).** After each one, run the tests. `-x` stops at the first failure, which is the next thing to fix:

   ```sh
   NEURO_IMPL=starter uv run pytest projects/04-ai-and-learning -q -x
   ```

   | TODO | Function | What it gives you |
   |---|---|---|
   | 1 | `participant_rates` | One number per person |
   | 2 | `mean_difference` | The raw effect |
   | 3 | `cohens_d` | The effect in units of the spread between people |
   | 4 | `bootstrap_interval` | How uncertain the effect is |
   | 5 | `permutation_differences` | What chance alone would produce |
   | 6 | `permutation_p_value` | How unusual the real result is by that standard |

4. **Print the numbers and draw your figures.** The figures go to `figures/starter/`, so the reference figures stay intact:

   ```sh
   uv run python projects/04-ai-and-learning/starter/persistence_analysis.py
   ```

5. **Before reading [`RESULTS.md`](RESULTS.md)**, look at figures 3, 4 and 5 and write down two things: what you would tell a friend these experiments show, and what happens in Experiment 1. Then compare.

6. **Read the rest of the code**, especially Part 3, which holds the regressions. Then compare your functions with [`solution/persistence_analysis.py`](solution/persistence_analysis.py).

## Checking your work

- All tests should pass with `NEURO_IMPL=starter`. On the untouched starter, 23 fail and 3 pass. Without the dataset, 18 fail, 3 pass and 5 are skipped.
- The tests run from simple to scientific: your functions on numbers you can check by hand, then their behaviour on invented data where the right answer is known.
- Your means, differences and values of *d* should match the reference exactly. Intervals and p-values can differ in the last digit or so, because they depend on the order in which you draw random numbers.
- Your six figures should look the same as those in [`figures/`](figures/).

To test the reference solution, or to redraw its figures:

```sh
uv run pytest projects/04-ai-and-learning -q
uv run python projects/04-ai-and-learning/solution/persistence_analysis.py
```

## Exercises

Put your experiments in a new file, `starter/explore.py`, that starts with `import persistence_analysis as pa`. Most begin with `trials = pa.load_trials()` and `table = pa.participant_table(trials)`. Write down your prediction before you run each one.

1. **Use a mixed-effects model.** Fit `sm.MixedLM` to the final-block puzzles of each experiment, with a random intercept per person (`groups=`) and `pa.design_matrix(...)` as the predictors. How does the effect compare with the difference between group means? *Check: identical (−2.2, −6.3 and −11.1 points), with nearly the same intervals. Why must they agree when everyone answers exactly three puzzles?*

2. **Bound the damage from the exclusions.** In Experiment 1 the paper's rule keeps 97% of the AI group but 76% of the control group. Apply it, then trim the AI group until it is kept at the same rate: drop the 40 *best* final scores, then instead the 40 *worst*. This idea is known as Lee bounds. *Check: from −27.1 to +0.5 points.* The bounds assume the assistant never causes anyone to fail the rule. Is that believable?

3. **Ask what the studies could have detected.** Use `TTestIndPower` from `statsmodels.stats.power`. How many people per group give an 80% chance of detecting *d* = 0.2 at the 5% level? How small an effect could each experiment detect with that chance? *Check: 394 per group. With everyone included, 0.30, 0.22 and 0.40.* What does that say about Experiment 1's result?

4. **Try to rescue the usage comparison.** Among AI users in Experiment 2, regress `solved` on `share_helped`, then add `pretest`. *Check: the slope moves from −0.31 to −0.27.* It hardly changes. Give two reasons why this is still not evidence that heavy use *causes* worse results.

5. **Break your own test.** Write a simulation in which the assistant has no effect on the final block, people differ in ability, and the assistant lifts the first block. Vary how many first-block puzzles a person must solve to be kept. *Check: the fake effect grows as the rule gets stricter, as in figure 4.* Then vary how much people differ in ability. *Check: when everyone is equally able, the fake effect vanishes.* Why?

## Files

| Path | What it is |
|---|---|
| `PRIMER.md` | The concepts, and what to read |
| `starter/` | The version you complete |
| `solution/` | The reference version |
| `tests/` | Checks on the behaviour of either version |
| `figures/` | Figures from the reference version |
| `RESULTS.md` | What the figures show, how they compare with the paper, and what they cannot say |
