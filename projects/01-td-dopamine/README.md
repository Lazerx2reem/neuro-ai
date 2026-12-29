# Project 1: dopamine as a prediction error

Build a small learning model whose error signal behaves like the dopamine neurons in a classic experiment (Schultz, Dayan & Montague, 1997). Then extend it to a population of optimistic and pessimistic units (after Dabney et al., 2020).

You will write three short functions. The set-up, plots and tests are done.

## What to do, in order

Run every command from the repository root.

1. **Read [`PRIMER.md`](PRIMER.md).**

2. **Fill in the three `TODO` blocks in [`starter/td_dopamine.py`](starter/td_dopamine.py).** After each one, run the tests. `-x` stops at the first failure, which is the next thing to fix:

   ```sh
   NEURO_IMPL=starter uv run pytest projects/01-td-dopamine -q -x
   ```

   | TODO | Function | Part |
   |---|---|---|
   | 1 | `td_error` | 1: one prediction, moving through time |
   | 2 | `update_weights` | 1 |
   | 3 | `asymmetric_update` | 2: many predictions of a varying reward |

3. **Draw your figures.** They go to `figures/starter/`, so the reference figures stay intact:

   ```sh
   uv run python projects/01-td-dopamine/starter/td_dopamine.py
   ```

4. **Before reading [`RESULTS.md`](RESULTS.md)**, write two sentences on what each of your figures shows and one thing a real neuron would do differently. Then compare.

5. **Compare your code with [`solution/td_dopamine.py`](solution/td_dopamine.py).**

## Checking your work

- All tests should pass with `NEURO_IMPL=starter`. On the untouched starter, 18 fail and 1 passes.
- The tests run from simple to scientific: first each function on numbers you can check by hand, then the behaviour those functions should produce.
- Your four figures should look the same as those in [`figures/`](figures/).

To test the reference solution, or to redraw its figures:

```sh
uv run pytest projects/01-td-dopamine -q
uv run python projects/01-td-dopamine/solution/td_dopamine.py
```

## Exercises

Put your experiments in a new file, `starter/explore.py`, that starts with `import td_dopamine as td`. Make new settings with, for example, `td.Task(reward_step=20)`. Leave the defaults alone, because the tests use them. Write down your prediction before you run each one.

1. **Change the delay.** Try cue–reward delays of 5, 10 and 20 steps, with `n_steps` and `n_trials` large enough. How many trials pass before the error at the cue exceeds 0.5? *Check: about 48, 98 and 198. Why does it double?*

2. **Add an earlier cue.** Give a second cue at step 2 its own delay line (join two feature arrays with `np.hstack`), and keep the first cue at step 5. Where does the error end up? *Check: at the earlier cue only. The 1997 paper made this prediction for neurons.*

3. **Make the reward uncertain.** Deliver it on a random half of trials, using a learning rate of about 0.02 and several thousand trials. What is the error at the cue, at a delivered reward, and at a missing one? *Check: about 0.5, 0.5 and −0.5. What are they for a probability of 0.25?*

4. **Break the model.** Train as normal, then use `run_trial` with a learning rate of 0 to test a reward that arrives five steps early. What happens at the usual time? *Check: the model dips to −1. In Hollerman & Schultz (1998), 6 of 8 neurons showed no such dip.* How might you change the state so that an early reward cancels the prediction?

5. **Add eligibility traces.** An eligibility trace is a fading memory of recent states, so one error can update several of them at once. Keep a vector `z`, and at each step set `z = lam * gamma * z + features[t - 1]`, then update the weights with `z` in place of `features[t - 1]`. Redraw the heat map for `lam` = 0, 0.5, 0.9 and 1. *Check: learning speeds up, and at 1 the error jumps to the cue without passing through the delay. What does that mean for experiments that look for the gradual shift?*

## Files

| Path | What it is |
|---|---|
| `PRIMER.md` | The concepts, and what to read |
| `starter/` | The version you complete |
| `solution/` | The reference version |
| `tests/` | Checks on the behaviour of either version |
| `figures/` | Figures from the reference version |
| `RESULTS.md` | What the figures show, and where the model falls short |
