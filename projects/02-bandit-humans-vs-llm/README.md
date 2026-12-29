# Project 2: one slot-machine task, two kinds of player

Fit five small models of choice to 44 people playing four pairs of slot machines (Lefebvre et al., 2017). Then put a language model through the same task and describe both in the same terms.

You will write four short pieces: the choice rule, the learning step, the likelihood and the recovery check. The data loading, the other models, the plots, the tests and the language-model runs are done. You don't need a language model on your machine.

## What to do, in order

Run every command from the repository root.

1. **Read [`PRIMER.md`](PRIMER.md).**

2. **Get the human data.** This downloads one file of the public [Psych-101 dataset](https://huggingface.co/datasets/marcelbinz/Psych-101) (95 MB, Apache-2.0) into the repository's `data/` folder and extracts a small table. It runs once:

   ```sh
   uv run python projects/02-bandit-humans-vs-llm/support/bandit_task.py
   ```

3. **Fill in the four `TODO` blocks in [`starter/bandit_models.py`](starter/bandit_models.py).** After each one, run the tests. `-x` stops at the first failure, which is the next thing to fix:

   ```sh
   NEURO_IMPL=starter uv run pytest projects/02-bandit-humans-vs-llm -q -x
   ```

   | TODO | Function | What it is |
   |---|---|---|
   | 1 | `softmax_first` | From values to a choice probability |
   | 2 | `QLearner.learn` | From an outcome to new values |
   | 3 | `negative_log_likelihood` | How well a model predicts someone's choices |
   | 4 | `parameter_recovery` | Whether fitting finds answers you already know |

4. **Check the method before looking at people.** Run the full analysis with your code, which takes about a minute on eight cores. Your figures go to `figures/starter/`, so the reference figures stay intact:

   ```sh
   NEURO_IMPL=starter uv run python projects/02-bandit-humans-vs-llm/support/bandit_figures.py
   ```

   Open only figures 01 and 02. Which parameters would you trust? Which pairs of models get confused?

5. **Now open figures 03 to 07. Before reading [`RESULTS.md`](RESULTS.md)**, write two sentences on how the people and the language model differ, and one on what figure 06 does to the claim that people learn more from good news. Then compare.

6. **Compare your code with [`solution/bandit_models.py`](solution/bandit_models.py).**

## Checking your work

- All tests should pass with `NEURO_IMPL=starter`. On the untouched starter, 17 fail and 14 pass, because the task and the language-model runner need nothing from you. Without the human data, 3 tests are skipped.
- The tests run from simple to scientific: first each piece on numbers you can check by hand, then whether fitting recovers answers that are known in advance.
- Your seven figures should look the same as those in [`figures/`](figures/), and the printed numbers should match those in `RESULTS.md`.

To test the reference solution, or to redraw its figures:

```sh
uv run pytest projects/02-bandit-humans-vs-llm -q
uv run python projects/02-bandit-humans-vs-llm/support/bandit_figures.py
```

## Exercises

Put your experiments in a new file, `starter/explore.py`, that starts with `import bandit_models as bm` and `import bandit_task as task`. Get the 44 people with `list(task.sessions_from_table(task.load_human_table()).values())`. Write down your prediction before you run each one.

1. **Let both explanations compete.** Build a `bm.Model` whose agent has two learning rates *and* stickiness (`bm.QLearner` already accepts all four numbers). Fit it to the people. What happens to the learning-rate gap? *Check: the median gap falls from 0.12 to about 0.04 but is above zero for about 70% of people, and median stickiness falls from 0.67 to about 0.39. The combined model wins on BIC for nobody. Why can both of these be true?*

2. **How many trials do you need?** Repeat parameter recovery for the two-rate model with 6, 24, 96 and 240 visits per casino (pass your own `casinos` list to `bm.simulate`). *Check: with 60 agents, the rank correlation for the good-news learning rate goes from about 0.3 at 6 visits to 0.8 at 24 and 0.9 at 240. Which would help a real study more, more people or more trials?*

3. **Tame the inverse temperature.** Many fits end at the upper limit of 30. Add a mild prior: subtract `log(beta) - beta / 3` from the loss for plain Q-learning, which says that values near 3 are likely and huge ones are not. This is regularisation, as in ridge regression. *Check: over 100 simulated agents, the mean error in the inverse temperature falls from about 6 to about 1.6, and the rank correlation rises from about 0.6 to 0.8. What have you assumed in exchange?*

4. **Look past the sampled letters.** The `p_first` column in `llm_runs/*.csv` holds the probability the language model gave the first-listed machine, which no human dataset can offer. For every return to a casino, compute the probability of repeating the previous choice, separately after wins and after losses. *Check: about 0.43 after a loss and 0.45 after a win in plain text, and 0.97 and 0.99 in chat. With shuffled lists it is 0.80 and 0.85. What would you expect to see if it were learning from the outcomes, as people do?*

5. **Change the prompt** (needs [Ollama](https://ollama.com) with `qwen2.5:7b`; a run takes about 20 to 35 seconds). Edit `QUESTION` or `INSTRUCTIONS` in `support/bandit_llm.py`, for example to add a running count of wins for each machine, and save 10 runs under a new `--name`. Decide beforehand which number would convince you that behaviour changed. *Check: there is no known answer. Compare the difference with the run-to-run spread in figure 03 before you believe it. Then check with `--shuffle-listing` that the change is not just a new habit about positions.*

## Files

| Path | What it is |
|---|---|
| `PRIMER.md` | The concepts, and what to read |
| `starter/` | The version you complete |
| `solution/` | The reference version |
| `support/bandit_task.py` | The task, the human data, and simple descriptions of behaviour |
| `support/bandit_figures.py` | The full analysis; prints the numbers and draws the figures |
| `support/bandit_llm.py` | The experiment on the language model |
| `llm_runs/` | Every choice the language model made, one file per condition |
| `tests/` | Checks on either version |
| `figures/` | Figures from the reference version |
| `RESULTS.md` | What the figures show, and what they cannot |
