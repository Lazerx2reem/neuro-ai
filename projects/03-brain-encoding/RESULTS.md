# Results

These figures and numbers come from the reference solution, and the figure command prints most of them. Scores are held-out correlations: median voxel per person, then median over people. Square brackets are 95% intervals from resampling the ten participants. "Published" values for one model come from the source data of Xiao et al. (2026).

**In one paragraph:** both published results reproduce. On sentences, GPT2-XL predicts the language network clearly better than simple descriptors do. On reasoning problems, Qwen2-1.5B predicts brain responses too, but about as well as counting words does. We found no reliable evidence that its activations add anything beyond the wording of the problems. With ten people and 70 problems, a small extra contribution could easily be missed.

## Figure 1: the method on made-up data

![Three demonstrations: planted signal, shared noise, best of many layers](figures/01_method_on_made_up_data.png)

- **Left:** voxels that follow the features score 0.63 in the middle; unrelated voxels score about zero.
- **Middle:** features and voxels share nothing except that each has its own offset in every session. Shuffled folds give 0.62. Holding out whole sessions gives 0.04.
- **Right:** forty layers of pure noise. The best one reaches 0.13. That is typical of what shuffling produces (p = 0.56), so it means nothing.

**What this cannot tell us:** whether any of these problems affects a real dataset. That has to be tested, as below.

# Part A: sentences and the language network

## Figure 2: GPT2-XL beats simple descriptors

![Scores by GPT2-XL layer, and compared with sentence descriptors](figures/02_sentences.png)

The response is averaged over five people and the language network. Descriptors are the number of words, the number of characters, and **surprisal** (how unexpected the words are, here according to GPT2-XL itself).

| Features | Held-out r |
|---|---|
| Trained GPT2-XL, layer 22 | 0.37 |
| Trained, layer chosen inside the training folds | 0.35 |
| Untrained GPT2-XL, best layer | 0.22 |
| Characters / surprisal / words | 0.22 / 0.22 / 0.03 |
| All three descriptors | 0.27 |
| All three descriptors plus layer 22 | 0.40 |

Take away what the descriptors predict, and layer 22 still predicts the rest with r = 0.31. For the untrained model that figure is at most 0.21, because even random weights keep track of which words are present. Nearly every sentence has six words, so word count could not have predicted much here.

**Compared with the paper:** it reports 0.38 at layer 22, with a noise ceiling of 0.56. With the paper's own folds and penalties we get 0.382. Our 0.37 averages ten different shuffles; the published shuffle is slightly on the lucky side. Layer 22 is also our best.

**What this cannot tell us:** why the trained model is better. It also carries word frequency, topic and grammar, and we did not test those. Surprisal comes from GPT2-XL, so it is not a model-free baseline.

# Part B: reasoning problems

Ten people judged 72 conclusions in the scanner: 36 **syllogisms** ("all A are B …") and 36 **transitive** problems ("X is taller than Y …"). Two problems with contradictory premises are left out, as in the paper. The model is Qwen2-1.5B-Instruct. Its **localised units** are the 1,536 that respond most differently to solving a problem and to reading its premises. Brain data plays no part in choosing them.

## Figure 3: the published result reproduces

![Scores by layer for all problems, syllogisms and transitive problems](figures/03_published_pipeline.png)

| Localised units | Deduction, ours / published | Language | Multiple demand |
|---|---|---|---|
| All 70 problems | 0.209 / 0.209 | 0.159 / 0.159 | 0.192 / 0.192 |
| Syllogisms | 0.077 / 0.077 | 0.047 / 0.047 | 0.043 / 0.043 |
| Transitive | 0.068 / 0.068 | 0.088 / 0.088 | 0.043 / 0.043 |

**Compared with the paper:** identical to three decimals. The published best layer for this model is the 19th attention output, and so is ours. The paper divides by a noise ceiling of 0.257 for the 70 problems, which gives its 0.81. The paper itself points out that the high score for all problems comes largely from the difference between the two types, and that scores within a type are much lower.

**What this cannot tell us:** the paper tests ten models. We ran one of the smaller ones.

## Figure 4: do we need the language model?

![Scores of the model and of simple baselines, one dot per participant](figures/04_do_we_need_the_model.png)

From here on, scores with shuffled folds average ten shuffles, so they differ slightly from Figure 3.

| Features | All problems | Syllogisms | Transitive |
|---|---|---|---|
| Trained model | 0.188 [0.139, 0.217] | 0.085 [0.005, 0.132] | 0.061 [0.023, 0.078] |
| Untrained model (3 seeds) | 0.168 [0.133, 0.224] | 0.027 [−0.005, 0.047] | −0.013 [−0.031, 0.016] |
| Random numbers | 0.001 | 0.005 | −0.005 |
| Task type (one bit) | 0.201 [0.168, 0.263] | – | – |
| Number of words | 0.203 [0.162, 0.263] | 0.100 [−0.029, 0.191] | 0.091 [0.055, 0.129] |
| "Not" in the conclusion (one bit) | 0.093 [0.023, 0.133] | 0.093 [0.007, 0.174] | 0.091 [0.055, 0.129] |
| Own accuracy and response time | 0.151 [0.094, 0.252] | 0.112 [0.082, 0.162] | 0.132 [0.065, 0.213] |
| Other participants' brains | 0.209 [0.109, 0.239] | 0.100 [0.024, 0.138] | 0.115 [0.048, 0.166] |

- **All problems:** one bit, which type it is, does as well as the model (0.201 against 0.188). So do untrained weights.
- **Within a type:** training matters. The trained model beats the untrained one in 7 of 10 people for syllogisms and 9 of 10 for transitive problems (p = 0.049 for both).
- **But so does wording.** Counting words does as well as the model for syllogisms, and better in 9 of 10 people for transitive problems (p = 0.006). There, the word count *is* one bit: whether the conclusion contains "not".

**Compared with the paper:** it reports untrained models and says that task type explains much of the pooled score. It does not report word counts or similar descriptors.

**What this cannot tell us:** *why* "not" matters to the brain. A negated conclusion is longer to read, but it is also harder to reason about. In these problems the two cannot be separated.

## Figure 5: stricter splits, and removing what is simple

![Trained model scores under different splits and controls](figures/05_splits.png)

| Trained model, deduction regions | All problems | Syllogisms | Transitive |
|---|---|---|---|
| 5 shuffled folds | 0.188 [0.139, 0.217] | 0.085 [0.005, 0.132] | 0.061 [0.023, 0.078] |
| 2 shuffled folds | – | 0.061 [−0.003, 0.091] | 0.057 [−0.006, 0.079] |
| Whole run held out | 0.045 [0.021, 0.058] | 0.049 [−0.026, 0.088] | 0.053 [−0.022, 0.124] |
| Train on one task, test on the other | 0.001 [−0.039, 0.075] | – | – |
| Beyond task type | 0.063 [0.036, 0.096] | – | – |
| Beyond wording | 0.016 [−0.023, 0.061] | 0.034 [−0.043, 0.076] | 0.013 [−0.026, 0.042] |
| Beyond all descriptors | 0.012 [−0.035, 0.058] | 0.009 [−0.070, 0.130] | 0.008 [−0.031, 0.029] |

"Beyond X" first removes what X predicts, then scores the activations on what is left. **Wording** is the number of words and the "not". **All descriptors** adds whether the conclusion is true and whether it needs all three premises.

- **All problems, whole run held out** drops from 0.188 to 0.045. Every run holds only one task, so within a held-out run the difference between tasks can no longer help.
- **Within a type, holding out a run** costs little once training size is matched. Each type has only two runs, so it trains on half the data. Two shuffled folds do the same and score about the same.
- **The other task** cannot be predicted at all: what is learned from syllogisms does not carry over to transitive problems, or back.
- **Wording** is what makes the difference. Without it, no version is reliably above zero.

The method can still find something after wording is removed. Other participants' brains score 0.091 for syllogisms and 0.075 for transitive problems, and are above zero in 7 and 10 of 10 people. So there is signal left that this model does not capture.

**What this cannot tell us:** that the model adds nothing. The intervals beyond wording reach 0.08. Truth and the number of premises needed are part of the reasoning itself, so removing them may remove what we are looking for. The wording row is the fairer test, but it is not perfect either: "not" is part of the logic as well as the wording.

## Figure 6: is it just time in the scanner?

![Similarity by distance in time, effect of dropping neighbours, and separability of runs](figures/06_time_in_the_scanner.png)

Raw fMRI signals from neighbouring moments resemble each other, so a shuffled split can put near-copies on both sides. Here the GLM has already turned the signal into one estimate per problem, and we checked whether anything is left.

- **Left:** neighbours are barely more alike than trials far apart (−0.03 against about −0.06, the value expected for unrelated trials).
- **Middle:** leaving a test trial's neighbours out of training changes nothing: 0.165, against 0.160 when the same number of random trials is left out.
- **Right:** responses cannot tell two runs of the same task apart (−0.04), but easily separate runs of different tasks (0.22). General drift between runs does not explain the difference between tasks.

So leakage between neighbours is a fair worry in general, but **we found no sign that it inflates this result.**

**What this cannot tell us:** the two tasks were never mixed within a run, and their response estimates were fitted separately. Part of the difference between tasks may come from that, not from the reasoning. All ten people also saw the problems in the same order, so agreement between people includes anything that depends on order. Separating these needs a new experiment, or at least the raw scans.

## Figure 7: choosing a layer, and what chance looks like

![Five ways to choose a layer, and real scores against shuffled ones](figures/07_layer_choice_and_chance.png)

| How the layer is chosen | All problems | Syllogisms | Transitive |
|---|---|---|---|
| Best layer for each person, on the scored data | 0.237 | 0.156 | 0.145 |
| Best layer for the group, on the scored data | 0.224 | 0.116 | 0.121 |
| Best layer for the *other* nine people | 0.209 | 0.092 | 0.112 |
| Chosen inside the training folds | 0.196 | 0.046 | 0.039 |
| Localised units, no layer choice | 0.209 | 0.077 | 0.068 |

Choosing on the scored data matters most where the signal is weak. For syllogisms the score falls from 0.156 to 0.046.

**Against chance.** We gave each problem the brain response to another problem from the same run, for all ten people at once, and repeated the whole analysis 500 times. Every run holds one task, so the shuffle keeps the difference between tasks. p is the share of shuffles that score at least as high as the real pairing.

| Deduction regions | Localised: real | Shuffled, middle | p | Best of 56 layers: real | Shuffled, middle | p |
|---|---|---|---|---|---|---|
| All problems | 0.209 | 0.139 | 0.002 | 0.224 | 0.194 | 0.014 |
| All, beyond task type | 0.072 | 0.012 | 0.002 | 0.089 | 0.040 | 0.006 |
| All, run held out | 0.045 | 0.006 | 0.036 | 0.063 | 0.035 | 0.048 |
| Syllogisms | 0.077 | 0.019 | 0.020 | 0.117 | 0.060 | 0.018 |
| Syllogisms, run held out | 0.049 | −0.001 | 0.054 | 0.083 | 0.047 | 0.086 |
| Syllogisms, beyond wording | 0.033 | 0.009 | 0.18 | 0.043 | 0.047 | 0.60 |
| Syllogisms, beyond descriptors | 0.004 | 0.004 | 0.50 | 0.043 | 0.043 | 0.49 |
| Transitive | 0.068 | 0.015 | 0.060 | 0.121 | 0.061 | 0.034 |
| Transitive, run held out | 0.053 | −0.002 | 0.058 | 0.082 | 0.051 | 0.16 |
| Transitive, beyond wording | 0.015 | 0.014 | 0.48 | 0.040 | 0.056 | 0.76 |
| Transitive, beyond descriptors | 0.010 | 0.010 | 0.50 | 0.032 | 0.053 | 0.81 |

- With shuffled problems, the score for all problems is still 0.139. Two thirds of the published 0.209 needs only the task, not the individual problem.
- The model does tell individual problems apart: "beyond task type" is above every shuffle.
- Beyond wording, the real scores are ordinary shuffled scores.
- The best of 56 layers reaches about 0.06 within a type by luck alone.

These p-values are not corrected for the number of tests, and those between 0.02 and 0.06 are borderline. The real scores differ a little from Figure 5 because the shuffles average at most three fold seeds, not ten.

Chance is not exactly zero here. Shuffled scores usually sit at 0.01 to 0.02, and so do scores on pure noise with plain scikit-learn. The average voxel does score zero, so this is not leakage; it comes from taking the *median* voxel. Tests against zero, as in Figure 5, are therefore slightly generous.

**Compared with the paper:** its main scores use localised units, so they do not have the best-layer problem. An earlier version did pick the best layer, and the authors changed this during peer review.

**What this cannot tell us:** choosing for "the other nine" is not fully independent, because everyone saw the same problems. Choosing inside the training folds is noisy with about 28 problems, so it may be too pessimistic.

## Figure 8: is it special to deduction regions?

![Scores in deduction, language and multiple-demand regions under each control](figures/08_regions.png)

| Trained model | Deduction | Language | Multiple demand |
|---|---|---|---|
| All problems | 0.188 | 0.159 | 0.186 |
| Syllogisms | 0.085 | 0.048 | 0.058 |
| Transitive | 0.061 | 0.059 | 0.056 |
| Syllogisms, beyond wording | 0.034 | −0.003 | 0.010 |
| Transitive, beyond wording | 0.013 | 0.017 | 0.016 |

Comparing regions within each person, no difference is reliable: the smallest p-value of the 20 comparisons in this figure is 0.08.

**Compared with the paper:** it reports higher scores for deduction regions on average over ten models, and says that some of these differences are not significant. Its tests treat *models* as the repeated measurement. Ours treat *people* that way, which asks a different question: would this hold for new participants?

**What this cannot tell us:** that the regions are the same. Regions differ in size and noise, and ten people are too few to rule out a modest difference.

## Bottom line

**Survives:**

- The published numbers, exactly.
- Trained activations tell individual problems apart, beyond the difference between the two types (wording may be the reason). Within a single type the evidence is weaker: shuffle p = 0.020 for syllogisms and 0.060 for transitive problems. Trained beats untrained in both, narrowly (p = 0.049).
- That does not depend on neighbouring trials. Holding out a whole run lowers it a little, about as much as the smaller training set would, but the result is then borderline (p = 0.05 to 0.06 within a type).

**Does not survive, in this model and these data:**

- The high score for all problems as evidence about *reasoning*. One bit does as well, which the paper largely says itself.
- An advantage over counting words.
- Transfer from one kind of reasoning to the other.
- A reliable advantage for deduction regions.

**Still open:** whether larger models add something beyond wording, whether the remaining signal shared between people is about reasoning, and how much comes from the fixed order. None of this tests the paper's other main result, that brain data can be used to improve a model's reasoning.

# Part C: does the picture change with other models?

Part B ran one of the paper's ten models. The biggest open question is whether the others add something beyond wording. Two more of the ten fit on a laptop: **Qwen3-4B** and **Phi-4-mini-instruct** (3.8 billion weights). The remaining seven need a larger machine.

## Plan, fixed before running the new models

This section was committed before any new model was run, so the choices below cannot have been tuned to the answer. Qwen2-1.5B is the exception: its results above were already known when this was written.

**Same pipeline.** Everything is as in Part B: the published prompts and unit selection, the same 70 problems, ten participants, folds and penalties. Each new model must first reproduce its published score before anything else is read from it.

**The one headline test.** For each problem type, take each participant's "beyond wording" score in the deduction regions (localised units, 5 shuffled folds, 10 fold seeds) and average it over the three models. Compare the group median with 500 shuffles of problems within runs, using the same shuffle for every model. That is two tests, one per type; both are reported, and the smaller p-value is doubled.

**Per model, also reported:**

- the "beyond wording" score for each type, with its own shuffle p-value, corrected for six tests (Holm);
- the model against word counts alone, within each type, paired over participants;
- trained against untrained weights (three random seeds);
- whole run held out, and "beyond task type" for all problems;
- deduction regions against language and multiple-demand regions.

**How it will be read.**

- *Headline p below 0.05:* these models carry something about individual problems beyond their wording. Part B's negative result was then about one small model.
- *Otherwise:* no evidence of it in three of the ten models. With ten people that is still not evidence of absence, and the larger models remain untested.
- A rise in the "beyond wording" score from the 1.5-billion to the 4-billion models is worth noting but, with three models, proves nothing.
