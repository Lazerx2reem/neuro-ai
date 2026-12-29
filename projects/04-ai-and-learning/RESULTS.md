# Results

These figures and numbers come from the reference solution, run on the public data. "The paper" is version 6 of [arXiv 2604.04721](https://arxiv.org/abs/2604.04721). Differences are always AI minus control. Unless stated otherwise, everyone in the public data is included.

**In one paragraph:** in Experiments 2 and 3, people who had worked with the assistant solved fewer problems alone afterwards, and the paper's estimates hold up well. In Experiment 1 the effect appears only after an exclusion rule that the assistant itself influenced. With everyone included, it is close to zero and uncertain. The evidence that people *give up* more is weak in all three.

## Figure 1: what happened in each block

![Solve and skip rates by block, condition and experiment](figures/01_solve_and_skip_by_block.png)

Bars are 95% intervals across people. With the assistant, the AI group solved more in the initial block: 88% against 53%, 88% against 68%, and 89% against 81%. In the final block the lead was gone. The pretests are close (66% and 67%; 82% and 86%), as they should be after random assignment.

**Compared with the paper:** the same overall pattern. The paper plots each problem separately, after exclusions.

**What this cannot tell us:** the AI group's fall from initial to final is not the effect. The final problems differ from the initial ones, and the assistant's own skill is in the initial score. The effect is the gap between the groups in the final block.

## Figure 2: could it be chance?

![Permutation distributions and observed differences in final solve rate](figures/02_permutation_test.png)

Grey bars show the gaps produced by shuffling the labels. The blue line is the real gap.

| | People (AI / control) | Final solve rate | Difference [95% interval] | p |
|---|---|---|---|---|
| Exp 1 | 191 / 161 | 55.1% / 57.3% | −2.2 [−11.1, +6.5] | 0.65 |
| Exp 2 | 348 / 318 | 67.0% / 73.4% | −6.3 [−11.8, −0.8] | 0.025 |
| Exp 3 | 104 / 97 | 72.4% / 83.5% | −11.1 [−20.3, −1.8] | 0.021 |

| | Final skip rate | Difference [95% interval] | p |
|---|---|---|---|
| Exp 1 | 20.8% / 18.2% | +2.5 [−4.6, +9.8] | 0.52 |
| Exp 2 | 11.1% / 8.8% | +2.3 [−1.7, +6.1] | 0.29 |
| Exp 3 | 3.5% / 0.7% | +2.8 [+0.2, +5.8] | 0.064 |

**What this cannot tell us:** Experiment 1's large p-value is not evidence of no effect. Its interval still allows a drop of 11 points or a gain of 6. For Experiment 3 skipping, the interval just excludes zero while the permutation test does not reach 0.05. Only 10 people skipped anything (9 AI, 1 control), and with so few events neither method deserves much trust.

## Figure 3: next to the paper

![Cohen's d with everyone, with the paper's exclusion rule, and as reported](figures/03_effects_vs_paper.png)

| Final block | Everyone, *d* | Paper's rule on the public data, *d* | Paper reports, *d* |
|---|---|---|---|
| Exp 1 solve | −0.05 [−0.26, +0.15] | −0.39 [−0.62, −0.17] | −0.45 [−0.69, −0.22] |
| Exp 2 solve | −0.17 [−0.33, −0.02] | −0.19 [−0.35, −0.03] | −0.20 [−0.36, −0.03] |
| Exp 3 solve | −0.34 [−0.61, −0.07] | −0.41 [−0.72, −0.11] | −0.42 [−0.73, −0.11] |
| Exp 1 skip | +0.07 [−0.14, +0.29] | +0.23 [+0.01, +0.45] | +0.27 [+0.04, +0.51] |
| Exp 2 skip | +0.09 [−0.06, +0.24] | +0.09 [−0.07, +0.26] | +0.10 [−0.07, +0.26] |
| Exp 3 skip | +0.27 [+0.02, +0.50] | +0.22 [−0.08, +0.45] | +0.42 [+0.11, +0.72] |

**Compared with the paper:** Experiments 2 and 3 reproduce closely for solving. Two rows do not agree: Experiment 1 depends on the exclusions, and Experiment 3's skip effect, under the paper's rule, is about half the reported size, with an interval that includes zero.

### Every mismatch we found

- **Exp 1, people.** The paper recruited 354 (191 AI, 163 control). The public file has 352 (191, 161).
- **Exp 1, after exclusions.** The paper keeps 305 (185, 120). Applying its performance rule to the public data keeps 307 (185, 122). Version 1 of the paper also had 307, but reported *d* = −0.42 where we get −0.39.
- **Exp 2, people.** The paper has 349 in the AI group and the file has 348. After exclusions the paper has 308 and 277, and we have 309 and 278.
- **Exp 2, perfect-pretest subgroup (appendix C.4).** The paper gives 143 AI and 140 control. The file gives 140 and 143. The solve rates agree, so the two counts may have been swapped, but we cannot confirm that.
- **Exp 3, skipping.** After exclusions the paper reports 8% against 1%. We get 3.1% against 0.8%. The paper also counts answers given in under 5 seconds as skips. The data's own README defines a skip as pressing the button, and there are no response times, so the paper's number cannot be reproduced from the public files.
- **Attention checks.** The paper removes people who failed one in every experiment. The result is not in the public data, so we cannot apply that rule. In Experiment 3, the pretest rule alone already gives the paper's exact counts.
- **Description.** The data's README calls these "pilot runs". The paper does not.

We do not know the reasons for these differences. The authors would.

## Figure 4: the exclusion rule in Experiment 1

![People removed by rules of different strictness, and the resulting effects](figures/04_exclusion_rules.png)

The paper keeps people who solved at least 3 of the 12 *initial* problems. The AI group had help with those. The rule removes 39 of 161 controls (24%) but 6 of 191 AI users (3%). The removed controls went on to solve 11% of the final problems, so dropping them lifts the control average from 57% to 72%. The AI group barely moves, from 55% to 57%.

On the right, each stricter version of the rule gives a larger effect, from −0.05 with everyone to −0.61. Applying the same kind of rule to Experiment 2 doubles its effect, from −0.17 to −0.36. The paper's actual rule for Experiment 2, based on the pretest, hardly changes it.

**Compared with the paper:** the authors raise this problem themselves in section 2.2, saying it may have inflated the gap, and they redesigned Experiment 2 to avoid it. What the paper does not report is the estimate with everyone included.

**What this cannot tell us:** the true effect in Experiment 1. Including everyone gives a fair comparison, but it also includes people who could not do fractions with or without help, which may dilute a real effect. The fair reading is that Experiment 1 is inconclusive, not that it shows no harm.

## Figure 5: every analysis on the list

![All analysis variants for solve and skip rates](figures/05_all_analyses.png)

Blue uses one value per person, green uses one row per puzzle clustered by person, and orange applies the paper's exclusions.

- **People or puzzles** makes no visible difference, because everyone answered exactly three final puzzles. What matters is clustering. Treating puzzles as independent would make the solve-rate intervals about 30% too narrow.
- **Adjusting for the pretest** moves the solve estimates by about a point or less (Exp 2: −6.3 to −6.0; Exp 3: −11.1 to −9.8) and narrows the intervals slightly.
- **Solving:** in Experiments 2 and 3, and in both pooled sets, every interval lies below zero. Pooling 2 and 3 gives −7.4 points [−12.2, −2.7].
- **Skipping:** every estimate is positive, at 2 to 8 points, but only the two orange rows that include Experiment 1's exclusions have intervals clear of zero.
- **Exclusions** matter in Experiment 1, and in anything pooled with it. Nowhere else.

**What this cannot tell us:** these rows are not independent confirmations, since they reuse the same people. The list was fixed in code and is shown in full, but it was drawn up after reading the paper and exploring the data, so it is not a preregistration. Pooling also assumes that averaging fractions and reading makes sense.

## Figure 6: how people used the assistant

![Share of puzzles with a message, and solve rates by amount of use](figures/06_assistant_use.png)

Use varied a lot. The median person sent 11, 10 and 5 messages in the three experiments, while 15, 42 and 23 people sent none. In Experiment 2, those who asked about every puzzle solved 59% of the final problems, against 79% for those who never asked.

**Compared with the paper:** its usage groups (asking for answers, asking for hints, not using it) come from a self-report question that is not in the public data. We count messages instead, so the two cannot be compared directly. The paper also cautions that its usage comparison is not necessarily causal.

**What this cannot tell us:** whether heavy use *caused* the lower scores. People chose how much to ask. In Experiment 2 the heavy users already had a lower pretest score (63% against 74%), though that gap could be chance. Adjusting for it changes little (exercise 4), but three easy problems are a rough measure of skill and say nothing about motivation or haste. Experiment 3 shows no clear pattern.

## What the data cannot tell us at all

- **How long it lasts.** The final block came minutes after the assistant was removed.
- **Why.** People may have learned less, lost momentum, or been put off by losing a tool. The two later experiments also took a sidebar away from the control group, which helps, but losing worked examples or tips is not the same as losing an assistant.
- **Who dropped out.** Everyone in the files has complete records. If people quit partway, and more did so in one group, we would not see it.
- **Other people, tasks and tools.** These were US-based people paid to take part online, doing short exercises with one assistant.

## Bottom line

Two of three experiments, and the better-designed two, show that people solved fewer problems alone just after working with an assistant: about 6 points fewer for fractions and 11 for reading, with wide intervals. The first experiment does not add independent support once everyone is counted. The claim about persistence is weaker than the claim about solving: the direction is consistent, but the public data do not establish it.
