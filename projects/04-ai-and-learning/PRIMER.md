# Primer: measuring what help leaves behind

Read this before opening the code. It assumes Python and basic probability, and no psychology or experimental statistics.

## Performance is not learning

**Performance** is how well you do right now, with whatever support you have. **Learning** is what stays with you afterwards. The two can come apart: practice that feels smooth can leave little behind, and practice that feels hard can leave a lot. So good results *while using* an AI assistant tell you little about what the person can do alone. You have to take the assistant away and look.

## The experiments

| Block | What happens | AI group | Control group |
|---|---|---|---|
| **Pretest** (Experiments 2 and 3 only) | 3 fraction problems or 1 reading problem | alone | alone |
| **Initial** | 12, 11 or 5 problems | assistant available | alone |
| **Final** | 3 problems, the same for everyone | alone | alone |

We measure two outcomes: the **solve rate**, and the **skip rate**, which the authors treat as a sign of giving up. The final block is the one that matters, because it is the only one after the assistant where both groups work under the same conditions. Comparing the initial block mostly tells you that the assistant can do fractions.

## What randomisation buys

People who choose to use AI differ from those who do not, perhaps in skill, interest or tiredness. Here a random draw decided who got the assistant. The groups therefore differ only by chance at the start, in everything, including things nobody measured. A later gap is either caused by the assistant or is bad luck, and statistics can tell us how plausible bad luck is.

The **pretest** has two jobs. It shows whether the groups really did start out alike, and it can be used to **adjust**: if we account for how skilled each person already was, less unexplained variation is left and the estimate can be more precise.

## Randomisation protects groups, not leftovers

The guarantee covers *everyone who was randomised*. If you then remove people, it survives only if the reason for removal could not have been affected by the assistant. A pretest score is safe, because it came first. A score from the initial block is not: weak solvers in the control group fail the rule, while equally weak solvers with an assistant pass it. The groups left over are no longer alike, and a gap can appear even if the assistant does nothing. This is **post-treatment bias**, and it matters a great deal in Experiment 1.

## How big, how uncertain, how surprising

- The **raw difference** is the AI group's mean minus the control group's, in percentage points.
- **Cohen's *d*** divides that by the **pooled standard deviation**, the typical spread between people. It lets you compare studies with different tests. A *d* of −0.2 means the average AI user scored a fifth of a standard deviation lower.
- The **bootstrap** asks how much the answer would move with other people. Draw a new sample from your own data, with replacement, and recompute. Repeat thousands of times. The middle 95% of the results is a **95% interval**.
- The **permutation test** asks whether chance is enough. If the assistant did nothing, the labels "AI" and "control" are arbitrary, so shuffle them many times and see how often the gap is as large as the real one. That share is the **p-value**. It is *not* the probability that the assistant does nothing. A large p-value does not show that there is no effect either; look at how wide the interval is.

## Count people, not puzzles

Each person answers three final puzzles. Someone who solves the first will probably solve the others, so three answers from one person hold less information than three answers from three people. Treating them as independent makes intervals too narrow and false alarms too common. There are two honest options:

1. **One number per person.** Average first, then compare people. This is our main analysis.
2. **One row per puzzle, clustered by person.** We fit a **logistic regression**, which models the chance of solving, and compute **cluster-robust standard errors**, which let answers from the same person be related in any way.

A **mixed-effects model**, which gives each person their own baseline, is a third option. We do not use one for solved/not solved because `statsmodels` offers only an approximate Bayesian version. Exercise 1 fits the simpler linear kind.

## Many reasonable analyses

Adjust or not? People or puzzles? Which exclusions? Each choice is defensible, and trying several but reporting one is misleading. We fix a short list in the code, run all of it and plot all of it.

## Why "heavy users did worse" proves little

The coin decided who *had* the assistant, not who *used* it. People who asked about every puzzle may have been less confident, less skilled or in more of a hurry to begin with. Any of these could also lower their final score, and one short pretest cannot rule them all out. That comparison is a description, not a cause.

## Weaknesses of this literature

Exposure is often short. Here the whole session took about 13 to 15 minutes, and the test came straight after, so nothing is known about next week. The outcome is three problems, a coarse measure, and skipping may show boredom or good time management as much as low persistence. Participants were paid online workers whose pay did not depend on their answers. Taking a tool away without warning may itself be disruptive, which is not the same as having learned less. Some studies are small: Shen and Tamkin (2026) compared [two groups of 26](https://arxiv.org/abs/2601.20245). The paper we reanalyse is itself a preprint. Results also depend on design: in Bastani and colleagues' school experiment, a plain chatbot lowered later exam scores while a version built to give hints did not detectably change them.

## Readings

1. **Start here:** Bastani et al. (2025), [Generative AI without guardrails can harm learning](https://pmc.ncbi.nlm.nih.gov/articles/PMC12232635/). About a thousand high-school students, randomised by classroom. Notice that the standard errors are clustered by classroom.
2. **The paper we reanalyse:** Liu et al. (2026), [AI assistance reduces persistence and hurts independent performance](https://arxiv.org/abs/2604.04721). Read the exclusion rules in sections 2.2 and 3.2 closely.
3. **On exclusions:** Montgomery, Nyhan & Torres (2018), [How conditioning on posttreatment variables can ruin your experiment](https://sites.dartmouth.edu/nyhan/files/2021/03/post-treatment-bias.pdf). Section 3.1 gives the intuition.

On performance versus learning, see the abstract of [Soderstrom & Bjork (2015)](https://pubmed.ncbi.nlm.nih.gov/25910388/).
