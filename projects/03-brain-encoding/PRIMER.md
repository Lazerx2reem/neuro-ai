# Primer: predicting brain responses from a language model

Read this before opening the code. It assumes Python, linear regression and basic probability, and no neuroscience.

## What fMRI measures

**Functional magnetic resonance imaging (fMRI)** does not record nerve cells. When cells in one part of the brain work harder, fresh blood flows there and the balance of oxygen-rich to oxygen-poor blood changes. The scanner picks up that change, called the **BOLD** signal (blood-oxygen-level dependent).

This has three consequences:

- **It is slow.** The signal peaks about 4 to 6 seconds after the event and takes longer to fade. Events a few seconds apart blur together.
- **It is coarse.** The scanner divides the brain into small cubes called **voxels** (volume pixels), typically 2 to 3 mm wide. One holds hundreds of thousands of cells.
- **It is noisy.** Head movement, breathing and slow scanner drift are all in the signal, often larger than the effect you want.

Scanning happens in **runs** of several minutes. Measurements from one run share its drift, so they resemble each other for reasons that have nothing to do with the task.

## Voxels, regions and betas

A **region of interest (ROI)** is a set of voxels chosen in advance. This project uses three:

- the **language network**, which responds to sentences more than to lists of nonwords;
- **deduction regions**, areas that earlier studies reported during deductive reasoning;
- the **multiple-demand network**, which works harder on almost any difficult task.

To get from a noisy time series to one number per stimulus, researchers fit a **general linear model (GLM)**: a regression that explains each voxel's signal as a sum of blurred responses, one per event, plus noise terms. The fitted size of a response is called a **beta**. After this step the data is a plain table, stimuli by voxels, and that table is where we start.

## The encoding model, step by step

An **encoding model** asks whether features of a stimulus predict the brain's response to it.

1. Show the same stimuli to people and to a language model.
2. For each stimulus, take the model's internal numbers at one layer: its **activations**. That is a row of `X`, with 1,536 or 1,600 columns here.
3. The betas for the same stimuli form `Y`, one column per voxel.
4. Fit a linear map from `X` to `Y` on some of the stimuli.
5. Predict `Y` for the stimuli you held back.
6. Correlate predicted and measured values, voxel by voxel. That correlation, `r`, is the score. Summarise it with the median voxel per person.

## Why ridge regression

With 56 training stimuli and 1,536 features, ordinary regression can fit the training data perfectly in infinitely many ways, most of which are useless for new stimuli. **Ridge regression** adds a penalty, `alpha`, on the size of the weights:

```
minimise  ‖Y − XW‖² + alpha · ‖W‖²
```

A large `alpha` keeps the weights small and predictions cautious. The best value depends on the data, so we choose it using the training stimuli only.

## Cross-validation and leakage

In **k-fold cross-validation** the stimuli are cut into k parts, and each takes one turn as the held-out test set. The score is honest only if the test stimuli are new in the way that matters.

**Leakage** is when they are not. Suppose sentences 7 and 8 come from one story and were read back to back. Their responses share drift and topic. If 7 is in training and 8 in test, a model can score well just by knowing that the two belong together. Shuffling the stimuli into folds creates many such pairs. The remedy is to hold out whole groups: a whole story, or a whole run.

Whether this matters is an empirical question for each dataset. Part B tests it instead of assuming it.

There is a second kind. If you try 56 layers and report the best, you have used the test data to choose. The maximum of 56 noisy numbers is high even when nothing is there. Choose the layer on other data, such as other participants.

## Two reference points: the ceiling and the null

The **noise ceiling** estimates the best score any model could reach given the noise in `Y`, usually from how well people, or repeated measurements, agree. A score of 0.38 against a ceiling of 0.56 means something quite different from 0.38 out of 1. A ceiling is itself an estimate, and a shaky one with few people. It also counts anything the people share, including the order in which they saw the stimuli.

The **null distribution** shows what chance looks like. Shuffle which response goes with which stimulus, run the *whole* analysis again, including any choice of layer, and repeat a few hundred times. If the real score is not clearly above those, there is nothing to explain. What you keep fixed while shuffling defines the question: shuffling only within runs keeps every difference between runs, so it asks about individual stimuli.

## Why baselines matter

Language-model activations contain nearly everything about a text: its length, its punctuation, its topic. If brain activity rises with length, activations will predict it, and so would counting words. So ask three questions of any score:

- **Is the model needed?** Compare it with simple descriptors such as length or type of task.
- **Is the training needed?** Compare it with the same model with random weights, an **untrained** model.
- **Does it add anything?** Remove what the descriptors predict, and score the activations on the rest.

## What a good score shows, and does not

It shows that information in the activations is linearly related to the brain response, for these stimuli and these people. It does *not* show that the model computes the way the brain does. Two systems that both notice sentence length will align. Nor does a higher score in one region mean that the region is special, unless you compare it with other regions directly.

## Where this is disputed

In 2026 Hadidi and colleagues re-analysed three widely used language datasets. With shuffled splits, a model that only knew which stimuli were neighbours explained most of what GPT2-XL did. Position and word rate then accounted for everything an untrained GPT2-XL predicted. They also say that many studies avoid these problems. Part A uses a dataset built to avoid some of them, and Part B asks the same questions of a reasoning study.

## Readings

1. **Start here:** Mark Stokes, [What does fMRI measure?](https://www.nature.com/scitable/blog/brain-metrics/what_does_fmri_measure/) A short, clear blog post.
2. **The method:** Dupré la Tour et al. (2025), [The Voxelwise Encoding Model framework](https://pmc.ncbi.nlm.nih.gov/articles/PMC12319962/). A tutorial paper; read up to the first example.
3. **The critique:** Hadidi et al. (2026), [Spurious alignment between large language models and brains can emerge from non-robust methods and overlooked confounds](https://pmc.ncbi.nlm.nih.gov/articles/PMC13324000/). Read the abstract, then look at Figures 1 and 6.

The two studies we re-analyse: [Tuckute et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC10120732/) for Part A and [Xiao et al. 2026](https://arxiv.org/abs/2606.11893) for Part B.
