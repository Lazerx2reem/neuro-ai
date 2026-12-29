# Study guide: the on-ramp

About two weeks at 8–10 hours a week. The aim is enough vocabulary and method to start the projects, not full coverage. Project 1 can start in week 1 alongside the reading.

As you go, add terms to [`glossary.md`](glossary.md) in your own words, and write one short note per topic in this folder (`01-neurons-and-recordings.md`, and so on). Writing the note is the test of whether the idea stuck.

## Week 1: what the brain measures, and what a model is

| Do | Where | Time |
|---|---|---|
| The opening weeks: neurons, spikes, why this matters for ML | [Neuroscience for Machine Learners](https://neuro4ml.github.io/) | 3 h |
| Intro videos: human psychophysics, spiking activity, fMRI, neurotransmitters | [Neuromatch Computational Neuroscience](https://compneuro.neuromatch.io/tutorials/intro.html) | 2 h |
| "Model Types" day: what, how and why models | Neuromatch, same course | 2 h |
| Start [Project 1](../projects/01-td-dopamine/): read its primer | This repo | 1–2 h |

**You should be able to answer:**
- What does a spike train record, and what does fMRI record instead? Which is faster, and which covers more of the brain?
- What is the difference between a model that describes data, one that explains a mechanism, and one that explains why the system is built that way?

## Week 2: learning from reward, and fitting models to behaviour

| Do | Where | Time |
|---|---|---|
| "Model Fitting" day: least squares, maximum likelihood, model comparison. Skim what you already know from ML. | Neuromatch | 2 h |
| "Reinforcement Learning" day, tutorials 1–4 | Neuromatch | 3 h |
| Chapter 6 (temporal-difference learning) and chapter 15 (neuroscience) | [Sutton & Barto, 2nd edition](http://incompleteideas.net/book/the-book-2nd.html) (free PDF) | 3 h |
| The method paper every later project relies on | [Wilson & Collins 2019, "Ten simple rules for the computational modeling of behavioral data"](https://elifesciences.org/articles/49547) | 2 h |
| Finish Project 1 | This repo | 2–3 h |

**You should be able to answer:**
- What is a reward prediction error, and why would a learning system want one?
- What is the difference between model-free and model-based control?
- What is parameter recovery, and why do it before fitting real data?
- Why is "the model fits well" weaker evidence than "this model fits better than the alternatives, and I can tell them apart on simulated data"?

## Skip for now

Biological neuron models (Hodgkin–Huxley and friends), generalised linear models for spikes, network causality, Kalman filters. They matter, but not for the first four projects.

## Read first when you reach each project

| Project | One paper to read first |
|---|---|
| 2: Bandit, humans vs LLM | [Binz et al. 2025, "A foundation model to predict and capture human cognition"](https://www.nature.com/articles/s41586-025-09215-4) |
| 3: Brain encoding | [Schrimpf et al. 2021, "The neural architecture of language"](https://www.pnas.org/doi/10.1073/pnas.2105646118), then a critique of the method |
| 4: AI and learning | [Bastani et al. 2025, "Generative AI without guardrails can harm learning"](https://www.pnas.org/doi/10.1073/pnas.2422633122) |
