# Primer: reading a learner's mind from its choices

Read this before opening the code. It assumes Python, basic probability and project 1.

## The bandit task

"One-armed bandit" is an old name for a slot machine. In a **bandit task** you choose between machines that pay out with fixed chances you are not told. You find out only by playing, and you only see the result of the machine you played.

Our data come from Lefebvre and colleagues (2017). People met four pairs of options, 24 times each, in mixed order. Each play won €0.50 or nothing. In two pairs one option paid 75% of the time and the other 25%. In the other two pairs both options were equal, at 25% or at 75%. People saw abstract symbols. The Psych-101 dataset later retold the experiment as text, with four "casinos" and lettered slot machines, and that text is what we give the language model.

## From choices to a cognitive model

A **cognitive model** is a small program that makes choices the way we suspect a mind does, with a few adjustable numbers called **parameters**. Ours is project 1 with a decision added. For each machine it keeps a value `Q`, the expected payout, and updates it from the prediction error:

```
δ = r − Q
Q ← Q + α · δ
```

- `r` is 1 for a win and 0 for no win.
- `α` is the **learning rate**. The **two-rate model** has one for good surprises and one for bad ones, like the optimistic and pessimistic units in project 1.

### The softmax rule

Values are not yet choices. The **softmax rule** turns them into probabilities:

```
P(first) = 1 / (1 + exp(−β · (Q_first − Q_second)))
```

`β` is the **inverse temperature**. At 0 the values are ignored and every choice is a coin flip. When it is large, the better-looking machine is chosen almost every time. It is the output layer of logistic regression, and `β` is a language model's temperature setting turned upside down.

One of our models adds **stickiness** (also called **perseveration**): a bonus for the machine chosen last time in that casino, whatever it paid.

The other two models are simple. **Side bias** ignores all feedback and picks the first-listed machine with a fixed probability. **Win-stay/lose-shift** remembers only the last outcome.

## The likelihood: scoring a model on real choices

Suppose you guess `α = 0.3` and `β = 5`. Walk through a person's 96 trials. Before each one, ask the model how probable their actual choice was. Then let the model learn from what the person did and saw. The product of the 96 probabilities is the **likelihood**. Since a product of many small numbers is awkward, we add up `−log(probability)` instead and call it the **negative log-likelihood**. Lower is better, and pure guessing scores `96 · log 2 ≈ 66.5`.

**Fitting** means searching for the parameters with the lowest score. It is the same as training a classifier with cross-entropy loss.

## Why test the method on fake data first

A search always returns *some* numbers. Before believing them, ask whether the method could have found the right ones.

- **Parameter recovery:** simulate agents whose parameters you chose, fit them, and compare. If the fitted values don't follow the true ones, the values fitted to people mean little.
- **Model recovery:** simulate from each model, fit all of them, and see whether the right one wins. The table of results is a **confusion matrix**, as in classification.

This matters here because two of our models are easily confused. Someone who learns little from bad surprises keeps playing the same machine after a loss. So does someone who is just sticky. Katahira (2018) analysed this problem, and later work showed that it runs both ways. The conclusion of the 2017 paper, that people learn more from good news than from bad, depends on telling the two apart.

## What BIC does

A model with more parameters always fits at least as well. The **Bayesian information criterion** (BIC) charges for that:

```
BIC = 2 · (negative log-likelihood) + (number of parameters) · log(number of trials)
```

Lower is better. With 96 trials, each extra parameter must improve the negative log-likelihood by about 2.3 to pay for itself. BIC picks the best of the models you offered. It cannot tell you that all of them are wrong. For that, simulate from the fitted model and check whether its behaviour looks like the real thing.

## Giving the experiment to a language model

A language model predicts the next piece of text. We give it the instructions and the trials so far, take its next letter as a choice, let our own code draw the outcome, add that line to the text, and repeat. The network's weights never change. Any learning happens through what it reads in the prompt, which is called **in-context learning**.

**What this can tell you:** how this model, with this prompt and these sampling settings, behaves on this task, described in the same terms as people.

**What it cannot tell you:**

- **That it has a learning rate.** A fitted `α` is a summary of behaviour. A good fit does not mean that anything inside computes prediction errors. The same goes for people.
- **How "LLMs" behave.** Forty-four runs are 44 repeats of one subject, not 44 subjects. They show how much its behaviour varies from run to run. They say nothing about other models, and a significance test that treats them like 44 people would be misleading.
- **That the behaviour belongs to the model and not the prompt.** Changing the wording can change the result, so we test two prompt formats and the order in which the machines are listed.
- **That the task is new to it.** Bandit tasks are standard in textbooks and papers. The model may have read about them, and perhaps even this text, during training.

## Readings

1. **Start here:** Wilson & Collins (2019), [Ten simple rules for the computational modeling of behavioral data](https://pmc.ncbi.nlm.nih.gov/articles/PMC6879303/). This project follows its order of work, and its examples are bandit tasks. Read up to the section on model comparison first.
2. **The experiment:** Lefebvre et al. (2017), [Behavioural and neural characterization of optimistic reinforcement learning](https://www.mrcbndu.ox.ac.uk/sites/default/files/LefebvreNHB2017.pdf). Read the introduction and the behavioural results. You can skip the brain imaging.
3. **The complication:** Sugawara & Katahira (2021), [Dissociation between asymmetric value updating and perseverance in human reinforcement learning](https://pmc.ncbi.nlm.nih.gov/articles/PMC7878894/). Read the introduction, then look at the simulations.

For language models as subjects, see the abstract of Binz & Schulz, [Using cognitive psychology to understand GPT-3](https://arxiv.org/abs/2206.14576): it did better than people on a bandit task, yet small changes to other tasks led it "vastly astray".
