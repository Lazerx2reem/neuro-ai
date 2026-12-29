# Results

These figures come from the reference solution, and the figure command prints most of the numbers quoted here. Unless stated otherwise, a number is a median across sessions, and square brackets hold the middle half of them.

The human data are the 44 people in Psych-101's copy of experiment 1 of Lefebvre et al. (2017). The paper reports 50, and we have not found out why six are missing, so our numbers should be close to the paper's but not equal.

The language model is `qwen2.5:7b` (4-bit version, Ollama 0.40.26). It appears as **runs, not people**: repeats of one subject with fresh letters, odds, visit order and random seed. We report the spread between runs. We do not run significance tests between runs and people, because 44 runs say nothing about other language models.

## Part 1: can the method be trusted?

### Parameter recovery

![True against fitted parameters for the sticky and two-rate models](figures/01_parameter_recovery.png)

Each dot is one simulated agent with known parameters, playing the same 96 trials as a person. A perfect method would put every dot on the line. The rank correlations (r) are:

| Model | Learning rate(s) | Inverse temperature | Stickiness |
|---|---|---|---|
| Q-learning | 0.86 | 0.59 | |
| Q + stickiness | 0.73 | 0.56 | 0.94 |
| Q, two learning rates | 0.66 (good), 0.79 (bad) | 0.71 | |

Stickiness is recovered well, learning rates roughly, and inverse temperature poorly. Many inverse temperatures land on the upper limit of 30, far above the true value.

**Compared with published results:** Wilson & Collins (2019) recommend this check and warn that recovery depends on the task, the number of trials and the parameter range. We have no published recovery figures for this exact design to compare with.

**What this cannot tell us:** recovery assumes the model is right. If people do something none of the models describe, good recovery doesn't help.

### Model recovery

![Confusion matrices for the five models](figures/02_model_recovery.png)

Rows show which model made the choices, columns which one BIC picked. Side bias, win-stay/lose-shift and Q-learning are usually identified. The two richer models are often mistaken for plain Q-learning: with wide parameter ranges, a true two-rate agent is called two-rate only 27% of the time. With parameters copied from the people it is 52%, and for sticky agents 49%.

So a win for a richer model is informative, since the simpler models rarely produce one. A win for plain Q-learning is weak evidence that the extra parameter is absent.

**What this cannot tell us:** BIC rarely confuses the two richer models *with each other*. That sounds like they can be told apart, but figure 06 shows that their parameters mislead even when the winner is right.

## Part 2: people and the language model

The language model played in four conditions, always at temperature 1 so that its answers are drawn from its own probabilities:

| Name in the figures | Prompt | Runs | Invalid replies |
|---|---|---|---|
| LLM, plain text | An unfinished transcript line to complete, in the human format | 44 | 0.5% |
| LLM, chat | The same transcript as a chat message, plus a question | 44 | 6.3% |
| LLM, chat, cut-offs | As chat, with Ollama's default cut-offs (`top_p` 0.9, `top_k` 40), which drop unlikely answers | 22 | 6.8% |
| LLM, chat, shuffled | As chat, but the two machines are listed in random order on every trial | 22 | 3.6% |

In chat, almost all invalid replies were a letter from another casino. Every invalid reply was replaced by a draw from the model's own probabilities for the two letters on offer.

### Learning and switching

![Learning curves and switching after wins and losses](figures/03_behaviour.png)

The top row shows how often the better machine was chosen (mean and middle half). The bottom row shows how often a player changed machine on the next visit.

| | Better machine | Switch after a win | Switch after a loss |
|---|---|---|---|
| People | 0.82 [0.71, 0.90] | 0.11 | 0.32 |
| LLM, plain text | 0.50 [0.44, 0.58] | 0.57 | 0.61 |
| LLM, chat | 0.50 [0.48, 0.50] | 0.00 | 0.02 |
| LLM, chat, cut-offs | 0.50 [0.48, 0.50] | 0.00 | 0.02 |
| LLM, chat, shuffled | 0.59 [0.36, 0.86] | 0.15 | 0.20 |

People learn, and they leave a machine more readily after a loss. The language model does neither clearly in any condition. In plain text it behaves almost like a coin. In chat it almost never moves. With shuffled lists the typical run is slightly above chance, but the runs are spread from well below to well above it, so this is at most a hint of learning.

The dashed lines are agents that copy each session's best model. For people they come close to the real curve, slightly below it, so the models capture most of the learning.

**Compared with published results:** Lefebvre et al. report that people chose correctly on roughly three quarters of trials. Our mean is 78%, in line with that (the table above shows the median, 82%). For the language model, see the preprint comparison below.

**What this cannot tell us:**
- Whether `qwen2.5:7b` *can* learn this task. It did not with these prompts.
- Why the prompt format matters so much. The two formats differ in several ways at once.

### Which model describes each group

![Sessions won by each model and mean BIC differences](figures/04_model_comparison.png)

For people the three learning models share the wins: two rates 14, stickiness 11, plain Q 11, the rest 8. On average the two-rate model is ahead of the sticky one by 1.4 BIC points, which is too close to call.

For plain text and for both chat conditions with a fixed listing order, side bias wins most often. That model ignores every outcome.

**Compared with published results:** the paper compared plain Q-learning with the two-rate model and reports mean BICs of 99.4 and 93.6. Ours are 98.5 and 92.3. In the paper each model was better for 25 of the 50 people, so the split between individuals is not new either.

**What this cannot tell us:** the best of five is not necessarily good. A side-bias win for the language model means that the learning models did not earn their extra parameters. It does not explain where the bias comes from.

### Fitted parameters

![Fitted learning rate, inverse temperature, stickiness and learning-rate gap](figures/05_fitted_parameters.png)

People have a learning rate near 0.16, a stickiness of 0.67 [0.35, 1.11] and a learning-rate gap (good minus bad) of 0.12 [0.03, 0.33]. Inverse temperature hits the upper limit for 39% of them, so its exact value means little.

In plain text the language model has slightly negative stickiness (−0.34): it tends to alternate. In chat its stickiness sits at the upper limit of 10, and its learning-rate gap is often the largest possible. **Read literally, that would be an extremely stubborn, extremely optimistic learner. It is neither.** A model that never learns still gets a learning rate when we fit one, and figure 07 shows what the "stickiness" really is.

**Compared with published results:** the paper's averages are 0.36 for good and 0.22 for bad surprises. Ours are 0.33 and 0.16: the same direction and a similar size.

**What this cannot tell us:** a fitted parameter describes choices. It does not show that a person or a network computes anything like it.

### Do people really learn more from good news?

![What each biased model reports about agents with only the other bias](figures/06_mimicry.png)

Here we simulated agents copied from the people but gave them only one of the two biases, or neither. Then we asked both models about them.

| Group | Learning-rate gap | Above 0 | Stickiness | Above 0 |
|---|---|---|---|---|
| People | 0.12 | 91% | 0.67 | 95% |
| Neither bias | 0.00 | 55% | −0.10 | 39% |
| Only stickiness | 0.04 | 70% | 0.67 | 85% |
| Only two rates | 0.07 | 81% | 0.40 | 76% |

Agents with **only stickiness** still appear to learn more from good news. Agents with **only two rates** still appear sticky. The reason is simple: both biases make you stay after a loss, and that is most of what either model can see.

**Compared with published results:** this is the problem that Katahira (2018) raised and that Sugawara & Katahira (2021) examined with models containing both biases. In our data the people's gap is larger than stickiness alone usually produces, so stickiness does not obviously explain all of it. Exercise 1 fits both at once: the gap shrinks to about 0.04, and most of the stickiness survives.

**What this cannot tell us:** how much of each bias people have. With 96 trials each, this design cannot settle it.

### Same machine, or same place in the list?

![Share of second-listed choices and share of repeated machines](figures/07_listing_order.png)

In chat, the language model chose the *second-listed* machine on 99% of trials in a typical run. In the human format a casino always lists its machines in the same order, so "the second one again" and "the same machine again" look identical. That is why the sticky model reported a stickiness of 10.

The shuffled condition separates the two. If the model followed only the machine, its last choice would be repeated equally often wherever it was listed. It was repeated 98% of the time when listed second and 69% when listed first. If it followed only the position, the 69% would be near zero. So both habits are present: a pull towards the machine it chose before, and a pull towards the second place. The fitted stickiness drops from 10 to 1.44 [1.11, 2.00]. For people the two numbers are 77% and 75%, so position hardly matters to them.

This is the most useful lesson in the project. The fit was good, the parameter was extreme, and its name was misleading. One change to the experiment showed that. No further model fitting would have.

**What this cannot tell us:** where the habits come from. On the very first trial the chat model picks the second machine about half the time, so the position habit seems to build up from the model reading its own earlier choices. We did not test that directly.

## Compared with an earlier preprint

A public repository, [llm-cognitive-subjects](https://github.com/Muzz698/llm-cognitive-subjects), also gave `qwen2.5:7b` two-armed bandits and fitted similar models. It is a preprint, not a reviewed result, so treat it as another data point.

| Only casinos with a better machine | Better machine | Switch | Stickiness |
|---|---|---|---|
| People, preprint | 0.82 | 0.21 | 0.38 |
| People, here | 0.82 | 0.21 | 0.38 |
| `qwen2.5:7b`, preprint | 0.90 | 0.11 | 1.69 |
| `qwen2.5:7b` here, plain text | 0.50 | 0.58 | −0.44 |
| `qwen2.5:7b` here, chat | 0.50 | 0.00 | 10 (the limit) |
| `qwen2.5:7b` here, chat, shuffled | 0.59 | 0.14 | 1.57 |

The human numbers agree, which is a useful check on both analyses. (The stickiness values in this table come from fitting only these two casinos, which the figure command does not do.)

The language-model numbers do not agree: theirs learned and ours did not. **This is not a failed replication, because the tasks differ.** The preprint used its own wording and gave the model one pair of machines at a time, 24 trials in a row. We used the human wording and mixed four casinos over 96 trials, so the model must find the relevant lines among many others. The versions of the software may differ too.

Two points carry over. The preprint's main comparison, stickiness of about 2.2 for the model against 0.4 for people, takes the first number from a different task from the second; on the matched design it is 1.69. And as far as we can tell from its code, it always lists machine F before machine J. A position habit like ours could therefore be counted as stickiness there too. We have not tested whether it is.

## Limits that apply to everything here

- **One model, two prompt formats, one task.** Nothing here is about "LLMs" in general.
- **It may have seen this before.** Bandit tasks, the paper, and possibly the Psych-101 transcripts themselves could be in the model's training data. Our plain-text prompt copies the Psych-101 wording. We cannot check this. Its poor performance suggests it was not reciting good human play, but does not rule out other influences.
- **People and model did not do quite the same thing.** People saw abstract symbols and were paid in euros. The model read a text retelling with letters and points.
- **We looked before we decided.** The shuffled condition was added after seeing the position habit. It is a follow-up check, not a prediction made in advance.

## Bottom line

People learned which machine was better. This language model, given the same task as text, mostly did not, and its behaviour changed completely with the prompt format. The same models can be fitted to both and will always return numbers. Whether the numbers mean what their names say had to be checked: by recovery, by simulation, and by changing the experiment.
