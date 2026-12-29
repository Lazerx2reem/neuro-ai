# Primer: dopamine as a prediction error

Read this before opening the code. It assumes Python and basic probability, and no neuroscience.

## What dopamine neurons are

A **neuron** is a brain cell that signals by sending brief electrical pulses called **spikes**. Its **firing rate** is how many spikes it sends per second, and its **baseline** is the rate when nothing special is happening.

**Dopamine** is a chemical that some neurons release to influence others. The neurons in this project sit in the **midbrain**, roughly behind the mouth and between the ears, in two areas called the **ventral tegmental area** (VTA) and the **substantia nigra**. Their output fibres reach, among other places, the **striatum** and **frontal cortex**, areas involved in motivation and goal-directed behaviour.

## What the recordings showed

Wolfram Schultz and colleagues recorded single dopamine neurons in awake monkeys. A light (the **cue**) came on, the monkey touched a lever, and a drop of juice (the **reward**) followed. Three patterns stood out:

1. **Before learning**, the neurons fired a short burst just after the juice.
2. **After learning**, they fired at the light, and no longer responded to the juice.
3. **When the juice failed to come after learning**, firing dropped below baseline at the moment the juice should have arrived.

The third pattern is the striking one: nothing happened in the outside world at that moment, yet the neurons responded to the absence.

## What a prediction error is

A **reward prediction error** is the reward you got minus the reward you expected. It is positive when things go better than expected, zero when they go as expected, and negative when they go worse. All three patterns fit that description. In 1997 Schultz, Peter Dayan and Read Montague argued that the neurons behave like the error signal in an existing learning algorithm.

## How TD learning works

**Temporal-difference (TD) learning** learns to predict future reward at every moment, not just once per trial. The prediction is called the **value**, `V`. You need not wait for the final outcome to learn: if your prediction changes from one moment to the next, the earlier one must have been off, and you can correct it straight away.

### The update, symbol by symbol

```
δ(t) = r(t) + γ · V(t) − V(t−1)
w ← w + α · δ(t) · x(t−1)
```

- `t` is the current time step within the trial.
- `r(t)` is the reward received on arriving at step `t`.
- `V(t)` is the reward still expected after step `t`. `V(t−1)` is what was expected one step ago.
- `γ` (gamma), between 0 and 1, is the **discount factor**. Below 1, it makes distant rewards count for less. Here it is 1.
- `δ(t)` (delta) is the **TD error**: what you now know, minus what you predicted.
- `x(t−1)` is a list of numbers describing the previous moment: the **state**.
- `w` is a list of **weights**, one per entry in `x`. The value is their weighted sum, `V = w · x`.
- `α` (alpha) is the **learning rate**, the fraction of the error corrected each time.

The 1997 paper numbers the time steps slightly differently, writing `r(t) + γV(t+1) − V(t)`. The idea is the same. We label each error with the step at which it is felt, so it lines up with the plots.

### Representing time

To expect juice *ten steps* after a light, the model must know how long ago the light came on. The simplest scheme gives every delay its own on/off entry: one for "cue now", one for "cue one step ago", and so on. This is called a **tapped delay line**, or **complete serial compound**. Exactly one entry is on at a time, so each delay learns its own value.

On the first trial, only the reward is a surprise, so only the state just before it learns. On the next trial that state already predicts some reward, so arriving there is a small surprise, and the state before *it* learns. Trial by trial, the prediction works its way back to the cue. It stops there because nothing announces the cue.

## How the model maps onto the experiment

| Experiment | Model |
|---|---|
| Light comes on | The delay line starts |
| Drop of juice | `r(t) = 1` at one step |
| Firing above baseline | `δ > 0` |
| Baseline firing | `δ = 0` |
| Firing below baseline | `δ < 0` |

## From one prediction to many

In this basic model all dopamine neurons carry the same error. In 2020, Will Dabney and colleagues tested another idea, **distributional reinforcement learning**: each unit weighs good and bad surprises differently. A unit that learns more from good surprises settles on an optimistic prediction, and one that learns more from bad surprises settles on a pessimistic one. Together they describe the range of possible rewards, not just the average. In recordings from mice, dopamine neurons did differ in the reward size at which their response flipped from below to above baseline (the **reversal point**). Part 2 builds a small version of this.

## Where the account is disputed or incomplete

The delay line is a convenience: the 1997 authors wrote that virtually nothing was known about how the brain represents a stimulus over time. It also makes a wrong prediction. If a reward comes early, the model still dips at the usual time, but in one study 6 of 8 neurons did not (Hollerman & Schultz, 1998). The gradual backward movement is debated too. Amo and colleagues (2022) reported it in mice, noting that earlier studies had failed to find it. The same year, Jeong and colleagues reported not finding it, and argued that dopamine release in one target area signals which events *cause* reward, not a prediction error. Treat the TD account as a very useful model under active challenge, not as settled fact.

## Readings

1. **Start here:** Schultz (2016), [Dopamine reward prediction error coding](https://pmc.ncbi.nlm.nih.gov/articles/PMC4826767/). A readable review that opens with a vending machine.
2. **The classic:** Schultz, Dayan & Montague (1997), [A neural substrate of prediction and reward](https://www.gatsby.ucl.ac.uk/~dayan/papers/sdm97.html). Abstract page with a PDF link. Look at Figures 1 and 3 first.
3. **For Part 2:** Dabney et al. (2020), [A distributional code for value in dopamine-based reinforcement learning](https://pmc.ncbi.nlm.nih.gov/articles/PMC7476215/). Read up to Figure 2, then look at Figure 4.

Sources for the disputes: [Hollerman & Schultz 1998](https://www.pdn.cam.ac.uk/system/files/documents/1998-hollerman-natneurosci.pdf), [Amo et al. 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9624460/), [Jeong et al. 2022](https://escholarship.org/content/qt5x2455q3/qt5x2455q3.pdf).
