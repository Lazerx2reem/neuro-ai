# Results

These figures come from the reference solution. The comparison with published work is by eye: the model reproduces the *pattern* in the data. It was not fitted to any recordings, and its time steps and error units do not correspond to seconds or spikes.

## Part 1: the error moves from the reward to the cue

### Three trials

![Prediction error before learning, after learning, and when the reward is omitted](figures/01_three_trials.png)

Before learning, the error is +1 at the reward and zero elsewhere. After 300 trials it is +1 at the cue and zero at the reward. If the reward is then left out, the error is −1 at the step where it was expected.

**Compared with the published pattern:** the signs and timing match the three panels of Figure 1 in Schultz, Dayan & Montague (1997). The set-ups differ slightly. Their top panel shows a reward with no cue at all, while ours shows a cue that has not been learned yet. Their missing reward came from a mistake by the monkey, while ours is simply removed.

**What the model gets wrong or leaves out:**
- The dip is exactly as large as the burst. A real neuron cannot fire fewer than zero spikes, so how far it can dip is limited by its baseline rate.
- Each error lasts one tidy step, and there is no noise. Real responses are spread over time and vary from trial to trial.
- With no discounting, the cue response is as large as the reward response however long the delay. Schultz (2016) reports that dopamine responses shrink as the delay to reward grows. Setting `gamma` below 1 gives the model that property.

### The error across trials

![Heat map of prediction error by trial and time step](figures/02_error_heatmap.png)

Trials run down the page and time runs across. The error starts at the reward (step 15), drifts back through the delay, and collects at the cue (step 5). On the way it is spread thinly over several steps: on trial 50 it is about 0.01 at the reward, about 0.02 at the cue, and at most about 0.18 at any step between. The colour scale is stretched so that these small values can be seen.

**Compared with the published pattern:** the simulation in Figure 3 of the 1997 paper behaves the same way, including that the reward stops being surprising well before the cue response is complete. That figure is also a model, so agreeing with it says nothing about neurons.

**What the model gets wrong or leaves out:** whether real dopamine signals drift like this is disputed. Amo et al. (2022) reported a gradual shift in mice, and Jeong et al. (2022) did not find one. The drift also depends on modelling choices: with eligibility traces (exercise 5 in the README) it can shrink or vanish.

## Part 2: optimistic and pessimistic units

Each trial delivers one of seven reward sizes (0.1, 0.3, 1.2, 2.5, 5, 10 or 20 µL), chosen with equal probability. These are the sizes used in the mouse task that Dabney et al. (2020) analysed. Nine units see the same rewards. They differ only in how they split their learning rate between positive and negative errors.

### Where the units settle

![Three units learning, and the settled value of all nine units](figures/03_population_learning.png)

The balanced unit settles at 5.5 µL, close to the mean reward of 5.6 µL. The most pessimistic unit settles at 1.7 µL and the most optimistic at 13.2 µL. The values keep jittering because the learning rate is constant, so "settled" means the average over the second half of training.

**Compared with the published pattern:** Dabney et al. found that neurons which scaled positive errors more steeply, relative to negative ones, tended to have higher reversal points. The right-hand panel shows the same direction.

**What the model gets wrong or leaves out:** in the model this relationship is exact and built in, because the learning rates cause the settled values. In the recordings it is a correlation across 40 neurons, and the authors leave open which biological mechanism produces it.

### Where each unit's error changes sign

![Sign of each unit's error for each reward size](figures/04_reversal_points.png)

Red triangles mark rewards that disappoint a unit, blue triangles mark rewards that please it, and the black bar is its settled value, where its error is zero. That crossing point is different for every unit. A 5 µL reward pleases the four most pessimistic units and disappoints the other five.

**Compared with the published pattern:** real neurons also disagreed about 5 µL. Of 40 cells, 13 responded significantly above baseline and 10 significantly below.

**What the model gets wrong or leaves out:**
- We chose nine evenly spaced levels of optimism. The spread is therefore an assumption we put in, not something the model discovered.
- Some recorded cells reversed between the two smallest rewards. None of our units do. In this model that would take an optimism below about 0.005.
- There is no cue and no time here, only a one-step prediction, and reward is measured in raw volume, not in how much an animal values it.

## Bottom line

A few lines of TD learning are enough to produce the three classic patterns, and splitting the learning rate is enough to produce diverse reversal points. That shows the account is *sufficient* to explain these patterns. It does not show that the brain works this way, because other models can produce similar patterns.
