# Glossary

Starter definitions, one or two sentences each. Rewrite them in your own words as you learn, and add terms as they come up.

## Learning and decisions

- **Reward prediction error (RPE):** the gap between the reward you got and the reward you expected. Positive when things go better than expected, negative when worse.
- **Temporal-difference (TD) learning:** a way to learn how much future reward to expect from each moment, by nudging each estimate toward the reward received plus the next moment's estimate.
- **Dopamine:** a chemical released by a small group of midbrain neurons. Their brief bursts and pauses look a lot like a reward prediction error.
- **Value:** the total future reward expected from a state or action.
- **Learning rate:** how far one surprise moves an estimate. High means fast and jumpy; low means slow and stable.
- **Explore–exploit trade-off:** choosing between the option that looks best now and an uncertain one that might be better.
- **Bandit task:** a repeated choice between options with unknown pay-offs; the simplest test of learning from reward.
- **Softmax / inverse temperature:** a rule that turns values into choice probabilities. A high inverse temperature means almost always picking the best option; a low one means near-random choice.
- **Perseveration (stickiness):** repeating the last choice regardless of how it turned out.
- **Model-free control:** repeating what paid off before, with no map of how the task works. Cheap but inflexible.
- **Model-based control:** planning with an internal map of the task. Flexible but costly.
- **Two-step task:** a choice task built so that model-free and model-based learners behave differently after a rare event.
- **Evidence accumulation (drift-diffusion):** a model in which noisy evidence builds up until it hits a threshold, which explains both which choice is made and how long it takes.
- **Metacognition:** knowing how good your own judgement is; measured by how well confidence tracks being right.

## Fitting models to behaviour

- **Cognitive model:** a small program with a few parameters that turns a history of events into choice probabilities.
- **Likelihood:** how probable the observed choices are under a model with given parameters. Fitting means finding the parameters that maximise it.
- **Parameter recovery:** simulate data from known parameters, fit it, and check you get those parameters back. If you cannot, fits to real data mean little.
- **Model comparison (AIC, BIC):** scores that reward fit and penalise extra parameters, used to choose between models.
- **Model recovery:** simulate data from each candidate model and check that comparison picks the right one.

## Measuring brains

- **Spike:** a brief electrical pulse from one neuron; the basic unit of neural signalling.
- **fMRI:** measures blood-oxygen changes across the whole brain. Good spatial detail (millimetres), slow (the signal lags neural activity by several seconds).
- **EEG / MEG:** sensors outside the head that pick up electrical or magnetic activity. Fast (milliseconds), spatially blurry.
- **ECoG:** electrodes placed on the brain surface in surgical patients. Fast and precise, but only where the electrodes sit.
- **Voxel:** one 3-D pixel of an fMRI image, covering many thousands of neurons.

## Comparing models to brains

- **Encoding model:** predict brain activity from a model's internal activations (usually by regression), scored on held-out data.
- **Representational similarity analysis (RSA):** compare two systems by asking whether they treat the same pairs of stimuli as similar.
- **Noise ceiling:** the best score any model could reach given how noisy the recordings are.
- **Nuisance baseline:** simple features (word count, position, timing) that might explain a score without any interesting shared computation.
- **Data leakage through shuffled splits:** neighbouring time points in brain data are correlated, so random train/test splits can inflate scores. Splitting by whole runs avoids this.

## People using AI

- **Cognitive offloading:** using something external to reduce mental work.
- **Performance vs learning:** doing better with help does not mean you learned anything; learning is measured later, without the help.
- **Over-reliance (automation bias):** accepting advice even when it is wrong.
- **Appropriate reliance:** following good advice and rejecting bad advice.
- **Cognitive forcing function:** an interface design that makes a person think before they see or accept an answer.
