# Lesson 02 — How Machines Actually Learn

**Status:** Completed  
**Week:** 01

## Learning goals
- Understand how training examples help a model learn.
- Distinguish features/inputs, target, and learned parameters.
- Understand predictions, error, loss, and optimization.
- Build intuition for gradient descent, learning rate, and epochs.
- Implement a tiny linear model trainer in Python.

## Example: house-price prediction
We used sample data where area (in thousands of square feet) is the input and house price (₹ lakh) is the target:

| Area | Price |
|---:|---:|
| 0.5 | 25 |
| 0.8 | 40 |
| 1.0 | 50 |
| 1.2 | 60 |

The input feature is area; the target is price.

## Linear model
\[
\hat y = wx + b
\]

- \(x\): input feature
- \(\hat y\): model prediction
- \(w\): weight (controls slope)
- \(b\): bias (shifts the line vertically)

The model starts with initial parameter values and makes predictions. Training attempts to improve those parameter values.

## Error and loss
For one example, squared error is:

\[
L=(y-\hat y)^2
\]

Example: actual 25, predicted 35 → squared error = 100.

Loss is a numerical measure of how far predictions are from the targets. During training, an optimizer uses gradients to adjust parameters in an attempt to reduce the loss.

## Gradient descent intuition
Imagine the loss as a landscape:
- Current location: current parameter values
- Height: loss
- Gradient: direction/rate of steepest increase
- Moving against the gradient: a step toward reducing loss

Parameter update (weight):

\[
w_{new}=w_{old}-\alpha\frac{\partial L}{\partial w}
\]

The bias is updated similarly. The weight changes the line's slope; the bias shifts it.

## Learning rate
The learning rate (\(\alpha\)) controls update step size.
- Too small: training may progress very slowly.
- Too large: updates may overshoot, oscillate, or diverge.
- A larger learning rate is **not automatically better**; the value must suit the problem and scaling.

## Epochs
An epoch is one pass through the training dataset. More epochs mean more opportunities to update parameters, but more epochs are not always better (future lesson: overfitting).

## Python practice
A small trainer is included in [the revision code file](lesson-02-linear-regression-revision.py). It uses only standard Python, not an ML library.

Syntax practiced:
- Lists and variables
- `for` loops
- `zip()` to pair corresponding items from two lists
- Tuple unpacking (e.g. `x, y`)
- List comprehensions
- `sum()`, `len()`, and `append()`
- Basic arithmetic and assignment

## What the learner reasoned correctly
- If the prediction is below the target, the model has underpredicted for that example.
- The optimizer adjusts learned parameters rather than changing the input feature.
- Weight and bias both need updates: weight changes slope; bias shifts the line.
- A small learning rate can be slow; a large one can overshoot and may behave unstably.

## Revision checklist
- [ ] Explain feature vs target.
- [ ] Explain weight vs bias.
- [ ] Explain prediction vs error vs loss.
- [ ] Explain what gradient descent does without using equations.
- [ ] Explain why learning rate matters.
- [ ] Explain what an epoch means.

## Key takeaway
Training is an iterative process: make predictions, measure loss, calculate gradients, update parameters, repeat. The model learns by adjusting its parameters—not by manually changing the training examples.
