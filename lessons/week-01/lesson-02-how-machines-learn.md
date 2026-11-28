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


## Deep dive: understanding the gradients `dw` and `db`

In the Python trainer, these lines calculate the gradients for the model's two parameters:

```python
dw = (2 / n) * sum(e * x for e, x in zip(errors, areas))
db = (2 / n) * sum(errors)
```

- `dw` is the gradient of the loss with respect to the weight `w`.
- `db` is the gradient of the loss with respect to the bias `b`.
- A gradient indicates how the loss changes as a parameter changes. The gradients are calculated here; the following update lines actually change the parameters.

### Why are the formulas different?

The weight controls how strongly the input area affects the prediction, so each error is multiplied by its corresponding area (`e * x`). Bias shifts every prediction by the same amount, so its gradient uses the errors alone, without multiplying by the inputs.

### Step-by-step Python interpretation

```python
# Pair each error with its corresponding area, multiply them, and add the results
dw_total = sum(e * x for e, x in zip(errors, areas))

# Add all errors together
db_total = sum(errors)

# Average the gradient contributions and account for the derivative of squared error
dw = (2 / n) * dw_total
db = (2 / n) * db_total
```

The compact expression `sum(e * x for e, x in zip(errors, areas))` is similar to this longer version:

```python
dw_total = 0
for e, x in zip(errors, areas):
    dw_total = dw_total + (e * x)
```

### Numerical example: first training step

Starting values: `w = 20`, `b = 5`. Training data:

| Area (x) | Actual price (y) | Prediction (20x + 5) | Error (prediction − actual) |
|---:|---:|---:|---:|
| 0.5 | 25 | 15 | -10 |
| 0.8 | 40 | 21 | -19 |
| 1.0 | 50 | 25 | -25 |
| 1.2 | 60 | 29 | -31 |

Therefore, `errors = [-10, -19, -25, -31]`. Pair each error with its area:

| Error (e) | Area (x) | e × x |
|---:|---:|---:|
| -10 | 0.5 | -5 |
| -19 | 0.8 | -15.2 |
| -25 | 1.0 | -25 |
| -31 | 1.2 | -37.2 |
| **Sum** | | **-82.4** |

There are `n = 4` samples, so:

\[
dw = \frac{2}{4}(-82.4) = -41.2
\]

For the bias gradient, add errors without area multiplication:

\[
\sum e = -10 - 19 - 25 - 31 = -85
\]

\[
db = \frac{2}{4}(-85) = -42.5
\]

Both gradients are negative. The update rule subtracts the gradient times the learning rate, so with learning rate `0.1` this first update increases both parameters:

```python
w = 20 - (0.1 * -41.2)  # 24.12
b = 5 - (0.1 * -42.5)   # 9.25
```

This moves predictions upward, which is sensible because the starting model underpredicted all four prices. This is the calculation for the **first update only**; subsequent epochs recalculate errors and gradients using the newly updated parameters.

### Where does the factor `2 / n` come from?

We use Mean Squared Error (MSE):

\[
L = \frac{1}{n}\sum_{i=1}^{n}(\hat y_i-y_i)^2
\]

- Dividing by `n` averages the contributions over the training examples.
- The factor `2` comes from differentiating the squared error: the derivative of `e²` is `2e`.

For this model, the resulting gradients are:

\[
 dw = \frac{2}{n}\sum_{i=1}^{n}e_i x_i \qquad db = \frac{2}{n}\sum_{i=1}^{n}e_i
\]

No need to memorize the calculus yet. Remember the intuition: **weight's gradient uses error × input because weight controls the input's influence; bias's gradient uses error alone because bias adds a constant to every prediction.**

### Python syntax notes from this explanation

- `zip(errors, areas)`: pairs items by position.
- `for e, x in ...`: unpacks each pair into variables `e` and `x`.
- `e * x`: multiplies that pair.
- `sum(...)`: adds the generated values.
- `(2 / n) * ...`: scales the sum by 2 and divides by the number of samples.
- `sum(e * x for ...)`: a generator expression inside `sum`; a compact way to calculate a total without first building another list.
