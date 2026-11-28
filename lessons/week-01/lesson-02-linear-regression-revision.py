# Lesson 02 revision: a tiny linear regression model trained with gradient descent.
# Goal: predict house price (₹ lakh) from area (in thousands of sq ft).
# This is plain Python—no ML libraries are required.

# 1) Training examples (input features and target values)
areas = [0.5, 0.8, 1.0, 1.2]
prices = [25, 40, 50, 60]

# 2) Initial guesses for the model's learned parameters
w = 20.0  # weight: slope
b = 5.0   # bias: vertical offset

learning_rate = 0.1
epochs = 10000
n = len(areas)  # number of training examples

# 3) Training loop: each epoch updates the parameters once
for epoch in range(epochs):

    # Calculate prediction error for each example: (prediction - actual)
    errors = [w * x + b - y for x, y in zip(areas, prices)]

    # Calculate gradients (how loss changes with each parameter)
    dw = (2 / n) * sum(e * x for e, x in zip(errors, areas))
    db = (2 / n) * sum(errors)

    # Update parameters in the direction intended to reduce loss
    w = w - learning_rate * dw
    b = b - learning_rate * db

# 4) Evaluate on the training examples (this is NOT a test-set evaluation)
predictions = [w * x + b for x in areas]
mse = sum((p - y) ** 2 for p, y in zip(predictions, prices)) / n

print("Weight:", w)
print("Bias:", b)
print("Predictions:", predictions)
print("MSE:", mse)

# Revision reminders:
# - zip(a, b) pairs items position-by-position.
# - x, y in the for-loop unpack each pair.
# - A list comprehension builds a list from an expression for each item.
# - dw and db are gradient estimates for weight and bias.
# - Learning rate controls the step size; epochs control repeated passes.
# - This is a toy example to understand training mechanics, not a robust
#   real-world house-price model.
