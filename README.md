# Neural Network From Scratch in Go

A single-neuron neural network built from scratch in Go that **learns** the Celsius-to-Fahrenheit conversion formula entirely on its own — no libraries, no frameworks, just math.

We feed the neuron a handful of known temperature pairs (like 0°C → 32°F, 100°C → 212°F), and over thousands of training iterations it figures out the underlying relationship by itself.

---

## The Known Formula

Every physics textbook tells us:

$$F = C \times 1.8 + 32$$

But our neuron doesn't know this. It starts with random-ish numbers and gradually **discovers** that the multiplier should be 1.8 and the offset should be 32.

---

## What Is a Neuron?

A neuron is the simplest building block of a neural network. Ours has two learnable parameters:

- **Weight (`w`)** — a multiplier applied to the input. Think of it as the "slope" of a line. It controls *how much* the input influences the output.
- **Bias (`b`)** — an offset added after the multiplication. Think of it as the "y-intercept". It shifts the output up or down regardless of the input.

The neuron computes:

$$\text{output} = \text{input} \times w + b$$

In our Celsius-to-Fahrenheit problem, we need the neuron to eventually learn `w = 1.8` and `b = 32` (or their normalized equivalents — more on that below).

---

## The Problem With Raw Inputs: Why We Need Normalization

### First Attempt (No Normalization) — Why It Fails

Imagine we feed raw Celsius values directly into the neuron:

$$\text{output} = C \times w + b$$

Our training data includes values like `C = 100` and the expected output `F = 212`. If the weight is even slightly off — say `w = 2.0` instead of `1.8` — the neuron computes:

$$100 \times 2.0 + b = 200 + b$$

The error is huge. When we compute the gradient (more on this later), it involves multiplying the error by the input:

$$\text{weightGradient} = C \times \text{error}$$

With `C = 100` and a large error, this gradient becomes **enormous**. The weight update overshoots wildly. The weight swings from too high to too low, then back again — it never settles. This is called **exploding gradients**, and it makes training impossible (or at least very unstable).

### The Fix: Normalization

Normalization means scaling your inputs to a smaller, more manageable range. We divide every Celsius value by 100:

$$\text{normalizedInput} = \frac{C}{100}$$

So instead of feeding `0, 10, 25, 50, 100` into the neuron, we feed `0.0, 0.1, 0.25, 0.5, 1.0`.

Now the gradients stay small and well-behaved, and the neuron can learn smoothly.

### How Normalization Changes the Learned Values

Without normalization, the neuron needs to learn:

$$F = C \times 1.8 + 32 \quad \Rightarrow \quad w = 1.8, \; b = 32$$

With normalization, we're computing:

$$F = \frac{C}{100} \times w + b$$

For this to still produce the correct answer, we need:

$$\frac{C}{100} \times w + b = C \times 1.8 + 32$$

$$\frac{C \times w}{100} = C \times 1.8 \quad \Rightarrow \quad w = 180$$

So the neuron learns **`w = 180`** and **`b = 32`**. The weight is 100× larger to compensate for the input being 100× smaller. The bias stays the same because it's independent of the input.

You can verify: `(30 / 100) × 180 + 32 = 0.3 × 180 + 32 = 54 + 32 = 86°F` ✓

---

## How the Neuron Learns

### Step 1: Forward Pass (Make a Prediction)

The neuron takes an input, applies its current weight and bias, and produces a prediction:

```
prediction = (celsius / 100) × weight + bias
```

At the start (with `weight = 0.5` and `bias = 0.1`), the predictions are terrible. For example, for 100°C:

```
prediction = (100 / 100) × 0.5 + 0.1 = 0.6
```

The correct answer is 212. We're off by **211.4**. That's the error.

### Step 2: Compute the Error

$$\text{error} = \text{prediction} - \text{actual}$$

For our example: `error = 0.6 - 212 = -211.4`

A negative error means the prediction was too low. A positive error means it was too high.

### Step 3: Compute the Gradient

The **gradient** tells us: *"If I nudge this parameter a tiny bit, how does the error change?"*

More precisely, the gradient is the **partial derivative** of the loss with respect to each parameter. If we define the loss as:

$$L = \frac{1}{2}(\text{prediction} - \text{actual})^2 = \frac{1}{2} \cdot \text{error}^2$$

Then using the chain rule of calculus:

**Weight gradient:**

$$\frac{\partial L}{\partial w} = \text{error} \times \frac{\partial(\text{prediction})}{\partial w} = \text{error} \times \frac{C}{100}$$

This is because `prediction = (C/100) × w + b`, so the derivative of the prediction with respect to `w` is just `C/100`.

**Bias gradient:**

$$\frac{\partial L}{\partial b} = \text{error} \times \frac{\partial(\text{prediction})}{\partial b} = \text{error} \times 1$$

The derivative of `prediction` with respect to `b` is just `1`, because `b` appears as a simple addition.

In the code:

```go
weightGradient := (data.input / 100) * err   // error × normalized input
biasGradient := err * 1.0                      // error × 1
```

#### Intuition Behind the Gradient

- If the error is **negative** (prediction too low), the gradient is negative, and subtracting a negative number **increases** the weight/bias — pushing the prediction higher. Good.
- If the error is **positive** (prediction too high), the gradient is positive, and subtracting it **decreases** the weight/bias — pushing the prediction lower. Also good.
- The weight gradient is scaled by the input value. A larger input means the weight had more influence on the error, so it gets a bigger correction. This makes sense — if the input was 0, changing the weight wouldn't have affected the output at all.

### Step 4: Update Weight and Bias

We adjust the parameters in the **opposite direction** of the gradient to reduce the error:

$$w_{\text{new}} = w_{\text{old}} - \alpha \times \text{weightGradient}$$

$$b_{\text{new}} = b_{\text{old}} - \alpha \times \text{biasGradient}$$

Where $\alpha$ is the **learning rate** (`0.01` in our code). The learning rate controls how big each step is:

- **Too large** → the neuron overshoots and oscillates wildly (never converges)
- **Too small** → the neuron learns extremely slowly (takes forever to converge)
- **Just right** → smooth, steady convergence toward the correct values

In the code:

```go
n.weight = n.weight - (learningRate * weightGradient)
n.bias   = n.bias   - (learningRate * biasGradient)
```

### Step 5: Repeat (Epochs)

One pass through all the training data is called an **epoch**. We train for **5000 epochs**, meaning the neuron sees every data point 5000 times. With each pass, the weight and bias get closer to their ideal values:

| Epoch | Weight | Bias | Deviation |
|-------|--------|------|-----------|
| 0     | 0.5    | 0.1  | Huge      |
| 100   | ~      | ~    | Smaller   |
| 1000  | ~      | ~    | Small     |
| 5000  | ~180   | ~32  | ≈ 0       |

By epoch 5000, the neuron has converged to `weight ≈ 180` and `bias ≈ 32`.

---

## The Journey: From Wrong to Right

Here's what actually happens during training:

1. **Epoch 0** — The neuron starts with `weight = 0.5, bias = 0.1`. It has no idea how to convert temperatures. Its predictions are almost zero for all inputs.

2. **Early epochs** — The errors are massive. The gradients push the weight and bias upward aggressively. The bias climbs fast because every single data point tells it "you're too low, add more". The weight also climbs, but scaled by the (small) normalized inputs.

3. **Middle epochs** — The neuron is in the right ballpark but still off. The errors are smaller now, so the corrections are gentler. The weight and bias are fine-tuning themselves.

4. **Late epochs** — The errors are near zero. The gradients are tiny. The weight has settled around 180 and the bias around 32. The neuron has effectively "discovered" the formula $F = C \times 1.8 + 32$.

5. **Final test** — We ask: *"What is 30°C in Fahrenheit?"* The neuron computes `(30/100) × 180 + 32 = 86°F`. The real answer is `30 × 1.8 + 32 = 86°F`. It nailed it.

---

## Code Structure

```
main.go   — The entire neural network in ~65 lines
go.mod    — Go module definition
```

### Key Types

- **`Neuron`** — Holds a `weight` and `bias`. Has methods for forward pass, prediction, and training.
- **`TrainData`** — A simple struct pairing a Celsius input with its expected Fahrenheit output.

### Key Functions

| Function | Purpose |
|----------|---------|
| `Forward(input)` | Compute `input × weight + bias` |
| `Predict(celsius)` | Normalize the input, then call Forward |
| `Train(data)` | Run one prediction, compute error and gradients, update weight and bias |

---

## Running It

```bash
go run main.go
```

You'll see logs every 100 epochs showing the weight, bias, and deviation. At the end, the neuron predicts the Fahrenheit value for 30°C and prints its final learned weight and bias.

---

## Summary of Key Concepts

| Concept | What It Means |
|---------|--------------|
| **Weight** | A multiplier on the input — the neuron's learned "slope" |
| **Bias** | An additive offset — the neuron's learned "intercept" |
| **Normalization** | Scaling inputs to a small range to keep gradients stable |
| **Error** | `prediction - actual` — how far off the neuron is |
| **Gradient** | The direction and magnitude to adjust a parameter to reduce error |
| **Learning Rate** | How big each adjustment step is (too big = chaos, too small = slow) |
| **Epoch** | One full pass through all training data |
| **Forward Pass** | Computing the output from input, weight, and bias |
| **Training** | Repeatedly adjusting weight and bias to minimize error |
