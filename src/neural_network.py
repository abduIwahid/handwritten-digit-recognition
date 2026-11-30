"""
Neural network built completely from scratch with NumPy.

Architecture: 784 -> 128 (ReLU) -> 64 (ReLU) -> 10 (softmax)
Loss: cross-entropy. Optimiser: mini-batch stochastic gradient descent.
No ML frameworks are used anywhere in this file - every operation,
including backpropagation, is implemented by hand.

Author: Abdul Wahid (FA24-BAI-024) - PAI (AIC270) project
"""

import numpy as np


def relu(z):
    return np.maximum(0, z)


def relu_derivative(z):
    return (z > 0).astype(float)


def softmax(z):
    # subtract the max first so exp() never overflows
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


class NeuralNetwork:
    def __init__(self, layer_sizes=(784, 128, 64, 10), seed=42):
        rng = np.random.default_rng(seed)
        self.weights = []
        self.biases = []
        for fan_in, fan_out in zip(layer_sizes[:-1], layer_sizes[1:]):
            # He initialisation: keeps signal variance stable through ReLU layers
            w = rng.normal(0, np.sqrt(2.0 / fan_in), size=(fan_in, fan_out))
            b = np.zeros(fan_out)
            self.weights.append(w)
            self.biases.append(b)

    def forward(self, x):
        """Run a forward pass. Returns (probabilities, cache for backprop)."""
        activations = [x]
        pre_activations = []
        a = x
        last = len(self.weights) - 1
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = a @ w + b
            pre_activations.append(z)
            a = softmax(z) if i == last else relu(z)
            activations.append(a)
        return a, (activations, pre_activations)

    def predict(self, x):
        probs, _ = self.forward(x)
        return np.argmax(probs, axis=1)

    def loss(self, probs, y_onehot):
        eps = 1e-12
        return -np.mean(np.sum(y_onehot * np.log(probs + eps), axis=1))

    def backward(self, cache, y_onehot):
        """Hand-written backpropagation using the chain rule."""
        activations, pre_activations = cache
        n = y_onehot.shape[0]
        grads_w = [None] * len(self.weights)
        grads_b = [None] * len(self.biases)

        # output layer: softmax + cross-entropy gives the simple (p - y) gradient
        delta = (activations[-1] - y_onehot) / n
        for i in reversed(range(len(self.weights))):
            grads_w[i] = activations[i].T @ delta
            grads_b[i] = np.sum(delta, axis=0)
            if i > 0:
                delta = (delta @ self.weights[i].T) * relu_derivative(pre_activations[i - 1])
        return grads_w, grads_b

    def train(self, x_train, y_train, x_val, y_val, epochs=12, batch_size=32,
              lr=0.1, lr_decay=0.9, seed=1, verbose=True):
        rng = np.random.default_rng(seed)
        y_train_oh = np.eye(self.weights[-1].shape[1])[y_train]
        y_val_oh = np.eye(self.weights[-1].shape[1])[y_val]
        history = {"loss": [], "train_acc": [], "val_acc": []}
        n = x_train.shape[0]

        for epoch in range(epochs):
            order = rng.permutation(n)
            xs, ys = x_train[order], y_train_oh[order]
            for start in range(0, n, batch_size):
                xb = xs[start:start + batch_size]
                yb = ys[start:start + batch_size]
                _, cache = self.forward(xb)
                gw, gb = self.backward(cache, yb)
                for i in range(len(self.weights)):
                    self.weights[i] -= lr * gw[i]
                    self.biases[i] -= lr * gb[i]
            lr *= lr_decay

            probs, _ = self.forward(x_train)
            train_loss = self.loss(probs, y_train_oh)
            train_acc = np.mean(np.argmax(probs, axis=1) == y_train)
            val_probs, _ = self.forward(x_val)
            val_acc = np.mean(np.argmax(val_probs, axis=1) == y_val)
            history["loss"].append(float(train_loss))
            history["train_acc"].append(float(train_acc))
            history["val_acc"].append(float(val_acc))
            if verbose:
                print(f"epoch {epoch + 1:2d}/{epochs}  loss={train_loss:.4f}  "
                      f"train_acc={train_acc:.4f}  val_acc={val_acc:.4f}")
        return history

    def save(self, path):
        np.savez(path, **{f"W{i}": w for i, w in enumerate(self.weights)},
                 **{f"b{i}": b for i, b in enumerate(self.biases)})

    @classmethod
    def load(cls, path):
        data = np.load(path)
        count = sum(1 for k in data.files if k.startswith("W"))
        net = cls.__new__(cls)
        net.weights = [data[f"W{i}"] for i in range(count)]
        net.biases = [data[f"b{i}"] for i in range(count)]
        return net
