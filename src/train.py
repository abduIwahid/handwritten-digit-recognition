"""
Train the from-scratch network on MNIST and export the weights.

Outputs:
  src/weights.npz   - weights for the Python model
  demo/weights.json - the same weights for the browser demo
  docs/training_history.json - loss/accuracy per epoch (for the report)

Run:  python3 src/train.py
"""

import json
import os
import urllib.request

import numpy as np

from neural_network import NeuralNetwork

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
MNIST_PATH = os.path.join(ROOT, "data", "mnist.npz")


def load_mnist():
    if not os.path.exists(MNIST_PATH):
        print("Downloading MNIST ...")
        urllib.request.urlretrieve(MNIST_URL, MNIST_PATH)
    d = np.load(MNIST_PATH)
    x_train = d["x_train"].reshape(-1, 784).astype(np.float32) / 255.0
    x_test = d["x_test"].reshape(-1, 784).astype(np.float32) / 255.0
    return x_train, d["y_train"], x_test, d["y_test"]


def main():
    x_train, y_train, x_test, y_test = load_mnist()
    # hold out the last 5,000 training images as a validation set
    x_val, y_val = x_train[-5000:], y_train[-5000:]
    x_fit, y_fit = x_train[:-5000], y_train[:-5000]

    net = NeuralNetwork()
    history = net.train(x_fit, y_fit, x_val, y_val, epochs=12)

    test_acc = np.mean(net.predict(x_test) == y_test)
    print(f"\nFINAL TEST ACCURACY: {test_acc:.4f}")

    net.save(os.path.join(HERE, "weights.npz"))
    weights_json = {
        "weights": [w.tolist() for w in net.weights],
        "biases": [b.tolist() for b in net.biases],
        "test_accuracy": float(test_acc),
    }
    with open(os.path.join(ROOT, "demo", "weights.json"), "w") as f:
        json.dump(weights_json, f)
    with open(os.path.join(ROOT, "docs", "training_history.json"), "w") as f:
        json.dump({"history": history, "test_accuracy": float(test_acc)}, f, indent=2)
    print("Saved src/weights.npz, demo/weights.json, docs/training_history.json")


if __name__ == "__main__":
    main()
