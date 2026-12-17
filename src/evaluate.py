"""
Evaluate the trained model on the MNIST test set:
overall accuracy, per-digit accuracy and a confusion matrix.

Run after train.py:  python3 src/evaluate.py
"""

import os

import numpy as np

from neural_network import NeuralNetwork
from train import load_mnist

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    _, _, x_test, y_test = load_mnist()
    net = NeuralNetwork.load(os.path.join(HERE, "weights.npz"))
    pred = net.predict(x_test)

    acc = np.mean(pred == y_test)
    print(f"Test accuracy: {acc:.4f}  ({int(acc * len(y_test))}/{len(y_test)} correct)\n")

    print("Per-digit accuracy:")
    for d in range(10):
        mask = y_test == d
        print(f"  digit {d}: {np.mean(pred[mask] == d):.4f}  (n={int(mask.sum())})")

    n_classes = net.biases[-1].shape[0]  # 11 for v3 (10 digits + "not a digit")
    cm = np.zeros((10, n_classes), dtype=int)
    for t, p in zip(y_test, pred):
        cm[t, p] += 1
    print("\nConfusion matrix (rows = true, cols = predicted):")
    print("     " + " ".join(f"{i:5d}" for i in range(n_classes)))
    for d in range(10):
        print(f"  {d}: " + " ".join(f"{v:5d}" for v in cm[d]))
    np.save(os.path.join(HERE, "confusion_matrix.npy"), cm)


if __name__ == "__main__":
    main()
