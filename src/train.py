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
        os.makedirs(os.path.dirname(MNIST_PATH), exist_ok=True)
        urllib.request.urlretrieve(MNIST_URL, MNIST_PATH)
    d = np.load(MNIST_PATH)
    x_train = d["x_train"].reshape(-1, 784).astype(np.float32) / 255.0
    x_test = d["x_test"].reshape(-1, 784).astype(np.float32) / 255.0
    return x_train, d["y_train"], x_test, d["y_test"]


def augment_batch(images, labels, rng):
    """Create one augmented copy of the dataset (pure NumPy).

    Each image gets a random small rotation (+-12 degrees), scale
    (0.85-1.15) and shift (+-2 px), applied with bilinear interpolation.
    This teaches the network that the same digit can be drawn in
    slightly different positions, sizes and slants - the main reason
    the first model missed real hand-drawn digits.
    """
    n = images.shape[0]
    imgs = images.reshape(n, 28, 28)
    out = np.zeros_like(imgs)
    gy, gx = np.mgrid[0:28, 0:28].astype(np.float32)
    cx = cy = 13.5
    for start in range(0, n, 5000):
        chunk = imgs[start:start + 5000]
        m = chunk.shape[0]
        ang = np.deg2rad(rng.uniform(-12, 12, size=m)).astype(np.float32)
        scl = rng.uniform(0.85, 1.15, size=m).astype(np.float32)
        dx = rng.uniform(-2, 2, size=m).astype(np.float32)
        dy = rng.uniform(-2, 2, size=m).astype(np.float32)
        cos = (np.cos(ang) / scl)[:, None, None]
        sin = (np.sin(ang) / scl)[:, None, None]
        # inverse affine map: output pixel -> source pixel
        X = (gx[None] - cx - dx[:, None, None])
        Y = (gy[None] - cy - dy[:, None, None])
        sx = cos * X + sin * Y + cx
        sy = -sin * X + cos * Y + cy
        x0 = np.floor(sx).astype(int); y0 = np.floor(sy).astype(int)
        fx = sx - x0; fy = sy - y0
        def sample(xx, yy):
            valid = (xx >= 0) & (xx < 28) & (yy >= 0) & (yy < 28)
            xc = np.clip(xx, 0, 27); yc = np.clip(yy, 0, 27)
            idx = np.arange(m)[:, None, None]
            return np.where(valid, chunk[idx, yc, xc], 0.0)
        out[start:start + m] = (sample(x0, y0) * (1 - fx) * (1 - fy) +
                                sample(x0 + 1, y0) * fx * (1 - fy) +
                                sample(x0, y0 + 1) * (1 - fx) * fy +
                                sample(x0 + 1, y0 + 1) * fx * fy)
    return out.reshape(n, 784), labels


def main():
    x_train, y_train, x_test, y_test = load_mnist()
    # hold out the last 5,000 training images as a validation set
    x_val, y_val = x_train[-5000:], y_train[-5000:]
    x_fit, y_fit = x_train[:-5000], y_train[:-5000]

    # v2 (30 Nov 2026): data augmentation. The training set is tripled -
    # the original images plus two randomly shifted/rotated/scaled copies -
    # so the network learns to recognise digits the way people actually
    # draw them, not only the perfectly centred MNIST originals.
    rng = np.random.default_rng(7)
    aug1_x, aug1_y = augment_batch(x_fit, y_fit, rng)
    aug2_x, aug2_y = augment_batch(x_fit, y_fit, rng)
    x_big = np.concatenate([x_fit, aug1_x, aug2_x])
    y_big = np.concatenate([y_fit, aug1_y, aug2_y])
    print(f"Training set: {len(x_fit)} originals + {len(aug1_x) + len(aug2_x)} augmented = {len(x_big)}")

    net = NeuralNetwork()
    history = net.train(x_big, y_big, x_val, y_val, epochs=12, lr=0.08)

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
