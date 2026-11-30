"""
Train v3: same from-scratch network, but with an 11th output class -
"not a digit" - trained on synthetic junk: random strokes, arcs, arrows,
zigzags, spirals and half-erased MNIST digits.

Why: softmax confidence alone cannot reject partial shapes (a single arc
IS the top of a 0, so the v2 model answered 92-100% confident on junk).
The network has to be taught what "not a digit" looks like.

Outputs are the same files as train.py (weights.npz / weights.json /
training_history.json), plus junk metrics in the history file.

Run:  python3 src/train_v3.py
"""

import json
import os

import numpy as np
from PIL import Image, ImageDraw

from neural_network import NeuralNetwork
from train import augment_batch, load_mnist

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
JUNK = 10  # class index of "not a digit"


def render(draw_fn, rng):
    """Draw at 56x56, downscale to 28x28 (anti-aliased, MNIST-like)."""
    img = Image.new("L", (56, 56), 0)
    d = ImageDraw.Draw(img)
    draw_fn(d, rng)
    img = img.resize((28, 28), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32).reshape(-1) / 255.0


def thick(rng, w=5):
    return max(3, int(rng.integers(w - 1, w + 2)))


def junk_sample(rng, x_digits):
    kind = rng.integers(0, 10)
    if kind == 0:  # random polyline
        pts = [(rng.uniform(4, 52), rng.uniform(4, 52))]
        for _ in range(rng.integers(1, 5)):
            pts.append((rng.uniform(4, 52), rng.uniform(4, 52)))
        return render(lambda d, r: d.line(pts, fill=255, width=thick(r)), rng)
    if kind == 1:  # arc (part of a circle/ellipse)
        x0, y0 = rng.uniform(2, 24, 2)
        w, h = rng.uniform(20, 52, 2)
        a0 = rng.uniform(0, 360)
        sweep = rng.uniform(50, 300)
        return render(lambda d, r: d.arc([x0, y0, x0 + w, y0 + h], a0, a0 + sweep, fill=255, width=thick(r)), rng)
    if kind == 2:  # single straight line
        p = [(rng.uniform(2, 54), rng.uniform(2, 54)), (rng.uniform(2, 54), rng.uniform(2, 54))]
        return render(lambda d, r: d.line(p, fill=255, width=thick(r)), rng)
    if kind == 3:  # arrow
        def f(d, r):
            x0, y0 = r.uniform(6, 20, 2)
            x1, y1 = x0 + r.uniform(24, 42), y0 + r.uniform(-16, 16)
            d.line([x0, y0, x1, y1], fill=255, width=thick(r))
            ang = np.arctan2(y1 - y0, x1 - x0)
            for s in (2.6, -2.6):
                d.line([x1, y1, x1 - 11 * np.cos(ang + s * 0.42), y1 - 11 * np.sin(ang + s * 0.42)], fill=255, width=thick(r))
        return render(f, rng)
    if kind == 4:  # zigzag / wave
        pts = []
        x = rng.uniform(2, 8)
        up = rng.random() < 0.5
        while x < 52:
            pts.append((x, rng.uniform(8, 24) if up else rng.uniform(32, 48)))
            up = not up
            x += rng.uniform(7, 13)
        return render(lambda d, r: d.line(pts, fill=255, width=thick(r)), rng)
    if kind == 5:  # spiral
        pts = []
        cx, cy = rng.uniform(24, 32, 2)
        turns = rng.uniform(1.0, 2.2)
        for t in np.linspace(0, turns * 2 * np.pi, 60):
            rad = 2.2 * t
            pts.append((cx + rad * np.cos(t), cy + rad * np.sin(t)))
        return render(lambda d, r: d.line(pts, fill=255, width=thick(r) - 1), rng)
    if kind == 6:  # cross / plus / X / open box
        def f(d, r):
            c = r.integers(0, 3)
            if c == 0:
                d.line([28, 6, 28, 50], fill=255, width=thick(r)); d.line([6, 28, 50, 28], fill=255, width=thick(r))
            elif c == 1:
                d.line([8, 8, 48, 48], fill=255, width=thick(r)); d.line([48, 8, 8, 48], fill=255, width=thick(r))
            else:
                x0, y0 = r.uniform(4, 16, 2); x1, y1 = x0 + r.uniform(26, 44), y0 + r.uniform(26, 44)
                d.line([x0, y0, x1, y0, x1, y1, x0, y1], fill=255, width=thick(r))  # 3 sides (open)
        return render(f, rng)
    if kind == 7:  # random walk scribble
        pts = [(rng.uniform(10, 46), rng.uniform(10, 46))]
        ang = rng.uniform(0, 2 * np.pi)
        for _ in range(rng.integers(7, 18)):
            ang += rng.normal(0, 0.9)
            step = rng.uniform(4, 10)
            pts.append((np.clip(pts[-1][0] + step * np.cos(ang), 2, 54),
                        np.clip(pts[-1][1] + step * np.sin(ang), 2, 54)))
        return render(lambda d, r: d.line(pts, fill=255, width=thick(r)), rng)
    if kind == 8:  # half-erased real digit (an unfinished drawing)
        img = x_digits[rng.integers(0, len(x_digits))].reshape(28, 28).copy()
        mode = rng.integers(0, 3)
        if mode == 0:
            img[int(rng.uniform(8, 20)):, :] = 0
        elif mode == 1:
            img[:int(rng.uniform(8, 20)), :] = 0
        else:
            img[:, int(rng.uniform(8, 20)):] = 0
        return (img * 255).astype(np.float32).reshape(-1) / 255.0
    # kind == 9: two short unrelated strokes
    def f(d, r):
        for _ in range(2):
            x, y = r.uniform(4, 44, 2)
            d.line([x, y, x + r.uniform(-16, 20), y + r.uniform(-16, 20)], fill=255, width=thick(r))
    return render(f, rng)


def make_junk(n, rng, x_digits):
    X = np.stack([junk_sample(rng, x_digits) for _ in range(n)]).astype(np.float32)
    return X, np.full(n, JUNK, dtype=np.int64)


def main():
    x_train, y_train, x_test, y_test = load_mnist()
    x_val, y_val = x_train[-5000:], y_train[-5000:]
    x_fit, y_fit = x_train[:-5000], y_train[:-5000]

    rng = np.random.default_rng(11)
    aug1_x, aug1_y = augment_batch(x_fit, y_fit, rng)
    aug2_x, aug2_y = augment_batch(x_fit, y_fit, rng)

    junk_x, junk_y = make_junk(12000, rng, x_fit.reshape(-1, 784))
    junk_aug_x, junk_aug_y = augment_batch(junk_x, junk_y, rng)
    hold_x, hold_y = make_junk(1500, np.random.default_rng(99), x_fit.reshape(-1, 784))

    x_big = np.concatenate([x_fit, aug1_x, aug2_x, junk_x, junk_aug_x])
    y_big = np.concatenate([y_fit, aug1_y, aug2_y, junk_y, junk_aug_y])
    print(f"Training set: {len(x_big)} ({int(np.sum(y_big != JUNK))} digits + {int(np.sum(y_big == JUNK))} junk)")

    net = NeuralNetwork(layer_sizes=(784, 128, 64, 11))
    history = net.train(x_big, y_big, x_val, y_val, epochs=12, lr=0.08)

    pred = net.predict(x_test)
    test_acc = float(np.mean(pred == y_test))
    rejected_digits = float(np.mean(pred == JUNK))
    junk_rej = float(np.mean(net.predict(hold_x) == JUNK))
    print(f"\nFINAL DIGIT TEST ACCURACY: {test_acc:.4f} (digits wrongly rejected: {rejected_digits:.4f})")
    print(f"JUNK REJECTION RATE (held-out): {junk_rej:.4f}")

    net.save(os.path.join(HERE, "weights.npz"))
    weights_json = {
        "weights": [w.tolist() for w in net.weights],
        "biases": [b.tolist() for b in net.biases],
        "test_accuracy": test_acc,
    }
    with open(os.path.join(ROOT, "demo", "weights.json"), "w") as f:
        json.dump(weights_json, f)
    with open(os.path.join(ROOT, "docs", "training_history.json"), "w") as f:
        json.dump({"history": history, "test_accuracy": test_acc,
                   "junk_rejection_rate": junk_rej, "version": "v3-11class"}, f, indent=2)
    print("Saved src/weights.npz, demo/weights.json, docs/training_history.json")


if __name__ == "__main__":
    main()
