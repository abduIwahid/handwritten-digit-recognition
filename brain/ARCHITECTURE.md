# Architecture

## Stack
- **Model:** Python 3 + NumPy only (`src/neural_network.py`)
- **Training:** `src/train.py` — downloads MNIST, trains, saves weights to `src/weights.npz` and exports `demo/weights.json` for the browser
- **Demo:** static HTML/JS (`demo/index.html`) — the forward pass is re-implemented in JavaScript so the demo runs anywhere (GitHub Pages) with zero server; the math is identical to the Python network
- **Air writing (bonus):** `demo/air.html` — MediaPipe Hands (CDN) tracks the index fingertip; strokes are drawn to the same canvas and fed to the same JS forward pass
- **Notebook:** `notebooks/training_walkthrough.ipynb` — the story of the model for the report/viva

## Network
```
Input 784 (28x28 pixels, 0..1)
  → Hidden 1: 128 units, ReLU
  → Hidden 2: 64 units, ReLU
  → Output: 10 units, softmax
Loss: cross-entropy · Optimiser: mini-batch SGD (batch 32, lr 0.1 → decay)
Init: He initialisation
```

## Data flow (demo)
```
Mouse stroke → canvas (280x280) → downscale to 28x28 → centre by mass →
flatten + normalise → JS forward pass → probabilities → live UI bars
```

## Why the JS twin?
The viva demo must never fail. A static page has no server, no installs, no
Python environment to break — and re-implementing forward propagation in JS
is itself proof the maths is understood. Training stays in Python/NumPy,
which is where the from-scratch requirement lives.
