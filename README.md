# Handwritten Digit Recognition

A neural network built **completely from scratch in Python + NumPy** — no TensorFlow, no PyTorch, no scikit-learn — that recognises handwritten digits (0–9). Forward propagation, backpropagation and weight updates are all implemented by hand.

**Test accuracy: 97.87%** on the MNIST test set (10,000 images).

![Live demo](docs/demo-screenshot.png)

## Live demo

**▶ Try it live: https://handwritten-digit-recognition-nine-iota.vercel.app**

Draw a digit with the mouse — the model predicts **live, as you draw**, with confidence bars for all ten digits. (Or open `demo/index.html` locally.)

Bonus: `demo/air.html` — draw in the air in front of your webcam (hand tracking by MediaPipe); the same model predicts.

## How it works

| Layer | Size | Activation |
|---|---|---|
| Input | 784 (28×28 pixels) | — |
| Hidden 1 | 128 | ReLU |
| Hidden 2 | 64 | ReLU |
| Output | 10 | Softmax |

- **Loss:** cross-entropy · **Optimiser:** mini-batch SGD (batch 32) · **Init:** He initialisation
- **Preprocessing:** drawn digits are centred by centre of mass, exactly like MNIST
- The browser demo re-implements the same forward pass in JavaScript using the exported weights (`demo/weights.json`), so it runs anywhere with no server

## Project structure

```
src/neural_network.py   the from-scratch network (forward, backprop, training)
src/train.py            downloads MNIST, trains, exports weights
src/evaluate.py         test accuracy, per-digit accuracy, confusion matrix
notebooks/              step-by-step training walkthrough with graphs
demo/                   live drawing demo + air-writing bonus
brain/                  project brain: PRD, architecture, build plan, viva prep
docs/                   report outline, training history
```

## Run it

```bash
pip install numpy matplotlib
python src/train.py       # trains (~3 min) and exports the weights
python src/evaluate.py    # accuracy + confusion matrix
```

## Results

- Test accuracy **97.87%** (9,787 / 10,000 correct)
- Weakest digit: 5 (96.41%) · Strongest: 1 (99.21%)
- Full per-epoch history in `docs/training_history.json`

## Future extension

Retrain the identical code on **EMNIST** to recognise letters A–Z as well — only the output layer grows from 10 to 36 units.

## Team

- Abdul Wahid — FA24-BAI-024
- Saeed Shah — FA24-BAI-032
- Adan — FA24-BAI-059

Programming for AI (AIC270), COMSATS University Islamabad, Attock Campus. Instructor: Ms. Fouzia Jabeen.

## License

MIT
