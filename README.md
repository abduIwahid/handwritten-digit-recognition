# Handwritten Digit Recognition

A neural network built **completely from scratch in Python + NumPy** — no TensorFlow, no PyTorch, no scikit-learn — that recognises handwritten digits (0–9). Forward propagation, backpropagation and weight updates are all implemented by hand.

**Test accuracy: 98.97%** on the MNIST test set (10,000 images). When the model answers, it is right **99.94%** of the time; low-confidence drawings get a "not sure" instead of a guess.

![Live demo](docs/demo-screenshot.png)

## Live demo

**▶ Try it live: https://drawdigits.vercel.app**

Draw a digit with the mouse — the model predicts **live, as you draw**, with confidence bars for all ten digits. (Or open `demo/index.html` locally.)

Bonus: `demo/air.html` — draw in the air in front of your webcam (hand tracking by MediaPipe); the same model predicts.

## How it works

| Layer | Size | Activation |
|---|---|---|
| Input | 784 (28×28 pixels) | — |
| Hidden 1 | 256 | ReLU |
| Hidden 2 | 128 | ReLU |
| Output | 11 (10 digits + “not a digit”) | Softmax |

- **Ensemble (v4):** the larger 784→256→128→11 network (Adam, trained on 205,000 images: MNIST + augmentation + stroke-thickness variety + 40,000 junk/non-digit examples) is ensembled with the earlier v3 network, and each drawing is checked at 5 small shifts and averaged (test-time augmentation), so off-centre or slanted digits still read correctly
- **Loss:** cross-entropy · **Init:** He initialisation
- **Preprocessing:** drawn digits are cropped to their bounding box, fitted into 20×20 and centred by centre of mass, exactly like MNIST
- **Rejection:** an 11th "not a digit" output class trained on synthetic non-digits (random strokes, arcs, arrows, half-erased digits) — junk is rejected instead of guessed, and the demo also refuses answers below **85% confidence**
- The browser demo re-implements the same forward pass in JavaScript using the exported weights (`demo/weights.json`), so it runs anywhere with no server

## Project structure

```
src/neural_network.py   the from-scratch network (forward, backprop, training)
src/train.py            downloads MNIST, trains, exports weights
src/train_v3.py         current model: adds the 11th "not a digit" class
src/evaluate.py         test accuracy, per-digit accuracy, confusion matrix
notebooks/              step-by-step training walkthrough with graphs
demo/                   live drawing demo + air-writing bonus
brain/                  project brain: PRD, architecture, build plan, viva prep
docs/                   report outline, training history
```

## Run it

```bash
pip install -r requirements.txt
python src/train.py       # trains (~3 min) and exports the weights
python src/train_v3.py    # current 11-class model (digits + "not a digit")
python src/evaluate.py    # accuracy + confusion matrix
```

## Results

- Test accuracy **98.97%** (9,897 / 10,000 correct)
- **99.94% correct when it answers**; below 85% confidence it says "not sure" instead of guessing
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
