# PRD — Handwritten Digit Recognition

## Core feature (one sentence)
Draw a digit with the mouse and a neural network we wrote from scratch in NumPy predicts it live, with confidence, as you draw.

## Problem
Most students use ready-made ML libraries, so they never learn what happens inside a neural network. This project proves understanding by implementing everything — forward pass, backpropagation, weight updates — by hand.

## Target users
- The course instructor and viva examiner (primary): they must see real understanding.
- Classmates: the live demo should be fun to try.

## Features

### MUST
1. **From-scratch neural network (NumPy only)** — layers 784 → 128 → 64 → 10, ReLU hidden activations, softmax output, cross-entropy loss.
2. **Hand-written backpropagation** — gradients computed manually, mini-batch gradient descent.
3. **MNIST training** — 60,000 training images; target ≥ 95% test accuracy.
4. **Training notebook** — step-by-step notebook with loss/accuracy curves and a confusion matrix.
5. **Live drawing demo** — HTML canvas; prediction updates in real time while drawing; confidence bars for all 10 digits; Clear button.
6. **Correct preprocessing** — drawn digit is centred, scaled and normalised exactly like MNIST so predictions stay accurate.

### SHOULD
7. **Sample tester** — click any test-set image and see the prediction vs the true label.
8. **Evaluation report** — per-digit accuracy + confusion matrix exported from the trained model.

### COULD (bonus)
9. **Air writing** — webcam + hand tracking (MediaPipe Hands in the browser); draw in the air, same model predicts. Bonus only; core marks never depend on it.
10. **EMNIST letters extension** — same code retrained for A–Z; documented as future work in the report.

## Non-goals
- No TensorFlow/PyTorch/scikit-learn model anywhere in the core.
- No alphabets in the delivered scope.
- No mobile app.

## Success criteria
- Test accuracy ≥ 95% on MNIST test set.
- Live demo predicts correctly for normally drawn digits.
- Every line of the network can be explained in the viva from `VIVA_PREP.md`.
