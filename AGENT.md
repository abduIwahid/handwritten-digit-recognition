# AGENT.md

Project: Handwritten Digit Recognition — PAI (AIC270) semester project.
Read `brain/00-START-HERE.md` first.

Hard rules:
- Neural network core = NumPy only. Never replace it with a framework model.
- Digits 0–9 only. Letters (EMNIST) are future work, not scope.
- The browser demo's JS forward pass must stay mathematically identical to `src/neural_network.py`.
- After any change to the network, re-run training and re-export `demo/weights.json`.

Commands:
- Train: `python3 src/train.py`
- Evaluate: `python3 src/evaluate.py`
