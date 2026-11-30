# Decisions

1. **Digits only (MNIST), not alphabets** — decided with Wadi 30 Nov 2026. MNIST is clean, accuracy is high, the demo never fails. EMNIST letters are a documented future extension (same code, output layer 10 → 36).
2. **NumPy only for the network** — the course reward is in implementing backpropagation by hand. Frameworks would defeat the purpose.
3. **Level 1 (mouse drawing) is the core demo; Level 2 (camera air-writing) is a bonus** — decided with Wadi 30 Nov 2026. Air writing is unstable (hand jitter); marks must never depend on it.
4. **Demo runs in the browser with a JS twin of the forward pass** — zero-install, works on any laptop in the classroom, can be hosted on GitHub Pages. Training and the graded code stay in Python.
5. **Two hidden layers (128, 64)** — comfortably ≥ 95% while still small enough to explain line by line in a viva.
