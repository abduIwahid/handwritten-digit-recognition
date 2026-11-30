# Build Plan

## Phase 1 — Brain (30 Nov 2026)
- [x] Project brain + PRD + architecture + decisions
- [x] Full feature list fixed (digits only; letters = future extension)

## Phase 2 — The network (core marks)
- [ ] `src/neural_network.py` — forward, backprop, train loop (NumPy only)
- [ ] `src/train.py` — MNIST download, training, weight export
- [ ] Verify: test accuracy ≥ 95%
- [ ] Confusion matrix + per-digit accuracy

## Phase 3 — Live demo
- [ ] `demo/index.html` — canvas drawing, real-time prediction, confidence bars
- [ ] Preprocessing matched to MNIST (centre-of-mass shift)
- [ ] Verify: draw test digits in a headless browser, predictions correct

## Phase 4 — Bonus: air writing
- [ ] `demo/air.html` — MediaPipe Hands fingertip tracking → same canvas/model
- [ ] Note: camera test happens on Wadi's laptop (sandbox has no camera)

## Phase 5 — Submission pack
- [ ] Training notebook with curves + explanation
- [ ] `docs/REPORT_OUTLINE.md` followed into a full report
- [ ] `brain/VIVA_PREP.md` — Q&A from our own code
- [ ] GitHub repo public, README with demo link + screenshots

## Cut list (drop in this order if time runs short)
1. Air writing (bonus — always cut first)
2. Sample tester
3. Second hidden layer (fall back to 784 → 128 → 10, still ≥ 95%)
