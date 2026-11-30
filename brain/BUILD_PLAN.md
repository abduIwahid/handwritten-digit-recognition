# Build Plan

## Phase 1 — Brain (30 Nov 2026)
- [x] Project brain + PRD + architecture + decisions
- [x] Full feature list fixed (digits only; letters = future extension)

## Phase 2 — The network (core marks) ✅ DONE 30 Nov 2026
- [x] `src/neural_network.py` — forward, backprop, train loop (NumPy only)
- [x] `src/train.py` — MNIST download, training, weight export
- [x] Verify: test accuracy ≥ 95% → **97.87%** (9,787/10,000)
- [x] Confusion matrix + per-digit accuracy (`src/evaluate.py`; weakest digit 5 = 96.41%)

## Phase 3 — Live demo ✅ DONE 30 Nov 2026
- [x] `demo/index.html` — canvas drawing, real-time prediction, confidence bars
- [x] Preprocessing matched to MNIST (centre-of-mass shift)
- [x] Verify: headless-browser draws of 7, 3, 8 all predicted correctly (7 at 100% confidence)

## Phase 4 — Bonus: air writing ✅ CODE DONE 30 Nov 2026
- [x] `demo/air.html` — MediaPipe Hands fingertip tracking → same canvas/model
- [ ] Camera test on a real laptop (sandbox has no camera) — Wadi/group to try once

## Phase 5 — Submission pack (mostly done)
- [x] Training notebook with curves + explanation (executed, outputs embedded)
- [ ] `docs/REPORT_OUTLINE.md` followed into a full report (at submission time)
- [x] `brain/VIVA_PREP.md` — Q&A from our own code
- [x] GitHub repo public, README + screenshot — github.com/abduIwahid/handwritten-digit-recognition
- [ ] Optional: enable GitHub Pages (Settings → Pages → main /demo) for a live demo link — PAT lacks Pages scope, 3 clicks by Wadi

## Cut list (drop in this order if time runs short)
1. Air writing (bonus — always cut first)
2. Sample tester
3. Second hidden layer (fall back to 784 → 128 → 10, still ≥ 95%)

## v2 accuracy round (30 Nov 2026)
- Data augmentation in train.py (shift/rotate/scale, dataset 55k -> 165k): test accuracy 97.87% -> **98.55%**, val 98.84%
- Demo preprocessing upgraded to true MNIST normalisation (bbox crop -> 20x20 fit -> centre of mass): simulated hand-drawn accuracy 66.1% (v1 path) -> 98.7% (v2 model + v2 preprocessing)
- Per-digit v2: best 1 = 99.65%, worst 9 = 97.13% (top confusions 9->7, 9->4)

## Theme + domain final (30 Nov 2026, Wadi's pick)
- Theme: **Bento Grid** chosen from 3 previews (Swiss / Bento / Neo-Brutalism) — grey backdrop #e9eaed, borderless rounded cards (26px), black span-2 accuracy tile; applied to index + air pages.
- Domain: project renamed to **digitnet**; short domain **drawdigits.vercel.app** is the only public link. Old handwritten-digit-recognition-nine-iota.vercel.app alias DELETED on Wadi's order (30 Nov).

## v3 reject class (30 Nov 2026, Wadi's junk screenshots)
- 11th output "not a digit": 24k synthetic junk (strokes/arcs/arrows/zigzag/spiral/half-erased digits) in training (189k total). Digit test accuracy 98.51% (only 0.12% of real digits wrongly rejected); held-out junk rejection 95.8%.
- Wadi's 7 shapes retested: 4 rejected outright, 1 blocked by the 80% gate, 2 still pass (bare ">" chevron -> 7 @98%, T-junction -> 6 @93%) — v3.1 top-up (chevron/T junk) is the known next step if he wants it.
- neural_network.py fixed: one-hot now derives class count from the output layer (was hardcoded 10 — crashed v3's first run).
