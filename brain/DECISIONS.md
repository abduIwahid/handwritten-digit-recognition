# Decisions

1. **Digits only (MNIST), not alphabets** — decided with Wadi 30 Nov 2026. MNIST is clean, accuracy is high, the demo never fails. EMNIST letters are a documented future extension (same code, output layer 10 → 36).
2. **NumPy only for the network** — the course reward is in implementing backpropagation by hand. Frameworks would defeat the purpose.
3. **Level 1 (mouse drawing) is the core demo; Level 2 (camera air-writing) is a bonus** — decided with Wadi 30 Nov 2026. Air writing is unstable (hand jitter); marks must never depend on it.
4. **Demo runs in the browser with a JS twin of the forward pass** — zero-install, works on any laptop in the classroom, can be hosted on GitHub Pages. Training and the graded code stay in Python.
5. **Two hidden layers (128, 64)** — comfortably ≥ 95% while still small enough to explain line by line in a viva.

## ADR-012 — Air-writing tracking rulebook (1 Dec 2026)
Wadi: "camera tracking ke lia sai se rules assign kro… mujh par dependent na raho."
Eight rules now govern demo/air.html (also written as a comment block in the file):
R1 pinch is scale-invariant (gap / wrist→middle-MCP; ON 0.30 / OFF 0.46, 2-frame hold both ways).
R2 hand loss ≤8 frames preserves stroke + One Euro filters; longer loss closes the stroke via endStroke() (saved + predicted), never silently dropped.
R3 fist/palm/peace end any in-progress stroke via endStroke() before taking over.
R4 full landmark model (complexity 1), detection/tracking confidence 0.5.
R5 sends capped ~30/s and never queued (busy-flag drops frames).
R6 pen point = mirrored midpoint of landmarks 4+8, One Euro (1.2, 0.06, 1.0); filters reset only on real pen-up / gesture / long loss.
R7 display mapping exact: video box takes the stream's aspect (loadedmetadata), object-fit contain — fixes the phone 16:9-stream-in-4:3-box vertical drift from object-fit: cover.
R8 status line always names the current state.
Verified WITHOUT a phone by tests/air_sim_test.py: stubbed Hands/Camera + scripted landmark streams against the real page — scale invariance, dropout grace/close, still-hand spread 0.6px, threshold-flicker immunity, fast-stroke continuity, zero page errors. ALL PASS. Root bug history: 30 Nov perf round left a stray `oeX.reset()` at top level (line 442) that killed the whole script at load — the camera "not working" report; fixed + deployed earlier 1 Dec (commit 6dd4cd7).

## ADR-013 — POINT is the primary pen (1 Dec 2026, Wadi's ask)
Pinch stalls mid-stroke because the thumb and index tips occlude each other at the exact moment they touch — MediaPipe loses the landmarks it needs most. New primary pen (R9 in the rulebook): POINT — index finger extended alone, middle folded; pen point = landmark 8. One fingertip, always visible, nothing covering it: the easiest pose for the camera to track. Pinch remains as a secondary pen; either holds the pen down, both must release (2 frames) to lift. Page copy updated (hero, gesture cards 1–2, status line, meta). Sim bench scenario F covers point-draw + open-hand lift; all 8 scenarios pass.

## ADR-014 — Gesture safety: hold-to-confirm + pen arming (1 Dec 2026, Wadi's spec)
Wadi's two failure cases: (1) a finger crossing the camera by accident started drawing; (2) a quick accidental fist wiped everything. Fixes (R10/R11 in the rulebook): FIST clears only after an unbroken 3-second hold with a progress ring around the hand + countdown status ("Clearing in Ns — open your hand to cancel"); opening the hand cancels, nothing happens. PEACE undo = 1s hold + ring; PALM lock = 0.6s hold + ring. The pen arms only after the draw pose is held ~0.25s within a small radius (anchor), so sweeps/passes never draw; a small ring around the fingertip shows the arming progress. Holds are time-based (performance.now), not frame counts. Sim bench grew scenarios G (fist timing + cancel + full-hold clear) and H (sweep never draws, steady point does) and a fake clock (33ms/frame); all 10 scenarios pass.

## ADR-015 — Fullscreen stage + fist hold set to 2s (1 Dec 2026, Wadi's spec)
Opt-in fullscreen: a "Full screen" button puts the demo stage fullscreen (native Fullscreen API; fixed-overlay fallback where the API is unavailable, e.g. iPhone Safari). In fullscreen the camera fills the screen — fitted to the stream's real aspect via fitStage() so overlay mapping stays exact (R7) — the prediction card floats on top (top-right default) and is draggable with mouse or touch (pointer events, clamped to the stage), the status line becomes a bottom pill, and the network-viz card is hidden. Exiting restores the default layout untouched; the default page is unchanged. Sim bench scenario I covers enter/drag/exit. Same evening Wadi set the fist clear hold from 3s to 2s (code, countdown, card copy and R10 updated; bench scenario G re-verified).

## ADR-016 — Premium redesign: Bento boxes retired (1 Dec 2026, Wadi's order)
Wadi: the site felt congested width-wise, everything in separate boxes "gives an AI feel", and the copy had em dashes. Both pages rebuilt on a premium open system: container widened 1180px to 1360px with fluid side padding; page background near-white; content sections (steps, results, team, FAQ) are boxless, separated by whitespace and hairlines with ghost numerals; only the working surfaces (draw/camera/prediction/viz) keep a quiet 1px frame with a soft shadow; hero type scaled up (4.3rem, -0.03em tracking); section heads left-aligned; header frosted-glass sticky. All 61 em dashes removed from copy and status strings (replaced with commas/colours/colons as each sentence needed). Functionality untouched: air sim bench 11/11, index draw test predicts 7 at 100%. This supersedes the Bento Grid theme choice of 30 Nov.

## ADR-017 — Dopely palette + fullscreen bottom bar (1 Dec 2026, Wadi's spec)
Palette (from the Dopely card Wadi sent): Paper White #FFFDF7 page background, Paper Warm #EAE6DD soft fills and hairlines, Ink Black #252525 text, Text Gray #666666 secondary text, Pure Black #000000 accents, buttons, dark bands and footer. Applied to both pages through the CSS variables plus the hardcoded spots (header frost, ghost numerals, bar tracks, footer, air band). Fullscreen: the prediction card is now a horizontal pill bar centred at the bottom (digit, confidence text, model-view thumb, Clear), the status pill moved to the top centre, and the drag handler pins the bar at its visual spot before moving (the centring transform/bottom anchor are cleared on grab) and clears inline styles on exit so it re-centres next time. Sim bench scenario I updated for the bottom bar (drag up-left); 11/11 pass.
