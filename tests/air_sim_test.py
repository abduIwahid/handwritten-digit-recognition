"""
Simulation bench for the air-writing page (demo/air.html).

Stubs out MediaPipe Hands/Camera, then drives the page's real onResults
handler with scripted landmark streams and asserts the tracking rules:

  A  pinch engages at near / mid / far hand scales (scale invariance)
  B  short hand loss (<=8 frames) keeps the stroke; long loss closes it
  C  a still pinched hand draws a tight point cluster (jitter precision)
  D  pinch values flickering around the threshold never toggle the pen
  E  a fast stroke has no teleport gaps

Run:  python3 tests/air_sim_test.py        (needs the demo served on :8077)
"""

import asyncio
import json

from playwright.async_api import async_playwright

HANDS_STUB = """
window.Hands = class {
  constructor(o) {}
  setOptions(o) {}
  onResults(cb) { window.__onResults = cb; }
  async send(x) {}
};
"""

CAMERA_STUB = """
window.Camera = class {
  constructor(v, o) { window.__camOpts = o; }
  async start() { window.__camStarted = true; }
};
"""

DRIVER = r"""
window.__makeHand = function(px, py, scale, ratio, noise) {
  const nz = () => noise ? (Math.random() * 2 - 1) * noise : 0;
  const lm = [];
  for (let i = 0; i < 21; i++) lm.push({ x: px, y: py, z: 0 });
  const wrist = { x: px + nz(), y: py + scale * 1.55 + nz(), z: 0 };
  const mcp9  = { x: px + nz(), y: py + scale * 0.55 + nz(), z: 0 };
  lm[0] = wrist; lm[9] = mcp9;
  const gap = ratio * scale;
  lm[8] = { x: px + gap / 2 + nz(), y: py + nz(), z: 0 };   // index tip
  lm[4] = { x: px - gap / 2 + nz(), y: py + nz(), z: 0 };   // thumb tip
  const along = (tip, f) => ({ x: wrist.x + (tip.x - wrist.x) * f, y: wrist.y + (tip.y - wrist.y) * f, z: 0 });
  lm[6] = along(lm[8], 0.92); lm[5] = along(lm[8], 0.75); lm[7] = along(lm[8], 0.96);
  lm[1] = along(lm[4], 0.4); lm[2] = along(lm[4], 0.65); lm[3] = along(lm[4], 0.85);
  const ext = (dx, tipUp, pipUp) => {
    const tip = { x: mcp9.x + dx, y: mcp9.y - scale * tipUp, z: 0 };
    const pip = { x: mcp9.x + dx, y: mcp9.y - scale * pipUp, z: 0 };
    return [tip, pip];
  };
  [lm[12], lm[10]] = ext(0.03, 0.55, 0.12);
  [lm[16], lm[14]] = ext(0.06, 0.48, 0.10);
  [lm[20], lm[18]] = ext(0.09, 0.38, 0.08);
  lm[11] = lm[10]; lm[13] = lm[14]; lm[15] = lm[16]; lm[17] = lm[18]; lm[19] = lm[20];
  return lm;
};
window.__makePoint = function(px, py, scale, noise) {
  // POINT pose (R9): index extended on its own, middle/ring/pinky folded,
  // thumb held away from the index tip (pinch wide open).
  const nz = () => noise ? (Math.random() * 2 - 1) * noise : 0;
  const lm = [];
  for (let i = 0; i < 21; i++) lm.push({ x: px, y: py, z: 0 });
  const wrist = { x: px + nz(), y: py + scale * 1.55 + nz(), z: 0 };
  const mcp9  = { x: px + nz(), y: py + scale * 0.55 + nz(), z: 0 };
  lm[0] = wrist; lm[9] = mcp9;
  lm[8] = { x: px + nz(), y: py + nz(), z: 0 };                       // index tip = pen point
  const along = (tip, f) => ({ x: wrist.x + (tip.x - wrist.x) * f, y: wrist.y + (tip.y - wrist.y) * f, z: 0 });
  lm[6] = along(lm[8], 0.72); lm[5] = along(lm[8], 0.55); lm[7] = along(lm[8], 0.88);
  lm[4] = { x: px - scale * 0.55 + nz(), y: py + scale * 0.35 + nz(), z: 0 };  // thumb away
  lm[1] = along(lm[4], 0.4); lm[2] = along(lm[4], 0.65); lm[3] = along(lm[4], 0.85);
  const folded = (dx) => {
    const pip = { x: mcp9.x + dx, y: mcp9.y - scale * 0.18, z: 0 };
    const tip = { x: mcp9.x + dx, y: mcp9.y + scale * 0.10, z: 0 };   // tip tucked below pip
    return [tip, pip];
  };
  [lm[12], lm[10]] = folded(0.03);
  [lm[16], lm[14]] = folded(0.06);
  [lm[20], lm[18]] = folded(0.09);
  lm[11] = lm[10]; lm[13] = lm[14]; lm[15] = lm[16]; lm[17] = lm[18]; lm[19] = lm[20];
  return lm;
};
window.__makeFist = function(px, py, scale) {
  const lm = [];
  for (let i = 0; i < 21; i++) lm.push({ x: px, y: py, z: 0 });
  const wrist = { x: px, y: py + scale * 1.55, z: 0 };
  const mcp9  = { x: px, y: py + scale * 0.55, z: 0 };
  lm[0] = wrist; lm[9] = mcp9;
  const finger = (dx, tipIdx, pipIdx) => {
    const top = { x: mcp9.x + dx, y: mcp9.y - scale * 0.5, z: 0 };
    lm[pipIdx] = { x: wrist.x + (top.x - wrist.x) * 0.55, y: wrist.y + (top.y - wrist.y) * 0.55, z: 0 };
    lm[tipIdx] = { x: wrist.x + (top.x - wrist.x) * 0.45, y: wrist.y + (top.y - wrist.y) * 0.45, z: 0 };
  };
  finger(0.0, 8, 6); finger(0.03, 12, 10); finger(0.06, 16, 14); finger(0.09, 20, 18);
  lm[5] = lm[6]; lm[7] = lm[6]; lm[11] = lm[10]; lm[13] = lm[14]; lm[15] = lm[16]; lm[17] = lm[18]; lm[19] = lm[20];
  lm[4] = { x: px - scale * 0.2, y: py + scale * 0.3, z: 0 };
  lm[1] = lm[2] = lm[3] = lm[4];
  return lm;
};
window.__t = 0;
performance.now = () => window.__t;   // fake clock: 33ms per fed frame
window.__feed = function(lm) { window.__t += 33; window.__onResults({ multiHandLandmarks: lm ? [lm] : [] }); };
window.__feed2 = function(a, b) { window.__t += 33; window.__onResults({ multiHandLandmarks: [a, b] }); };
window.__reset = function() {
  strokes = []; current = null; penDown = false;
  lostFrames = 0; pinchHold = 0; releaseHold = 0;
  oeX.reset(); oeY.reset(); smooth = null; lastMid = null;
  holdCancel(); fistLatched = false; peaceLatched = false; palmLatched = false;
  fsGest.zone = null; fsGest.t = 0; fsGest.coolUntil = 0;
};
"""


async def main():
    results = []
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(
            executable_path="/home/hatch/.cache/ms-playwright/chromium_headless_shell-1255/chrome-headless-shell-linux64/chrome-headless-shell",
            args=["--no-sandbox"])
        page = await browser.new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)[:160]))
        await page.route("**/@mediapipe/hands/hands.js",
                         lambda r: r.fulfill(body=HANDS_STUB, content_type="application/javascript"))
        await page.route("**/@mediapipe/camera_utils/camera_utils.js",
                         lambda r: r.fulfill(body=CAMERA_STUB, content_type="application/javascript"))
        await page.goto("http://127.0.0.1:8077/air.html")
        await page.wait_for_timeout(2500)   # let weights.json load
        await page.evaluate(DRIVER)
        await page.click("#start")
        await page.wait_for_timeout(300)

        async def ev(expr):
            return await page.evaluate(expr)

        # --- A: scale invariance ---
        a_ok = True
        for scale in (0.12, 0.25, 0.45):
            await ev("__reset()")
            await ev(f"for (let i=0;i<10;i++) __feed(__makeHand(0.5, 0.42, {scale}, 0.20, 0))")
            down = await ev("penDown")
            await ev(f"for (let i=0;i<5;i++) __feed(__makeHand(0.5, 0.42, {scale}, 0.85, 0))")
            n = await ev("strokes.length")
            a_ok = a_ok and down and n == 1
        results.append(("A pinch engages at all hand scales", a_ok))

        # --- B: dropout grace + long-loss close ---
        await ev("__reset()")
        await ev("for (let i=0;i<10;i++) __feed(__makeHand(0.45, 0.42, 0.25, 0.20, 0))")
        await ev("for (let i=0;i<5;i++) __feed(null)")
        kept = await ev("current !== null && penDown === true")
        await ev("for (let i=0;i<4;i++) __feed(__makeHand(0.47, 0.42, 0.25, 0.20, 0))")
        await ev("for (let i=0;i<5;i++) __feed(__makeHand(0.47, 0.42, 0.25, 0.85, 0))")
        one = await ev("strokes.length")
        await ev("for (let i=0;i<10;i++) __feed(__makeHand(0.5, 0.42, 0.25, 0.20, 0))")
        await ev("for (let i=0;i<12;i++) __feed(null)")
        closed = await ev("strokes.length")
        gone = await ev("current === null")
        results.append(("B1 short dropout keeps the stroke", bool(kept and one == 1)))
        results.append(("B2 long loss closes the stroke", bool(closed == 2 and gone)))

        # --- C: jitter precision ---
        await ev("__reset()")
        await ev("for (let i=0;i<60;i++) __feed(__makeHand(0.5, 0.42, 0.25, 0.20, 0.004))")
        spread = await ev("""
          (() => { const pts = current.md; if (!pts.length) return -1;
            const cx = pts.reduce((s,p)=>s+p.x,0)/pts.length, cy = pts.reduce((s,p)=>s+p.y,0)/pts.length;
            return Math.max(...pts.map(p => Math.hypot(p.x-cx, p.y-cy))); })()
        """)
        results.append((f"C still-hand point spread {spread:.1f}px (< 7px)", 0 <= spread < 7))

        # --- D: threshold flicker ---
        await ev("__reset()")
        await ev("for (let i=0;i<20;i++) __feed(__makeHand(0.5, 0.42, 0.25, i%2 ? 0.36 : 0.28, 0))")
        never = await ev("penDown === false")
        await ev("for (let i=0;i<10;i++) __feed(__makeHand(0.5, 0.42, 0.25, 0.25, 0))")
        engages = await ev("penDown === true")
        results.append(("D flicker never toggles pen, steady pinch engages", bool(never and engages)))

        # --- E: fast stroke continuity ---
        await ev("__reset()")
        await ev("for (let i=0;i<10;i++) __feed(__makeHand(0.30, 0.42, 0.25, 0.20, 0))");
        await ev("for (let i=1;i<=8;i++) __feed(__makeHand(0.30 + i*0.05, 0.42, 0.25, 0.20, 0))")
        maxgap = await ev("""
          (() => { const pts = current.md; let m = 0;
            for (let i=1;i<pts.length;i++) m = Math.max(m, Math.hypot(pts[i].x-pts[i-1].x, pts[i].y-pts[i-1].y));
            return m; })()
        """)
        results.append((f"E fast stroke max point gap {maxgap:.0f}px (< 70px)", 0 <= maxgap < 70))

        # --- F: POINT mode draws without any pinch (R9) ---
        await ev("__reset()")
        await ev("for (let i=0;i<10;i++) __feed(__makePoint(0.45, 0.42, 0.25, 0))")
        pdown = await ev("penDown")
        await ev("for (let i=0;i<4;i++) __feed(__makePoint(0.47, 0.42, 0.25, 0))")
        await ev("for (let i=0;i<5;i++) __feed(__makeHand(0.47, 0.42, 0.25, 0.85, 0))")  # open hand = pen up
        pstrokes = await ev("strokes.length")
        pup = await ev("penDown === false")
        results.append(("F point mode draws, open hand lifts pen", bool(pdown and pstrokes == 1 and pup)))

        # --- G: fist clear needs a full unbroken 3s hold; opening cancels ---
        await ev("__reset()")
        await ev("for (let i=0;i<10;i++) __feed(__makePoint(0.45, 0.42, 0.25, 0))")
        await ev("for (let i=0;i<5;i++) __feed(__makeHand(0.45, 0.42, 0.25, 0.85, 0))")
        g0 = await ev("strokes.length")
        await ev("for (let i=0;i<45;i++) __feed(__makeFist(0.45, 0.42, 0.25))")        # ~1.5s
        g1 = await ev("strokes.length")
        await ev("for (let i=0;i<3;i++) __feed(__makeHand(0.45, 0.42, 0.25, 0.85, 0))")  # open = cancel
        await ev("for (let i=0;i<45;i++) __feed(__makeFist(0.45, 0.42, 0.25))")        # ~1.5s more, restarted
        g2 = await ev("strokes.length")
        await ev("for (let i=0;i<55;i++) __feed(__makeFist(0.45, 0.42, 0.25))")        # unbroken total ~3.3s
        g3 = await ev("strokes.length")
        results.append(("G fist: short hold no clear, cancel resets, full 2s clears",
                        bool(g0 == 1 and g1 == 1 and g2 == 1 and g3 == 0)))

        # --- H: a finger sweeping past never draws; a steady point does ---
        await ev("__reset()")
        await ev("for (let i=0;i<10;i++) __feed(__makePoint(0.20 + i*0.06, 0.42, 0.25, 0))")
        h_never = await ev("penDown === false && strokes.length === 0")
        await ev("for (let i=0;i<10;i++) __feed(__makePoint(0.74, 0.42, 0.25, 0))")
        h_down = await ev("penDown === true")
        results.append(("H sweeping finger never draws, steady point does", bool(h_never and h_down)))

        # --- I: fullscreen stage floats the prediction card; drag moves it ---
        await page.click("#fsbtn")
        await page.wait_for_timeout(500)
        fs_on = await ev("document.getElementById('stage').classList.contains('fs-mode')")
        pos = await ev("getComputedStyle(document.getElementById('predcard')).position")
        r1 = await page.evaluate("(() => { const r = document.getElementById('predcard').getBoundingClientRect(); return { x: r.x, y: r.y }; })()")
        await page.mouse.move(r1["x"] + 40, r1["y"] + 12)
        await page.mouse.down()
        await page.mouse.move(r1["x"] - 80, r1["y"] - 110, steps=6)
        await page.mouse.up()
        r2 = await page.evaluate("(() => { const r = document.getElementById('predcard').getBoundingClientRect(); return { x: r.x, y: r.y }; })()")
        moved = r2["x"] < r1["x"] - 40 and r2["y"] < r1["y"] - 50
        await page.click("#fsbtn")
        await page.wait_for_timeout(400)
        fs_off = await ev("!document.getElementById('stage').classList.contains('fs-mode')")
        results.append(("I fullscreen bottom bar floats + drags, exit restores",
                        bool(fs_on and pos == "absolute" and moved and fs_off)))

        # --- J: two-hand gesture: open wide = fullscreen, close = exit (R12);
        #        a live stroke ends cleanly when the second hand enters ---
        await ev("__reset()")
        await ev("for (let i=0;i<12;i++) __feed(__makePoint(0.40, 0.42, 0.25, 0))")
        await ev("for (let i=0;i<6;i++) __feed(__makePoint(0.42 + i*0.01, 0.42, 0.25, 0))")
        j_pen = await ev("penDown === true && current !== null")
        await ev("for (let i=0;i<4;i++) __feed2(__makeHand(0.45,0.42,0.25,0.85,0), __makeHand(0.55,0.42,0.25,0.85,0))")   # together, d=0.10
        j_safe = await ev("strokes.length === 1 && current === null && penDown === false")
        await ev("for (let i=0;i<4;i++) __feed2(__makeHand(0.35,0.42,0.25,0.85,0), __makeHand(0.65,0.42,0.25,0.85,0))")   # mid, d=0.30
        await ev("for (let i=0;i<4;i++) __feed2(__makeHand(0.22,0.42,0.25,0.85,0), __makeHand(0.78,0.42,0.25,0.85,0))")   # wide, d=0.56 -> enter
        await page.wait_for_timeout(500)   # enterFS awaits the fullscreen promise
        j_on = await ev("document.getElementById('stage').classList.contains('fs-mode')")
        await ev("for (let i=0;i<80;i++) __feed2(__makeHand(0.22,0.42,0.25,0.85,0), __makeHand(0.78,0.42,0.25,0.85,0))")  # burn the 2.5s cooldown apart
        await ev("for (let i=0;i<4;i++) __feed2(__makeHand(0.45,0.42,0.25,0.85,0), __makeHand(0.55,0.42,0.25,0.85,0))")   # close together -> exit
        await page.wait_for_timeout(300)
        j_off = await ev("!document.getElementById('stage').classList.contains('fs-mode')")
        results.append(("J two-hand open = fullscreen, close = exit, stroke safe",
                        bool(j_pen and j_safe and j_on and j_off)))

        # --- K: no false fires: closing hands outside fullscreen does
        #        nothing, and a slow open (past the 1.2s window) does nothing ---
        await ev("__reset()")
        await ev("for (let i=0;i<5;i++) __feed2(__makeHand(0.22,0.42,0.25,0.85,0), __makeHand(0.78,0.42,0.25,0.85,0))")   # apart first
        await ev("for (let i=0;i<5;i++) __feed2(__makeHand(0.45,0.42,0.25,0.85,0), __makeHand(0.55,0.42,0.25,0.85,0))")   # close: exit attempted while not in fs
        k_off1 = await ev("!document.getElementById('stage').classList.contains('fs-mode')")
        await ev("for (let i=0;i<40;i++) __feed2(__makeHand(0.35,0.42,0.25,0.85,0), __makeHand(0.65,0.42,0.25,0.85,0))")  # mid for ~1.3s: window expires
        await ev("for (let i=0;i<5;i++) __feed2(__makeHand(0.22,0.42,0.25,0.85,0), __makeHand(0.78,0.42,0.25,0.85,0))")   # slow open completes
        k_off2 = await ev("!document.getElementById('stage').classList.contains('fs-mode')")
        results.append(("K two-hand false fires: none",
                        bool(k_off1 and k_off2)))

        results.append((f"page errors: {errors if errors else 'none'}", not errors))
        await browser.close()

    print()
    allok = True
    for name, ok in results:
        print(("PASS " if ok else "FAIL ") + name)
        allok = allok and ok
    print("\nALL PASS" if allok else "\nSOME FAILED")


if __name__ == "__main__":
    asyncio.run(main())
