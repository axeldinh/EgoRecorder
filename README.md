# EgoRecorder

Three screens, switched with the tab bar at the bottom: Learn · Objects · Imagine. Everything is learned on the phone from the live camera, the motion sensors and the microphone (sound is turned into frequency bands and kept only ~25 s, never saved).

**1. Learn (opens first).** The phone learns live to predict what its camera will see 0.2 s ahead, from the current view plus its own movement (gyroscope + accelerometer). Everything runs on the phone. The convolutions run in native C (`app/src/main/cpp/brainnative.c`), vectorised with NEON on arm64, 2–3× faster than the Java fallback; the rest is plain Java (`Brain.java`: a small convolutional network with movement-modulated channels (FiLM), hand-written backpropagation, Adam, multithreaded).
- **Colour vision** (`Colour.java`): the brain sees and predicts brightness plus two colour-difference channels (blue–yellow, red–green) at half detail, like the retina's opponent channels and like the camera's own YUV output (no conversion needed). Brains learned before colour are carried over: they keep their brightness knowledge and start colour from scratch. About 11% more work per step.
- **Turn correction** (`EgoWarp.java`): before predicting, the old view is turned the way the gyroscope says the phone turned (a rotation homography using the lens's focal length). The brain only has to learn what a turn can't explain: things moving by themselves and parallax. It costs one lookup per pixel on the CPU, nothing on the GPU. Which way the gyroscope's axes map onto the image is checked live against what the camera sees (all 8 sign patterns) and remembered. On a synthetic test, the correction alone cuts the copy error by 72%, and a brain using it starts at a lower error than a brain without it reaches after 2000 steps.
- Three views: what it sees now, what it imagined 0.2 s earlier for this moment, and a surprise map (where it was wrong).
- Learning curves for three predictors trained on the same moments: copying the last view (no learning), a blind brain (no movement data) and a brain that knows its movement. The gap between the last two is what self-motion knowledge buys.
- Its first-layer visual filters, live.
- Settings (⚙ button): **Detail** 32 / 64 / 128 / 256 px (the network gets one extra level per doubling, so its core is always 8×8 and can follow turns at any detail) and **Brain size** Small / Medium / Large / Huge / Giant (12k to 0.5M+ parameters). Each combination keeps its own saved brain; "New brain" starts over. The batch size and remembered history adapt automatically so big brains fit in memory.
- **Speed test** (in settings): measures views learned per second on this phone for each size, with both GPU kernel sets and the CPU.
- **GPU engine** (default on): the whole learning step of the predictor runs as OpenGL ES 3.1 compute shaders on the phone's GPU (`GpuShaders.java`, `GpuBrain.java`, `AndroidGpu.java`); only the updated parameters come back each step. At start-up it must match the CPU engine's gradients (self-test), otherwise the app falls back to the CPU. Two kernel sets: *tiled* (8×8 pixel tiles in on-chip shared memory, inputs and weights loaded once per workgroup) and *simple*; the app times both on your GPU and keeps the faster one for each size. Verified off the phone against the CPU engine at every size including 256 px (gradient agreement ~1e-7). "GPU: off" switches back to the native CPU engine.
- "Blind" switch: turn off the comparison brain to learn twice as fast.
- Pink outlines on the live view: regions it could not predict (things moving on their own). Unsupervised, from prediction error; with the turn correction, the phone's own turning no longer shows up here.
- It remembers the last ~60 s of views and trains on random moments from them.

**2. Objects.** Teach the phone a thing by holding "Hold to teach" while you move around it (it stores views every 0.1 s), name it, and it recognises it from other sides.
- In the background it keeps learning, without labels, that views seen close together in time belong together (temporal contiguity, as in Li & DiCarlo 2008), using a VICReg objective with an expander (`WorldBrain.java`). Taught views of the same object are used as extra pairs.
- Recognition = best match of the reticle view against all taught views, using the brain's learned features joined with a small pixel template.
- **Hearing** (`Hearing.java`, `AudioHead.java`): the microphone is turned into 24 frequency bands (log-mel, like the cochlea). Every other learning step, the brain learns which sights go with which sounds: in a batch of moments, each view should pick out the sound heard at that moment (contrastive, both directions; audio-visual correspondence, Arandjelović & Zisserman 2018). Each of the 8×8 patches of a view is compared with the sound, so it has to find *where* the sound comes from; this shapes the shared visual descriptions, and when something is heard the screen shades in orange where it thinks the sound comes from. On a synthetic test (two textured things in view, one making its own sound), the map pointed at the sounding thing in 97–100% of cases after 60 steps.
- "Regions" shows an experimental automatic grouping of the view by learned features (weak; see notes).
- Tested on COIL-20 (real photos, 72 viewpoints per object) with objects the brain never saw while learning: from one remembered view, learned features rose from 58% to 66% (clean) and from 41% to 58% (cluttered backgrounds); learned features + template reached 76–77% from one view and 88–93% from four views (chance 10%).

**3. Imagine.** Uses the brain from Learn to picture views it has not seen.
- *What if I turn?*: freeze a view, pick a turn (±45° left/right, ±30° up/down) and it imagines the result by chaining its 0.2 s predictions in ~7° steps. Then turn the phone for real: when you reach the target it scores imagined vs real against "nothing changes".
- *Dream*: from what it sees now it imagines a 15 s walk with a wandering gaze, feeding each imagined frame back in as its next view.

Install: open the **latest** release on your phone, download `EgoRecorder.apk`, allow "install unknown apps" for your browser when asked.

Built by GitHub Actions on every push (`.github/workflows/build.yml`).

## MiniBrain for Windows and macOS (`desktop/`)

The same brains, learning live from the computer's camera (download from the **desktop** release: `MiniBrain-Windows.zip`, `MiniBrain-macOS-AppleSilicon.dmg`, `MiniBrain-macOS-Intel.dmg`).
- **Learn**: predicts the camera's view 0.2 s ahead. A webcam doesn't move, so there's no self-motion: it learns how the scene moves by itself (you, your hands, what you show it). Detail up to 256 px, brain sizes Small→Giant. "Imagine the next 5 s" lets it continue the scene on its own.
- **Objects**: hold the Teach button (or Space) while turning a thing in front of the camera, name it; it then recognises it from other sides. Same method and file format as the phone.
- Engines: native C convolutions on every platform. On Windows the whole learning step can run on the graphics card (OpenGL 4.3 compute, the same shaders as the phone). On Macs it runs on the graphics chip with Apple's Metal Performance Shaders Graph (`desktop/src/main/native/brainmetal.m`: the same network built as a graph, gradients and Adam on the GPU). Both are checked against the processor engine at start-up and in CI. (The Neural Engine isn't used: Apple only runs finished Core ML models on it, it can't learn.)
- Brains and taught objects are kept in `~/MiniBrain`. No camera? It shows a practice scene instead.
- Mac: the app isn't notarised by Apple (that needs a paid developer account), so the first time macOS says it "could not verify" it. Click Done, then System Settings → Privacy & Security → "Open Anyway", or run `xattr -dr com.apple.quarantine /Applications/MiniBrain.app`.
- Java 21 + Swing, packaged with jpackage by `.github/workflows/desktop.yml` (no Java install needed).
