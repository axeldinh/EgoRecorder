# EgoRecorder

Two screens:

**1. Learn (opens first).** The phone learns live to predict what its camera will see 0.2 s ahead, from the current view plus its own movement (gyroscope + accelerometer). Everything runs on the phone. The convolutions run in native C (`app/src/main/cpp/brainnative.c`), vectorised with NEON on arm64, 2–3× faster than the Java fallback; the rest is plain Java (`Brain.java`: a small convolutional network with movement-modulated channels (FiLM), hand-written backpropagation, Adam, multithreaded).
- Three views: what it sees now, what it imagined 0.2 s earlier for this moment, and a surprise map (where it was wrong).
- Learning curves for three predictors trained on the same moments: copying the last view (no learning), a blind brain (no movement data) and a brain that knows its movement. The gap between the last two is what self-motion knowledge buys.
- Its first-layer visual filters, live.
- Two independent settings: **Detail** 32 / 64 / 128 px (the network gets one extra level per doubling, so its core is always 8×8 and can follow turns at any detail) and **Brain size** Small / Medium / Large (channel width). Each combination keeps its own saved brain; "New brain" starts over.
- **GPU engine** (default on): the whole learning step of the predictor runs as OpenGL ES 3.1 compute shaders on the phone's GPU (`GpuShaders.java`, `GpuBrain.java`, `AndroidGpu.java`); only the updated parameters come back each step. At start-up it must match the CPU engine's gradients (self-test), otherwise the app falls back to the CPU. Verified off the phone against the CPU engine at every size (gradient agreement ~1e-7). "GPU: off" switches back to the native CPU engine.
- "Blind" switch: turn off the comparison brain to learn twice as fast.
- Pink outlines on the live view: regions it could not predict (things moving on their own). Unsupervised, from prediction error.
- It remembers the last ~60 s of views and trains on random moments from them.

**2. Objects.** Teach the phone a thing by holding "Hold to teach" while you move around it (it stores views every 0.1 s), name it, and it recognises it from other sides.
- In the background it keeps learning, without labels, that views seen close together in time belong together (temporal contiguity, as in Li & DiCarlo 2008), using a VICReg objective with an expander (`WorldBrain.java`). Taught views of the same object are used as extra pairs.
- Recognition = best match of the reticle view against all taught views, using the brain's learned features joined with a small pixel template.
- "Regions" shows an experimental automatic grouping of the view by learned features (weak; see notes).
- Tested on COIL-20 (real photos, 72 viewpoints per object) with objects the brain never saw while learning: from one remembered view, learned features rose from 58% to 66% (clean) and from 41% to 58% (cluttered backgrounds); learned features + template reached 76–77% from one view and 88–93% from four views (chance 10%).

**3. Recorder.** Records datasets for training bigger models off the phone:

Android app that records **video and motion sensors on one clock**, for training a world model from self-motion (predicting how the view changes when you move).

- One button: Record / Stop.
- Video 640×480 @ 30 fps, H.264, electronic and optical stabilisation off where the phone allows.
- Every video frame keeps the camera's sensor timestamp; gyroscope, accelerometer and game-rotation-vector are logged at the fastest rate the phone allows, with timestamps on the same clock (when the camera reports a REALTIME timestamp source; the app shows ✓ when it does).
- Each recording is saved as `Download/EgoRecorder/ego_YYYYMMDD_HHMMSS.zip` containing:
  `video.mp4`, `video_frames.csv` (frame index → t_ns), `camera_frames.csv` (exposure, rolling-shutter skew, focus), `gyro.csv`, `accel.csv`, `rotation.csv`, `meta.json` (device, lens intrinsics/distortion, clock info, counts).

Install: open the **latest** release on your phone, download `EgoRecorder.apk`, allow "install unknown apps" for your browser when asked.

Built by GitHub Actions on every push (`.github/workflows/build.yml`).
