# EgoRecorder

Two screens:

**1. Learn (opens first).** The phone learns live to predict what its camera will see 0.2 s ahead, from the current view plus its own movement (gyroscope + accelerometer). Everything runs on the phone, in plain Java (`Brain.java`: a small convolutional network with movement-modulated channels (FiLM), hand-written backpropagation, Adam, multithreaded).
- Three views: what it sees now, what it imagined 0.2 s earlier for this moment, and a surprise map (where it was wrong).
- Learning curves for three predictors trained on the same moments: copying the last view (no learning), a blind brain (no movement data) and a brain that knows its movement. The gap between the last two is what self-motion knowledge buys.
- Its first-layer visual filters, live.
- Two independent settings: **Detail** 32 / 64 / 128 px (the network gets one extra level per doubling, so its core is always 8×8 and can follow turns at any detail) and **Brain size** Small / Medium / Large (channel width). Each combination keeps its own saved brain; "New brain" starts over.
- "Blind brain" switch: turn off the comparison brain to learn twice as fast.
- Pink outlines on the live view: regions it could not predict (things moving on their own). Unsupervised, from prediction error.
- It remembers the last ~60 s of views and trains on random moments from them.

**2. Recorder.** Records datasets for training bigger models off the phone:

Android app that records **video and motion sensors on one clock**, for training a world model from self-motion (predicting how the view changes when you move).

- One button: Record / Stop.
- Video 640×480 @ 30 fps, H.264, electronic and optical stabilisation off where the phone allows.
- Every video frame keeps the camera's sensor timestamp; gyroscope, accelerometer and game-rotation-vector are logged at the fastest rate the phone allows, with timestamps on the same clock (when the camera reports a REALTIME timestamp source; the app shows ✓ when it does).
- Each recording is saved as `Download/EgoRecorder/ego_YYYYMMDD_HHMMSS.zip` containing:
  `video.mp4`, `video_frames.csv` (frame index → t_ns), `camera_frames.csv` (exposure, rolling-shutter skew, focus), `gyro.csv`, `accel.csv`, `rotation.csv`, `meta.json` (device, lens intrinsics/distortion, clock info, counts).

Install: open the **latest** release on your phone, download `EgoRecorder.apk`, allow "install unknown apps" for your browser when asked.

Built by GitHub Actions on every push (`.github/workflows/build.yml`).
