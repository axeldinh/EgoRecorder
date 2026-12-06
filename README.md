# EgoRecorder

Android app that records **video and motion sensors on one clock**, for training a world model from self-motion (predicting how the view changes when you move).

- One button: Record / Stop.
- Video 640×480 @ 30 fps, H.264, electronic and optical stabilisation off where the phone allows.
- Every video frame keeps the camera's sensor timestamp; gyroscope, accelerometer and game-rotation-vector are logged at the fastest rate the phone allows, with timestamps on the same clock (when the camera reports a REALTIME timestamp source; the app shows ✓ when it does).
- Each recording is saved as `Download/EgoRecorder/ego_YYYYMMDD_HHMMSS.zip` containing:
  `video.mp4`, `video_frames.csv` (frame index → t_ns), `camera_frames.csv` (exposure, rolling-shutter skew, focus), `gyro.csv`, `accel.csv`, `rotation.csv`, `meta.json` (device, lens intrinsics/distortion, clock info, counts).

Install: open the **latest** release on your phone, download `EgoRecorder.apk`, allow "install unknown apps" for your browser when asked.

Built by GitHub Actions on every push (`.github/workflows/build.yml`).
