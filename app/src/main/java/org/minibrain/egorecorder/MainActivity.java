package org.minibrain.egorecorder;

import android.Manifest;
import android.app.Activity;
import android.content.ContentResolver;
import android.content.ContentValues;
import android.content.pm.PackageManager;
import android.graphics.Color;
import android.graphics.SurfaceTexture;
import android.graphics.drawable.GradientDrawable;
import android.hardware.Sensor;
import android.hardware.SensorEvent;
import android.hardware.SensorEventListener;
import android.hardware.SensorManager;
import android.hardware.camera2.CameraAccessException;
import android.hardware.camera2.CameraCaptureSession;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraDevice;
import android.hardware.camera2.CameraManager;
import android.hardware.camera2.CameraMetadata;
import android.hardware.camera2.CaptureRequest;
import android.hardware.camera2.CaptureResult;
import android.hardware.camera2.TotalCaptureResult;
import android.hardware.camera2.params.StreamConfigurationMap;
import android.media.AudioFormat;
import android.media.AudioRecord;
import android.media.AudioTimestamp;
import android.media.MediaCodec;
import android.media.MediaRecorder;
import android.media.MediaCodecInfo;
import android.media.MediaFormat;
import android.media.MediaMuxer;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.SystemClock;
import android.provider.MediaStore;
import android.util.Range;
import android.util.Size;
import android.view.Gravity;
import android.view.Surface;
import android.view.TextureView;
import android.view.View;
import android.view.WindowManager;
import android.widget.Button;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.TextView;

import java.io.BufferedWriter;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileWriter;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.io.RandomAccessFile;
import java.nio.ByteBuffer;
import java.text.SimpleDateFormat;
import java.util.Arrays;
import java.util.Date;
import java.util.Locale;
import java.util.zip.ZipEntry;
import java.util.zip.ZipOutputStream;

/**
 * EgoRecorder: records video + IMU on one clock, for learning a world model from self-motion.
 * Every encoded video frame keeps the camera's sensor timestamp (ns, same clock as SensorEvent.timestamp
 * when the camera reports SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME), so frames and motion line up exactly.
 */
public class MainActivity extends Activity implements SensorEventListener {
    private static final int W_TARGET = 640, H_TARGET = 480, FPS = 30, BITRATE = 2_500_000;

    private TextureView preview;
    private TextView status;
    private Button recBtn;

    private CameraManager camMgr;
    private CameraDevice camera;
    private CameraCaptureSession session;
    private String camId;
    private CameraCharacteristics chars;
    private Size videoSize;
    private boolean realtimeClock;

    private HandlerThread camThread, sensThread, encThread;
    private Handler camHandler, sensHandler, encHandler;

    private SensorManager sensMgr;
    private Sensor gyro, accel, rotv;

    private volatile boolean recording = false;
    private MediaCodec encoder;
    private Surface encSurface;
    private MediaMuxer muxer;
    private int track = -1;
    private boolean muxStarted = false;
    private File sessionDir;
    private BufferedWriter wGyro, wAccel, wRot, wCap, wVid;
    private long recStartElapsed;
    private int nGyro, nAccel, nFrames, nCap;
    private final Object ioLock = new Object();

    // ---- sound: 48 kHz mono 16-bit WAV, with timestamps on the same boot clock as the camera and motion sensors
    static final int SR = 48000;
    private boolean askedMic = false;
    private AudioRecord audio; private Thread audioThread; private volatile boolean audioOn = false;
    private volatile float audioLevel = 0; private volatile long audioFrames = 0; private BufferedWriter wAudT; private String audioNote = "off";

    // ---------------------------------------------------------------- lifecycle
    @Override
    protected void onCreate(Bundle b) {
        super.onCreate(b);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        FrameLayout root = new FrameLayout(this);
        root.setBackgroundColor(Color.BLACK);
        preview = new TextureView(this);
        root.addView(preview, new FrameLayout.LayoutParams(-1, -1, Gravity.TOP));

        LinearLayout bottom = new LinearLayout(this);
        bottom.setOrientation(LinearLayout.VERTICAL);
        bottom.setGravity(Gravity.CENTER_HORIZONTAL);
        bottom.setPadding(32, 24, 32, 32);
        bottom.setBackgroundColor(0xCC0B110E);
        status = new TextView(this);
        status.setTextColor(0xFFE6F2EA);
        status.setTextSize(15);
        status.setText("Starting camera…");
        bottom.addView(status, new LinearLayout.LayoutParams(-1, -2));
        recBtn = new Button(this);
        recBtn.setText("● Record");
        recBtn.setTextSize(20);
        recBtn.setTextColor(Color.WHITE);
        GradientDrawable bg = new GradientDrawable();
        bg.setCornerRadius(80);
        bg.setColor(0xFFE0245E);
        recBtn.setBackground(bg);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(-1, 180);
        lp.topMargin = 24;
        bottom.addView(recBtn, lp);
        recBtn.setOnClickListener(v -> { if (recording) stopRecording(); else startRecording(); });
        recBtn.setEnabled(false);
        root.addView(bottom, new FrameLayout.LayoutParams(-1, -2, Gravity.BOTTOM));
        LinearLayout outer = new LinearLayout(this); outer.setOrientation(LinearLayout.VERTICAL);
        outer.addView(root, new LinearLayout.LayoutParams(-1, 0, 1));
        outer.addView(Nav.bar(this, 3), new LinearLayout.LayoutParams(-1, -2));
        setContentView(outer);

        camMgr = (CameraManager) getSystemService(CAMERA_SERVICE);
        sensMgr = (SensorManager) getSystemService(SENSOR_SERVICE);
        gyro = sensMgr.getDefaultSensor(Sensor.TYPE_GYROSCOPE);
        accel = sensMgr.getDefaultSensor(Sensor.TYPE_ACCELEROMETER);
        rotv = sensMgr.getDefaultSensor(Sensor.TYPE_GAME_ROTATION_VECTOR);
    }

    @Override
    protected void onResume() {
        super.onResume();
        camThread = new HandlerThread("cam"); camThread.start(); camHandler = new Handler(camThread.getLooper());
        sensThread = new HandlerThread("sens"); sensThread.start(); sensHandler = new Handler(sensThread.getLooper());
        encThread = new HandlerThread("enc"); encThread.start(); encHandler = new Handler(encThread.getLooper());
        boolean cam = checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED;
        boolean mic = checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED;
        if (!cam || (!mic && !askedMic)) { askedMic = true; requestPermissions(new String[]{Manifest.permission.CAMERA, Manifest.permission.RECORD_AUDIO}, 1); }
        else startWhenReady();
    }

    @Override
    public void onRequestPermissionsResult(int rc, String[] p, int[] g) {
        if (checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) startWhenReady();
        else status.setText("Camera permission is needed to record.");
    }

    private void startWhenReady() {
        if (preview.isAvailable()) openCamera();
        else preview.setSurfaceTextureListener(new TextureView.SurfaceTextureListener() {
            public void onSurfaceTextureAvailable(SurfaceTexture s, int w, int h) { openCamera(); }
            public void onSurfaceTextureSizeChanged(SurfaceTexture s, int w, int h) { }
            public boolean onSurfaceTextureDestroyed(SurfaceTexture s) { return true; }
            public void onSurfaceTextureUpdated(SurfaceTexture s) { }
        });
    }

    @Override
    protected void onPause() {
        if (recording) stopRecording();
        sensMgr.unregisterListener(this);
        try { if (session != null) session.close(); } catch (Exception ignored) { }
        if (camera != null) camera.close();
        session = null; camera = null;
        camThread.quitSafely(); sensThread.quitSafely(); encThread.quitSafely();
        super.onPause();
    }

    // ---------------------------------------------------------------- camera
    private void openCamera() {
        try {
            for (String id : camMgr.getCameraIdList()) {
                CameraCharacteristics c = camMgr.getCameraCharacteristics(id);
                Integer f = c.get(CameraCharacteristics.LENS_FACING);
                if (f != null && f == CameraCharacteristics.LENS_FACING_BACK) { camId = id; chars = c; break; }
            }
            if (camId == null) { status.setText("No back camera found."); return; }
            Integer src = chars.get(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE);
            realtimeClock = src != null && src == CameraMetadata.SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME;
            StreamConfigurationMap map = chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP);
            videoSize = pickSize(map.getOutputSizes(MediaCodec.class));
            fitPreview();
            if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) return;
            camMgr.openCamera(camId, new CameraDevice.StateCallback() {
                public void onOpened(CameraDevice d) { camera = d; startSession(null); }
                public void onDisconnected(CameraDevice d) { d.close(); camera = null; }
                public void onError(CameraDevice d, int e) { d.close(); camera = null; ui("Camera error " + e); }
            }, camHandler);
        } catch (CameraAccessException e) {
            status.setText("Cannot open camera: " + e.getMessage());
        }
    }

    private Size pickSize(Size[] sizes) {
        Size best = sizes[0];
        long bestScore = Long.MAX_VALUE;
        for (Size s : sizes) {
            long score = Math.abs((long) s.getWidth() * s.getHeight() - (long) W_TARGET * H_TARGET)
                    + (s.getWidth() * 3 == s.getHeight() * 4 ? 0 : 200_000);
            if (score < bestScore) { bestScore = score; best = s; }
        }
        return best;
    }

    private void fitPreview() {
        // sensor frames are landscape; in this portrait-locked screen they are shown rotated, so height = width * w/h
        int w = getResources().getDisplayMetrics().widthPixels;
        int h = (int) (w * (float) videoSize.getWidth() / videoSize.getHeight());
        runOnUiThread(() -> preview.setLayoutParams(new FrameLayout.LayoutParams(w, h, Gravity.TOP)));
    }

    /** (Re)creates the capture session; encoder surface is added while recording. */
    private void startSession(Surface encoderSurface) {
        if (camera == null) return;
        try {
            if (session != null) { session.close(); session = null; }
            SurfaceTexture st = preview.getSurfaceTexture();
            st.setDefaultBufferSize(videoSize.getWidth(), videoSize.getHeight());
            Surface prev = new Surface(st);
            final CaptureRequest.Builder rb = camera.createCaptureRequest(
                    encoderSurface != null ? CameraDevice.TEMPLATE_RECORD : CameraDevice.TEMPLATE_PREVIEW);
            rb.addTarget(prev);
            if (encoderSurface != null) rb.addTarget(encoderSurface);
            rb.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, new Range<>(FPS, FPS));
            rb.set(CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE, CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE_OFF);
            int[] ois = chars.get(CameraCharacteristics.LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION);
            if (ois != null) for (int m : ois)
                if (m == CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE_OFF)
                    rb.set(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE, CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE_OFF);
            rb.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_VIDEO);
            final CameraCaptureSession.CaptureCallback cb = new CameraCaptureSession.CaptureCallback() {
                @Override
                public void onCaptureCompleted(CameraCaptureSession s, CaptureRequest r, TotalCaptureResult res) {
                    if (!recording) return;
                    Long ts = res.get(CaptureResult.SENSOR_TIMESTAMP);
                    Long exp = res.get(CaptureResult.SENSOR_EXPOSURE_TIME);
                    Long skew = res.get(CaptureResult.SENSOR_ROLLING_SHUTTER_SKEW);
                    Float fd = res.get(CaptureResult.LENS_FOCUS_DISTANCE);
                    Integer oisMode = res.get(CaptureResult.LENS_OPTICAL_STABILIZATION_MODE);
                    line(wCap, ts + "," + res.getFrameNumber() + "," + exp + "," + skew + "," + fd + "," + oisMode);
                    nCap++;
                }
            };
            Surface[] outs = encoderSurface != null ? new Surface[]{prev, encoderSurface} : new Surface[]{prev};
            camera.createCaptureSession(Arrays.asList(outs), new CameraCaptureSession.StateCallback() {
                public void onConfigured(CameraCaptureSession s) {
                    session = s;
                    try { s.setRepeatingRequest(rb.build(), cb, camHandler); } catch (Exception e) { ui("Camera: " + e.getMessage()); }
                    runOnUiThread(() -> { recBtn.setEnabled(true); showIdle(); });
                }
                public void onConfigureFailed(CameraCaptureSession s) { ui("Camera session failed (size " + videoSize + ")"); }
            }, camHandler);
        } catch (Exception e) {
            ui("Camera: " + e.getMessage());
        }
    }

    // ---------------------------------------------------------------- recording
    private void startRecording() {
        recBtn.setEnabled(false);
        try {
            String name = "ego_" + new SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(new Date());
            sessionDir = new File(getExternalFilesDir(null), name);
            sessionDir.mkdirs();
            synchronized (ioLock) {
                wGyro = open("gyro.csv", "t_ns,x_rad_s,y_rad_s,z_rad_s");
                wAccel = open("accel.csv", "t_ns,x_m_s2,y_m_s2,z_m_s2");
                wRot = open("rotation.csv", "t_ns,qx,qy,qz,qw");
                wCap = open("camera_frames.csv", "t_ns,frame_number,exposure_ns,rolling_shutter_skew_ns,focus_diopters,ois_mode");
                wVid = open("video_frames.csv", "video_frame_index,t_ns");
            }
            nGyro = nAccel = nFrames = nCap = 0;

            MediaFormat fmt = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, videoSize.getWidth(), videoSize.getHeight());
            fmt.setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface);
            fmt.setInteger(MediaFormat.KEY_BIT_RATE, BITRATE);
            fmt.setInteger(MediaFormat.KEY_FRAME_RATE, FPS);
            fmt.setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1);
            encoder = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC);
            muxer = new MediaMuxer(new File(sessionDir, "video.mp4").getPath(), MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4);
            Integer orient = chars.get(CameraCharacteristics.SENSOR_ORIENTATION);
            muxer.setOrientationHint(orient == null ? 0 : orient);
            track = -1; muxStarted = false;
            encoder.setCallback(new MediaCodec.Callback() {
                public void onInputBufferAvailable(MediaCodec c, int i) { }
                public void onOutputFormatChanged(MediaCodec c, MediaFormat f) {
                    track = muxer.addTrack(f); muxer.start(); muxStarted = true;
                }
                public void onOutputBufferAvailable(MediaCodec c, int i, MediaCodec.BufferInfo info) {
                    ByteBuffer buf = c.getOutputBuffer(i);
                    boolean config = (info.flags & MediaCodec.BUFFER_FLAG_CODEC_CONFIG) != 0;
                    if (!config && info.size > 0 && muxStarted && buf != null) {
                        muxer.writeSampleData(track, buf, info);
                        line(wVid, nFrames + "," + (info.presentationTimeUs * 1000L));
                        nFrames++;
                    }
                    c.releaseOutputBuffer(i, false);
                    if ((info.flags & MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) finishRecording();
                }
                public void onError(MediaCodec c, MediaCodec.CodecException e) { ui("Encoder error: " + e.getMessage()); }
            }, encHandler);
            encoder.configure(fmt, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE);
            encSurface = encoder.createInputSurface();
            encoder.start();

            int rate = SensorManager.SENSOR_DELAY_FASTEST;
            if (gyro != null) sensMgr.registerListener(this, gyro, rate, sensHandler);
            if (accel != null) sensMgr.registerListener(this, accel, rate, sensHandler);
            if (rotv != null) sensMgr.registerListener(this, rotv, rate, sensHandler);
            startAudio();
            recStartElapsed = SystemClock.elapsedRealtimeNanos();
            recording = true;
            startSession(encSurface);
            recBtn.setText("■ Stop");
            tick();
        } catch (Exception e) {
            recording = false;
            status.setText("Could not start: " + e.getMessage());
            recBtn.setEnabled(true);
        }
    }

    private void stopRecording() {
        if (!recording) return;
        recBtn.setEnabled(false);
        status.setText("Finishing…");
        try { if (session != null) session.stopRepeating(); } catch (Exception ignored) { }
        sensMgr.unregisterListener(this);
        stopAudio();
        try { encoder.signalEndOfInputStream(); } catch (Exception e) { finishRecording(); }
    }

    /** Runs on the encoder thread once the last frame is written. */
    private void finishRecording() {
        recording = false;
        try { encoder.stop(); } catch (Exception ignored) { }
        encoder.release();
        try { if (muxStarted) muxer.stop(); } catch (Exception ignored) { }
        muxer.release();
        if (encSurface != null) encSurface.release();
        synchronized (ioLock) {
            closeQ(wGyro); closeQ(wAccel); closeQ(wRot); closeQ(wCap); closeQ(wVid);
            wGyro = wAccel = wRot = wCap = wVid = null;
        }
        writeMeta();
        final String saved = exportZip();
        startSession(null);
        runOnUiThread(() -> {
            recBtn.setText("● Record");
            recBtn.setEnabled(true);
            status.setText(saved);
        });
    }

    // ---------------------------------------------------------------- sound
    private void startAudio() {
        audioFrames = 0; audioLevel = 0;
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) { audioNote = "off (microphone permission not given)"; return; }
        try {
            int min = AudioRecord.getMinBufferSize(SR, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT);
            audio = new AudioRecord(MediaRecorder.AudioSource.CAMCORDER, SR, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT, Math.max(min * 2, SR / 2));
            if (audio.getState() != AudioRecord.STATE_INITIALIZED) { audio.release(); audio = null; audioNote = "off (microphone unavailable)"; return; }
            synchronized (ioLock) { wAudT = open("audio_timestamps.csv", "sample_index,t_ns"); }
            final File wav = new File(sessionDir, "audio.wav");
            audio.startRecording(); audioOn = true; audioNote = "on";
            audioThread = new Thread(() -> {
                try (RandomAccessFile f = new RandomAccessFile(wav, "rw")) {
                    f.write(new byte[44]);
                    short[] buf = new short[SR / 50]; byte[] bb = new byte[buf.length * 2];
                    AudioTimestamp ts = new AudioTimestamp(); long lastTs = -SR;
                    while (audioOn) {
                        int n = audio.read(buf, 0, buf.length);
                        if (n <= 0) { if (!audioOn) break; continue; }
                        double sq = 0;
                        for (int k = 0; k < n; k++) { short v = buf[k]; bb[2 * k] = (byte) v; bb[2 * k + 1] = (byte) (v >> 8); sq += (double) v * v; }
                        f.write(bb, 0, 2 * n); audioFrames += n;
                        audioLevel = (float) (Math.sqrt(sq / n) / 32768.0);
                        if (audioFrames - lastTs >= SR / 4 && audio.getTimestamp(ts, AudioTimestamp.TIMEBASE_BOOTTIME) == AudioRecord.SUCCESS) {
                            line(wAudT, ts.framePosition + "," + ts.nanoTime); lastTs = audioFrames;
                        }
                    }
                    f.seek(0); f.write(wavHeader(audioFrames * 2));
                } catch (IOException e) { audioNote = "error: " + e.getMessage(); }
            }, "audio");
            audioThread.start();
        } catch (Exception e) { audioNote = "off (" + e.getMessage() + ")"; if (audio != null) { audio.release(); audio = null; } }
    }

    private void stopAudio() {
        if (audio == null) return;
        audioOn = false;
        try { audio.stop(); } catch (Exception ignored) { }
        try { audioThread.join(2000); } catch (InterruptedException ignored) { }
        audio.release(); audio = null;
        synchronized (ioLock) { closeQ(wAudT); wAudT = null; }
    }

    static byte[] wavHeader(long dataBytes) {
        ByteBuffer h = ByteBuffer.allocate(44).order(java.nio.ByteOrder.LITTLE_ENDIAN);
        h.put("RIFF".getBytes()).putInt((int) (36 + dataBytes)).put("WAVE".getBytes()).put("fmt ".getBytes()).putInt(16)
         .putShort((short) 1).putShort((short) 1).putInt(SR).putInt(SR * 2).putShort((short) 2).putShort((short) 16)
         .put("data".getBytes()).putInt((int) dataBytes);
        return h.array();
    }

    // ---------------------------------------------------------------- sensors
    @Override
    public void onSensorChanged(SensorEvent e) {
        if (!recording) return;
        float[] v = e.values;
        int t = e.sensor.getType();
        if (t == Sensor.TYPE_GYROSCOPE) { line(wGyro, e.timestamp + "," + v[0] + "," + v[1] + "," + v[2]); nGyro++; }
        else if (t == Sensor.TYPE_ACCELEROMETER) { line(wAccel, e.timestamp + "," + v[0] + "," + v[1] + "," + v[2]); nAccel++; }
        else if (t == Sensor.TYPE_GAME_ROTATION_VECTOR) {
            float w = v.length > 3 ? v[3] : (float) Math.sqrt(Math.max(0, 1 - v[0] * v[0] - v[1] * v[1] - v[2] * v[2]));
            line(wRot, e.timestamp + "," + v[0] + "," + v[1] + "," + v[2] + "," + w);
        }
    }

    @Override
    public void onAccuracyChanged(Sensor s, int a) { }

    // ---------------------------------------------------------------- files
    private BufferedWriter open(String name, String header) throws IOException {
        BufferedWriter w = new BufferedWriter(new FileWriter(new File(sessionDir, name)), 1 << 16);
        w.write(header); w.newLine();
        return w;
    }

    private void line(BufferedWriter w, String s) {
        synchronized (ioLock) {
            if (w == null) return;
            try { w.write(s); w.newLine(); } catch (IOException ignored) { }
        }
    }

    private static void closeQ(BufferedWriter w) { try { if (w != null) w.close(); } catch (IOException ignored) { } }

    private static String arr(float[] a) {
        if (a == null) return "null";
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < a.length; i++) { if (i > 0) sb.append(','); sb.append(a[i]); }
        return sb.append(']').toString();
    }

    private void writeMeta() {
        try (FileWriter w = new FileWriter(new File(sessionDir, "meta.json"))) {
            float[] intr = chars.get(CameraCharacteristics.LENS_INTRINSIC_CALIBRATION);
            float[] dist = Build.VERSION.SDK_INT >= 28 ? chars.get(CameraCharacteristics.LENS_DISTORTION) : null;
            float[] pose = chars.get(CameraCharacteristics.LENS_POSE_ROTATION);
            float[] trans = chars.get(CameraCharacteristics.LENS_POSE_TRANSLATION);
            float[] focal = chars.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS);
            android.util.SizeF phys = chars.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE);
            android.graphics.Rect active = chars.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE);
            Integer orient = chars.get(CameraCharacteristics.SENSOR_ORIENTATION);
            w.write("{\n");
            w.write("  \"app\": \"EgoRecorder 1.0\",\n");
            w.write("  \"device\": \"" + Build.MANUFACTURER + " " + Build.MODEL + "\",\n");
            w.write("  \"android_sdk\": " + Build.VERSION.SDK_INT + ",\n");
            w.write("  \"camera_id\": \"" + camId + "\",\n");
            w.write("  \"clock\": \"" + (realtimeClock ? "REALTIME (camera and IMU share SystemClock.elapsedRealtimeNanos)" : "UNKNOWN (camera clock may be offset from IMU)") + "\",\n");
            w.write("  \"camera_imu_same_clock\": " + realtimeClock + ",\n");
            w.write("  \"video_size\": [" + videoSize.getWidth() + "," + videoSize.getHeight() + "],\n");
            w.write("  \"fps_target\": " + FPS + ",\n");
            w.write("  \"bitrate\": " + BITRATE + ",\n");
            w.write("  \"sensor_orientation_deg\": " + orient + ",\n");
            w.write("  \"lens_intrinsics_fx_fy_cx_cy_s\": " + arr(intr) + ",\n");
            w.write("  \"lens_distortion\": " + arr(dist) + ",\n");
            w.write("  \"lens_pose_rotation_quat\": " + arr(pose) + ",\n");
            w.write("  \"lens_pose_translation_m\": " + arr(trans) + ",\n");
            w.write("  \"focal_lengths_mm\": " + arr(focal) + ",\n");
            w.write("  \"sensor_physical_size_mm\": " + (phys == null ? "null" : "[" + phys.getWidth() + "," + phys.getHeight() + "]") + ",\n");
            w.write("  \"active_array\": " + (active == null ? "null" : "[" + active.width() + "," + active.height() + "]") + ",\n");
            w.write("  \"gyro\": \"" + (gyro == null ? "none" : gyro.getName() + " / " + gyro.getVendor()) + "\",\n");
            w.write("  \"accel\": \"" + (accel == null ? "none" : accel.getName() + " / " + accel.getVendor()) + "\",\n");
            w.write("  \"audio\": {\"recorded\": \"" + audioNote + "\", \"file\": \"audio.wav\", \"sample_rate\": " + SR + ", \"channels\": 1, \"bits\": 16, \"samples\": " + audioFrames + ", \"timestamps\": \"audio_timestamps.csv maps a sample index to t_ns on the boot clock (same clock as the sensors)\"},\n");
            w.write("  \"counts\": {\"video_frames\": " + nFrames + ", \"camera_frames\": " + nCap + ", \"gyro\": " + nGyro + ", \"accel\": " + nAccel + "},\n");
            w.write("  \"notes\": \"t_ns columns share one clock. video_frames.csv maps each frame of video.mp4 (in order) to its camera sensor timestamp. Axes: Android device coordinates (x right, y up, z out of screen, portrait).\"\n");
            w.write("}\n");
        } catch (IOException ignored) { }
    }

    /** Zips the session into Download/EgoRecorder/ (visible in My Files), then deletes the private copy. */
    private String exportZip() {
        String zipName = sessionDir.getName() + ".zip";
        ContentValues cv = new ContentValues();
        cv.put(MediaStore.MediaColumns.DISPLAY_NAME, zipName);
        cv.put(MediaStore.MediaColumns.MIME_TYPE, "application/zip");
        cv.put(MediaStore.MediaColumns.RELATIVE_PATH, "Download/EgoRecorder");
        ContentResolver cr = getContentResolver();
        Uri uri = cr.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, cv);
        if (uri == null) return "Saved (private folder): " + sessionDir.getPath();
        long bytes = 0;
        try (OutputStream os = cr.openOutputStream(uri); ZipOutputStream zos = new ZipOutputStream(os)) {
            File[] files = sessionDir.listFiles();
            if (files != null) for (File f : files) {
                zos.putNextEntry(new ZipEntry(sessionDir.getName() + "/" + f.getName()));
                try (InputStream in = new FileInputStream(f)) {
                    byte[] b = new byte[1 << 16]; int n;
                    while ((n = in.read(b)) > 0) { zos.write(b, 0, n); bytes += n; }
                }
                zos.closeEntry();
            }
        } catch (IOException e) {
            return "Export failed: " + e.getMessage() + "\nFiles are in " + sessionDir.getPath();
        }
        File[] files = sessionDir.listFiles();
        if (files != null) for (File f : files) f.delete();
        sessionDir.delete();
        return String.format(Locale.US, "Saved Download/EgoRecorder/%s (%.1f MB)\n%d frames · %d gyro · %d accel samples · %.1f s of sound\nReady for the next recording.",
                zipName, bytes / 1e6, nFrames, nGyro, nAccel, audioFrames / (double) SR);
    }

    // ---------------------------------------------------------------- UI
    private void showIdle() {
        status.setText(String.format(Locale.US,
                "Camera %s · %dx%d @ %d fps · stabilization off · sound %s\nClock: %s\nHold the phone upright and move naturally.",
                camId, videoSize.getWidth(), videoSize.getHeight(), FPS,
                checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED ? "on" : "off (no microphone permission)",
                realtimeClock ? "camera and motion sensors share one clock ✓" : "camera clock NOT guaranteed in sync ⚠"));
    }

    private void tick() {
        if (!recording) return;
        double s = (SystemClock.elapsedRealtimeNanos() - recStartElapsed) / 1e9;
        int bars = (int) Math.min(10, Math.max(0, 10 + 20 * Math.log10(audioLevel + 1e-6) / 6));   // −60 dB … 0 dB
        String meter = audio == null ? "sound " + audioNote : "sound " + "▮▮▮▮▮▮▮▮▮▮".substring(0, bars) + "▯▯▯▯▯▯▯▯▯▯".substring(bars);
        status.setText(String.format(Locale.US, "Recording %d:%02d\nvideo %d frames (%.0f fps) · gyro %.0f Hz · accel %.0f Hz\n%s\n%s",
                (int) s / 60, (int) s % 60, nFrames, nFrames / Math.max(s, 0.01), nGyro / Math.max(s, 0.01), nAccel / Math.max(s, 0.01), meter,
                realtimeClock ? "Clock synced ✓" : "Clock sync not guaranteed ⚠"));
        status.postDelayed(this::tick, 500);
    }

    private void ui(String s) { runOnUiThread(() -> status.setText(s)); }
}
