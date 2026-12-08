package org.minibrain.egorecorder;

import android.Manifest;
import android.app.Activity;
import android.content.Context;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.ImageFormat;
import android.graphics.Paint;
import android.graphics.Path;
import android.graphics.Rect;
import android.graphics.RectF;
import android.graphics.SurfaceTexture;
import android.graphics.drawable.GradientDrawable;
import android.hardware.Sensor;
import android.hardware.SensorEvent;
import android.hardware.SensorEventListener;
import android.hardware.SensorManager;
import android.hardware.camera2.CameraCaptureSession;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraDevice;
import android.hardware.camera2.CameraManager;
import android.hardware.camera2.CaptureRequest;
import android.hardware.camera2.params.StreamConfigurationMap;
import android.media.Image;
import android.media.ImageReader;
import android.os.Bundle;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.SystemClock;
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

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.nio.ByteBuffer;
import java.util.Arrays;
import java.util.Locale;
import java.util.Random;

/**
 * Live learning: the phone learns to predict what its camera will see 0.2 s ahead,
 * from the current view plus its own movement (gyroscope + accelerometer).
 * Two brains learn side by side on the same moments: one knows the movement, one is blind to it.
 */
public class LearnActivity extends Activity implements SensorEventListener {
    static final int K = 6;              // horizon in frames (≈0.2 s at 30 fps)
    /** remembered frames: ≈60 s, or ≈30 s at 256 px to keep memory in check */
    static int maxFrames(int res) { return res >= 256 ? 900 : 1800; }
    private volatile int MAXF = 1800;
    static final int MAXI = 1 << 16;     // remembered IMU samples

    // ---- UI
    private TextureView preview;
    private Dash dash;
    private Button pauseBtn;

    // ---- camera
    private CameraManager camMgr;
    private CameraDevice camera;
    private CameraCaptureSession session;
    private ImageReader reader;
    private int sensorOrientation = 90;
    private HandlerThread camThread, sensThread;
    private Handler camHandler, sensHandler;

    // ---- sensors (ring buffers, guarded by imuLock)
    private SensorManager sensMgr;
    private final Object imuLock = new Object();
    private final long[] gT = new long[MAXI], aT = new long[MAXI];
    private final float[] gX = new float[MAXI], gY = new float[MAXI], gZ = new float[MAXI];
    private final float[] aX = new float[MAXI], aY = new float[MAXI], aZ = new float[MAXI];
    private long gN = 0, aN = 0;

    // ---- frames (ring buffer, guarded by frameLock)
    private final Object frameLock = new Object();
    private byte[][] frames = new byte[MAXF][];
    private final long[] frameT = new long[MAXF];
    private long fN = 0;
    private volatile int S = 32;

    // ---- brains & training
    private volatile int resIdx = 0, widthIdx = 1;
    private volatile boolean blindOn = true, useGpu = true;
    private Brain motion, blind;
    private Thread trainer;
    private volatile boolean training = false, paused = false;
    private final Random rnd = new Random();
    /** turn correction: focal length (in units of the view's side) and which way the gyroscope's axes map onto the image */
    private volatile float focal = 0.75f;
    private EgoWarp.Calib calib;

    // shared with the dashboard (written by the trainer thread)
    static final class Snap {
        float[] now, imagined, surprise, filters; int[] moving; int S, C1;
        long steps; double sps; long frames; int batch = 1; int res, width; boolean blindOn = true;
        float[] hCopy = new float[0], hBlind = new float[0], hMotion = new float[0];
        double eCopy, eBlind, eMotion, eTurn, blindShare = 1; boolean calSettled; String engine = ""; String msg = "Point the camera around and move. Learning starts after a few seconds.";
    }
    private volatile Snap snap = new Snap();

    // ================================================================== lifecycle
    @Override protected void onCreate(Bundle b) {
        super.onCreate(b);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(Nav.BG);

        LinearLayout top = new LinearLayout(this);
        top.setPadding(16, 14, 16, 8); top.setGravity(android.view.Gravity.CENTER_VERTICAL);
        LinearLayout head = Nav.header(this, "Learn", "Predicts what the camera sees 0.2 s ahead");
        head.setPadding(12, 0, 0, 0);
        top.addView(head, new LinearLayout.LayoutParams(0, -2, 1));
        sizeBtn = Nav.pill(this, "", false); sizeBtn.setOnClickListener(v -> showSettings());
        top.addView(sizeBtn, new LinearLayout.LayoutParams(-2, 110));
        pauseBtn = Nav.pill(this, "Pause", false);
        pauseBtn.setOnClickListener(v -> { paused = !paused; pauseBtn.setText(paused ? "Resume" : "Pause"); Nav.style(pauseBtn, paused); });
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(-2, 110); lp.leftMargin = 12;
        top.addView(pauseBtn, lp);
        root.addView(top, new LinearLayout.LayoutParams(-1, -2));

        FrameLayout pv = new FrameLayout(this);
        preview = new TextureView(this);
        pv.addView(preview, new FrameLayout.LayoutParams(-1, -1));
        int w = getResources().getDisplayMetrics().widthPixels;
        root.addView(pv, new LinearLayout.LayoutParams(-1, (int) (w * 0.42f)));

        dash = new Dash(this);
        root.addView(dash, new LinearLayout.LayoutParams(-1, 0, 1));
        root.addView(Nav.bar(this, 0), new LinearLayout.LayoutParams(-1, -2));
        setContentView(root);

        camMgr = (CameraManager) getSystemService(CAMERA_SERVICE);
        sensMgr = (SensorManager) getSystemService(SENSOR_SERVICE);
        resIdx = Math.min(Brain.RES.length - 1, getPreferences(MODE_PRIVATE).getInt("res", 0));
        widthIdx = Math.min(Brain.WIDTHS.length - 1, getPreferences(MODE_PRIVATE).getInt("width", 1));
        blindOn = getPreferences(MODE_PRIVATE).getBoolean("blind", true);
        useGpu = getPreferences(MODE_PRIVATE).getBoolean("gpu", true);
        markSize();
    }

    private Button sizeBtn;
    private android.app.AlertDialog settings;

    private void markSize() { sizeBtn.setText(Brain.RES_NAMES[resIdx] + " · " + Brain.WIDTH_NAMES[widthIdx] + "  ⚙"); }

    /** Settings sheet: detail, brain size, engine, comparison brain, speed test, fresh start. */
    private void showSettings() {
        LinearLayout box = new LinearLayout(this); box.setOrientation(LinearLayout.VERTICAL); box.setPadding(36, 24, 36, 12); box.setBackgroundColor(Nav.PANEL);
        box.addView(section("Detail", "How many pixels it sees. More detail = slower learning."));
        LinearLayout r1 = new LinearLayout(this);
        for (int i = 0; i < Brain.RES.length; i++) { final int ri = i; Button bt = Nav.pill(this, Brain.RES_NAMES[i], i == resIdx);
            bt.setOnClickListener(v -> { settings.dismiss(); switchConfig(ri, widthIdx); }); r1.addView(bt, cell()); }
        box.addView(r1);
        box.addView(section("Brain size", "More neurons can learn more, but each step takes longer."));
        for (int row = 0; row < 2; row++) {
            LinearLayout r = new LinearLayout(this);
            for (int i = row * 3; i < Math.min(Brain.WIDTHS.length, row * 3 + 3); i++) { final int wi = i;
                Button bt = Nav.pill(this, Brain.WIDTH_NAMES[i] + "\n" + human(Brain.paramsFor(resIdx, i)), i == widthIdx); bt.setTextSize(12);
                bt.setOnClickListener(v -> { settings.dismiss(); switchConfig(resIdx, wi); }); r.addView(bt, cell()); }
            box.addView(r);
        }
        box.addView(section("Options", null));
        LinearLayout r3 = new LinearLayout(this);
        Button gpuB = Nav.pill(this, useGpu ? "GPU: on" : "GPU: off", useGpu);
        gpuB.setOnClickListener(v -> { settings.dismiss(); useGpu = !useGpu; getPreferences(MODE_PRIVATE).edit().putBoolean("gpu", useGpu).apply(); stopBrains(true); startBrains(); });
        Button blindB = Nav.pill(this, blindOn ? "Blind twin: on" : "Blind twin: off", blindOn);
        blindB.setOnClickListener(v -> { blindOn = !blindOn; Nav.style(blindB, blindOn); blindB.setText(blindOn ? "Blind twin: on" : "Blind twin: off");
            getPreferences(MODE_PRIVATE).edit().putBoolean("blind", blindOn).apply(); });
        r3.addView(gpuB, cell()); r3.addView(blindB, cell());
        box.addView(r3);
        TextView hint = new TextView(this); hint.setTextColor(Nav.MUTED); hint.setTextSize(11); hint.setPadding(6, 4, 6, 8);
        hint.setText("The blind twin learns without knowing how the phone moved, to show what motion adds. Turn it off to learn twice as fast.");
        box.addView(hint);
        LinearLayout r4 = new LinearLayout(this);
        Button speed = Nav.pill(this, "Speed test", false); speed.setOnClickListener(v -> { settings.dismiss(); speedTest(); });
        Button fresh = Nav.pill(this, "New brain", false);
        fresh.setOnClickListener(v -> new android.app.AlertDialog.Builder(this).setTitle("Start a new brain?")
                .setMessage("This erases what the " + Brain.RES_NAMES[resIdx] + " " + Brain.WIDTH_NAMES[widthIdx] + " brain has learned.")
                .setPositiveButton("Erase", (d, x) -> { settings.dismiss(); resetBrain(); }).setNegativeButton("Cancel", null).show());
        r4.addView(speed, cell()); r4.addView(fresh, cell());
        box.addView(r4);
        android.widget.ScrollView sv = new android.widget.ScrollView(this); sv.addView(box);
        settings = new android.app.AlertDialog.Builder(this).setView(sv).create();
        settings.show();
    }
    private LinearLayout.LayoutParams cell() { LinearLayout.LayoutParams l = new LinearLayout.LayoutParams(0, -2, 1); l.setMargins(6, 6, 6, 6); return l; }
    private LinearLayout section(String title, String sub) {
        LinearLayout h = new LinearLayout(this); h.setOrientation(LinearLayout.VERTICAL); h.setPadding(6, 18, 6, 4);
        TextView t = new TextView(this); t.setText(title); t.setTextColor(Color.WHITE); t.setTextSize(15); h.addView(t);
        if (sub != null) { TextView s2 = new TextView(this); s2.setText(sub); s2.setTextColor(Nav.MUTED); s2.setTextSize(11); h.addView(s2); }
        return h;
    }
    static String human(long n) { return n >= 1_000_000 ? String.format(Locale.US, "%.1fM", n / 1e6) : n >= 1000 ? (n / 1000) + "k" : String.valueOf(n); }

    @Override protected void onResume() {
        super.onResume();
        camThread = new HandlerThread("cam"); camThread.start(); camHandler = new Handler(camThread.getLooper());
        sensThread = new HandlerThread("imu"); sensThread.start(); sensHandler = new Handler(sensThread.getLooper());
        Sensor g = sensMgr.getDefaultSensor(Sensor.TYPE_GYROSCOPE), a = sensMgr.getDefaultSensor(Sensor.TYPE_ACCELEROMETER);
        if (g != null) sensMgr.registerListener(this, g, SensorManager.SENSOR_DELAY_FASTEST, sensHandler);
        if (a != null) sensMgr.registerListener(this, a, SensorManager.SENSOR_DELAY_FASTEST, sensHandler);
        startBrains();
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED)
            requestPermissions(new String[]{Manifest.permission.CAMERA}, 1);
        else whenPreviewReady();
    }

    @Override public void onRequestPermissionsResult(int rc, String[] p, int[] r) {
        if (r.length > 0 && r[0] == PackageManager.PERMISSION_GRANTED) whenPreviewReady();
    }

    private void whenPreviewReady() {
        if (preview.isAvailable()) openCamera();
        else preview.setSurfaceTextureListener(new TextureView.SurfaceTextureListener() {
            public void onSurfaceTextureAvailable(SurfaceTexture s, int w, int h) { openCamera(); }
            public void onSurfaceTextureSizeChanged(SurfaceTexture s, int w, int h) { }
            public boolean onSurfaceTextureDestroyed(SurfaceTexture s) { return true; }
            public void onSurfaceTextureUpdated(SurfaceTexture s) { }
        });
    }

    @Override protected void onPause() {
        stopBrains(true);
        sensMgr.unregisterListener(this);
        try { if (session != null) session.close(); } catch (Exception ignored) { }
        if (camera != null) camera.close();
        if (reader != null) reader.close();
        session = null; camera = null; reader = null;
        camThread.quitSafely(); sensThread.quitSafely();
        super.onPause();
    }

    // ================================================================== camera
    private void openCamera() {
        try {
            String id = null; CameraCharacteristics ch = null;
            for (String c : camMgr.getCameraIdList()) {
                CameraCharacteristics cc = camMgr.getCameraCharacteristics(c);
                Integer f = cc.get(CameraCharacteristics.LENS_FACING);
                if (f != null && f == CameraCharacteristics.LENS_FACING_BACK) { id = c; ch = cc; break; }
            }
            if (id == null) return;
            Integer so = ch.get(CameraCharacteristics.SENSOR_ORIENTATION);
            sensorOrientation = so == null ? 90 : so;
            StreamConfigurationMap map = ch.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP);
            Size ys = pick(map.getOutputSizes(ImageFormat.YUV_420_888), 640, 480);
            focal = focalOf(ch, ys);
            getPreferences(MODE_PRIVATE).edit().putFloat("focal", focal).apply();
            reader = ImageReader.newInstance(ys.getWidth(), ys.getHeight(), ImageFormat.YUV_420_888, 4);
            reader.setOnImageAvailableListener(this::onImage, camHandler);
            final CameraCharacteristics chf = ch;
            if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) return;
            camMgr.openCamera(id, new CameraDevice.StateCallback() {
                public void onOpened(CameraDevice d) { camera = d; startSession(chf, ys); }
                public void onDisconnected(CameraDevice d) { d.close(); camera = null; }
                public void onError(CameraDevice d, int e) { d.close(); camera = null; }
            }, camHandler);
        } catch (Exception e) { setMsg("Camera error: " + e.getMessage()); }
    }

    /** Focal length in units of the centre square's side (the brain's view), from the lens calibration or the lens and sensor sizes. */
    static float focalOf(CameraCharacteristics ch, Size ys) {
        int W = ys.getWidth(), side = Math.min(W, ys.getHeight());
        try {
            float[] in = ch.get(CameraCharacteristics.LENS_INTRINSIC_CALIBRATION);
            android.graphics.Rect act = ch.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE);
            if (in != null && act != null && in[0] > 0 && act.width() > 0) { float f = in[0] * W / act.width() / side; if (f > 0.3f && f < 3f) return f; }
            float[] fl = ch.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS);
            android.util.SizeF ph = ch.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE);
            if (fl != null && fl.length > 0 && ph != null && ph.getWidth() > 0) { float f = fl[0] / ph.getWidth() * W / side; if (f > 0.3f && f < 3f) return f; }
        } catch (Exception ignored) { }
        return 0.75f * W / side;   // a typical main camera (~67° across)
    }

    private static Size pick(Size[] sizes, int w, int h) {
        Size best = sizes[0]; long bs = Long.MAX_VALUE;
        for (Size s : sizes) {
            long sc = Math.abs((long) s.getWidth() * s.getHeight() - (long) w * h) + (s.getWidth() * 3 == s.getHeight() * 4 ? 0 : 100_000);
            if (sc < bs) { bs = sc; best = s; }
        }
        return best;
    }

    private void startSession(CameraCharacteristics ch, Size ys) {
        try {
            SurfaceTexture st = preview.getSurfaceTexture();
            st.setDefaultBufferSize(ys.getWidth(), ys.getHeight());
            Surface prev = new Surface(st);
            CaptureRequest.Builder rb = camera.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW);
            rb.addTarget(prev); rb.addTarget(reader.getSurface());
            rb.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, new Range<>(30, 30));
            rb.set(CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE, CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE_OFF);
            int[] ois = ch.get(CameraCharacteristics.LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION);
            if (ois != null) for (int m : ois) if (m == CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE_OFF)
                rb.set(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE, CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE_OFF);
            camera.createCaptureSession(Arrays.asList(prev, reader.getSurface()), new CameraCaptureSession.StateCallback() {
                public void onConfigured(CameraCaptureSession s) {
                    session = s;
                    try { s.setRepeatingRequest(rb.build(), null, camHandler); } catch (Exception ignored) { }
                }
                public void onConfigureFailed(CameraCaptureSession s) { setMsg("Camera session failed"); }
            }, camHandler);
        } catch (Exception e) { setMsg("Camera error: " + e.getMessage()); }
    }

    /** Camera frame → upright, centre-square colour view (brightness S×S + two half-size colour planes, see Colour). */
    private void onImage(ImageReader r) {
        Image im = r.acquireNextImage();
        if (im == null) return;
        try {
            int s = S;
            Image.Plane[] pl = im.getPlanes();
            byte[] f = Colour.fromYuv(pl[0].getBuffer(), pl[0].getRowStride(), pl[0].getPixelStride(), pl[1].getBuffer(), pl[1].getRowStride(), pl[1].getPixelStride(),
                    pl[2].getBuffer(), pl[2].getRowStride(), pl[2].getPixelStride(), im.getWidth(), im.getHeight(), sensorOrientation, s);
            synchronized (frameLock) {
                if (s != S) return;
                int k = (int) (fN % MAXF);
                frames[k] = f; frameT[k] = im.getTimestamp(); fN++;
            }
        } finally { im.close(); }
    }

    // ================================================================== IMU
    @Override public void onSensorChanged(SensorEvent e) {
        synchronized (imuLock) {
            if (e.sensor.getType() == Sensor.TYPE_GYROSCOPE) {
                int k = (int) (gN % MAXI); gT[k] = e.timestamp; gX[k] = e.values[0]; gY[k] = e.values[1]; gZ[k] = e.values[2]; gN++;
            } else {
                int k = (int) (aN % MAXI); aT[k] = e.timestamp; aX[k] = e.values[0]; aY[k] = e.values[1]; aZ[k] = e.values[2]; aN++;
            }
        }
    }
    @Override public void onAccuracyChanged(Sensor s, int a) { }

    /** Movement between two frame times: integrated rotation (rad, ×4) and mean acceleration (g). Null if not covered yet. */
    private float[] action(long t0, long t1) {
        float[] a = new float[Brain.A];
        synchronized (imuLock) {
            if (gN == 0 || gT[(int) ((gN - 1) % MAXI)] < t1) return null;
            long lo = Math.max(0, gN - MAXI);
            if (gT[(int) (lo % MAXI)] > t0) return null;
            long prev = -1;
            for (long q = gN - 1; q >= lo; q--) {
                int k = (int) (q % MAXI); long t = gT[k];
                if (t <= t0) break;
                if (t <= t1) {
                    long tp = q > lo ? gT[(int) ((q - 1) % MAXI)] : t;
                    float dt = Math.max(0, Math.min(t, t1) - Math.max(tp, t0)) * 1e-9f;
                    a[0] += gX[k] * dt * 4; a[1] += gY[k] * dt * 4; a[2] += gZ[k] * dt * 4;
                }
            }
            int n = 0; long la = Math.max(0, aN - MAXI);
            for (long q = aN - 1; q >= la; q--) {
                int k = (int) (q % MAXI); long t = aT[k];
                if (t < t0) break;
                if (t <= t1) { a[3] += aX[k]; a[4] += aY[k]; a[5] += aZ[k]; n++; }
            }
            if (n > 0) { a[3] /= n * 9.81f; a[4] /= n * 9.81f; a[5] /= n * 9.81f; }
        }
        return a;
    }

    // ================================================================== brains
    private File brainFile(String kind) { return new File(getFilesDir(), "brain_" + kind + "_r" + resIdx + "_w" + widthIdx + ".bin"); }

    private float[] toF(byte[] b) { return Colour.toF(b, S); }

    private void startBrains() {
        int threads = Math.max(1, Math.min(6, Runtime.getRuntime().availableProcessors() - 1));
        S = Brain.RES[resIdx];
        synchronized (frameLock) { MAXF = maxFrames(S); frames = new byte[MAXF][]; fN = 0; }
        motion = new Brain(resIdx, widthIdx, 1, threads); blind = new Brain(resIdx, widthIdx, 1, threads);
        calib = new EgoWarp.Calib(getPreferences(MODE_PRIVATE).getInt("signs", EgoWarp.DEFAULT_SIGNS));
        Snap sn = new Snap();
        long[] st = new long[1];
        loadBrain(motion, "motion", st); loadBrain(blind, "blind", null);
        float[][] h = loadHistory();
        if (h != null) { sn.hCopy = h[0]; sn.hBlind = h[1]; sn.hMotion = h[2]; }
        sn.steps = st[0]; sn.res = resIdx; sn.width = widthIdx;
        snap = sn;
        training = true;
        trainer = new Thread(this::trainLoop, "trainer");
        trainer.setPriority(Thread.NORM_PRIORITY - 1);
        trainer.start();
    }

    private void stopBrains(boolean save) {
        training = false;
        if (trainer != null) { try { trainer.join(15000); } catch (InterruptedException ignored) { } }
        if (save && motion != null) { saveBrain(motion, "motion"); saveBrain(blind, "blind"); saveHistory(); }
        if (motion != null) { motion.shutdown(); blind.shutdown(); }
        motion = blind = null;
    }

    private void switchConfig(int ri, int wi) {
        if (ri == resIdx && wi == widthIdx) return;
        stopBrains(true);
        resIdx = ri; widthIdx = wi;
        getPreferences(MODE_PRIVATE).edit().putInt("res", ri).putInt("width", wi).apply();
        markSize();
        startBrains();
    }

    private void resetBrain() {
        stopBrains(false);
        brainFile("motion").delete(); brainFile("blind").delete(); brainFile("history").delete();
        startBrains();
    }

    private void loadBrain(Brain b, String kind, long[] stepsOut) {
        File f = brainFile(kind);
        if (!f.exists()) return;
        try (DataInputStream in = new DataInputStream(new BufferedInputStream(new FileInputStream(f)))) {
            if (b.load(in) && stepsOut != null) stepsOut[0] = b.t;
        } catch (Exception ignored) { }
    }

    private void saveBrain(Brain b, String kind) {
        try (DataOutputStream o = new DataOutputStream(new BufferedOutputStream(new FileOutputStream(brainFile(kind))))) { b.save(o); }
        catch (Exception ignored) { }
    }

    private void saveHistory() {
        Snap s = snap;
        try (DataOutputStream o = new DataOutputStream(new BufferedOutputStream(new FileOutputStream(brainFile("history"))))) {
            o.writeInt(s.hCopy.length);
            for (float[] arr : new float[][]{s.hCopy, s.hBlind, s.hMotion}) for (float x : arr) o.writeFloat(x);
        } catch (Exception ignored) { }
    }

    private float[][] loadHistory() {
        File f = brainFile("history");
        if (!f.exists()) return null;
        try (DataInputStream in = new DataInputStream(new BufferedInputStream(new FileInputStream(f)))) {
            int n = in.readInt(); float[][] h = new float[3][n];
            for (int a = 0; a < 3; a++) for (int k = 0; k < n; k++) h[a][k] = in.readFloat();
            return h;
        } catch (Exception e) { return null; }
    }

    private void setMsg(String m) { Snap s = snap; s.msg = m; dash.postInvalidate(); }

    /** The learning loop: sample moments from the last minute, learn, and refresh the visuals. */
    /** Sets up the GPU engine (with a self-test against the CPU engine), runs the learning loop, then brings everything back from the GPU. */
    private void trainLoop() {
        int B = Brain.batchFor(resIdx, widthIdx);
        Brain mo = motion, bl = blind;
        String engine = NativeConv.OK ? "native CPU" : "Java CPU";
        GpuApi gpu = null; GpuBrain gm = null, gbl = null;
        if (useGpu) {
            try {
                String key = "kern_r" + resIdx + "_w" + widthIdx, pref = getPreferences(MODE_PRIVATE).getString(key, null);
                int kind = -1;
                if (pref != null) for (int k = 0; k < 3; k++) if (pref.equals(GpuBrain.KIND_NAMES[k])) kind = k;
                if (kind < 0) { setMsg("Finding the fastest way to run this brain on the GPU…"); Bench bn = bench(mo, B); kind = bn.best; if (kind < 0) throw new IllegalStateException(bn.err[1]); }
                String err = null;
                // the chosen kernels first; if they don't match the CPU maths on this GPU, try the others
                for (int k : new int[]{kind, GpuBrain.SIMPLE, GpuBrain.TEXTURE, GpuBrain.TILED}) {
                    try { gpu = new AndroidGpu(); gm = new GpuBrain(mo, gpu, B, k); err = gpuSelfTest(mo, gm, B); }
                    catch (Throwable t) { err = t.getMessage(); }
                    if (err == null) { kind = k; break; }
                    if (gpu != null) try { gpu.release(); } catch (Throwable ignored) { }
                    gpu = null; gm = null;
                }
                if (err != null) throw new IllegalStateException(err);
                getPreferences(MODE_PRIVATE).edit().putString(key, GpuBrain.KIND_NAMES[kind]).apply();
                // more views per step: the GPU's time is mostly the number of passes, not their size; keep the batch that
                // learns the most views per second (measured once per brain size on this phone)
                String bkey = "batch_r" + resIdx + "_w" + widthIdx; int nb = getPreferences(MODE_PRIVATE).getInt(bkey, 0);
                if (nb == 0) { setMsg("Finding how many views per step suit this GPU…"); gm.gl.release(); gpu = null; gm = null; nb = chooseBatch(mo, kind); getPreferences(MODE_PRIVATE).edit().putInt(bkey, nb).apply(); }
                if (nb != B || gm == null) {
                    if (gpu != null) gpu.release();
                    B = nb; gpu = new AndroidGpu(); gm = new GpuBrain(mo, gpu, B, kind);
                    err = gpuSelfTest(mo, gm, B); if (err != null) throw new IllegalStateException(err);
                }
                mo.lr = Brain.lrFor(B);
                // the blind twin learns on the processor at the same time as the GPU trains the main brain
                engine = "GPU, " + GpuBrain.KIND_NAMES[kind] + " kernels, " + B + " views/step (" + gpu.renderer() + "); blind twin on the CPU alongside";
            } catch (Throwable e) {
                if (gpu != null) try { gpu.release(); } catch (Throwable ignored) { }
                gpu = null; gm = gbl = null; B = Brain.batchFor(resIdx, widthIdx); mo.lr = Brain.lrFor(B);
                String m = e.getMessage() == null ? e.getClass().getSimpleName() : e.getMessage();
                engine = (NativeConv.OK ? "native CPU" : "Java CPU") + " (GPU off: " + (m.length() > 40 ? m.substring(0, 40) + "…" : m) + ")";
            }
        }
        try { trainLoopBody(B, gm, gbl, engine); }
        finally {
            if (gm != null) try { gm.syncAll(); } catch (Throwable ignored) { }
            if (gpu != null) try { gpu.release(); } catch (Throwable ignored) { }
        }
    }

    /** Times each batch size worth trying with the chosen kernels; keeps a bigger one only if it learns ≥15% more views/s. */
    static int chooseBatch(Brain br, int kind) {
        int[] opts = Brain.batchOptions(br.resIdx, br.widthIdx); int best = opts[0]; double bestV = 0; int t0 = br.t;
        for (int B : opts) {
            GpuApi g = null; double v = 0;
            try {
                g = new AndroidGpu(); GpuBrain gb = new GpuBrain(br, g, B, kind);
                int n = br.K * br.S * br.S; float[][] xs = new float[B][n], ys = new float[B][n], as = new float[B][Brain.A];
                gb.train(xs, as, ys); g.finish();
                long s0 = System.nanoTime(); int steps = 0;
                while (steps < 2 || (steps < 20 && System.nanoTime() - s0 < 1_500_000_000L)) { gb.train(xs, as, ys); g.finish(); steps++; }
                v = steps * B / ((System.nanoTime() - s0) / 1e9);
            } catch (Throwable e) { v = 0; }
            finally { if (g != null) try { g.release(); } catch (Throwable ignored) { } br.t = t0; }
            if (bestV == 0 && B == opts[0]) bestV = v;
            else if (v >= 1.15 * bestV) { best = B; bestV = v; }
        }
        return best;
    }

    /** Result of timing the three GPU kernel sets: views learned per second (0 = failed, with the reason). */
    static final class Bench { double[] sps = new double[3]; String[] err = new String[3]; int best = -1; }

    /** Times every GPU kernel set on this brain (on GPU copies; the brain itself is untouched). */
    static Bench bench(Brain br, int B) {
        Bench r = new Bench(); int t0 = br.t; double bestS = 0;
        for (int k = 0; k < 3; k++) {
            GpuApi g = null;
            try {
                g = new AndroidGpu(); GpuBrain gb = new GpuBrain(br, g, B, k);
                int n = br.K * br.S * br.S; Random rr = new Random(1);
                float[][] xs = new float[B][n], ys = new float[B][n], as = new float[B][Brain.A];
                for (int b = 0; b < B; b++) for (int q = 0; q < n; q++) { xs[b][q] = rr.nextFloat(); ys[b][q] = rr.nextFloat(); }
                gb.train(xs, as, ys); g.finish();
                long s0 = System.nanoTime(); int steps = 0;
                while (steps < 2 || (steps < 20 && System.nanoTime() - s0 < 1_500_000_000L)) { gb.train(xs, as, ys); g.finish(); steps++; }
                r.sps[k] = steps * B / ((System.nanoTime() - s0) / 1e9);
                if (r.sps[k] > bestS) { bestS = r.sps[k]; r.best = k; }
            } catch (Throwable e) { r.sps[k] = 0; r.err[k] = e.getMessage() == null ? e.getClass().getSimpleName() : e.getMessage(); }
            finally { if (g != null) try { g.release(); } catch (Throwable ignored) { } br.t = t0; }
        }
        if (r.best < 0 && r.err[1] == null) r.err[1] = "no kernel set ran";
        return r;
    }

    /** Where one learning step's GPU time goes, kernel by kernel. */
    static String profile(Brain br, int B, int kind) {
        GpuApi g = null; int t0 = br.t;
        try {
            g = new AndroidGpu(); ProfGpu pg = new ProfGpu(g); GpuBrain gb = new GpuBrain(br, pg, B, kind);
            int n = br.K * br.S * br.S; Random rr = new Random(1);
            float[][] xs = new float[B][n], ys = new float[B][n], as = new float[B][Brain.A];
            for (int b = 0; b < B; b++) for (int q = 0; q < n; q++) { xs[b][q] = rr.nextFloat(); ys[b][q] = rr.nextFloat(); }
            gb.train(xs, as, ys); pg.reset();
            for (int s = 0; s < 3; s++) gb.train(xs, as, ys);
            return pg.report(3, 8);
        } catch (Throwable e) { return "profile failed: " + e.getMessage(); }
        finally { if (g != null) try { g.release(); } catch (Throwable ignored) { } br.t = t0; }
    }

    /** Measures learning speed on this phone for several brain sizes, shows a table, and remembers the faster GPU kernels. */
    private void speedTest() {
        stopBrains(true);
        TextView out = new TextView(this); out.setTextColor(Color.WHITE); out.setTextSize(12); out.setTypeface(android.graphics.Typeface.MONOSPACE); out.setPadding(40, 30, 40, 10);
        out.setText("Measuring… keep the app open (about a minute).");
        android.widget.ScrollView osv = new android.widget.ScrollView(this); osv.addView(out);
        android.app.AlertDialog dlg = new android.app.AlertDialog.Builder(this).setTitle("Speed test").setView(osv).setCancelable(false)
                .setPositiveButton("Done", null).create();
        dlg.show(); dlg.getButton(android.app.AlertDialog.BUTTON_POSITIVE).setEnabled(false);
        final int ri0 = resIdx, wi0 = widthIdx;
        new Thread(() -> {
            StringBuilder sb = new StringBuilder("views/s  tiled · simple · texture (GPU) · CPU\n\n");
            final String[] prof = new String[1];
            java.util.LinkedHashSet<String> cfgs = new java.util.LinkedHashSet<>();
            for (int w = 0; w < Brain.WIDTHS.length; w++) cfgs.add(ri0 + "," + w);
            for (int r = 0; r < Brain.RES.length; r++) cfgs.add(r + "," + wi0);
            for (String c : cfgs) {
                int ri = Integer.parseInt(c.split(",")[0]), wi = Integer.parseInt(c.split(",")[1]), B = Brain.batchFor(ri, wi);
                Brain br = new Brain(ri, wi, 1, Math.max(1, Math.min(6, Runtime.getRuntime().availableProcessors() - 1)));
                Bench k = bench(br, B);
                // CPU: one batch, timed
                int n = br.K * br.S * br.S; float[][] xs = new float[B][n], ys = new float[B][n], as = new float[B][Brain.A];
                long s0 = System.nanoTime(); br.train(xs, as, ys); double cpu = B / ((System.nanoTime() - s0) / 1e9);
                if (k.best >= 0) getPreferences(MODE_PRIVATE).edit().putString("kern_r" + ri + "_w" + wi, GpuBrain.KIND_NAMES[k.best]).remove("batch_r" + ri + "_w" + wi).apply();
                sb.append(String.format(Locale.US, "%-6s %-5s %4.0f · %4.0f · %4.0f · %4.0f%n", Brain.RES_NAMES[ri], Brain.WIDTH_NAMES[wi], k.sps[0], k.sps[1], k.sps[2], cpu));
                for (int q = 0; q < 3; q++) if (k.err[q] != null && k.sps[q] == 0) {
                    String m = k.err[q]; sb.append("   ").append(GpuBrain.KIND_NAMES[q]).append(": ").append(m.length() > 60 ? m.substring(0, 60) + "…" : m).append('\n'); }
                if (ri == ri0 && wi == wi0 && k.best >= 0) prof[0] = profile(br, B, k.best);
                br.shutdown();
                final String txt = sb.toString(); runOnUiThread(() -> out.setText(txt + "\nmeasuring…"));
            }
            sb.append("\nThe app now uses the fastest GPU kernels for each size.\n");
            if (prof[0] != null) sb.append("\nWhere the GPU time goes (").append(Brain.RES_NAMES[ri0]).append(" ").append(Brain.WIDTH_NAMES[wi0]).append("):\n").append(prof[0]);
            final String txt = sb.toString();
            runOnUiThread(() -> { out.setText(txt); out.setTextIsSelectable(true); dlg.getButton(android.app.AlertDialog.BUTTON_POSITIVE).setEnabled(true);
                dlg.setOnDismissListener(d -> startBrains()); });
        }, "speedtest").start();
    }

    /** Compares the GPU gradients with the verified CPU engine on a random batch; returns null if they agree. */
    private static String gpuSelfTest(Brain b, GpuBrain g, int B) {
        Random r = new Random(5); int n = b.K * b.S * b.S;
        float[][] xs = new float[B][n], ys = new float[B][n], as = new float[B][Brain.A];
        for (int i = 0; i < B; i++) { for (int k = 0; k < n; k++) { xs[i][k] = r.nextFloat(); ys[i][k] = r.nextFloat(); } for (int k = 0; k < Brain.A; k++) as[i][k] = (float) r.nextGaussian() * 0.3f; }
        float[] gc = new float[b.P.length];
        for (int i = 0; i < B; i++) { Brain.Pass p = b.new Pass(xs[i], as[i]); p.forward(); p.backward(ys[i], gc); }
        float[] gg = g.gradients(xs, as, ys);
        double num = 0, den = 0; for (int k = 0; k < gc.length; k++) { double d = gc[k] - gg[k]; num += d * d; den += (double) gc[k] * gc[k]; }
        double rel = Math.sqrt(num / Math.max(den, 1e-30));
        return rel < 1e-3 ? null : String.format(Locale.US, "self-test mismatch %.1e", rel);
    }

    private void trainLoopBody(final int B, GpuBrain gm, GpuBrain unused, String engine) {
        Brain mo = motion, bl = blind;
        Snap prev = snap;
        double eC = prev.eCopy, eB = prev.eBlind, eM = prev.eMotion;
        long steps = prev.steps, t0 = SystemClock.elapsedRealtime(), s0 = steps;
        float[] hC = prev.hCopy, hB = prev.hBlind, hM = prev.hMotion;
        String msg = prev.msg;
        java.util.concurrent.ExecutorService blindExec = java.util.concurrent.Executors.newSingleThreadExecutor();
        try { trainSteps(B, gm, engine, mo, bl, prev, eC, eB, eM, steps, t0, s0, hC, hB, hM, msg, blindExec); }
        finally { blindExec.shutdownNow(); }
    }

    private void trainSteps(final int B, GpuBrain gm, String engine, Brain mo, Brain bl, Snap prev, double eC, double eB, double eM, long steps, long t0, long s0,
                            float[] hC, float[] hB, float[] hM, String msg, java.util.concurrent.ExecutorService blindExec) {
        long lastViz = 0, lastHist = 0; double eT = 0; boolean calSaved = false;
        java.util.concurrent.Future<Float> blindPending = null;   // the blind twin's step on the processor, if still running
        long viewsM = 0, viewsB = 0;   // views each brain has learned from since this start
        while (training) {
            long nowMs = SystemClock.elapsedRealtime();
            // ---- gather a batch of (view, movement, view 0.2 s later)
            // xs: the view as it was; xw: the same view turned the way the gyroscope says the phone turned (what the motion brain gets)
            float[][] xs = new float[B][], xw = new float[B][], as = new float[B][], ys = new float[B][], zs = new float[B][];
            int got = 0; long avail;
            synchronized (frameLock) { avail = fN; }
            if (!paused && avail > K + 30) {
                for (int tries = 0; tries < B * 4 && got < B; tries++) {
                    long lo = Math.max(0, avail - MAXF + 2), hi = avail - 1 - K;
                    if (hi <= lo) break;
                    long i = lo + (long) (rnd.nextDouble() * (hi - lo));
                    byte[] xb, yb; long ti, tj;
                    synchronized (frameLock) {
                        xb = frames[(int) (i % MAXF)]; yb = frames[(int) ((i + K) % MAXF)];
                        ti = frameT[(int) (i % MAXF)]; tj = frameT[(int) ((i + K) % MAXF)];
                    }
                    if (xb == null || yb == null || xb.length != Colour.bytes(mo.S) || tj - ti > 400_000_000L || tj <= ti) continue;
                    float[] x = toF(xb), y = toF(yb);
                    float[] a = action(ti, tj);
                    if (a == null) continue;
                    xs[got] = x; ys[got] = y; as[got] = a; zs[got] = new float[Brain.A];
                    xw[got] = EgoWarp.warp(x, mo.S, focal, a, calib.signs()); got++;
                }
            }
            if (got == B) {
                float lm, lb = (float) eB;
                boolean useBlind = blindOn, blindGot = false;
                try {
                    // With the GPU on the main brain, the blind twin learns on the processor alongside, from the same moments,
                    // but never holds the GPU up: if its last step is still running, this batch goes without it.
                    if (useBlind && gm != null) {
                        if (blindPending != null && blindPending.isDone()) { lb = blindPending.get(); blindGot = true; blindPending = null; viewsB += Math.min(B, Brain.batchFor(resIdx, widthIdx)); }
                        if (blindPending == null) {
                            int nb = Math.min(B, Brain.batchFor(resIdx, widthIdx));
                            final float[][] fx = Arrays.copyOf(xs, nb), fz = Arrays.copyOf(zs, nb), fy = Arrays.copyOf(ys, nb);
                            blindPending = blindExec.submit(() -> bl.train(fx, fz, fy));
                        }
                    }
                    lm = gm != null ? gm.train(xw, as, ys) : mo.train(xw, as, ys);
                    if (useBlind && gm == null) { lb = bl.train(xs, zs, ys); blindGot = true; viewsB += B; }
                    viewsM += B;
                }
                catch (Exception e) { blindExec.shutdownNow(); return; }   // brain was shut down (size switch / leaving the screen)
                double lc = 0, lt = 0;
                for (int b = 0; b < B; b++) for (int k = 0; k < xs[b].length; k++) { double e = xs[b][k] - ys[b][k], et = xw[b][k] - ys[b][k]; lc += e * e; lt += et * et; }
                lc /= B * xs[0].length; lt /= B * xs[0].length;
                eT = eT == 0 ? lt : eT + 0.02 * (lt - eT);
                // keep checking which way the gyroscope's axes map onto the image (a couple of moments per step: cheap)
                for (int b = 0; b < Math.min(2, B); b++)
                    if (calib.add(xs[b], as[b], ys[b], mo.S, focal) || (calib.settled() && !calSaved)) {
                        getPreferences(MODE_PRIVATE).edit().putInt("signs", calib.signs()).apply(); calSaved = calib.settled(); }
                double al = steps - s0 < 30 && eC == 0 ? 0.3 : 0.02;
                if (eC == 0) { eC = lc; eB = lb; eM = lm; }
                eC += al * (lc - eC); if (blindGot) eB += al * (lb - eB); eM += al * (lm - eM);
                steps++;
                msg = null;
                if (steps % 10 == 0 || nowMs - lastHist > 2000) {
                    lastHist = nowMs;
                    hC = append(hC, (float) eC); hB = append(hB, (float) eB); hM = append(hM, (float) eM);
                }
            } else {
                if (paused) msg = "Learning paused. Its memory of the last minute is kept.";
                else if (avail <= K + 30) msg = "Gathering the first views… move the phone around.";
                try { Thread.sleep(30); } catch (InterruptedException e) { return; }
            }
            // ---- visuals: what it imagined for the newest view, from the view 0.2 s before
            if (nowMs - lastViz > 120) {
                lastViz = nowMs;
                Snap sn = new Snap();
                long n; byte[] curB = null, oldB = null; float[] act0 = null;
                synchronized (frameLock) {
                    n = fN;
                    for (long j = n - 1; j >= Math.max(K, n - 15) && curB == null; j--) {
                        byte[] c = frames[(int) (j % MAXF)], o = frames[(int) ((j - K) % MAXF)];
                        if (c == null || o == null) continue;
                        long a = frameT[(int) (j % MAXF)], bb = frameT[(int) ((j - K) % MAXF)];
                        float[] act = action(bb, a);
                        if (act != null && c.length == Colour.bytes(mo.S)) { curB = c; oldB = o; act0 = act; }
                    }
                }
                if (curB != null) {
                    float[] cur = toF(curB), old = toF(oldB);
                    float[] oldTurned = EgoWarp.warp(old, mo.S, focal, act0, calib.signs());
                    try { sn.imagined = gm != null ? gm.predict(oldTurned, act0) : mo.predict(oldTurned, act0); } catch (RuntimeException e) { return; }
                    sn.now = cur;
                    sn.surprise = Colour.surprise(sn.imagined, cur, mo.S);
                    if (steps > 300) sn.moving = Seg.surpriseMask(sn.surprise, mo.S, 3f);
                }
                sn.filters = gm != null ? gm.firstFilters() : mo.firstFilters(); sn.S = mo.S; sn.C1 = mo.C1; sn.res = resIdx; sn.width = widthIdx; sn.blindOn = blindOn; sn.engine = engine;
                sn.steps = steps; sn.frames = Math.min(n, MAXF); sn.batch = B;
                double secs = (nowMs - t0) / 1000.0; sn.sps = secs > 1 ? (steps - s0) / secs : 0;
                sn.hCopy = hC; sn.hBlind = hB; sn.hMotion = hM;
                sn.eCopy = eC; sn.eBlind = eB; sn.eMotion = eM; sn.eTurn = eT; sn.blindShare = viewsM > 0 ? (double) viewsB / viewsM : 1; sn.calSettled = calib.settled(); sn.msg = msg;
                snap = sn;
                dash.postInvalidate();
            }
        }
    }

    private static float[] append(float[] a, float v) {
        if (a.length >= 600) { float[] b = new float[300]; for (int k = 0; k < 300; k++) b[k] = a[2 * k + 1]; a = b; }   // keep it light: thin out old points
        float[] b = Arrays.copyOf(a, a.length + 1); b[a.length] = v; return b;
    }

    // ================================================================== dashboard
    final class Dash extends View {
        final Paint p = new Paint(Paint.ANTI_ALIAS_FLAG), px = new Paint();
        final float d = getResources().getDisplayMetrics().density;
        Dash(Context c) { super(c); px.setFilterBitmap(false); }

        Bitmap img(float[] v, int s, boolean heat) {
            int[] c = new int[s * s];
            for (int k = 0; k < s * s; k++) {
                float x = Math.max(0, Math.min(1, v[k]));
                if (heat) { x = Math.min(1, x * 3); c[k] = Color.rgb((int) (255 * Math.min(1, x * 2)), (int) (255 * Math.max(0, x * 2 - 1)), (int) (90 * (1 - x))); }
                else c[k] = Colour.argb(v, s, k);
            }
            return Bitmap.createBitmap(c, s, s, Bitmap.Config.ARGB_8888);
        }

        void label(Canvas cv, String s, float x, float y, int col, float size, boolean bold) {
            p.setColor(col); p.setTextSize(size * d); p.setFakeBoldText(bold); p.setStyle(Paint.Style.FILL); cv.drawText(s, x, y, p);
        }

        @Override protected void onDraw(Canvas cv) {
            Snap s = snap;
            float W = getWidth(), H = getHeight(), m = 12 * d;
            cv.drawColor(0xFF0B110E);
            // --- row of three views
            float gap = 8 * d, tw = (W - 2 * m - 2 * gap) / 3f, y0 = 22 * d;
            String[] names = {"Sees now (pink: moving)", "Imagined 0.2 s ago", "Surprise"};
            for (int i = 0; i < 3; i++) {
                float x = m + i * (tw + gap);
                label(cv, names[i], x, y0 - 6 * d, 0xFFB9CDC0, 12, false);
                RectF r = new RectF(x, y0, x + tw, y0 + tw);
                p.setColor(0xFF000000); cv.drawRect(r, p);
                float[] v = i == 0 ? s.now : i == 1 ? s.imagined : s.surprise;
                if (v != null && s.S > 0 && v.length >= s.S * s.S) cv.drawBitmap(img(v, s.S, i == 2), null, r, px);
                if (i == 0 && s.moving != null && s.moving.length == s.S * s.S) {
                    float cs = tw / s.S; p.setColor(0xFFFF4FA3);
                    for (int yy = 0; yy < s.S; yy++) for (int xx = 0; xx < s.S; xx++) {
                        int q = yy * s.S + xx; if (s.moving[q] == 0) continue;
                        boolean edge = xx == 0 || yy == 0 || xx == s.S - 1 || yy == s.S - 1 || s.moving[q - 1] == 0 || s.moving[q + 1] == 0 || s.moving[q - s.S] == 0 || s.moving[q + s.S] == 0;
                        if (edge) cv.drawRect(x + xx * cs, y0 + yy * cs, x + (xx + 1) * cs, y0 + (yy + 1) * cs, p);
                    }
                }
            }
            float y = y0 + tw + 20 * d;
            // --- learning curves
            float ch = Math.max(90 * d, H - y - 150 * d);
            label(cv, "Prediction error (lower is better)", m, y, 0xFFEAF4EE, 13, true);
            y += 8 * d;
            RectF cr = new RectF(m, y, W - m, y + ch);
            p.setColor(0xFF121B17); cv.drawRect(cr, p);
            float[][] hs = {s.hCopy, s.hBlind, s.hMotion};
            int[] cols = {0xFFFFC34D, 0xFF9FB1A6, 0xFF3BE37F};
            float mx = 1e-6f, mn = 1e9f;
            for (float[] h : hs) for (float v : h) { mx = Math.max(mx, v); mn = Math.min(mn, v); }
            if (mn > mx) mn = 0;
            float lmx = (float) Math.log10(mx * 1.2), lmn = (float) Math.log10(Math.max(1e-5f, mn * 0.8));
            if (lmx - lmn < 0.3f) lmn = lmx - 0.3f;
            p.setStyle(Paint.Style.STROKE); p.setStrokeWidth(2.5f * d);
            for (int a = 0; a < 3; a++) {
                float[] h = hs[a]; if (h.length < 2) continue;
                Path path = new Path();
                for (int k = 0; k < h.length; k++) {
                    float px1 = cr.left + k * cr.width() / (h.length - 1);
                    float py1 = cr.bottom - (float) ((Math.log10(Math.max(1e-6, h[k])) - lmn) / (lmx - lmn)) * cr.height();
                    if (k == 0) path.moveTo(px1, py1); else path.lineTo(px1, py1);
                }
                p.setColor(cols[a]); cv.drawPath(path, p);
            }
            p.setStyle(Paint.Style.FILL);
            if (s.msg != null) label(cv, s.msg.length() > 60 ? s.msg.substring(0, 58) + "…" : s.msg, cr.left + 8 * d, cr.top + 20 * d, 0xFFCFE3D6, 12, false);
            y = cr.bottom + 18 * d;
            String[] ln = {String.format(Locale.US, "copy last view %.4f", s.eCopy), String.format(Locale.US, "blind %.4f", s.eBlind), String.format(Locale.US, "knows its motion %.4f", s.eMotion)};
            float lx = m;
            for (int a = 0; a < 3; a++) { p.setColor(cols[a]); cv.drawRect(lx, y - 9 * d, lx + 10 * d, y + 1 * d, p); label(cv, ln[a], lx + 14 * d, y, 0xFFB9CDC0, 11, false); lx += (W - 2 * m) / 3f; }
            y += 22 * d;
            // --- headline + stats
            String head = !s.blindOn ? "Blind comparison off: learning at full speed"
                    : s.eBlind > 0 && s.steps > 50
                    ? String.format(Locale.US, "Knowing its own movement cuts its error by %.0f%%", 100 * (1 - s.eMotion / s.eBlind))
                      + (s.blindShare < 0.9 ? String.format(Locale.US, " (blind twin saw %.0f%% as many views)", 100 * s.blindShare) : "")
                    : "Learning to predict the next view…";
            label(cv, head, m, y, 0xFFFFFFFF, 14, true);
            y += 20 * d;
            label(cv, String.format(Locale.US, "%s · %s brain · %,d steps · %.1f steps/s (%.0f views/s)", Brain.RES_NAMES[s.res], Brain.WIDTH_NAMES[s.width], s.steps, s.sps, s.sps * s.batch), m, y, 0xFF9FB1A6, 11, false);
            y += 14 * d;
            label(cv, "Engine: " + s.engine, m, y, 0xFF9FB1A6, 11, false);
            y += 14 * d;
            label(cv, s.eTurn > 0 && s.eCopy > 0
                    ? String.format(Locale.US, "Turn correction%s: undoing the phone's turn alone cuts the copy error by %.0f%%", s.calSettled ? " ✓" : " (calibrating, keep turning)", 100 * (1 - s.eTurn / s.eCopy))
                    : "Turn correction: waiting for movement", m, y, 0xFF9FB1A6, 11, false);
            y += 14 * d;
            // --- first-layer filters
            if (s.filters != null && y + 40 * d < H) {
                label(cv, "Its first visual filters (edge and contrast detectors)", m, y + 4 * d, 0xFF9FB1A6, 11, false);
                y += 10 * d;
                int nf = s.C1, per = Math.min(nf, 16); float fs = Math.min(36 * d, (W - 2 * m) / per - 4 * d);
                for (int f = 0; f < nf; f++) {
                    if (y + (f / per + 1) * (fs + 4 * d) > H) break;
                    float mxa = 1e-6f; for (int k = 0; k < 9; k++) mxa = Math.max(mxa, Math.abs(s.filters[f * 9 + k]));
                    for (int k = 0; k < 9; k++) {
                        float v = s.filters[f * 9 + k] / mxa;
                        p.setColor(v > 0 ? Color.rgb((int) (59 + 196 * v), (int) (227 * v + 20), (int) (127 * v + 20)) : Color.rgb((int) (-255 * v), (int) (-79 * v), (int) (-163 * v)));
                        float fx = m + (f % per) * (fs + 4 * d) + (k % 3) * fs / 3, fy = y + (f / per) * (fs + 4 * d) + (k / 3) * fs / 3;
                        cv.drawRect(fx, fy, fx + fs / 3 + 0.5f, fy + fs / 3 + 0.5f, p);
                    }
                }
            }
        }
    }
}
