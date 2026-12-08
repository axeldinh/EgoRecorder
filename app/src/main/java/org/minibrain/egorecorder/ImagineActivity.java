package org.minibrain.egorecorder;

import android.Manifest;
import android.app.Activity;
import android.content.Context;
import android.content.pm.PackageManager;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.ImageFormat;
import android.graphics.Paint;
import android.graphics.Path;
import android.graphics.RectF;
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
import android.view.View;
import android.view.WindowManager;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.SeekBar;
import android.widget.TextView;

import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.File;
import java.io.FileInputStream;
import java.nio.ByteBuffer;
import java.util.Collections;
import java.util.Locale;
import java.util.Random;

/**
 * Imagine: uses the brain trained on the Learn screen to imagine views it has not seen.
 * "What if": freeze a view, choose a turn, and see the brain's guess (its 0.2 s predictions chained in ~7° steps);
 * then turn for real and compare. "Dream": the brain imagines a 15 s walk, feeding each imagined view back in.
 */
public class ImagineActivity extends Activity implements SensorEventListener {
    static final float STEP_RAD = 0.12f;     // largest rotation per chained prediction (~7°)
    static final int DREAM_STEPS = 75;       // 75 × 0.2 s = 15 s of imagined time

    private Brain brain; private int S = 32; private String brainInfo = "";
    private Views views; private TextView info; private SeekBar yawBar, pitchBar; private Button modeWhat, modeDream, actionBtn;
    private LinearLayout whatControls;
    private boolean dreamMode = false;

    // camera
    private CameraManager camMgr; private CameraDevice camera; private CameraCaptureSession session; private ImageReader reader;
    private int sensorOrientation = 90; private HandlerThread camThread, brainThread; private Handler camHandler, brainHandler;
    private volatile float[] live;
    /** recent live views with the gyroscope's total turn when each arrived, to find the view 0.2 s before (MotionAhead) */
    private static final int RECENT = 24;
    private final Object recentLock = new Object();
    private final float[][] recentV = new float[RECENT][]; private final long[] recentT = new long[RECENT];
    private final double[][] recentR = new double[RECENT][]; private long recentN = 0;
    private final double[] gyroSum = new double[3];   // integrated gyroscope (rad), guarded by recentLock
    // sensors: gravity (low-passed accelerometer) and rotation since the view was frozen
    private SensorManager sens; private final float[] grav = {0, 9.81f, 0}; private long lastGyroT = 0;
    private volatile double turnedX = 0, turnedY = 0;

    // what-if state
    private volatile float[] frozen, imagined;
    /** the view 0.2 s before the frozen one, already turned to its viewpoint (null if none) */
    private volatile float[] frozenPrev; private volatile double targetYaw = 0, targetPitch = 0;
    // dream state
    private volatile float[][] dream; private volatile float[] dreamYaw, dreamPitch; private long dreamStart;

    private final Random rnd = new Random();

    // ================================================================== UI
    @Override protected void onCreate(Bundle b) {
        super.onCreate(b);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        LinearLayout root = new LinearLayout(this); root.setOrientation(LinearLayout.VERTICAL); root.setBackgroundColor(0xFF0B110E);
        root.addView(Nav.header(this, "Imagine", "Uses the brain from Learn to picture views it hasn't seen"));
        LinearLayout top = new LinearLayout(this); top.setPadding(16, 6, 16, 8);
        modeWhat = pill("What if I turn?"); modeDream = pill("Dream");
        modeWhat.setOnClickListener(v -> setMode(false)); modeDream.setOnClickListener(v -> setMode(true));
        LinearLayout.LayoutParams l1 = new LinearLayout.LayoutParams(0, 110, 1); l1.rightMargin = 8;
        top.addView(modeWhat, l1); top.addView(modeDream, new LinearLayout.LayoutParams(0, 110, 1));
        root.addView(top, new LinearLayout.LayoutParams(-1, -2));

        views = new Views(this); root.addView(views, new LinearLayout.LayoutParams(-1, 0, 1));

        info = new TextView(this); info.setTextColor(0xFFCFE3D6); info.setTextSize(14); info.setPadding(28, 8, 28, 8);
        root.addView(info, new LinearLayout.LayoutParams(-1, -2));

        whatControls = new LinearLayout(this); whatControls.setOrientation(LinearLayout.VERTICAL); whatControls.setPadding(28, 0, 28, 0);
        yawBar = slider(whatControls, 90); pitchBar = slider(whatControls, 60);
        root.addView(whatControls, new LinearLayout.LayoutParams(-1, -2));

        actionBtn = pill(""); actionBtn.setTextSize(16);
        GradientDrawable g = new GradientDrawable(); g.setCornerRadius(60); g.setColor(0xFF3BE37F); actionBtn.setBackground(g); actionBtn.setTextColor(0xFF062014);
        actionBtn.setOnClickListener(v -> { if (dreamMode) startDream(); else freeze(); });
        LinearLayout bot = new LinearLayout(this); bot.setPadding(16, 8, 16, 16);
        bot.addView(actionBtn, new LinearLayout.LayoutParams(-1, 140));
        root.addView(bot, new LinearLayout.LayoutParams(-1, -2));
        root.addView(Nav.bar(this, 2), new LinearLayout.LayoutParams(-1, -2));
        setContentView(root);

        camMgr = (CameraManager) getSystemService(CAMERA_SERVICE); sens = (SensorManager) getSystemService(SENSOR_SERVICE);
        setMode(false);
    }

    private Button pill(String t) {
        Button bt = new Button(this); bt.setText(t); bt.setAllCaps(false); bt.setTextSize(13); bt.setTextColor(Color.WHITE);
        GradientDrawable g = new GradientDrawable(); g.setCornerRadius(60); g.setColor(0xFF22302A); bt.setBackground(g); return bt;
    }
    /** slider from −range..+range degrees, centred */
    private SeekBar slider(LinearLayout parent, int range) {
        TextView l = new TextView(this); l.setTextColor(0xFF9FB1A6); l.setTextSize(13); parent.addView(l);
        SeekBar sb = new SeekBar(this); sb.setMax(2 * range); sb.setProgress(range); parent.addView(sb, new LinearLayout.LayoutParams(-1, 90));
        sb.setTag(l);
        sb.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            public void onProgressChanged(SeekBar s, int p, boolean user) { updateTargets(); }
            public void onStartTrackingTouch(SeekBar s) { }
            public void onStopTrackingTouch(SeekBar s) { }
        });
        return sb;
    }
    private void markMode() {
        for (Button bt : new Button[]{modeWhat, modeDream}) {
            boolean on = (bt == modeDream) == dreamMode;
            GradientDrawable g = new GradientDrawable(); g.setCornerRadius(60); g.setColor(on ? 0xFF3BE37F : 0xFF22302A);
            bt.setBackground(g); bt.setTextColor(on ? 0xFF062014 : Color.WHITE);
        }
    }
    private void setMode(boolean dreamOn) {
        dreamMode = dreamOn; markMode();
        whatControls.setVisibility(dreamOn ? View.GONE : View.VISIBLE);
        actionBtn.setText(dreamOn ? "Dream from what I see now" : frozen == null ? "Freeze this view" : "Freeze a new view");
        updateTargets();
    }

    private void updateTargets() {
        double yaw = yawBar.getProgress() - yawBar.getMax() / 2.0, pitch = pitchBar.getProgress() - pitchBar.getMax() / 2.0;
        ((TextView) yawBar.getTag()).setText(yaw == 0 ? "Turn: none" : String.format(Locale.US, "Turn %s %.0f°", yaw < 0 ? "left" : "right", Math.abs(yaw)));
        ((TextView) pitchBar.getTag()).setText(pitch == 0 ? "Tilt: none" : String.format(Locale.US, "Look %s %.0f°", pitch > 0 ? "up" : "down", Math.abs(pitch)));
        targetYaw = Math.toRadians(yaw); targetPitch = Math.toRadians(pitch);
        imagine();
    }

    // ================================================================== brain
    private void loadBrain() {
        android.content.SharedPreferences p = getSharedPreferences("LearnActivity", MODE_PRIVATE);
        int ri = Math.min(Brain.RES.length - 1, p.getInt("res", 0)), wi = Math.min(Brain.WIDTHS.length - 1, p.getInt("width", 1));
        focal = p.getFloat("focal", 0.75f * 4 / 3); signs = p.getInt("signs", EgoWarp.DEFAULT_SIGNS);
        File f = new File(getFilesDir(), "brain_motion_r" + ri + "_w" + wi + ".bin");
        brain = new Brain(ri, wi, 1, 1); S = brain.S;
        boolean ok = false;
        if (f.exists()) try (DataInputStream in = new DataInputStream(new BufferedInputStream(new FileInputStream(f)))) { ok = brain.load(in); } catch (Exception ignored) { }
        brainInfo = String.format(Locale.US, "%s %s brain, %,d learning steps", Brain.RES_NAMES[ri], Brain.WIDTH_NAMES[wi], ok ? brain.steps() : 0);
        if (!ok || brain.steps() < 300) brainInfo += ". It has barely learned yet: let it learn on the Learn screen for a few minutes first";
    }

    /** the Learn screen's turn correction: the brain learned to predict from the view already turned by the gyroscope */
    private float focal = 1f; private int signs = EgoWarp.DEFAULT_SIGNS;
    /**
     * One 0.2 s step, as on the Learn screen: x is first pushed on by what moved by itself since prevTurned (the view before
     * it, already turned to x's viewpoint; null = no push), then turned by a, then the brain corrects it.
     */
    private float[] step(float[] x, float[] prevTurned, float[] a) {
        float[] in = prevTurned != null && prevTurned.length == x.length ? MotionAhead.ahead(prevTurned, x, S) : x;
        return brain.predict(EgoWarp.warp(in, S, focal, a, signs), a);
    }

    /** the live view about 0.2 s before the newest one, turned to the newest's viewpoint; null if there is none yet */
    private float[] livePrevTurned() {
        float[] v0 = null, v1 = null; double[] r0 = null, r1 = null;
        synchronized (recentLock) {
            if (recentN < 2) return null;
            int last = (int) ((recentN - 1) % RECENT); long t1 = recentT[last]; v1 = recentV[last]; r1 = recentR[last];
            long bd = Long.MAX_VALUE;
            for (long q = recentN - 2; q >= Math.max(0, recentN - RECENT); q--) { int k = (int) (q % RECENT); long d = Math.abs(t1 - 200_000_000L - recentT[k]); if (d < bd) { bd = d; v0 = recentV[k]; r0 = recentR[k]; } }
            if (bd > 60_000_000L) return null;
        }
        if (v0 == null || v1 == null || v0.length != v1.length) return null;
        float[] a = new float[Brain.A]; for (int k = 0; k < 3; k++) a[k] = (float) ((r1[k] - r0[k]) * 4);
        return EgoWarp.warp(v0, S, focal, a, signs);
    }

    /** gravity in g, as the brain saw it while learning */
    private float[] gravity() { return new float[]{grav[0] / 9.81f, grav[1] / 9.81f, grav[2] / 9.81f}; }

    /** chain 0.2 s predictions to imagine a turn of (pitch, yaw) radians; yaw < 0 = left. */
    private float[] imagineTurn(float[] start, double pitch, double yaw, float[] g) {
        int n = (int) Math.max(1, Math.ceil(Math.max(Math.abs(pitch), Math.abs(yaw)) / STEP_RAD));
        float[] x = start.clone(), prev = frozenPrev;
        for (int s = 0; s < n; s++) {
            float[] a = new float[Brain.A];
            a[0] = (float) (pitch / n * 4);      // rotation about the phone's x axis: + = looking up
            a[1] = (float) (-yaw / n * 4);       // rotation about the phone's y axis: + = turning left
            a[3] = g[0]; a[4] = g[1]; a[5] = g[2];
            float[] xNext = step(x, prev, a);
            prev = EgoWarp.warp(x, S, focal, a, signs);   // this view, turned to the next one's viewpoint
            x = xNext;
            for (int k = 0; k < x.length; k++) x[k] = Math.max(0, Math.min(1, x[k]));
        }
        return x;
    }

    private volatile boolean busy = false;
    private void imagine() {
        final float[] f = frozen; if (f == null || brainHandler == null || busy) return;
        busy = true; final double p = targetPitch, y = targetYaw; final float[] g = gravity();
        brainHandler.post(() -> { try { imagined = imagineTurn(f, p, y, g); } finally { busy = false; }
            if (p != targetPitch || y != targetYaw) runOnUiThread(this::imagine); views.postInvalidate(); });
    }

    private void freeze() {
        float[] l = live; if (l == null) return;
        frozen = l.clone(); frozenPrev = livePrevTurned(); turnedX = 0; turnedY = 0; imagined = null;
        actionBtn.setText("Freeze a new view"); imagine();
    }

    private void startDream() {
        final float[] l = live; if (l == null || brainHandler == null) return;
        actionBtn.setEnabled(false); actionBtn.setText("Dreaming…");
        final float[] g = gravity(); final float[] lp = livePrevTurned();
        brainHandler.post(() -> {
            float[][] fr = new float[DREAM_STEPS + 1][]; float[] py = new float[DREAM_STEPS + 1], pp = new float[DREAM_STEPS + 1];
            fr[0] = l.clone(); double wy = 0, wp = 0, Y = 0, Pt = 0; float[] prev = lp;   // the view before, turned to the current one
            for (int s = 1; s <= DREAM_STEPS; s++) {
                wy = 0.85 * wy + rnd.nextGaussian() * 0.25; wy = Math.max(-0.9, Math.min(0.9, wy));       // a wandering head (rad/s)
                wp = 0.8 * wp + rnd.nextGaussian() * 0.10 - 0.15 * Pt; wp = Math.max(-0.4, Math.min(0.4, wp));
                double dy = wy * 0.2, dp = wp * 0.2; Y += dy; Pt += dp;
                float[] a = new float[Brain.A]; a[0] = (float) (dp * 4); a[1] = (float) (-dy * 4); a[3] = g[0]; a[4] = g[1]; a[5] = g[2];
                // the motion between the last two imagined views pushes the next one, so movement carries on
                float[] x = step(fr[s - 1], prev, a); for (int k = 0; k < x.length; k++) x[k] = Math.max(0, Math.min(1, x[k]));
                prev = EgoWarp.warp(fr[s - 1], S, focal, a, signs);
                fr[s] = x; py[s] = (float) Y; pp[s] = (float) Pt;
                if (s % 5 == 0) { final int pc = 100 * s / DREAM_STEPS; runOnUiThread(() -> actionBtn.setText("Dreaming… " + pc + "%")); }
            }
            dream = fr; dreamYaw = py; dreamPitch = pp; dreamStart = SystemClock.elapsedRealtime();
            runOnUiThread(() -> { actionBtn.setEnabled(true); actionBtn.setText("Dream again"); });
            animateDream();
        });
    }
    private void animateDream() { views.postInvalidate(); if (dreamMode && dream != null) views.postDelayed(this::animateDream, 100); }

    static double corr(float[] a, float[] b) {
        double ma = 0, mb = 0; for (int k = 0; k < a.length; k++) { ma += a[k]; mb += b[k]; } ma /= a.length; mb /= b.length;
        double s = 0, sa = 0, sb = 0; for (int k = 0; k < a.length; k++) { double x = a[k] - ma, y = b[k] - mb; s += x * y; sa += x * x; sb += y * y; }
        return s / Math.sqrt(sa * sb + 1e-12);
    }

    // ================================================================== lifecycle, camera, sensors
    @Override protected void onResume() {
        super.onResume();
        if (brain != null) brain.shutdown();
        loadBrain(); frozen = imagined = frozenPrev = null; dream = null; setMode(dreamMode);
        synchronized (recentLock) { recentN = 0; }   // the detail may have changed: old views don't fit
        camThread = new HandlerThread("cam"); camThread.start(); camHandler = new Handler(camThread.getLooper());
        brainThread = new HandlerThread("imagine"); brainThread.start(); brainHandler = new Handler(brainThread.getLooper());
        Sensor a = sens.getDefaultSensor(Sensor.TYPE_ACCELEROMETER), gy = sens.getDefaultSensor(Sensor.TYPE_GYROSCOPE);
        if (a != null) sens.registerListener(this, a, SensorManager.SENSOR_DELAY_GAME);
        if (gy != null) sens.registerListener(this, gy, SensorManager.SENSOR_DELAY_GAME);
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) requestPermissions(new String[]{Manifest.permission.CAMERA}, 1);
        else openCamera();
        tick();
    }
    @Override public void onRequestPermissionsResult(int rc, String[] p, int[] r) { if (r.length > 0 && r[0] == PackageManager.PERMISSION_GRANTED) openCamera(); }
    @Override protected void onPause() {
        sens.unregisterListener(this);
        try { if (session != null) session.close(); } catch (Exception ignored) { }
        if (camera != null) camera.close(); if (reader != null) reader.close(); session = null; camera = null; reader = null;
        camThread.quitSafely(); brainThread.quitSafely(); brainHandler = null;
        super.onPause();
    }
    @Override protected void onDestroy() { if (brain != null) brain.shutdown(); super.onDestroy(); }

    private void openCamera() {
        try {
            String id = null; CameraCharacteristics ch = null;
            for (String c : camMgr.getCameraIdList()) { CameraCharacteristics cc = camMgr.getCameraCharacteristics(c); Integer fc = cc.get(CameraCharacteristics.LENS_FACING);
                if (fc != null && fc == CameraCharacteristics.LENS_FACING_BACK) { id = c; ch = cc; break; } }
            if (id == null) return;
            Integer so = ch.get(CameraCharacteristics.SENSOR_ORIENTATION); sensorOrientation = so == null ? 90 : so;
            StreamConfigurationMap map = ch.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP);
            Size best = null; long bs = Long.MAX_VALUE;
            for (Size s : map.getOutputSizes(ImageFormat.YUV_420_888)) { long sc = Math.abs((long) s.getWidth() * s.getHeight() - 640L * 480) + (s.getWidth() * 3 == s.getHeight() * 4 ? 0 : 100_000); if (sc < bs) { bs = sc; best = s; } }
            reader = ImageReader.newInstance(best.getWidth(), best.getHeight(), ImageFormat.YUV_420_888, 3);
            reader.setOnImageAvailableListener(this::onImage, camHandler);
            if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) return;
            camMgr.openCamera(id, new CameraDevice.StateCallback() {
                public void onOpened(CameraDevice d) { camera = d;
                    try { CaptureRequest.Builder rb = d.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW); rb.addTarget(reader.getSurface());
                        rb.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, new Range<>(30, 30));
                        d.createCaptureSession(Collections.singletonList(reader.getSurface()), new CameraCaptureSession.StateCallback() {
                            public void onConfigured(CameraCaptureSession s) { session = s; try { s.setRepeatingRequest(rb.build(), null, camHandler); } catch (Exception ignored) { } }
                            public void onConfigureFailed(CameraCaptureSession s) { } }, camHandler);
                    } catch (Exception ignored) { } }
                public void onDisconnected(CameraDevice d) { d.close(); camera = null; }
                public void onError(CameraDevice d, int e) { d.close(); camera = null; } }, camHandler);
        } catch (Exception e) { info.setText("Camera error: " + e.getMessage()); }
    }

    /** same upright centre-square colour view the brain learned from */
    private void onImage(ImageReader r) {
        Image im = r.acquireLatestImage(); if (im == null) return;
        try {
            int s = S; Image.Plane[] pl = im.getPlanes();
            byte[] b = Colour.fromYuv(pl[0].getBuffer(), pl[0].getRowStride(), pl[0].getPixelStride(), pl[1].getBuffer(), pl[1].getRowStride(), pl[1].getPixelStride(),
                    pl[2].getBuffer(), pl[2].getRowStride(), pl[2].getPixelStride(), im.getWidth(), im.getHeight(), sensorOrientation, s);
            float[] v = Colour.toF(b, s); live = v;
            synchronized (recentLock) { int k = (int) (recentN % RECENT); recentV[k] = v; recentT[k] = im.getTimestamp(); recentR[k] = gyroSum.clone(); recentN++; }
        } finally { im.close(); }
    }

    @Override public void onSensorChanged(SensorEvent e) {
        if (e.sensor.getType() == Sensor.TYPE_ACCELEROMETER) { for (int k = 0; k < 3; k++) grav[k] += 0.1f * (e.values[k] - grav[k]); }
        else {
            if (lastGyroT != 0) { double dt = (e.timestamp - lastGyroT) * 1e-9;
                synchronized (recentLock) { for (int k = 0; k < 3; k++) gyroSum[k] += e.values[k] * dt; }
                if (frozen != null) { turnedX += e.values[0] * dt; turnedY += e.values[1] * dt; } }
            lastGyroT = e.timestamp;
        }
    }
    @Override public void onAccuracyChanged(Sensor s, int a) { }

    private void tick() {
        if (camThread == null || !camThread.isAlive()) return;
        String t;
        if (dreamMode) t = dream == null ? "Point at something, then tap below. The brain imagines a 15-second walk, feeding each imagined frame back in as its next view.\n" + brainInfo
                : "Left: where the dream started. Right: the dream, looping. The dot shows where its imagined gaze wandered. Details fade as small errors pile up.";
        else if (frozen == null) t = "Point at something and freeze the view. Then pick a turn with the sliders to see what the brain imagines you would see.\n" + brainInfo;
        else {
            double yawDone = -Math.toDegrees(turnedY), pitchDone = Math.toDegrees(turnedX);     // + = right, + = up
            double ty = Math.toDegrees(targetYaw), tp = Math.toDegrees(targetPitch);
            t = String.format(Locale.US, "Now turn the phone to check. You have turned %s %.0f° and looked %s %.0f° (target %s %.0f°, %s %.0f°).",
                    yawDone < 0 ? "left" : "right", Math.abs(yawDone), pitchDone >= 0 ? "up" : "down", Math.abs(pitchDone), ty < 0 ? "left" : "right", Math.abs(ty), tp >= 0 ? "up" : "down", Math.abs(tp));
            float[] l = live, im = imagined;
            if (l != null && im != null && Math.abs(yawDone - ty) < 6 && Math.abs(pitchDone - tp) < 6 && (Math.abs(ty) + Math.abs(tp)) >= 5)
                t += String.format(Locale.US, "\nOn target! Imagined vs reality: %.2f · \"nothing changes\" vs reality: %.2f (1 = identical)", corr(im, l), corr(frozen, l));
        }
        info.setText(t);
        views.postInvalidate();
        info.postDelayed(this::tick, 200);
    }

    // ================================================================== drawing
    final class Views extends View {
        final Paint p = new Paint(Paint.ANTI_ALIAS_FLAG), px = new Paint(); final float d = getResources().getDisplayMetrics().density;
        Views(Context c) { super(c); px.setFilterBitmap(false); }
        Bitmap bmp(float[] v) { int s = (int) Math.round(Math.sqrt(v.length / (double) Colour.K)); return Bitmap.createBitmap(Colour.argb(v, s), s, s, Bitmap.Config.ARGB_8888); }
        void panel(Canvas cv, float[] v, float x, float y, float w, String title) {
            p.setColor(0xFFB9CDC0); p.setTextSize(13 * d); cv.drawText(title, x, y - 8 * d, p);
            RectF r = new RectF(x, y, x + w, y + w); p.setColor(0xFF000000); cv.drawRect(r, p);
            if (v != null) cv.drawBitmap(bmp(v), null, r, px);
        }
        @Override protected void onDraw(Canvas cv) {
            float W = getWidth(), H = getHeight(), m = 14 * d, gap = 12 * d, w = Math.min((W - 2 * m - gap) / 2, H - 40 * d), y = 28 * d;
            if (dreamMode) {
                float[][] fr = dream;
                panel(cv, fr == null ? live : fr[0], m, y, w, fr == null ? "Sees now" : "Dream started here");
                int k = fr == null ? 0 : (int) (((SystemClock.elapsedRealtime() - dreamStart) / 200) % (fr.length));
                panel(cv, fr == null ? null : fr[k], m + w + gap, y, w, fr == null ? "Dream" : String.format(Locale.US, "Dreaming · %.1f s", k * 0.2));
                if (fr != null) {   // where the imagined gaze went: a small map under the dream
                    float cx = m + w + gap + w / 2, cy = y + w + 34 * d, sc = 30 * d;
                    p.setStyle(Paint.Style.STROKE); p.setStrokeWidth(2 * d); p.setColor(0x663BE37F);
                    Path path = new Path(); for (int i = 0; i <= k; i++) { float gx = cx + dreamYaw[i] * sc, gy = cy - dreamPitch[i] * sc; if (i == 0) path.moveTo(gx, gy); else path.lineTo(gx, gy); }
                    cv.drawPath(path, p); p.setStyle(Paint.Style.FILL); p.setColor(0xFF3BE37F); cv.drawCircle(cx + dreamYaw[k] * sc, cy - dreamPitch[k] * sc, 4 * d, p);
                    p.setColor(0xFF9FB1A6); p.setTextSize(11 * d); cv.drawText("imagined gaze", cx - 30 * d, cy + 22 * d, p);
                }
            } else {
                panel(cv, live, m, y, w, frozen == null ? "Sees now" : "Sees now (live)");
                panel(cv, imagined != null ? imagined : frozen, m + w + gap, y, w, frozen == null ? "Imagined" : (targetYaw == 0 && targetPitch == 0 ? "Frozen view" : "Imagined after the turn"));
            }
        }
    }
}
