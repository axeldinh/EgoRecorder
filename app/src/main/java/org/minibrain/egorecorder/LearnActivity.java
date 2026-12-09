package org.minibrain.egorecorder;

import android.Manifest;
import android.app.Activity;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.graphics.Color;
import android.graphics.ImageFormat;
import android.graphics.Rect;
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
    private LearnDash dash;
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
    /** each view pushed on by what moved by itself since 0.2 s earlier (MotionAhead, the phone's own turn taken out first):
     *  what the motion brain is shown; null until worked out (on its own thread, a frame or two behind the camera) */
    private byte[][] ahead = new byte[MAXF][];
    private Thread aheadThread;
    /** frames below this index have had their pushed view worked out (or skipped) */
    private volatile long aheadDone = 0;
    private volatile int S = 32;

    // ---- brains & training
    private volatile int resIdx = 0, widthIdx = 1;
    private volatile boolean blindOn = true, useGpu = true;
    /** "Learning: hybrid": pixels plus JEPA-style latent prediction (Brain.setLatent); processor engine only */
    private volatile boolean hybrid = false;
    private Brain motion, blind;
    private Thread trainer;
    private volatile boolean training = false, paused = false;
    /** Which learning run is current. A run's thread can outlive stopBrains' wait (GPU set-up at a big detail can take
     *  longer than that); it then finds its number is no longer current and stops instead of learning alongside the next
     *  run, or picking up brains stopBrains already cleared (that crashed: Guard on a null brain). */
    private volatile int run = 0;
    private boolean current(int myRun) { return training && run == myRun; }
    private final Random rnd = new Random();
    /** long-term memory: moments drawn evenly from everything seen, a share of every batch is replayed from it */
    private volatile Reservoir memory;
    /** turn correction: focal length (in units of the view's side) and which way the gyroscope's axes map onto the image */
    private volatile float focal = 0.75f;
    private EgoWarp.Calib calib;

    // shared with the dashboard (written by the trainer thread)
    static final class Snap {
        float[] now, imagined, surprise, filters; int[] moving, regions; int S, C1;
        long steps; double sps; long frames; int batch = 1; int res, width; boolean blindOn = true;
        float[] hCopy = new float[0], hBlind = new float[0], hMotion = new float[0];
        double eCopy, eBlind, eMotion, eTurn, blindShare = 1; boolean calSettled; String engine = ""; String msg = "Point the camera around and move. Learning starts after a few seconds.";
    }
    private volatile Snap snap = new Snap();

    // ================================================================== lifecycle
    @Override protected void onCreate(Bundle b) {
        super.onCreate(b);
        DebugReport.installCrashHandler(getFilesDir());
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

        // one big view: the live camera cropped to what the brain sees, with the picture and overlays chosen below it
        android.content.SharedPreferences pr = getPreferences(MODE_PRIVATE);
        FrameLayout pv = new FrameLayout(this);
        preview = new TextureView(this);
        pv.addView(preview, new FrameLayout.LayoutParams(-1, -1));
        lens = new LearnLens(this, () -> snap);
        lens.base = Math.max(0, Math.min(3, pr.getInt("lens_base", LearnLens.CAMERA)));
        lens.things = pr.getBoolean("lens_things", true); lens.moving = pr.getBoolean("lens_moving", true); lens.heat = pr.getBoolean("lens_heat", false);
        pv.addView(lens, new FrameLayout.LayoutParams(-1, -1));
        int w = getResources().getDisplayMetrics().widthPixels, hp = getResources().getDisplayMetrics().heightPixels;
        int side = Math.min(w - 24, (int) (hp * 0.40f));
        LinearLayout.LayoutParams plp = new LinearLayout.LayoutParams(side, side); plp.gravity = Gravity.CENTER_HORIZONTAL;
        root.addView(pv, plp);
        // picture: one of four; overlays: any of three
        LinearLayout baseRow = new LinearLayout(this), overRow = new LinearLayout(this);
        baseRow.setPadding(16, 10, 16, 0); overRow.setPadding(16, 6, 16, 6);
        Button[] baseBtns = new Button[4];
        for (int i = 0; i < 4; i++) {
            final int k = i;
            Button bt = chip(LearnLens.BASE_NAMES[i], lens.base == i); baseBtns[i] = bt;
            bt.setOnClickListener(v -> {
                lens.base = k; for (int j = 0; j < 4; j++) Nav.style(baseBtns[j], j == k);
                getPreferences(MODE_PRIVATE).edit().putInt("lens_base", k).apply(); lens.invalidate();
            });
            baseRow.addView(bt, chipLp());
        }
        String[] overNames = {"Outlines", "Moving", "Surprise heat"}, overKeys = {"lens_things", "lens_moving", "lens_heat"};
        boolean[] on = {lens.things, lens.moving, lens.heat};
        for (int i = 0; i < 3; i++) {
            final int k = i;
            Button bt = chip((i == 0 ? "▢ " : i == 1 ? "● " : "◐ ") + overNames[i], on[i]);
            bt.setOnClickListener(v -> {
                boolean nv = k == 0 ? (lens.things = !lens.things) : k == 1 ? (lens.moving = !lens.moving) : (lens.heat = !lens.heat);
                Nav.style((Button) v, nv); getPreferences(MODE_PRIVATE).edit().putBoolean(overKeys[k], nv).apply(); lens.invalidate();
            });
            overRow.addView(bt, chipLp());
        }
        root.addView(baseRow, new LinearLayout.LayoutParams(-1, -2));
        root.addView(overRow, new LinearLayout.LayoutParams(-1, -2));

        dash = new LearnDash(this, () -> snap);
        root.addView(dash, new LinearLayout.LayoutParams(-1, 0, 1));
        root.addView(Nav.bar(this, 0), new LinearLayout.LayoutParams(-1, -2));
        setContentView(root);

        camMgr = (CameraManager) getSystemService(CAMERA_SERVICE);
        sensMgr = (SensorManager) getSystemService(SENSOR_SERVICE);
        resIdx = Math.min(Brain.RES.length - 1, getPreferences(MODE_PRIVATE).getInt("res", 0));
        widthIdx = Math.min(Brain.WIDTHS.length - 1, getPreferences(MODE_PRIVATE).getInt("width", 1));
        blindOn = getPreferences(MODE_PRIVATE).getBoolean("blind", true);
        useGpu = getPreferences(MODE_PRIVATE).getBoolean("gpu", true);
        hybrid = getPreferences(MODE_PRIVATE).getBoolean("hybrid", false);
        markSize();
    }

    private Button sizeBtn;
    private LearnLens lens;
    private Button chip(String text, boolean on) { Button b = Nav.pill(this, text, on); b.setTextSize(12); b.setMinHeight(0); b.setMinimumHeight(0); b.setPadding(8, 0, 8, 0); return b; }
    private LinearLayout.LayoutParams chipLp() { LinearLayout.LayoutParams l = new LinearLayout.LayoutParams(0, 84, 1); l.leftMargin = 5; l.rightMargin = 5; return l; }

    /** The camera picture fills the square view stretched; undo the stretch and keep its centre square, which is exactly the brain's view. */
    private void fitPreview(Size ys) {
        float vw = preview.getWidth(), vh = preview.getHeight(); if (vw <= 0 || vh <= 0) return;
        float k = (float) Math.max(ys.getWidth(), ys.getHeight()) / Math.min(ys.getWidth(), ys.getHeight());
        android.graphics.Matrix mx = new android.graphics.Matrix();
        if (sensorOrientation % 180 != 0) mx.setScale(1, k, vw / 2, vh / 2); else mx.setScale(k, 1, vw / 2, vh / 2);
        preview.setTransform(mx);
    }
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
            getPreferences(MODE_PRIVATE).edit().putBoolean("blind", blindOn).apply(); stopBrains(true); startBrains(); });   // restart: with or without the twin, the fastest engine can differ
        r3.addView(gpuB, cell()); r3.addView(blindB, cell());
        box.addView(r3);
        LinearLayout r3b = new LinearLayout(this);
        Button hyB = Nav.pill(this, hybrid ? "Learning: hybrid" : "Learning: pixels", hybrid);
        hyB.setOnClickListener(v -> { settings.dismiss(); hybrid = !hybrid; getPreferences(MODE_PRIVATE).edit().putBoolean("hybrid", hybrid).apply();
            DebugReport.log("learning switched to " + (hybrid ? "hybrid" : "pixels")); stopBrains(true); startBrains(); });
        r3b.addView(hyB, cell()); box.addView(r3b);
        TextView hh = new TextView(this); hh.setTextColor(Nav.MUTED); hh.setTextSize(11); hh.setPadding(6, 4, 6, 8);
        hh.setText("Hybrid: besides drawing the next view, the brain predicts how it will itself describe it (JEPA-style). In tests it recognised objects a bit better but predicted pixels a bit worse. Runs on the processor only, so it is slower. Same brain: use \"New brain\" for a clean comparison.");
        box.addView(hh);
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
        box.addView(section("Brains", "Saved every 2 minutes and when you leave. Uninstalling the app erases them, so keep a backup."));
        LinearLayout r6 = new LinearLayout(this);
        Button bk = Nav.pill(this, "Back up brains", false); bk.setOnClickListener(v -> { settings.dismiss(); backUpBrains(); });
        Button rs = Nav.pill(this, "Restore brains", false); rs.setOnClickListener(v -> { settings.dismiss(); pickBackup(); });
        r6.addView(bk, cell()); r6.addView(rs, cell()); box.addView(r6);
        TextView bh = new TextView(this); bh.setTextColor(Nav.MUTED); bh.setTextSize(11); bh.setPadding(6, 4, 6, 8);
        long ab = getPreferences(MODE_PRIVATE).getLong("auto_backup_at", 0);
        bh.setText("A backup also goes to Downloads/EgoRecorder/EgoRecorder-brains-auto.zip on its own, at most every 6 hours"
                + (ab > 0 ? " (last: " + new java.text.SimpleDateFormat("d MMM HH:mm", Locale.getDefault()).format(new java.util.Date(ab)) + ")" : "")
                + ". Restore puts back every brain and taught object from a backup.");
        box.addView(bh);
        LinearLayout r5 = new LinearLayout(this);
        Button dbg = Nav.pill(this, "Save debug report", false); dbg.setOnClickListener(v -> { settings.dismiss(); saveDebugReport(); });
        r5.addView(dbg, cell()); box.addView(r5);
        TextView dh = new TextView(this); dh.setTextColor(Nav.MUTED); dh.setTextSize(11); dh.setPadding(6, 4, 6, 8);
        dh.setText("Saves a .zip to Downloads/EgoRecorder (settings, engine, learning curves, the last views, recent log, any crash, and the brain itself) that you can share for debugging. Nothing from the microphone is included.");
        box.addView(dh);
        android.widget.ScrollView sv = new android.widget.ScrollView(this); sv.addView(box);
        settings = new android.app.AlertDialog.Builder(this).setView(sv).create();
        settings.show();
    }
    // ================================================================== backups (BrainBackup)
    static final int PICK_BACKUP = 42;
    /** Writes a backup zip of every saved brain to Downloads/EgoRecorder; reuses `uri` when given (overwrites it), else
     *  makes a new file. Returns the file's Uri. Call with the brains saved. */
    private android.net.Uri writeBackup(String name, android.net.Uri uri) throws java.io.IOException {
        if (uri != null) {
            try (java.io.OutputStream o = getContentResolver().openOutputStream(uri, "wt")) { if (o != null) { BrainBackup.zip(getFilesDir(), new BufferedOutputStream(o), "EgoRecorder"); return uri; } }
            catch (Exception e) { /* deleted, or made by an earlier install of the app: make a new one */ }
        }
        android.content.ContentValues cv = new android.content.ContentValues();
        cv.put(android.provider.MediaStore.MediaColumns.DISPLAY_NAME, name);
        cv.put(android.provider.MediaStore.MediaColumns.MIME_TYPE, "application/zip");
        cv.put(android.provider.MediaStore.MediaColumns.RELATIVE_PATH, android.os.Environment.DIRECTORY_DOWNLOADS + "/EgoRecorder");
        android.net.Uri u = getContentResolver().insert(android.provider.MediaStore.Downloads.EXTERNAL_CONTENT_URI, cv);
        if (u == null) throw new java.io.IOException("Downloads refused the file");
        try (java.io.OutputStream o = getContentResolver().openOutputStream(u)) { BrainBackup.zip(getFilesDir(), new BufferedOutputStream(o), "EgoRecorder"); }
        return u;
    }
    /** "Back up brains": saves the brains, writes a dated backup, offers to share it. */
    private void backUpBrains() {
        stopBrains(true);
        new Thread(() -> {
            String err = null; android.net.Uri u = null; String name = BrainBackup.fileName("EgoRecorder");
            try { u = writeBackup(name, null); DebugReport.log("brains backed up: " + name); } catch (Exception e) { err = e.getMessage(); DebugReport.log("backup failed", e); }
            final String fe = err; final android.net.Uri fu = u;
            runOnUiThread(() -> {
                startBrains();
                if (fe != null) { android.widget.Toast.makeText(this, "Backup failed: " + fe, android.widget.Toast.LENGTH_LONG).show(); return; }
                new android.app.AlertDialog.Builder(this).setTitle("Brains backed up").setMessage("Downloads/EgoRecorder/" + name + "\n\nKeep it somewhere safe (or share it to your computer or cloud) before uninstalling the app.")
                        .setPositiveButton("Share", (d, x) -> startActivity(Intent.createChooser(new Intent(Intent.ACTION_SEND).setType("application/zip")
                                .putExtra(Intent.EXTRA_STREAM, fu).addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION), "Send brains backup")))
                        .setNegativeButton("Done", null).show();
            });
        }, "backup").start();
    }
    /** At most every 6 hours, when leaving Learn (brains just saved): refresh Downloads/EgoRecorder/EgoRecorder-brains-auto.zip. */
    private void autoBackup() {
        final android.content.SharedPreferences p = getPreferences(MODE_PRIVATE);
        long now = System.currentTimeMillis();
        if (now - p.getLong("auto_backup_at", 0) < 6 * 3600_000L) return;
        p.edit().putLong("auto_backup_at", now).apply();
        new Thread(() -> {
            try {
                String us = p.getString("auto_backup_uri", null);
                android.net.Uri u = writeBackup("EgoRecorder-brains-auto.zip", us == null ? null : android.net.Uri.parse(us));
                p.edit().putString("auto_backup_uri", u.toString()).apply();
                DebugReport.log("automatic brains backup written");
            } catch (Exception e) { DebugReport.log("automatic backup failed", e); }
        }, "auto-backup").start();
    }
    /** "Restore brains": pick a backup zip (any folder, Drive, …). */
    private void pickBackup() {
        Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType("*/*")
                .putExtra(Intent.EXTRA_MIME_TYPES, new String[]{"application/zip", "application/x-zip-compressed", "application/octet-stream"});
        try { startActivityForResult(i, PICK_BACKUP); }
        catch (Exception e) { android.widget.Toast.makeText(this, "No file picker on this phone", android.widget.Toast.LENGTH_LONG).show(); }
    }
    @Override protected void onActivityResult(int rc, int res, Intent data) {
        super.onActivityResult(rc, res, data);
        if (rc != PICK_BACKUP || res != RESULT_OK || data == null || data.getData() == null) return;
        final android.net.Uri u = data.getData();
        new android.app.AlertDialog.Builder(this).setTitle("Restore brains from this backup?")
                .setMessage("Brains, memories and taught objects in the backup replace the ones of the same size here. Others are kept.")
                .setPositiveButton("Restore", (d, x) -> {
                    stopBrains(true);
                    new Thread(() -> {
                        String msg;
                        try (java.io.InputStream in = getContentResolver().openInputStream(u)) { int n = BrainBackup.restore(in, getFilesDir()); msg = "Restored " + n + " files."; DebugReport.log("restored " + n + " files from a backup"); }
                        catch (Exception e) { msg = "Restore failed: " + e.getMessage(); DebugReport.log("restore failed", e); }
                        final String m = msg;
                        runOnUiThread(() -> { startBrains(); android.widget.Toast.makeText(this, m, android.widget.Toast.LENGTH_LONG).show(); });
                    }, "restore").start();
                }).setNegativeButton("Cancel", null).show();
    }

    /** Builds a debug report (DebugReport) off the UI thread, saves it to Downloads/EgoRecorder and offers to share it. */
    private void saveDebugReport() {
        android.widget.Toast.makeText(this, "Saving debug report…", android.widget.Toast.LENGTH_SHORT).show();
        final Snap s = snap; final Brain mo = motion, bl = blind;
        new Thread(() -> {
            try {
                DebugReport r = new DebugReport("EgoRecorder");
                String ver = "?"; try { ver = getPackageManager().getPackageInfo(getPackageName(), 0).versionName; } catch (Exception ignored) { }
                r.put("version", ver)
                 .put("device", android.os.Build.MANUFACTURER + " " + android.os.Build.MODEL + " (" + android.os.Build.DEVICE + "), Android " + android.os.Build.VERSION.RELEASE
                         + " / SDK " + android.os.Build.VERSION.SDK_INT + ", " + String.join(" ", android.os.Build.SUPPORTED_ABIS))
                 .put("screen", "Learn").put("detail", Brain.RES_NAMES[resIdx]).put("brain size", Brain.WIDTH_NAMES[widthIdx])
                 .put("GPU setting", useGpu).put("blind twin", blindOn).put("learning", hybrid ? "hybrid (latent weight " + Brain.HYBRID_W + ")" : "pixels").put("paused", paused)
                 .put("engine", s.engine).put("message", s.msg)
                 .put("steps", s.steps).put("views/step", s.batch).put("steps/s", String.format(Locale.US, "%.2f", s.sps)).put("frames seen", s.frames)
                 .put("error copy / blind / motion / turn", String.format(Locale.US, "%.6f / %.6f / %.6f / %.6f", s.eCopy, s.eBlind, s.eMotion, s.eTurn))
                 .put("processor share", s.blindShare).put("turn calibration settled", s.calSettled).put("focal", focal)
                 .put("long-term memory", memory == null ? "none" : "on");
                r.curve("copy", s.hCopy).curve("blind", s.hBlind).curve("motion", s.hMotion);
                r.view("now", s.now, s.S).view("imagined", s.imagined, s.S).view("surprise", s.surprise, s.S);
                r.brain("motion", mo, 16L << 20).brain("blind", bl, 0).objects(getFilesDir()).folder(getFilesDir());
                final byte[] zip = r.toBytes(); final String name = DebugReport.fileName("EgoRecorder");
                android.content.ContentValues cv = new android.content.ContentValues();
                cv.put(android.provider.MediaStore.MediaColumns.DISPLAY_NAME, name);
                cv.put(android.provider.MediaStore.MediaColumns.MIME_TYPE, "application/zip");
                cv.put(android.provider.MediaStore.MediaColumns.RELATIVE_PATH, android.os.Environment.DIRECTORY_DOWNLOADS + "/EgoRecorder");
                final android.net.Uri uri = getContentResolver().insert(android.provider.MediaStore.Downloads.EXTERNAL_CONTENT_URI, cv);
                if (uri == null) throw new java.io.IOException("Downloads refused the file");
                try (java.io.OutputStream o = getContentResolver().openOutputStream(uri)) { o.write(zip); }
                DebugReport.log("debug report saved: " + name + " (" + zip.length / 1024 + " kB)");
                runOnUiThread(() -> new android.app.AlertDialog.Builder(this).setTitle("Debug report saved")
                        .setMessage("Downloads/EgoRecorder/" + name + " (" + Math.max(1, zip.length / 1024) + " kB)")
                        .setPositiveButton("Share", (d, x) -> {
                            Intent i = new Intent(Intent.ACTION_SEND).setType("application/zip").putExtra(Intent.EXTRA_STREAM, uri).addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
                            startActivity(Intent.createChooser(i, "Send debug report"));
                        }).setNegativeButton("Done", null).show());
            } catch (Throwable e) {
                DebugReport.log("debug report failed", e);
                runOnUiThread(() -> android.widget.Toast.makeText(this, "Could not save the debug report: " + e.getMessage(), android.widget.Toast.LENGTH_LONG).show());
            }
        }, "debug-report").start();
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
        autoBackup();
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
        } catch (Exception e) { setMsg("Camera error: " + e.getMessage()); DebugReport.log("camera error", e); }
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
            runOnUiThread(() -> fitPreview(ys));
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
        } catch (Exception e) { setMsg("Camera error: " + e.getMessage()); DebugReport.log("camera error", e); }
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
                frames[k] = f; frameT[k] = im.getTimestamp(); ahead[k] = null; fN++;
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
        synchronized (frameLock) { MAXF = maxFrames(S); frames = new byte[MAXF][]; ahead = new byte[MAXF][]; fN = 0; }
        aheadDone = 0;
        motion = new Brain(resIdx, widthIdx, 1, threads); blind = new Brain(resIdx, widthIdx, 1, threads);
        if (hybrid) { motion.setLatent(Brain.HYBRID_W, false); blind.setLatent(Brain.HYBRID_W, false); }   // both, so the twin comparison stays fair
        memory = loadMemory();
        calib = new EgoWarp.Calib(getPreferences(MODE_PRIVATE).getInt("signs", EgoWarp.DEFAULT_SIGNS));
        Snap sn = new Snap();
        long[] st = new long[1];
        loadBrain(motion, "motion", st); loadBrain(blind, "blind", null);
        float[][] h = loadHistory();
        if (h != null) { sn.hCopy = h[0]; sn.hBlind = h[1]; sn.hMotion = h[2]; }
        sn.steps = st[0]; sn.res = resIdx; sn.width = widthIdx;
        snap = sn;
        training = true;
        final int myRun = ++run; final Brain mo0 = motion, bl0 = blind;   // this run's own brains: the fields are cleared when it stops
        trainer = new Thread(() -> trainLoop(myRun, mo0, bl0), "trainer");
        trainer.setPriority(Thread.NORM_PRIORITY - 1);
        trainer.start();
        aheadThread = new Thread(this::aheadLoop, "motion-ahead");
        aheadThread.start();
    }

    /**
     * Works out each new frame's pushed view (MotionAhead): the frame 0.2 s earlier is turned to this one's viewpoint by
     * the gyroscope, the motion left is what moved by itself, and the frame is pushed on by it. Runs beside the camera
     * so a slow frame never holds the camera up; if it falls behind it jumps to the newest frame (the skipped ones are
     * not learned from). At 256 px every other frame is enough.
     */
    private void aheadLoop() {
        final int s = S; long next = 0;
        while (training) {
            long n; synchronized (frameLock) { n = fN; }
            if (n - next > 4) next = n - 1;
            aheadDone = next;
            if (next >= n) { try { Thread.sleep(5); } catch (InterruptedException e) { return; } continue; }
            if (next < K || (s > 128 && (next & 1) == 1)) { next++; continue; }
            byte[] cb, pb; long tc, tp;
            synchronized (frameLock) {
                if (S != s) return;
                cb = frames[(int) (next % MAXF)]; pb = frames[(int) ((next - K) % MAXF)];
                tc = frameT[(int) (next % MAXF)]; tp = frameT[(int) ((next - K) % MAXF)];
            }
            if (cb == null || pb == null || cb.length != Colour.bytes(s) || pb.length != cb.length || tc - tp > 400_000_000L || tc <= tp) { next++; continue; }
            float[] a = action(tp, tc);
            if (a == null) {   // the gyroscope hasn't caught up with this frame yet: wait a moment, unless frames pile up
                if (n - next > 3) next++; else try { Thread.sleep(3); } catch (InterruptedException e) { return; }
                continue;
            }
            byte[] ab = MotionAhead.toBytes(MotionAhead.aheadTurning(Colour.toF(pb, s), a, Colour.toF(cb, s), s, focal, calib.signs()), s);
            synchronized (frameLock) { int k = (int) (next % MAXF); if (S == s && frames[k] == cb) ahead[k] = ab; }
            next++;
        }
    }

    /** Outlines of still things in one view, taught by the motion outlines (StillSeg); one for all sizes, kept in stillseg.bin. */
    private StillSeg stillSeg;
    private synchronized StillSeg stillSeg() {
        if (stillSeg == null) {
            stillSeg = new StillSeg(1);
            File f = new File(getFilesDir(), "stillseg.bin");
            if (f.exists()) try (DataInputStream in = new DataInputStream(new BufferedInputStream(new FileInputStream(f)))) {
                if (!stillSeg.load(in)) stillSeg = new StillSeg(1);
            } catch (Exception e) { stillSeg = new StillSeg(1); DebugReport.log("could not load the still outlines", e); }
        }
        return stillSeg;
    }
    private void saveStillSeg() {
        StillSeg ss = stillSeg; if (ss == null || ss.steps() == 0) return;
        synchronized (ss) { try { BrainBackup.atomic(new File(getFilesDir(), "stillseg.bin"), ss::save); } catch (Exception e) { DebugReport.log("could not save the still outlines", e); } }
    }

    private void stopBrains(boolean save) {
        training = false;
        if (trainer != null) { try { trainer.join(15000); } catch (InterruptedException ignored) { } }
        if (aheadThread != null) { try { aheadThread.join(2000); } catch (InterruptedException ignored) { } }
        if (save && motion != null) { saveBrain(motion, "motion"); saveBrain(blind, "blind"); saveHistory(); saveMemory(); saveStillSeg(); }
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
        brainFile("motion").delete(); brainFile("blind").delete(); brainFile("history").delete(); brainFile("memory").delete();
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
        if (!b.finite()) return;   // never overwrite a good saved brain with one whose learning blew up
        try { BrainBackup.atomic(brainFile(kind), b::save); }
        catch (Exception e) { DebugReport.log("could not save the " + kind + " brain", e); }
    }

    private void saveHistory() {
        Snap s = snap;
        try { BrainBackup.atomic(brainFile("history"), o -> {
            o.writeInt(s.hCopy.length);
            for (float[] arr : new float[][]{s.hCopy, s.hBlind, s.hMotion}) for (float x : arr) o.writeFloat(x);
        }); } catch (Exception ignored) { }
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

    private Reservoir loadMemory() {
        Reservoir r = new Reservoir(Reservoir.capFor(maxFrames(S)), Colour.bytes(S), System.nanoTime());
        File f = brainFile("memory");
        if (f.exists()) try (DataInputStream in = new DataInputStream(new BufferedInputStream(new FileInputStream(f)))) { r.load(in); } catch (Exception ignored) { }
        return r;
    }
    private void saveMemory() {
        Reservoir r = memory; if (r == null) return;
        try { BrainBackup.atomic(brainFile("memory"), r::save); }
        catch (Exception ignored) { }
    }

    private void setMsg(String m) { Snap s = snap; s.msg = m; dash.postInvalidate(); if (lens != null) lens.postInvalidate(); }

    /** The learning loop: sample moments from the last minute, learn, and refresh the visuals. */
    /** Sets up the GPU engine (with a self-test against the CPU engine), runs the learning loop, then brings everything back from the GPU. */
    private void trainLoop(final int myRun, final Brain mo, final Brain bl) {
        int B = Brain.batchFor(resIdx, widthIdx);
        String engine = NativeConv.OK ? "native CPU" : "Java CPU";
        GpuApi gpu = null; GpuBrain gm = null, gbl = null;
        // the speed test's numbers for this size: on the processor the blind twin takes turns with the main brain, so it halves its speed
        android.content.SharedPreferences sp = getPreferences(MODE_PRIVATE);
        float cpuV = sp.getFloat("cpu_r" + resIdx + "_w" + widthIdx, 0), gpuV = sp.getFloat("gpu_r" + resIdx + "_w" + widthIdx, 0);
        // (with the twin off, the GPU and the processor learn together, see trainSteps, which beats either alone)
        boolean cpuFaster = blindOn && cpuV > 0 && gpuV > 0 && cpuV / 2 > 1.1f * gpuV;
        if (useGpu && hybrid) engine += " (hybrid learning runs on the processor only)";
        else if (useGpu && cpuFaster)
            engine += String.format(Locale.US, " (faster than the GPU for this size: %.0f vs %.0f views/s)", cpuV / 2, gpuV);
        if (useGpu && !cpuFaster && !hybrid) {
            try {
                String key = "kern_r" + resIdx + "_w" + widthIdx, pref = getPreferences(MODE_PRIVATE).getString(key, null);
                int kind = -1;
                if (pref != null) for (int k = 0; k < 3; k++) if (pref.equals(GpuBrain.KIND_NAMES[k])) kind = k;
                if (kind < 0) { setMsg("Finding the fastest way to run this brain on the GPU…"); LearnGpuSetup.Bench bn = LearnGpuSetup.bench(mo, B); kind = bn.best; if (kind < 0) throw new IllegalStateException(bn.err[1]); }
                String err = null;
                // the chosen kernels first; if they don't match the CPU maths on this GPU, try the others
                for (int k : new int[]{kind, GpuBrain.SIMPLE, GpuBrain.TEXTURE, GpuBrain.TILED}) {
                    try { gpu = new AndroidGpu(); gm = new GpuBrain(mo, gpu, B, k); err = LearnGpuSetup.gpuSelfTest(mo, gm, B); }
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
                if (nb == 0) { setMsg("Finding how many views per step suit this GPU…"); gm.gl.release(); gpu = null; gm = null; nb = LearnGpuSetup.chooseBatch(mo, kind); getPreferences(MODE_PRIVATE).edit().putInt(bkey, nb).apply(); }
                if (nb != B || gm == null) {
                    if (gpu != null) gpu.release();
                    B = nb; gpu = new AndroidGpu(); gm = new GpuBrain(mo, gpu, B, kind);
                    err = LearnGpuSetup.gpuSelfTest(mo, gm, B); if (err != null) throw new IllegalStateException(err);
                }
                mo.lr = Brain.lrFor(B);
                // the blind twin learns on the processor at the same time as the GPU trains the main brain
                engine = "GPU, " + GpuBrain.KIND_NAMES[kind] + " kernels, " + B + " views/step (" + gpu.renderer() + ")" + (blindOn ? "; blind twin on the CPU alongside" : "");
            } catch (Throwable e) {
                if (gpu != null) try { gpu.release(); } catch (Throwable ignored) { }
                gpu = null; gm = gbl = null; B = Brain.batchFor(resIdx, widthIdx); mo.lr = Brain.lrFor(B);
                String m = e.getMessage() == null ? e.getClass().getSimpleName() : e.getMessage();
                engine = (NativeConv.OK ? "native CPU" : "Java CPU") + " (GPU off: " + (m.length() > 40 ? m.substring(0, 40) + "…" : m) + ")";
                DebugReport.log("GPU engine refused", e);
            }
        }
        DebugReport.log("learning " + Brain.RES_NAMES[resIdx] + " " + Brain.WIDTH_NAMES[widthIdx] + " on: " + engine + ", batch " + B);
        if (!current(myRun)) { DebugReport.log("a stopped learning run ended after its set-up"); if (gpu != null) try { gpu.release(); } catch (Throwable ignored) { } return; }
        try { trainLoopBody(B, gm, gbl, engine, myRun, mo, bl); }
        finally {
            if (gm != null) try { gm.syncAll(); } catch (Throwable ignored) { }
            if (gpu != null) try { gpu.release(); } catch (Throwable ignored) { }
        }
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
            StringBuilder sb = new StringBuilder("views/s  tiled · simple · texture (GPU) · CPU · both\n(both = GPU and processor together, used when the blind twin is off)\n\n");
            final String[] prof = new String[1];
            java.util.List<String> cpuWins = new java.util.ArrayList<>();
            double bestGain = 0;
            java.util.LinkedHashSet<String> cfgs = new java.util.LinkedHashSet<>();
            for (int w = 0; w < Brain.WIDTHS.length; w++) cfgs.add(ri0 + "," + w);
            for (int r = 0; r < Brain.RES.length; r++) cfgs.add(r + "," + wi0);
            for (String c : cfgs) {
                int ri = Integer.parseInt(c.split(",")[0]), wi = Integer.parseInt(c.split(",")[1]), B = Brain.batchFor(ri, wi);
                Brain br = new Brain(ri, wi, 1, Math.max(1, Math.min(6, Runtime.getRuntime().availableProcessors() - 1)));
                LearnGpuSetup.Bench k = LearnGpuSetup.bench(br, B);
                // CPU: one batch, timed
                int n = br.K * br.S * br.S; float[][] xs = new float[B][n], ys = new float[B][n], as = new float[B][Brain.A];
                br.train(xs, as, ys);   // warm-up (first call pays for compiling and allocating)
                int cs = 0; long s0 = System.nanoTime(); while (cs < 1 || (cs < 3 && System.nanoTime() - s0 < 1_500_000_000L)) { br.train(xs, as, ys); cs++; }
                double cpu = cs * B / ((System.nanoTime() - s0) / 1e9), gpuBest = k.best >= 0 ? k.sps[k.best] : 0;
                android.content.SharedPreferences.Editor ed = getPreferences(MODE_PRIVATE).edit().putFloat("cpu_r" + ri + "_w" + wi, (float) cpu).putFloat("gpu_r" + ri + "_w" + wi, (float) gpuBest);
                if (k.best >= 0) ed.putString("kern_r" + ri + "_w" + wi, GpuBrain.KIND_NAMES[k.best]).remove("batch_r" + ri + "_w" + wi);
                ed.apply();
                if (cpu > 1.1 * gpuBest) cpuWins.add(Brain.RES_NAMES[ri] + " " + Brain.WIDTH_NAMES[wi]);
                // both together: the processor's share sized from the two speeds, as learning would settle on it
                double both = k.best >= 0 ? LearnGpuSetup.benchShared(br, B, k.best, (int) Math.max(1, Math.round(B * cpu / Math.max(1, gpuBest)))) : 0;
                if (both > 0) bestGain = Math.max(bestGain, both / Math.max(gpuBest, cpu));
                sb.append(String.format(Locale.US, "%-6s %-5s %4.0f · %4.0f · %4.0f · %4.0f · %4.0f%n", Brain.RES_NAMES[ri], Brain.WIDTH_NAMES[wi], k.sps[0], k.sps[1], k.sps[2], cpu, both));
                for (int q = 0; q < 3; q++) if (k.err[q] != null && k.sps[q] == 0) {
                    String m = k.err[q]; sb.append("   ").append(GpuBrain.KIND_NAMES[q]).append(": ").append(m.length() > 60 ? m.substring(0, 60) + "…" : m).append('\n'); }
                if (ri == ri0 && wi == wi0 && k.best >= 0) prof[0] = LearnGpuSetup.profile(br, B, k.best);
                br.shutdown();
                final String txt = sb.toString(); runOnUiThread(() -> out.setText(txt + "\nmeasuring…"));
            }
            sb.append("\nThe app now uses the fastest GPU kernels for each size.\n");
            if (!cpuWins.isEmpty()) sb.append("The processor is faster for ").append(String.join(", ", cpuWins))
                    .append(".\n");
            if (bestGain > 0) sb.append(String.format(Locale.US, "Together they learn up to %.1f× as fast as the faster of the two alone.%n", bestGain));
            sb.append("With the blind twin off, the GPU and the processor learn together on every size (each takes a share of every batch). With it on, the twin uses the processor, so a size learns on the processor only where it is over twice as fast as the GPU.\n");
            if (prof[0] != null) sb.append("\nWhere the GPU time goes (").append(Brain.RES_NAMES[ri0]).append(" ").append(Brain.WIDTH_NAMES[wi0]).append("):\n").append(prof[0]);
            final String txt = sb.toString();
            runOnUiThread(() -> { out.setText(txt); out.setTextIsSelectable(true); dlg.getButton(android.app.AlertDialog.BUTTON_POSITIVE).setEnabled(true);
                dlg.setOnDismissListener(d -> startBrains()); });
        }, "speedtest").start();
    }

    private void trainLoopBody(final int B, GpuBrain gm, GpuBrain unused, String engine, int myRun, Brain mo, Brain bl) {
        Snap prev = snap;
        double eC = prev.eCopy, eB = prev.eBlind, eM = prev.eMotion;
        long steps = prev.steps, t0 = SystemClock.elapsedRealtime(), s0 = steps;
        float[] hC = prev.hCopy, hB = prev.hBlind, hM = prev.hMotion;
        String msg = prev.msg;
        java.util.concurrent.ExecutorService blindExec = java.util.concurrent.Executors.newSingleThreadExecutor();
        try { trainSteps(B, gm, engine, mo, bl, prev, eC, eB, eM, steps, t0, s0, hC, hB, hM, msg, blindExec, myRun); }
        finally { blindExec.shutdownNow(); }
    }

    private void trainSteps(final int B, GpuBrain gm, String engine, Brain mo, Brain bl, Snap prev, double eC, double eB, double eM, long steps, long t0, long s0,
                            float[] hC, float[] hB, float[] hM, String msg, java.util.concurrent.ExecutorService blindExec, int myRun) {
        long lastViz = 0, lastHist = 0, lastSave = System.currentTimeMillis(); double eT = 0; boolean calSaved = false;
        final Guard gMo = new Guard(mo), gBl = new Guard(bl);   // if learning blows up (NaN), go back to the last good copy and slow down
        final ParallaxSeg pseg = new ParallaxSeg(6);   // outlines of things from motion parallax; a fresh one per run (detail change, New brain, resume)
        final StillSeg still = stillSeg();             // learns from pseg's outlines to find them in a still view
        String segNote = "";
        // With the twin off, the processor would sit idle while the GPU learns: it takes a share of every batch instead (both work out
        // gradients at the same time, added on the GPU, one Adam step). The share adapts so neither waits long for the other.
        final boolean shared = gm != null && !blindOn;
        int bc = Math.max(1, B / 2); double tCpuSum = 0, tWaitSum = 0; int nTimed = 0;
        java.util.concurrent.Future<Float> blindPending = null;   // the blind twin's step on the processor, if still running
        long viewsM = 0, viewsB = 0;   // views each brain has learned from since this start
        long offered;                  // frames up to here have been offered to long-term memory
        synchronized (frameLock) { offered = fN - 1; }
        while (current(myRun)) {
            long nowMs = SystemClock.elapsedRealtime();
            // ---- gather a batch of (view, movement, view 0.2 s later)
            // xs: the view as it was; xw: the same view turned the way the gyroscope says the phone turned (what the motion brain gets)
            final int Bt = shared ? B + bc : B;   // views this step (GPU's B + the processor's share)
            // The motion brain gets each view pushed on by what moved by itself (MotionAhead), then turned (xw). The blind twin
            // still gets the plain view (it has no sensors, and the push uses the gyroscope); the copy curve still copies xs.
            float[][] xs = new float[Bt][], xw = new float[Bt][], as = new float[Bt][], ys = new float[Bt][], zs = new float[Bt][];
            int got = 0, rep = 0; long avail;
            synchronized (frameLock) { avail = fN; }
            Reservoir mem = memory;
            if (!paused && avail > K + 30 && mem != null) {
                // every new moment is offered once to long-term memory
                for (long i = Math.max(offered + 1, avail - MAXF + 2); i <= avail - 1 - K && i < aheadDone; i++) {
                    byte[] xb, yb; long ti, tj;
                    synchronized (frameLock) {
                        xb = ahead[(int) (i % MAXF)]; yb = frames[(int) ((i + K) % MAXF)];   // memory keeps the pushed view
                        ti = frameT[(int) (i % MAXF)]; tj = frameT[(int) ((i + K) % MAXF)];
                    }
                    offered = i;
                    if (xb == null || yb == null || tj - ti > 400_000_000L || tj <= ti) continue;
                    float[] a = action(ti, tj);
                    if (a != null) mem.offer(xb, a, yb);
                }
                // a share of the batch replayed from long-term memory, the rest from the last minute
                for (int q = mem.share(Bt); got < q; ) {
                    float[] a = new float[Brain.A]; byte[][] m = mem.sample(a);
                    if (m == null) break;
                    float[] x = toF(m[0]), y = toF(m[1]);
                    xs[got] = x; ys[got] = y; as[got] = a; zs[got] = new float[Brain.A];
                    xw[got] = EgoWarp.warp(x, mo.S, focal, a, calib.signs()); got++;
                }
                rep = got;   // replayed views (stored already pushed): left out of the copy and turn curves
            }
            if (!paused && avail > K + 30) {
                for (int tries = 0; tries < Bt * 4 && got < Bt; tries++) {
                    long lo = Math.max(0, avail - MAXF + 2), hi = avail - 1 - K;
                    if (hi <= lo) break;
                    long i = lo + (long) (rnd.nextDouble() * (hi - lo));
                    byte[] xb, pb, yb; long ti, tj;
                    synchronized (frameLock) {
                        xb = frames[(int) (i % MAXF)]; pb = ahead[(int) (i % MAXF)]; yb = frames[(int) ((i + K) % MAXF)];
                        ti = frameT[(int) (i % MAXF)]; tj = frameT[(int) ((i + K) % MAXF)];
                    }
                    if (xb == null || pb == null || yb == null || xb.length != Colour.bytes(mo.S) || pb.length != xb.length || tj - ti > 400_000_000L || tj <= ti) continue;
                    float[] x = toF(xb), y = toF(yb);
                    float[] a = action(ti, tj);
                    if (a == null) continue;
                    xs[got] = x; ys[got] = y; as[got] = a; zs[got] = new float[Brain.A];
                    xw[got] = EgoWarp.warp(toF(pb), mo.S, focal, a, calib.signs()); got++;
                }
            }
            if (got == Bt) {
                float lm, lb = (float) eB;
                boolean useBlind = blindOn, blindGot = false;
                try {
                    // With the GPU on the main brain, the blind twin learns on the processor alongside, from the same moments,
                    // but never holds the GPU up: if its last step is still running, this batch goes without it.
                    if (useBlind && gm != null) {
                        if (blindPending != null && blindPending.isDone()) { lb = blindPending.get(); if (gBl.check(lb, null)) lb = (float) eB; blindGot = true; blindPending = null; viewsB += Math.min(B, Brain.batchFor(resIdx, widthIdx)); }
                        if (blindPending == null) {
                            int nb = Math.min(B, Brain.batchFor(resIdx, widthIdx));
                            final float[][] fx = Arrays.copyOf(xs, nb), fz = Arrays.copyOf(zs, nb), fy = Arrays.copyOf(ys, nb);
                            blindPending = blindExec.submit(() -> bl.train(fx, fz, fy));
                        }
                    }
                    if (shared) {
                        final float[][] cx = Arrays.copyOfRange(xw, B, Bt), ca = Arrays.copyOfRange(as, B, Bt), cy = Arrays.copyOfRange(ys, B, Bt);
                        final long[] tc = new long[1]; long w0 = System.nanoTime();
                        lm = gm.trainShared(Arrays.copyOf(xw, B), Arrays.copyOf(as, B), Arrays.copyOf(ys, B),
                                g -> { long c0 = System.nanoTime(); float l = mo.gradSum(cx, ca, cy, g); tc[0] = System.nanoTime() - c0; return new float[]{l, cx.length}; });
                        // balance: time the step waited for the GPU after the processor was done vs the processor's own time
                        tCpuSum += tc[0]; tWaitSum += Math.max(0, System.nanoTime() - w0 - tc[0]); nTimed++;
                        if (nTimed == 6) {
                            if (tWaitSum > 0.25 * tCpuSum) bc = Math.min(3 * B, bc + 1);        // the processor waits: give it more
                            else if (tWaitSum < 0.08 * tCpuSum) bc = Math.max(1, bc - 1);       // the GPU waits for the processor: give it less
                            tCpuSum = tWaitSum = 0; nTimed = 0;
                        }
                    } else lm = gm != null ? gm.train(xw, as, ys) : mo.train(xw, as, ys);
                    if (gMo.check(lm, gm)) lm = (float) eM;   // this step blew up: the brain went back to its last good copy
                    if (useBlind && gm == null) { lb = bl.train(xs, zs, ys); if (gBl.check(lb, null)) lb = (float) eB; blindGot = true; viewsB += B; }
                    viewsM += Bt;
                }
                catch (Exception e) { blindExec.shutdownNow(); return; }   // brain was shut down (size switch / leaving the screen)
                // copy curve: copying the plain view; turn curve: the plain view turned by the gyroscope (the push left out, so
                // both keep meaning what they meant). Fresh moments only: replayed ones were stored already pushed.
                double lc = 0, lt = 0; int nc = 0;
                for (int b = rep; b < B; b++) {
                    float[] t = EgoWarp.warp(xs[b], mo.S, focal, as[b], calib.signs()); nc++;
                    for (int k = 0; k < xs[b].length; k++) { double e = xs[b][k] - ys[b][k], et = t[k] - ys[b][k]; lc += e * e; lt += et * et; } }
                if (nc > 0) { lc /= nc * (double) xs[0].length; lt /= nc * (double) xs[0].length; } else { lc = eC; lt = eT; }
                eT = eT == 0 ? lt : eT + 0.02 * (lt - eT);
                // keep checking which way the gyroscope's axes map onto the image (a couple of moments per step: cheap)
                for (int b = B - 1; b >= Math.max(0, B - 2); b--)   // the newest moments (the first ones may be replayed from long-term memory)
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
                // save every 2 minutes while learning, so a crash or the phone closing the app loses at most that much
                if (nowMs - lastSave > 120_000) {
                    lastSave = nowMs;
                    try { if (gm != null) gm.syncAll(); saveBrain(mo, "motion"); saveHistory(); saveStillSeg(); } catch (RuntimeException e) { DebugReport.log("periodic save failed", e); }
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
                long n; byte[] curB = null, oldB = null, oldA = null; float[] act0 = null;
                synchronized (frameLock) {
                    n = fN;
                    for (long j = n - 1; j >= Math.max(K, n - 15) && curB == null; j--) {
                        byte[] c = frames[(int) (j % MAXF)], o = frames[(int) ((j - K) % MAXF)];
                        if (c == null || o == null) continue;
                        long a = frameT[(int) (j % MAXF)], bb = frameT[(int) ((j - K) % MAXF)];
                        float[] act = action(bb, a);
                        if (act != null && c.length == Colour.bytes(mo.S)) { curB = c; oldB = o; oldA = ahead[(int) ((j - K) % MAXF)]; act0 = act; }
                    }
                }
                if (curB != null) {
                    float[] cur = toF(curB), old = toF(oldB);
                    float[] Rt = EgoWarp.rotation(act0, calib.signs());
                    float[] oldTurned = EgoWarp.warp(old, mo.S, focal, Rt, null);
                    // the brain is shown the pushed view, turned (as it learns); the outlines below still use the plain one
                    float[] shown = oldA != null && oldA.length == oldB.length ? EgoWarp.warp(toF(oldA), mo.S, focal, Rt, null) : oldTurned;
                    try { sn.imagined = gm != null ? gm.predict(shown, act0) : mo.predict(shown, act0); } catch (RuntimeException e) { return; }
                    sn.now = cur;
                    sn.surprise = Colour.surprise(sn.imagined, cur, mo.S);
                    ParallaxSeg.Result pr = pseg.update(oldTurned, cur, mo.S, focal, Rt);   // needs no trained brain
                    sn.moving = pr.at(pr.moving, mo.S); sn.regions = pr.at(pr.labels, mo.S);
                    // the phone moved sideways: parallax showed where things end, so teach the still-view learner with it.
                    // It didn't (held still, or only turned): parallax has nothing to go on, so the outlines of still things
                    // come from the still-view learner once it has learned enough; what moves by itself still comes from pseg.
                    synchronized (still) {
                        if (pr.translation != null && pseg.calls >= 2) still.learn(cur, mo.S, pr.labels);
                        else if (still.steps() >= StillSeg.READY) sn.regions = StillSeg.at(still.segment(cur, mo.S, 6), mo.S);
                        segNote = still.steps() < StillSeg.READY ? String.format(Locale.US, " · still outlines: learning from motion %d/%d", still.steps(), StillSeg.READY)
                            : pr.translation == null ? " · outlines from the still view" : " · outlines from motion";
                    }
                }
                sn.filters = gm != null ? gm.firstFilters() : mo.firstFilters(); sn.S = mo.S; sn.C1 = mo.C1; sn.res = resIdx; sn.width = widthIdx; sn.blindOn = blindOn; sn.engine = engine + (shared ? " · processor learns alongside: " + bc + " of " + (B + bc) + " views/step" : "") + gMo.note() + segNote + (mo.latent() ? String.format(Locale.US, " · hybrid learning, latent error %.3f", mo.latentLoss()) : "");
                sn.steps = steps; sn.frames = Math.min(n, MAXF); sn.batch = shared ? B + bc : B;
                double secs = (nowMs - t0) / 1000.0; sn.sps = secs > 1 ? (steps - s0) / secs : 0;
                sn.hCopy = hC; sn.hBlind = hB; sn.hMotion = hM;
                sn.eCopy = eC; sn.eBlind = eB; sn.eMotion = eM; sn.eTurn = eT; sn.blindShare = viewsM > 0 ? (double) viewsB / viewsM : 1; sn.calSettled = calib.settled(); sn.msg = msg;
                snap = sn;
                dash.postInvalidate(); if (lens != null) lens.postInvalidate();
            }
        }
    }

    private static float[] append(float[] a, float v) {
        if (a.length >= 600) { float[] b = new float[300]; for (int k = 0; k < 300; k++) b[k] = a[2 * k + 1]; a = b; }   // keep it light: thin out old points
        float[] b = Arrays.copyOf(a, a.length + 1); b[a.length] = v; return b;
    }}
