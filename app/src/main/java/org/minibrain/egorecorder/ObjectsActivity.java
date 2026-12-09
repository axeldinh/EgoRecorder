package org.minibrain.egorecorder;

import android.Manifest;
import android.app.Activity;
import android.app.AlertDialog;
import android.content.Context;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.ImageFormat;
import android.graphics.Paint;
import android.graphics.RectF;
import android.graphics.SurfaceTexture;
import android.graphics.drawable.GradientDrawable;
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
import android.text.InputType;
import android.util.Range;
import android.util.Size;
import android.view.Gravity;
import android.view.MotionEvent;
import android.view.Surface;
import android.view.TextureView;
import android.view.View;
import android.view.WindowManager;
import android.widget.Button;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.HorizontalScrollView;
import android.widget.ImageView;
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
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.Random;

/**
 * Objects: teach the phone a thing by holding the button while you move around it; it then recognises it from
 * other sides. By default it looks at the reticle (the centre half of the view); colour the thing in with your finger
 * on the picture instead, and that mask follows it as you move (ObjectMask): teaching stores, and recognition looks at, only what is
 * inside the mask, cut out around it (on synthetic cluttered scenes: 28% instead of 15%, tests/src/ObjectMaskTest.java). Meanwhile it keeps learning, without labels, that views seen close together in time belong together
 * (temporal contiguity), which is how it builds descriptions that stay stable across viewpoints.
 */
public class ObjectsActivity extends Activity {
    static final int MAXF = 600;         // remembered frames (~20 s)

    private TextureView preview;
    private Overlay overlay;
    private TextView status;
    private LinearLayout shelf;
    private Button teachBtn, regionsBtn, learnBtn, notBtn, clearBtn;
    private Button sizeBtn;

    private CameraManager camMgr; private CameraDevice camera; private CameraCaptureSession session; private ImageReader reader;
    private int sensorOrientation = 90;
    private HandlerThread camThread; private Handler camHandler;

    private final Object frameLock = new Object();
    private byte[][] frames = new byte[MAXF][]; private long fN = 0;
    private final long[] frameT = new long[MAXF];   // when each view arrived (elapsed-realtime ns), to pair it with what was heard

    // ---- hearing: the microphone feeds the ear; the audio head learns which sights go with which sounds
    private final Hearing ear = new Hearing();
    private AudioHead audio; private Thread mic; private volatile boolean micOn = false;
    private volatile int R = 64;          // stored frame side (= 2·S)
    /** the newest view in colour (CS×CS, Colour's layout), for finding things with the still-view outlines */
    private volatile byte[] lastColour; static final int CS = 64;
    /** Learn's still-view learner (outlines of things in one view, taught by motion), borrowed read-only; null until saved */
    private volatile StillSeg still;

    private volatile int resIdx = 0, widthIdx = 1;
    /** side taught views are stored at for the current detail (ObjectViews.viewSide); each stored view keeps its own */
    private volatile int VS = 64;
    private volatile SharedSight shared;   // the Learn screen's brain, lent for recognition (null until Learn has trained one)
    private WorldBrain brain; private Thread worker; private volatile boolean running = false;
    /** learning ran out of memory at this detail and size */
    private volatile boolean tooBig = false;
    private volatile boolean learning = true, showRegions = false, teaching = false, discovering = false;
    /** finds things by itself: follows the still-view regions and keeps views of each (Discovery); only used by the loop thread */
    private final Discovery disc = new Discovery();
    private volatile boolean flushDiscovery = false;
    private Button discoverBtn;

    // taught objects (guarded by objLock): name + views (side×side bytes, see ObjectViews)
    static final class Obj { String name; List<byte[]> views = new ArrayList<>(); float[][] emb; }
    private final Object objLock = new Object();
    private final List<Obj> objects = new ArrayList<>();
    private final List<byte[]> pending = new ArrayList<>();

    static final class Snap { List<boolean[]> following; int found; String label = "", detail = ""; float score; int[] regions; int regionsN = WorldBrain.G; float[] heard; int K = 5; long steps; double sps; String msg = null; }

    // ---- the chosen object (ObjectMask): painted on the overlay, followed on the camera thread; guarded by itself
    private final ObjectMask om = new ObjectMask();
    private volatile boolean erasing = false;    // the finger paints "not this" instead of the thing
    private volatile boolean hasMask = false;    // something is painted (the buttons follow it)
    private volatile int droppedViews = 0;       // views skipped while teaching because the mask was lost
    private volatile float[] lastGrey;           // the latest view at the mask's grid, for painting
    /** the latest view with the mask that goes with it (mask null: none chosen) */
    static final class Chosen { byte[] frame; int n; boolean[] mask; boolean lost; }
    private volatile Chosen chosen = new Chosen();
    private volatile Snap snap = new Snap();
    private final Random rnd = new Random();

    // ================================================================== UI
    @Override protected void onCreate(Bundle b) {
        super.onCreate(b);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        LinearLayout root = new LinearLayout(this); root.setOrientation(LinearLayout.VERTICAL); root.setBackgroundColor(0xFF0B110E);

        LinearLayout top = new LinearLayout(this); top.setPadding(16, 12, 16, 8);
        sizeBtn = pill(""); sizeBtn.setOnClickListener(v -> showSizes()); top.addView(sizeBtn, new LinearLayout.LayoutParams(-1, 110));
        root.addView(Nav.header(this, "Objects", "Hold to teach an object while moving around it; it then recognises it from new angles"));
        root.addView(top, new LinearLayout.LayoutParams(-1, -2));

        int w = getResources().getDisplayMetrics().widthPixels;
        FrameLayout pv = new FrameLayout(this);
        preview = new TextureView(this); pv.addView(preview, new FrameLayout.LayoutParams(w, w * 4 / 3));
        overlay = new Overlay(this); pv.addView(overlay, new FrameLayout.LayoutParams(w, w * 4 / 3));
        overlay.setOnTouchListener((v, e) -> onPaintTouch(e));
        root.addView(pv, new LinearLayout.LayoutParams(w, 0, 1));

        status = new TextView(this); status.setTextColor(0xFFB9CDC0); status.setTextSize(12); status.setPadding(24, 6, 24, 0);
        root.addView(status, new LinearLayout.LayoutParams(-1, -2));

        HorizontalScrollView hs = new HorizontalScrollView(this);
        shelf = new LinearLayout(this); shelf.setPadding(16, 8, 16, 8); hs.addView(shelf);
        root.addView(hs, new LinearLayout.LayoutParams(-1, -2));

        LinearLayout bottom = new LinearLayout(this); bottom.setPadding(16, 4, 16, 20);
        teachBtn = pill("Hold to teach"); teachBtn.setTextSize(16);
        GradientDrawable tg = new GradientDrawable(); tg.setCornerRadius(60); tg.setColor(0xFFE0245E); teachBtn.setBackground(tg);
        teachBtn.setOnTouchListener((v, e) -> {
            if (e.getAction() == MotionEvent.ACTION_DOWN) { synchronized (objLock) { pending.clear(); } droppedViews = 0; setErase(false); teaching = true; teachBtn.setText("Move around it…"); }
            else if (e.getAction() == MotionEvent.ACTION_UP || e.getAction() == MotionEvent.ACTION_CANCEL) { teaching = false; teachBtn.setText(teachText()); askName(); }
            return true; });
        regionsBtn = pill("Regions: off"); regionsBtn.setOnClickListener(v -> { showRegions = !showRegions; regionsBtn.setText(showRegions ? "Regions: on" : "Regions: off"); });
        discoverBtn = pill("Discover: off"); discoverBtn.setOnClickListener(v -> {
            if (!discovering) { StillSeg ss = still; if (ss == null || !ss.ready()) { Toast("Discovering needs outlines: first walk about for a minute in Learn (it learns them from motion)."); return; } }
            discovering = !discovering; if (!discovering) flushDiscovery = true; discoverBtn.setText(discovering ? "Discover: on" : "Discover: off"); });
        learnBtn = pill("Learning: on"); learnBtn.setOnClickListener(v -> { learning = !learning; learnBtn.setText(learning ? "Learning: on" : "Learning: off"); });
        bottom.addView(teachBtn, new LinearLayout.LayoutParams(0, 150, 1.6f));
        bottom.addView(regionsBtn, new LinearLayout.LayoutParams(0, 150, 1));
        bottom.addView(discoverBtn, new LinearLayout.LayoutParams(0, 150, 1));
        bottom.addView(learnBtn, new LinearLayout.LayoutParams(0, 150, 1));
        root.addView(bottom, new LinearLayout.LayoutParams(-1, -2));
        LinearLayout row2 = new LinearLayout(this); row2.setPadding(16, 0, 16, 12);
        notBtn = pill("Erase: off"); clearBtn = pill("Clear mask");
        notBtn.setOnClickListener(v -> setErase(!erasing));
        clearBtn.setOnClickListener(v -> { synchronized (om) { om.clear(); } chosen = new Chosen(); setErase(false); markMask(false); });
        row2.addView(notBtn, new LinearLayout.LayoutParams(0, 120, 1)); row2.setVisibility(View.GONE);
        row2.addView(clearBtn, new LinearLayout.LayoutParams(0, 120, 1));
        root.addView(row2, new LinearLayout.LayoutParams(-1, -2)); maskRow = row2;
        root.addView(Nav.bar(this, 1), new LinearLayout.LayoutParams(-1, -2));
        setContentView(root);

        camMgr = (CameraManager) getSystemService(CAMERA_SERVICE);
        resIdx = Math.max(0, Math.min(WorldBrain.RES.length - 1, getPreferences(MODE_PRIVATE).getInt("res", 0)));
        widthIdx = Math.max(0, Math.min(WorldBrain.WIDTHS.length - 1, getPreferences(MODE_PRIVATE).getInt("width", 1)));
        markRes();
        loadObjects(); refreshShelf();
    }

    private LinearLayout maskRow;
    private String teachText() { return hasMask ? "Hold to teach the painted thing" : "Hold to teach"; }
    /** "Erase" on: the finger paints what isn't part of the thing */
    private void setErase(boolean on) {
        erasing = on; runOnUiThread(() -> { notBtn.setText(on ? "Erase: on" : "Erase: off");
            GradientDrawable b = new GradientDrawable(); b.setCornerRadius(60); b.setColor(on ? 0xFFFF4FA3 : 0xFF22302A); notBtn.setBackground(b); });
        overlay.postInvalidate();
    }
    /** the mask buttons only show once something is painted, and Teach says what it will store */
    private void markMask(boolean has) {
        if (has == hasMask) return; hasMask = has;
        runOnUiThread(() -> { maskRow.setVisibility(has ? View.VISIBLE : View.GONE); if (!teaching) teachBtn.setText(teachText()); });
        if (!has) setErase(false);
    }
    /** a finger on the picture paints with a brush ~2 cells wide (of 32 across the square); with Erase on, "not this" */
    private float downX, downY; private long downT; private boolean downHadMask;
    private boolean onPaintTouch(MotionEvent e) {
        if (teaching) return false;
        if (e.getAction() == MotionEvent.ACTION_DOWN) { downX = e.getX(); downY = e.getY(); downT = e.getEventTime(); downHadMask = hasMask; }
        if (e.getAction() == MotionEvent.ACTION_UP && !downHadMask && !erasing && tapChoose(e)) return true;
        boolean erase = erasing && hasMask;
        float W = overlay.getWidth(), top = (overlay.getHeight() - W) / 2; float[] g = lastGrey; if (g == null || W <= 0) return true;
        if (e.getAction() == MotionEvent.ACTION_DOWN && (e.getY() < top || e.getY() > top + W)) return false;   // outside the analysed square
        boolean[] p = new boolean[ObjectMask.N * ObjectMask.N];
        for (int h = 0; h <= e.getHistorySize(); h++) {
            float x = h < e.getHistorySize() ? e.getHistoricalX(h) : e.getX(), y = h < e.getHistorySize() ? e.getHistoricalY(h) : e.getY();
            ObjectMask.brush(p, x / W * ObjectMask.N, (y - top) / W * ObjectMask.N, 1.8f);
        }
        boolean has; synchronized (om) { om.paint(p, g, !erase); has = om.mask() != null; }
        markMask(has); overlay.postInvalidate();
        return true;
    }

    /**
     * A quick tap (no mask yet) on a thing: choose the whole region the still-view outlines put it in, instead of painting it
     * in. Needs Learn's still-view learner to have learned enough; returns false (the tap stays a dab of paint) otherwise,
     * or when the tap lands on the background (a region covering most of the view).
     */
    private boolean tapChoose(MotionEvent e) {
        float dp = getResources().getDisplayMetrics().density;
        if (e.getEventTime() - downT > 350 || Math.hypot(e.getX() - downX, e.getY() - downY) > 12 * dp) return false;
        StillSeg ss = still; byte[] lc = lastColour; float[] g = lastGrey; float W = overlay.getWidth(), top = (overlay.getHeight() - W) / 2;
        if (ss == null || !ss.ready() || lc == null || g == null || W <= 0) return false;
        int[] lab = ss.segment(Colour.toF(lc, CS), CS, 6);
        boolean[] m = StillSeg.regionAt(lab, e.getX() / W, (e.getY() - top) / W, 0.6f);
        if (m == null) return false;
        boolean has; synchronized (om) { om.clear(); om.paint(m, g, true); has = om.mask() != null; }
        markMask(has); overlay.postInvalidate();
        return true;
    }

    private Button pill(String t) {
        Button bt = new Button(this); bt.setText(t); bt.setAllCaps(false); bt.setTextSize(13); bt.setTextColor(Color.WHITE);
        GradientDrawable g = new GradientDrawable(); g.setCornerRadius(60); g.setColor(0xFF22302A); bt.setBackground(g); return bt;
    }
    private void markRes() { sizeBtn.setText("Objects brain: " + WorldBrain.RES_NAMES[resIdx] + " · " + WorldBrain.WIDTH_NAMES[widthIdx] + "  ⚙"); }
    /** Detail (32–256 px) and size (Small–Giant) of the Objects brain; each combination keeps its own saved brain. */
    private void showSizes() {
        LinearLayout box = new LinearLayout(this); box.setOrientation(LinearLayout.VERTICAL); box.setPadding(36, 24, 36, 12);
        final AlertDialog[] dlg = new AlertDialog[1];
        TextView h1 = new TextView(this); h1.setText("Detail"); h1.setTextColor(Color.WHITE); h1.setTextSize(15); box.addView(h1);
        LinearLayout r1 = new LinearLayout(this);
        for (int i = 0; i < WorldBrain.RES.length; i++) { final int ri = i; Button bt = Nav.pill(this, WorldBrain.RES_NAMES[i], i == resIdx);
            bt.setOnClickListener(v -> { dlg[0].dismiss(); switchSize(ri, widthIdx); }); r1.addView(bt, cell()); }
        box.addView(r1);
        TextView h2 = new TextView(this); h2.setText("Brain size"); h2.setTextColor(Color.WHITE); h2.setTextSize(15); h2.setPadding(0, 18, 0, 0); box.addView(h2);
        for (int row = 0; row < 2; row++) { LinearLayout r = new LinearLayout(this);
            for (int i = row * 3; i < Math.min(WorldBrain.WIDTHS.length, row * 3 + 3); i++) { final int wi = i; Button bt = Nav.pill(this, WorldBrain.WIDTH_NAMES[i], i == widthIdx);
                bt.setOnClickListener(v -> { dlg[0].dismiss(); switchSize(resIdx, wi); }); r.addView(bt, cell()); }
            box.addView(r); }
        TextView hint = new TextView(this); hint.setTextColor(0xFF9FB1A6); hint.setTextSize(11); hint.setPadding(6, 12, 6, 8);
        hint.setText("More detail and bigger brains see more but learn more slowly (Objects learns on the processor). Each combination keeps its own brain; taught objects are kept for all of them. From 128 px, new views are stored in more detail.");
        box.addView(hint);
        android.widget.ScrollView sv = new android.widget.ScrollView(this); sv.addView(box);
        dlg[0] = new AlertDialog.Builder(this).setView(sv).create(); dlg[0].show();
    }
    private LinearLayout.LayoutParams cell() { LinearLayout.LayoutParams l = new LinearLayout.LayoutParams(0, -2, 1); l.setMargins(6, 6, 6, 6); return l; }

    private void askName() {
        final List<byte[]> views; synchronized (objLock) { views = new ArrayList<>(pending); pending.clear(); }
        if (views.size() < 3) { Toast(droppedViews > views.size() ? "The mask lost the thing, so almost nothing was stored. Paint it again (or Clear mask) and move more slowly." : "Hold the button a bit longer while pointing at the object."); return; }
        final EditText in = new EditText(this); in.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_CAP_SENTENCES);
        in.setHint("e.g. mug");
        new AlertDialog.Builder(this).setTitle("What is it? (" + views.size() + " views)").setView(in)
            .setPositiveButton("Save", (d, wh) -> {
                String name = in.getText().toString().trim(); if (name.isEmpty()) name = "Object " + (objects.size() + 1);
                synchronized (objLock) {
                    Obj found = null; for (Obj o : objects) if (o.name.equalsIgnoreCase(name)) found = o;
                    if (found == null) { found = new Obj(); found.name = name; objects.add(found); }
                    found.views.addAll(views); while (found.views.size() > 200) found.views.remove(0); found.emb = null;
                }
                saveObjects(); refreshShelf();
            }).setNegativeButton("Discard", null).show();
    }

    /** things found by discovering since the screen opened */
    private volatile int discovered = 0;
    /** How alike two sets of views look: for each view of a, its best match among b's, averaged. */
    static float likeness(float[][] a, float[][] b) {
        if (a == null || b == null || a.length == 0 || b.length == 0) return -1;
        float tot = 0; for (float[] x : a) { float mx = -1; for (float[] y : b) { float s = 0; for (int k = 0; k < x.length; k++) s += x[k] * y[k]; mx = Math.max(mx, s); } tot += mx; }
        return tot / a.length;
    }
    /**
     * A thing Discovery followed long enough: if its views look like an object already on the shelf, they are added to it
     * (more sides of the same thing); otherwise it becomes a new unnamed object ("Thing 3"), to be named later — or never.
     */
    private void adopt(WorldBrain b, Discovery.Track t) {
        float[][] em = new float[t.views.size()][]; for (int k = 0; k < em.length; k++) em[k] = embed(b, t.views.get(k), ObjectViews.side(t.views.get(k)), false);
        List<Obj> objs; synchronized (objLock) { objs = new ArrayList<>(objects); }
        Obj best = null; float bs = -1; for (Obj o : objs) { float s = likeness(em, o.emb); if (s > bs) { bs = s; best = o; } }
        String msg;
        synchronized (objLock) {
            if (best != null && (bs >= SAME_THING || (unnamed(best) && bs >= SAME_FOUND))) { best.views.addAll(t.views); while (best.views.size() > 200) best.views.remove(0); best.emb = null; msg = "Saw “" + best.name + "” again: " + t.views.size() + " more views"; }
            else { int k = 1; while (true) { String nm = "Thing " + k; boolean used = false; for (Obj o : objects) if (o.name.equalsIgnoreCase(nm)) used = true; if (!used) break; k++; }
                Obj o = new Obj(); o.name = "Thing " + k; o.views.addAll(t.views); o.emb = em; objects.add(o); discovered++; msg = "Found a new thing: “" + o.name + "” (" + t.views.size() + " views). Tap it on the shelf to name it."; }
        }
        DebugReport.log("discovery: " + msg + String.format(Locale.US, " (closest match %.2f)", bs));
        saveObjects(); refreshShelf(); Toast(msg);
    }
    /** views of a found thing this alike (likeness) to a known object's are taken as the same thing */
    static final float SAME_THING = 0.85f;
    /** ...and this alike to a thing found earlier and not named yet. Walking around one object, Discover tends to find it
     *  again and again; on a phone the repeats were 0.80–0.82 alike, just short of SAME_THING, and filled the shelf with
     *  "Thing 1…9" in a minute. Named objects keep the stricter bar, so a found thing isn't wrongly added to them. */
    static final float SAME_FOUND = 0.78f;
    static boolean unnamed(Obj o) { return o.name.matches("Thing \\d+"); }

    private void Toast(String s) { runOnUiThread(() -> android.widget.Toast.makeText(this, s, android.widget.Toast.LENGTH_SHORT).show()); }

    private void refreshShelf() {
        runOnUiThread(() -> {
            shelf.removeAllViews();
            List<Obj> copy; synchronized (objLock) { copy = new ArrayList<>(objects); }
            if (copy.isEmpty()) { TextView t = new TextView(this); t.setText("Nothing taught yet."); t.setTextColor(0xFF9FB1A6); shelf.addView(t); return; }
            for (Obj o : copy) {
                LinearLayout c = new LinearLayout(this); c.setOrientation(LinearLayout.VERTICAL); c.setPadding(8, 0, 8, 0); c.setGravity(Gravity.CENTER_HORIZONTAL);
                ImageView iv = new ImageView(this); byte[] mid = o.views.get(o.views.size() / 2); iv.setImageBitmap(gray(mid, ObjectViews.side(mid))); iv.setScaleType(ImageView.ScaleType.FIT_XY);
                c.addView(iv, new LinearLayout.LayoutParams(130, 130));
                TextView t = new TextView(this); t.setText(o.name + " · " + o.views.size()); t.setTextColor(Color.WHITE); t.setTextSize(11); c.addView(t);
                c.setOnClickListener(v -> new AlertDialog.Builder(this).setTitle("“" + o.name + "” · " + o.views.size() + " views")
                        .setPositiveButton("Name it", (d, wh) -> rename(o))
                        .setNeutralButton("Forget", (d, wh) -> { synchronized (objLock) { objects.remove(o); } saveObjects(); refreshShelf(); })
                        .setNegativeButton("Keep", null).show());
                shelf.addView(c);
            }
        });
    }

    /** Names (or renames) an object; a name that is already on the shelf joins the two (same thing found twice). */
    private void rename(Obj o) {
        final EditText in = new EditText(this); in.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_CAP_SENTENCES); in.setText(o.name); in.selectAll();
        new AlertDialog.Builder(this).setTitle("What is it?").setView(in).setPositiveButton("Save", (d, wh) -> {
            String nm = in.getText().toString().trim(); if (nm.isEmpty()) return;
            synchronized (objLock) {
                Obj same = null; for (Obj x : objects) if (x != o && x.name.equalsIgnoreCase(nm)) same = x;
                if (same != null) { same.views.addAll(o.views); while (same.views.size() > 200) same.views.remove(0); same.emb = null; objects.remove(o); }
                else o.name = nm;
            }
            saveObjects(); refreshShelf();
        }).setNegativeButton("Cancel", null).show();
    }

    static Bitmap gray(byte[] b, int s) { int[] c = new int[s * s]; for (int k = 0; k < s * s; k++) { int g = b[k] & 0xFF; c[k] = Color.rgb(g, g, g); } return Bitmap.createBitmap(c, s, s, Bitmap.Config.ARGB_8888); }

    // ================================================================== lifecycle
    @Override protected void onResume() {
        super.onResume();
        camThread = new HandlerThread("cam"); camThread.start(); camHandler = new Handler(camThread.getLooper());
        startBrain();
        boolean cam = checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED, mi = checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED;
        if (!cam || !mi) requestPermissions(cam ? new String[]{Manifest.permission.RECORD_AUDIO} : new String[]{Manifest.permission.CAMERA, Manifest.permission.RECORD_AUDIO}, 1);
        if (cam) whenReady();
        startMic();
    }
    @Override public void onRequestPermissionsResult(int rc, String[] p, int[] r) {
        for (int i = 0; i < p.length && i < r.length; i++) if (r[i] == PackageManager.PERMISSION_GRANTED) {
            if (p[i].equals(Manifest.permission.CAMERA)) whenReady(); else if (p[i].equals(Manifest.permission.RECORD_AUDIO)) startMic(); }
    }

    /** Listens at 16 kHz and feeds the ear in 32 ms steps. Nothing is stored beyond the ear's last ~25 s of frequency bands. */
    private void startMic() {
        if (micOn || checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) return;
        micOn = true;
        mic = new Thread(() -> {
            android.media.AudioRecord rec = null;
            try {
                int min = android.media.AudioRecord.getMinBufferSize(Hearing.RATE, android.media.AudioFormat.CHANNEL_IN_MONO, android.media.AudioFormat.ENCODING_PCM_16BIT);
                // VOICE_RECOGNITION: the microphone with the least processing (no automatic gain) on most phones
                rec = new android.media.AudioRecord(android.media.MediaRecorder.AudioSource.VOICE_RECOGNITION, Hearing.RATE, android.media.AudioFormat.CHANNEL_IN_MONO,
                        android.media.AudioFormat.ENCODING_PCM_16BIT, Math.max(min, Hearing.HOP * 8));
                if (rec.getState() != android.media.AudioRecord.STATE_INITIALIZED) return;
                rec.startRecording();
                short[] buf = new short[Hearing.HOP];
                while (micOn) {
                    int got = 0;
                    while (got < buf.length && micOn) { int k = rec.read(buf, got, buf.length - got); if (k <= 0) break; got += k; }
                    if (got == buf.length) ear.add(buf, 0, SystemClock.elapsedRealtimeNanos());
                    else if (micOn) Thread.sleep(20);
                }
            } catch (Exception ignored) {
            } finally { if (rec != null) try { rec.stop(); } catch (Exception ignored) { } if (rec != null) rec.release(); }
        }, "mic");
        mic.start();
    }
    private void stopMic() { micOn = false; if (mic != null) try { mic.join(1000); } catch (InterruptedException ignored) { } mic = null; }
    private void whenReady() {
        if (preview.isAvailable()) openCamera();
        else preview.setSurfaceTextureListener(new TextureView.SurfaceTextureListener() {
            public void onSurfaceTextureAvailable(SurfaceTexture s, int w, int h) { openCamera(); }
            public void onSurfaceTextureSizeChanged(SurfaceTexture s, int w, int h) { }
            public boolean onSurfaceTextureDestroyed(SurfaceTexture s) { return true; }
            public void onSurfaceTextureUpdated(SurfaceTexture s) { } });
    }
    @Override protected void onPause() {
        synchronized (om) { om.clear(); } chosen = new Chosen();   // the view will have moved on by the time we're back
        stopMic();
        stopBrain(true);
        try { if (session != null) session.close(); } catch (Exception ignored) { }
        if (camera != null) camera.close(); if (reader != null) reader.close();
        session = null; camera = null; reader = null; camThread.quitSafely();
        super.onPause();
    }

    // ================================================================== camera
    private void openCamera() {
        try {
            String id = null; CameraCharacteristics ch = null;
            for (String c : camMgr.getCameraIdList()) { CameraCharacteristics cc = camMgr.getCameraCharacteristics(c); Integer f = cc.get(CameraCharacteristics.LENS_FACING);
                if (f != null && f == CameraCharacteristics.LENS_FACING_BACK) { id = c; ch = cc; break; } }
            if (id == null) return;
            Integer so = ch.get(CameraCharacteristics.SENSOR_ORIENTATION); sensorOrientation = so == null ? 90 : so;
            StreamConfigurationMap map = ch.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP);
            Size best = null; long bs = Long.MAX_VALUE;
            for (Size s : map.getOutputSizes(ImageFormat.YUV_420_888)) { long sc = Math.abs((long) s.getWidth() * s.getHeight() - 640L * 480) + (s.getWidth() * 3 == s.getHeight() * 4 ? 0 : 100_000); if (sc < bs) { bs = sc; best = s; } }
            final Size ys = best;
            reader = ImageReader.newInstance(ys.getWidth(), ys.getHeight(), ImageFormat.YUV_420_888, 4);
            reader.setOnImageAvailableListener(this::onImage, camHandler);
            if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) return;
            camMgr.openCamera(id, new CameraDevice.StateCallback() {
                public void onOpened(CameraDevice d) { camera = d; startSession(ys); }
                public void onDisconnected(CameraDevice d) { d.close(); camera = null; }
                public void onError(CameraDevice d, int e) { d.close(); camera = null; } }, camHandler);
        } catch (Exception e) { setMsg("Camera error: " + e.getMessage()); }
    }
    private void startSession(Size ys) {
        try {
            SurfaceTexture st = preview.getSurfaceTexture(); st.setDefaultBufferSize(ys.getWidth(), ys.getHeight());
            Surface prev = new Surface(st);
            CaptureRequest.Builder rb = camera.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW);
            rb.addTarget(prev); rb.addTarget(reader.getSurface());
            rb.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, new Range<>(30, 30));
            camera.createCaptureSession(Arrays.asList(prev, reader.getSurface()), new CameraCaptureSession.StateCallback() {
                public void onConfigured(CameraCaptureSession s) { session = s; try { s.setRepeatingRequest(rb.build(), null, camHandler); } catch (Exception ignored) { } }
                public void onConfigureFailed(CameraCaptureSession s) { setMsg("Camera session failed"); } }, camHandler);
        } catch (Exception e) { setMsg("Camera error: " + e.getMessage()); }
    }

    /** upright centre square of the camera frame, downsampled to side n (grey bytes) */
    private byte[] square(Image im, int n) {
        Image.Plane yp = im.getPlanes()[0]; ByteBuffer buf = yp.getBuffer();
        int rs = yp.getRowStride(), ps = yp.getPixelStride(), W = im.getWidth(), H = im.getHeight();
        int side = Math.min(W, H), x0 = (W - side) / 2, y0 = (H - side) / 2;
        byte[] f = new byte[n * n];
        for (int oy = 0; oy < n; oy++) for (int ox = 0; ox < n; ox++) {
            int acc = 0, c = 0;
            for (int jy = 0; jy < 2; jy++) for (int jx = 0; jx < 2; jx++) {
                int u = (int) ((ox + (jx + 0.5f) / 2f) * side / n), v = (int) ((oy + (jy + 0.5f) / 2f) * side / n), sx, sy;
                switch (sensorOrientation) { case 90: sx = v; sy = side - 1 - u; break; case 270: sx = side - 1 - v; sy = u; break; case 180: sx = side - 1 - u; sy = side - 1 - v; break; default: sx = u; sy = v; }
                acc += buf.get((y0 + sy) * rs + (x0 + sx) * ps) & 0xFF; c++;
            }
            f[oy * n + ox] = (byte) (acc / c);
        }
        return f;
    }

    private long lastTeach = 0;
    private void onImage(ImageReader r) {
        Image im = r.acquireNextImage(); if (im == null) return;
        try {
            int n = R; byte[] f = square(im, n);
            Image.Plane[] pl = im.getPlanes();
            lastColour = Colour.fromYuv(pl[0].getBuffer(), pl[0].getRowStride(), pl[0].getPixelStride(), pl[1].getBuffer(), pl[1].getRowStride(), pl[1].getPixelStride(),
                    pl[2].getBuffer(), pl[2].getRowStride(), pl[2].getPixelStride(), im.getWidth(), im.getHeight(), sensorOrientation, CS);
            synchronized (frameLock) { if (n != R) return; frames[(int) (fN % MAXF)] = f; frameT[(int) (fN % MAXF)] = SystemClock.elapsedRealtimeNanos(); fN++; }
            // follow the chosen object (every frame, so the motion between views stays small)
            float[] g = ObjectMask.grey(f, n); lastGrey = g;
            Chosen ch = new Chosen(); ch.frame = f; ch.n = n;
            synchronized (om) { om.track(g); boolean[] mk = om.mask(); ch.mask = mk == null ? null : mk.clone(); ch.lost = om.lost; }
            chosen = ch; markMask(ch.mask != null);
            long now = SystemClock.elapsedRealtime();
            if (teaching && now - lastTeach > 100) {
                int vs = VS;
                byte[] c = ch.mask == null ? cropBytes(f, n, n / 4f, n / 4f, n / 2f, vs)   // the reticle: centre half of the square
                        : ch.lost ? null : ObjectMask.cutout(f, n, ch.mask, ObjectMask.box(ch.mask, 0.1f), vs, null);   // only the chosen thing
                if (c != null) { lastTeach = now; synchronized (objLock) { if (pending.size() < 120) pending.add(c); } }
                else { lastTeach = now; droppedViews++; }
            }
        } finally { im.close(); }
    }

    // ================================================================== image helpers
    /** bilinear crop (square, side sz, top-left x0,y0) of an n×n byte image, resized to out×out bytes */
    static byte[] cropBytes(byte[] im, int n, float x0, float y0, float sz, int out) {
        byte[] o = new byte[out * out];
        for (int y = 0; y < out; y++) for (int x = 0; x < out; x++) {
            float u = x0 + (x + 0.5f) * sz / out - 0.5f, v = y0 + (y + 0.5f) * sz / out - 0.5f;
            u = Math.max(0, Math.min(n - 1.001f, u)); v = Math.max(0, Math.min(n - 1.001f, v));
            int iu = (int) u, iv = (int) v; float fu = u - iu, fv = v - iv;
            float val = ((im[iv * n + iu] & 0xFF) * (1 - fu) + (im[iv * n + iu + 1] & 0xFF) * fu) * (1 - fv) + ((im[(iv + 1) * n + iu] & 0xFF) * (1 - fu) + (im[(iv + 1) * n + iu + 1] & 0xFF) * fu) * fv;
            o[y * out + x] = (byte) Math.round(val);
        }
        return o;
    }
    static float[] toF(byte[] b, float contrast, float bright) { float[] f = new float[b.length]; for (int k = 0; k < b.length; k++) f[k] = Math.max(0, Math.min(1, ((b[k] & 0xFF) / 255f - 0.5f) * contrast + 0.5f + bright)); return f; }
    static float[] norm(float[] e) { double s = 1e-9; for (float v : e) s += v * v; s = Math.sqrt(s); for (int k = 0; k < e.length; k++) e[k] /= s; return e; }

    /** Description used for recognition: the brain's deep features pooled over the crop, joined with a small normalised pixel
     *  template and, once Learn has trained a brain, with that brain's description of the crop (SharedSight). */
    float[] embed(WorldBrain b, byte[] crop, int cropSide, boolean live) { return SharedSight.embed(b, crop, cropSide, shared, live); }

    // ================================================================== brain
    private File brainFile() { return new File(getFilesDir(), ObjectViews.file("objbrain", resIdx, widthIdx)); }
    private File audioFile() { return new File(getFilesDir(), ObjectViews.file("objaudio", resIdx, widthIdx)); }
    private void startBrain() {
        int threads = Math.max(1, Math.min(6, Runtime.getRuntime().availableProcessors() - 1));
        R = ObjectViews.frameSide(resIdx); VS = ObjectViews.viewSide(resIdx);
        synchronized (frameLock) { frames = new byte[MAXF][]; fN = 0; }
        // the brain the Learn screen is set to (same Detail and Brain size; null if it was never saved)
        android.content.SharedPreferences lp = getSharedPreferences(LearnActivity.class.getSimpleName(), MODE_PRIVATE);
        shared = SharedSight.load(getFilesDir(), "brain_motion_", lp.getInt("res", 0), lp.getInt("width", 1));
        still = StillSeg.loadFile(new File(getFilesDir(), "stillseg.bin"));
        brain = new WorldBrain(resIdx, widthIdx, 5, threads);
        DebugReport.log("Objects brain " + WorldBrain.RES_NAMES[resIdx] + " " + WorldBrain.WIDTH_NAMES[widthIdx] + ", " + brain.paramCount() + " parameters, " + ObjectViews.batchFor(resIdx, widthIdx) + " pairs per step");
        File f = brainFile();
        if (f.exists()) try (DataInputStream in = new DataInputStream(new BufferedInputStream(new FileInputStream(f)))) { brain.load(in); } catch (Exception ignored) { }
        else if (shared != null) shared.startWorld(brain);   // a new Objects brain starts from the edges and textures Learn found
        audio = new AudioHead(brain.D, WorldBrain.G * WorldBrain.G, 11);
        File fa = audioFile();
        if (fa.exists()) try (DataInputStream in = new DataInputStream(new BufferedInputStream(new FileInputStream(fa)))) { if (!audio.load(in)) audio = new AudioHead(brain.D, WorldBrain.G * WorldBrain.G, 11); } catch (Exception ignored) { }
        synchronized (objLock) { for (Obj o : objects) o.emb = null; }
        if (tooBig) { tooBig = false; learning = true; runOnUiThread(() -> learnBtn.setText("Learning: on")); }
        running = true; worker = new Thread(this::loop, "objects"); worker.setPriority(Thread.NORM_PRIORITY - 1); worker.start();
    }
    private void stopBrain(boolean save) {
        running = false; if (worker != null) try { worker.join(15000); } catch (InterruptedException ignored) { }
        if (save && brain != null) try { BrainBackup.atomic(brainFile(), brain::save); } catch (Exception e) { DebugReport.log("could not save the Objects brain", e); }
        if (save && audio != null && audio.steps() > 0) try (DataOutputStream o = new DataOutputStream(new BufferedOutputStream(new FileOutputStream(audioFile())))) { audio.save(o); } catch (Exception ignored) { }
        if (brain != null) brain.shutdown(); brain = null;
        if (shared != null) shared.shutdown(); shared = null;
    }
    private String sharedNote() { SharedSight sh = shared; return sh == null ? " · tip: train a brain in Learn to recognise better" : String.format(Locale.US, " · also sees with the Learn brain (%s, %,d steps)", sh.name(), sh.steps()); }
    private void switchSize(int ri, int wi) {
        if (ri == resIdx && wi == widthIdx) return; stopBrain(true); resIdx = ri; widthIdx = wi;
        getPreferences(MODE_PRIVATE).edit().putInt("res", ri).putInt("width", wi).apply(); markRes(); startBrain();
    }
    private void setMsg(String m) { Snap s = snap; s.msg = m; overlay.postInvalidate(); }

    private void loop() {
        WorldBrain b = brain; AudioHead ah = audio; final int B = ObjectViews.batchFor(b.resIdx, b.widthIdx), BA = Math.min(16, Math.max(8, B)); long t0 = SystemClock.elapsedRealtime(), s0 = b.steps(), lastRec = 0, lastEmb = 0, lastSave = SystemClock.elapsedRealtime(); long iter = 0;
        Seg.KMeans km = new Seg.KMeans(5, 0.4f);
        String label = "", detail = ""; float score = 0; int[] regions = null; int regionsN = WorldBrain.G; float[] heard = null; List<boolean[]> following = null;
        while (running) {
            long now = SystemClock.elapsedRealtime(); long avail; int n = R;
            synchronized (frameLock) { avail = fN; }
            try {
                // ---- learn: views close in time belong together (temporal contiguity), plus taught views of the same object
                if (learning && avail > 60) {
                    float[][] xa = new float[B][], xb = new float[B][]; int S = b.S;
                    List<Obj> objs; synchronized (objLock) { objs = new ArrayList<>(objects); }
                    for (int k = 0; k < B; k++) {
                        if (!objs.isEmpty() && rnd.nextFloat() < 0.25f) {
                            Obj o = objs.get(rnd.nextInt(objs.size())); byte[] va, vb;
                            synchronized (objLock) { if (o.views.size() < 2) { k--; continue; } va = o.views.get(rnd.nextInt(o.views.size())); vb = o.views.get(rnd.nextInt(o.views.size())); }
                            xa[k] = augCrop(va, ObjectViews.side(va), S); xb[k] = augCrop(vb, ObjectViews.side(vb), S);
                        } else {
                            long lo = Math.max(0, avail - MAXF + 2), hi = avail - 2; long i = lo + (long) (rnd.nextDouble() * (hi - lo)), j = Math.min(hi + 1, i + 1 + rnd.nextInt(30));
                            byte[] fa, fb; synchronized (frameLock) { fa = frames[(int) (i % MAXF)]; fb = frames[(int) (j % MAXF)]; }
                            if (fa == null || fb == null || fa.length != n * n || fb.length != n * n) { k--; if (rnd.nextInt(50) == 0) break; continue; }
                            float sa = n * (0.4f + 0.6f * rnd.nextFloat()), sb = n * (0.4f + 0.6f * rnd.nextFloat());
                            float ax = rnd.nextFloat() * (n - sa), ay = rnd.nextFloat() * (n - sa);
                            float bx = Math.max(0, Math.min(n - sb, ax + sa / 2 - sb / 2 + (rnd.nextFloat() - 0.5f) * n * 0.2f)), by = Math.max(0, Math.min(n - sb, ay + sa / 2 - sb / 2 + (rnd.nextFloat() - 0.5f) * n * 0.2f));
                            xa[k] = jitter(cropBytes(fa, n, ax, ay, sa, S)); xb[k] = jitter(cropBytes(fb, n, bx, by, sb, S));
                        }
                    }
                    boolean full = true; for (float[] q : xa) if (q == null) full = false;
                    if (full) {
                        try { b.trainGlobal(xa, xb); }
                        catch (OutOfMemoryError oom) {   // big detail × big brain on a phone with little memory: stop learning, keep recognising
                            learning = false; System.gc(); tooBig = true; runOnUiThread(() -> learnBtn.setText("Learning: off"));
                            DebugReport.log("Objects brain " + WorldBrain.RES_NAMES[b.resIdx] + " " + WorldBrain.WIDTH_NAMES[b.widthIdx] + " ran out of memory; learning stopped");
                        }
                    } else Thread.sleep(20);
                    // ---- every other step: which sights go with which sounds (whole views paired with what was heard then)
                    if (++iter % 2 == 0 && ear.frames() > 100) {
                        float[][] xs = new float[BA][], ss = new float[BA][]; int got = 0; float[] loud = new float[1];
                        for (int tries = 0; tries < BA * 6 && got < BA; tries++) {
                            long lo = Math.max(0, avail - MAXF + 2), hi = avail - 6; if (hi <= lo) break;
                            long i = lo + (long) (rnd.nextDouble() * (hi - lo)); byte[] fa; long ti;
                            synchronized (frameLock) { fa = frames[(int) (i % MAXF)]; ti = frameT[(int) (i % MAXF)]; }
                            if (fa == null || fa.length != n * n) continue;
                            float[] snd = ear.around(ti, loud); if (snd == null) continue;
                            if (loud[0] < 0.5f && rnd.nextFloat() > 0.35f) continue;   // mostly moments when something was heard
                            xs[got] = jitter(cropBytes(fa, n, 0, 0, n, S)); ss[got] = snd; got++;
                        }
                        if (got == BA) b.trainAudio(xs, ss, ah);
                    }
                } else Thread.sleep(30);

                // ---- refresh the descriptions of taught views (the brain keeps changing)
                if (now - lastSave > 120_000) {   // every 2 minutes, so a crash loses at most that much
                    lastSave = now; final File bf = brainFile();
                    try { BrainBackup.atomic(bf, b::save); } catch (Exception e) { DebugReport.log("periodic Objects save failed", e); }
                }
                if (now - lastEmb > 3000) {
                    lastEmb = now; List<Obj> objs; synchronized (objLock) { objs = new ArrayList<>(objects); }
                    for (Obj o : objs) { List<byte[]> vs; synchronized (objLock) { vs = new ArrayList<>(o.views); }
                        float[][] em = new float[vs.size()][]; for (int k = 0; k < em.length; k++) em[k] = embed(b, vs.get(k), ObjectViews.side(vs.get(k)), false); o.emb = em; }
                }
                // ---- recognise what is in the reticle, and (optionally) find regions
                if (now - lastRec > 150) {
                    lastRec = now; byte[] f; synchronized (frameLock) { f = avail > 0 ? frames[(int) ((avail - 1) % MAXF)] : null; }
                    if (f != null && f.length == n * n) {
                        Chosen ch = chosen;   // look through the mask when something is chosen (and followed), else the reticle
                        boolean masked = ch.mask != null && !ch.lost && ch.n == n;
                        int vs = VS;
                        float[] q = masked ? embed(b, ObjectMask.cutout(ch.frame, n, ch.mask, ObjectMask.box(ch.mask, 0.1f), vs, null), vs, true)
                                : embed(b, cropBytes(f, n, n / 4f, n / 4f, n / 2f, vs), vs, true);
                        List<Obj> objs; synchronized (objLock) { objs = new ArrayList<>(objects); }
                        float best = -1, second = -1; String bn = "";
                        for (Obj o : objs) { float[][] em = o.emb; if (em == null) continue; float mx = -1;
                            for (float[] e : em) { float s = 0; for (int k = 0; k < e.length; k++) s += e[k] * q[k]; mx = Math.max(mx, s); }
                            if (mx > best) { second = best; best = mx; bn = o.name; } else if (mx > second) second = mx; }
                        score = best;
                        if (objs.isEmpty()) { label = ""; detail = ""; }
                        else if (best > 0.80f && (objs.size() == 1 || best - second > 0.02f)) { label = bn; detail = String.format(Locale.US, "match %.2f · next %.2f", best, Math.max(0, second)); }
                        else { label = "?"; detail = String.format(Locale.US, "closest: %s (%.2f)", bn, best); }
                        StillSeg ss = still; byte[] lc = lastColour;
                        int[] lab = ss != null && ss.ready() && lc != null && (showRegions || discovering) ? ss.segment(Colour.toF(lc, CS), CS, 6) : null;
                        // ---- find things by itself: follow the regions, keep views of each; a thing followed long enough is added
                        following = null;
                        if (discovering && lab != null && !teaching) {
                            for (Discovery.Track t : disc.update(lab, Colour.toF(lc, CS), CS, f, n, VS)) adopt(b, t);
                            following = disc.following();
                        }
                        if (flushDiscovery) { flushDiscovery = false; for (Discovery.Track t : disc.flush()) adopt(b, t); }
                        if (showRegions && lab != null) { regions = lab; regionsN = StillSeg.N; }
                        else if (showRegions) { regionsN = WorldBrain.G;
                            float[] full = toF(cropBytes(f, n, 0, 0, n, b.S), 1, 0);
                            float[] z = b.describeDeep(full); int C = b.C2, nn = WorldBrain.G * WorldBrain.G;
                            float[][] cells = new float[nn][C]; for (int k = 0; k < nn; k++) { for (int c = 0; c < C; c++) cells[k][c] = z[c * nn + k]; norm(cells[k]); }
                            regions = km.run(cells, WorldBrain.G, 6);
                        } else regions = null;
                        // ---- where the sound comes from (once it has learned a little, and only when something is heard)
                        heard = null; float[] loud = new float[1]; long tf; synchronized (frameLock) { tf = avail > 0 ? frameT[(int) ((avail - 1) % MAXF)] : 0; }
                        float[] snd = ah.steps() > 300 ? ear.around(tf - 130_000_000L, loud) : null;
                        if (snd != null && loud[0] > 1.5f) heard = ah.where(b.describe(toF(cropBytes(f, n, 0, 0, n, b.S), 1, 0)), snd);
                    }
                    Snap s = new Snap(); s.label = label; s.detail = detail; s.score = score; s.regions = regions; s.regionsN = regionsN; s.heard = heard; s.following = following; s.found = discovered; s.steps = b.steps();
                    final String hearing = !micOn ? " · not listening (microphone off)" : ah.steps() == 0 ? " · listening" :
                            String.format(Locale.US, " · hearing: matches sights to sounds %.1f× better than chance", ah.lastAcc * BA);
                    double secs = (now - t0) / 1000.0; s.sps = secs > 1 ? (b.steps() - s0) / secs : 0;
                    Chosen cs = chosen;
                    s.msg = teaching ? (cs.mask != null && cs.lost ? "Lost it — nothing is stored until the mask finds it again" : "Teaching: " + pending.size() + " views — move slowly around it")
                            : cs.mask != null && cs.lost ? "Lost the painted thing — point back at it, paint it again, or Clear mask"
                            : erasing ? "Erase is on: rub out what isn't part of it"
                            : discovering ? String.format(Locale.US, "Discovering: following %d thing%s (yellow) · found %d — move slowly around things", s.following == null ? 0 : s.following.size(), s.following != null && s.following.size() == 1 ? "" : "s", discovered) : null;
                    snap = s; overlay.postInvalidate();
                    runOnUiThread(() -> status.setText(String.format(Locale.US, "%s brain · %,d learning steps · %.1f/s · %s engine%s", WorldBrain.RES_NAMES[resIdx], s.steps, s.sps, NativeConv.OK ? "native" : "Java",
                            (tooBig ? " · too big for this phone's memory: learning stopped, pick a smaller size (⚙)" : learning ? " · learning from what you look at" : " · learning paused") + hearing + sharedNote())));
                }
            } catch (RuntimeException e) { return; }
            catch (InterruptedException e) { return; }
        }
    }
    private float[] jitter(byte[] c) { return toF(c, 0.8f + 0.4f * rnd.nextFloat(), (rnd.nextFloat() - 0.5f) * 0.2f); }
    private float[] augCrop(byte[] v, int side, int S) {
        float sc = side * (0.7f + 0.3f * rnd.nextFloat()), x0 = rnd.nextFloat() * (side - sc), y0 = rnd.nextFloat() * (side - sc);
        return jitter(cropBytes(v, side, x0, y0, sc, S));
    }

    // ================================================================== persistence
    private void saveObjects() {
        synchronized (objLock) {
            List<String> names = new ArrayList<>(); List<List<byte[]>> views = new ArrayList<>();
            for (Obj ob : objects) { names.add(ob.name); views.add(new ArrayList<>(ob.views)); }
            try { BrainBackup.atomic(new File(getFilesDir(), "objects.bin"), o -> ObjectViews.write(o, names, views)); }
            catch (Exception e) { DebugReport.log("could not save taught objects", e); }
        }
    }
    private void loadObjects() {
        File f = new File(getFilesDir(), "objects.bin"); if (!f.exists()) return;
        try (DataInputStream in = new DataInputStream(new BufferedInputStream(new FileInputStream(f)))) {
            List<ObjectViews.Saved> got = ObjectViews.read(in); if (got == null) return;
            synchronized (objLock) { for (ObjectViews.Saved sv : got) { Obj o = new Obj(); o.name = sv.name; o.views.addAll(sv.views); objects.add(o); } }
        } catch (Exception ignored) { }
    }

    // ================================================================== overlay: reticle, label, regions
    final class Overlay extends View {
        final Paint p = new Paint(Paint.ANTI_ALIAS_FLAG); final float d = getResources().getDisplayMetrics().density;
        final int[] COL = {0x663BE37F, 0x66FF4FA3, 0x6658C8FF, 0x66FFC34D, 0x66B48CFF};
        Overlay(Context c) { super(c); }
        @Override protected void onDraw(Canvas cv) {
            Snap s = snap; float W = getWidth(), H = getHeight(), top = (H - W) / 2;   // the analysed centre square
            if (s.regions != null) { int G = s.regionsN; float cs = W / G;
                for (int k = 0; k < s.regions.length; k++) { p.setStyle(Paint.Style.FILL); p.setColor(COL[s.regions[k] % COL.length]);
                    cv.drawRect((k % G) * cs, top + (k / G) * cs, (k % G + 1) * cs, top + (k / G + 1) * cs, p); } }
            if (s.following != null) { float cs = W / Discovery.N; p.setStyle(Paint.Style.FILL); p.setColor(0xCCFFD54F);   // things being followed: yellow outline
                for (boolean[] m : s.following) for (int y = 0; y < Discovery.N; y++) for (int x = 0; x < Discovery.N; x++) { int i = y * Discovery.N + x; if (!m[i]) continue;
                    boolean edge = x == 0 || y == 0 || x == Discovery.N - 1 || y == Discovery.N - 1 || !m[i - 1] || !m[i + 1] || !m[i - Discovery.N] || !m[i + Discovery.N];
                    if (edge) cv.drawRect(x * cs + cs * 0.3f, top + y * cs + cs * 0.3f, (x + 1) * cs - cs * 0.3f, top + (y + 1) * cs - cs * 0.3f, p); } }
            if (s.heard != null) { float cs = W / WorldBrain.G, mx = 0; for (float w : s.heard) mx = Math.max(mx, w);
                for (int k = 0; k < s.heard.length; k++) { float a = s.heard[k] / Math.max(1e-6f, mx); if (a < 0.35f) continue;
                    p.setStyle(Paint.Style.FILL); p.setColor(((int) (150 * a) << 24) | 0xFF9A1F);
                    cv.drawRect((k % WorldBrain.G) * cs, top + (k / WorldBrain.G) * cs, (k % WorldBrain.G + 1) * cs, top + (k / WorldBrain.G + 1) * cs, p); }
                p.setColor(0xFFFFC08A); p.setTextSize(12 * d); cv.drawText("Orange: where the sound seems to come from", 10 * d, top - 8 * d, p); }
            boolean known = s.label.length() > 0 && !s.label.equals("?");
            Chosen ch = chosen; RectF r;
            if (ch.mask != null) {   // the chosen thing: its cells, its outline, and the square that is looked at
                float cs = W / ObjectMask.N; int N = ObjectMask.N; boolean[] mk = ch.mask;
                int fill = ch.lost ? 0x55FF9A1F : teaching ? 0x55E0245E : 0x553BE37F, line = ch.lost ? 0xFFFF9A1F : teaching ? 0xFFE0245E : 0xFF3BE37F;
                p.setStyle(Paint.Style.FILL); p.setColor(fill);
                for (int k = 0; k < mk.length; k++) if (mk[k]) cv.drawRect((k % N) * cs, top + (k / N) * cs, (k % N + 1) * cs, top + (k / N + 1) * cs, p);
                p.setColor(line); p.setStrokeWidth(2.5f * d);
                for (int k = 0; k < mk.length; k++) { if (!mk[k]) continue; int x = k % N, y = k / N; float x0 = x * cs, y0 = top + y * cs;
                    if (x == 0 || !mk[k - 1]) cv.drawLine(x0, y0, x0, y0 + cs, p); if (x == N - 1 || !mk[k + 1]) cv.drawLine(x0 + cs, y0, x0 + cs, y0 + cs, p);
                    if (y == 0 || !mk[k - N]) cv.drawLine(x0, y0, x0 + cs, y0, p); if (y == N - 1 || !mk[k + N]) cv.drawLine(x0, y0 + cs, x0 + cs, y0 + cs, p); }
                float[] bx = ObjectMask.box(mk, 0.1f); r = new RectF(bx[0] * W, top + bx[1] * W, (bx[0] + bx[2]) * W, top + (bx[1] + bx[2]) * W);
            } else {
                r = new RectF(W / 4, top + W / 4, W * 3 / 4, top + W * 3 / 4);
                p.setStyle(Paint.Style.STROKE); p.setStrokeWidth(4 * d); p.setColor(teaching ? 0xFFE0245E : known ? 0xFF3BE37F : 0xCCFFFFFF);
                cv.drawRoundRect(r, 18 * d, 18 * d, p);
            }
            if (erasing) { p.setStyle(Paint.Style.STROKE); p.setStrokeWidth(1.5f * d); p.setColor(0x99FF4FA3); cv.drawRect(0, top, W, top + W, p); }
            if (!teaching && !(ch.mask != null && ch.lost)) {   // what to do next, above the square
                String[] steps = ch.mask == null ? new String[]{"① Paint it with your finger, or just use the square", "② Hold Teach and move around it  ·  ③ Name it"}
                        : new String[]{"① Painted ✓ — touch it up, or Erase what spilled", "② Hold Teach and move around it  ·  ③ Name it"};
                p.setStyle(Paint.Style.FILL); p.setTextSize(12 * d); p.setColor(0xFFCFE3D6);
                for (int i = 0; i < steps.length; i++) cv.drawText(steps[i], 10 * d, Math.max(16 * d, top - (steps.length - i) * 16 * d + 4 * d), p);
            }
            p.setStyle(Paint.Style.FILL);
            String big = teaching ? "Teaching…" : s.label;
            if (big.length() > 0) { p.setTextSize(26 * d); p.setFakeBoldText(true); float tw = p.measureText(big);
                p.setColor(0xCC0B110E); cv.drawRoundRect(W / 2 - tw / 2 - 14 * d, r.top - 50 * d, W / 2 + tw / 2 + 14 * d, r.top - 12 * d, 12 * d, 12 * d, p);
                p.setColor(Color.WHITE); cv.drawText(big, W / 2 - tw / 2, r.top - 22 * d, p); }
            p.setFakeBoldText(false); p.setTextSize(12 * d);
            String sub = s.msg != null ? s.msg : s.detail;
            if (sub != null && sub.length() > 0) { float tw = p.measureText(sub); p.setColor(0xCC0B110E); cv.drawRoundRect(W / 2 - tw / 2 - 8 * d, r.bottom + 8 * d, W / 2 + tw / 2 + 8 * d, r.bottom + 30 * d, 8 * d, 8 * d, p);
                p.setColor(0xFFCFE3D6); cv.drawText(sub, W / 2 - tw / 2, r.bottom + 24 * d, p); }
            if (s.regions != null) { p.setColor(0xFFCFE3D6); cv.drawText(s.regionsN == StillSeg.N ? "Regions: outlines learned from motion in Learn · tap a thing to choose it"
                    : "Regions (experimental): grouped by learned features · walk about in Learn to teach better outlines", 10 * d, top + W + 18 * d, p); }
        }
    }
}
