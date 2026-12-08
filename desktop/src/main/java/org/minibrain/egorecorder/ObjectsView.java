package org.minibrain.egorecorder;

import javax.swing.BorderFactory;
import javax.swing.ImageIcon;
import javax.swing.JButton;
import javax.swing.JComboBox;
import javax.swing.JLabel;
import javax.swing.JMenuItem;
import javax.swing.JOptionPane;
import javax.swing.JPanel;
import javax.swing.JPopupMenu;
import javax.swing.JScrollPane;
import javax.swing.SwingConstants;
import javax.swing.SwingUtilities;
import java.awt.BasicStroke;
import java.awt.BorderLayout;
import java.awt.Color;
import java.awt.Dimension;
import java.awt.FlowLayout;
import java.awt.Font;
import java.awt.Graphics;
import java.awt.Graphics2D;
import java.awt.Image;
import java.awt.RenderingHints;
import java.awt.event.MouseAdapter;
import java.awt.event.MouseEvent;
import java.awt.image.BufferedImage;
import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Random;

/**
 * Objects, on a computer: hold "Teach" while turning a thing in front of the camera, name it, and it recognises
 * it from other sides. Same method as the phone: in the background the brain keeps learning, without labels,
 * that views seen close together in time belong together (temporal contiguity, VICReg with an expander);
 * recognition compares the reticle with every taught view using learned features plus a small pixel template.
 * Or drag over the thing in the picture to paint it in (right button: "not this") before teaching; the mask follows it as
 * it moves (ObjectMask), and teaching stores, and recognition looks at, only what is inside it. Recognition also sees with
 * the brain Learn is set to (its Detail and Brain size), whichever that is.
 */
final class ObjectsView extends JPanel implements Webcam.Listener {
    static final int MAXF = 600;
    private final Webcam cam;
    private final JButton teachBtn = Ui.pill(TEACH_SQUARE, false), learnBtn = Ui.pill("Learning: on", true), regionsBtn = Ui.pill("Regions: off", false);
    private final JButton clearBtn = Ui.pill("Clear mask", false);
    // the chosen object (ObjectMask): painted with the mouse, followed on the camera thread; guarded by itself
    private final ObjectMask om = new ObjectMask();
    private volatile int droppedViews = 0;       // views skipped while teaching because the mask was lost
    private volatile float[] lastGrey;
    static final class Chosen { byte[] frame; int n; boolean[] mask; boolean lost; }
    private volatile Chosen chosen = new Chosen();
    private final JComboBox<String> res = new JComboBox<>(WorldBrain.RES_NAMES);
    private final JPanel shelf = new JPanel(new FlowLayout(FlowLayout.LEFT, 8, 6));
    private final View view = new View();

    private final Object frameLock = new Object(); private byte[][] frames = new byte[MAXF][]; private long fN = 0;
    private volatile int R = 64, resIdx, widthIdx, VS = 64;   // VS: side new taught views are stored at (ObjectViews.viewSide)
    private final JComboBox<String> size = new JComboBox<>(WorldBrain.WIDTH_NAMES);
    private volatile SharedSight shared;   // the Learn tab's brain, lent for recognition (null until Learn has trained one)
    static final class Obj { String name; List<byte[]> views = new ArrayList<>(); volatile float[][] emb; }
    private final Object objLock = new Object(); private final List<Obj> objects = new ArrayList<>(); private final List<byte[]> pending = new ArrayList<>();
    private volatile boolean active = false, teaching = false, learning = true, showRegions = false, running = false;
    /** learning ran out of memory at this detail and size */
    private volatile boolean tooBig = false;
    private WorldBrain brain; private Thread worker; private long lastTeach = 0;
    private final Random rnd = new Random();
    static final class Snap { String label = "", detail = "", msg = "Show it something and hold the Teach button while you turn it."; int[] regions; long steps; double sps; }
    private volatile Snap snap = new Snap();

    ObjectsView(Webcam cam) {
        this.cam = cam; setLayout(new BorderLayout()); setBackground(Ui.BG);
        resIdx = Math.min(WorldBrain.RES.length - 1, Ui.PREFS.getInt("objres", 1));
        widthIdx = Math.max(0, Math.min(WorldBrain.WIDTHS.length - 1, Ui.PREFS.getInt("objwidth", 1)));
        JPanel bar = new JPanel(new FlowLayout(FlowLayout.LEFT, 8, 8)); bar.setBackground(Ui.PANEL);
        teachBtn.setBackground(Ui.RED);
        bar.add(teachBtn); bar.add(clearBtn); bar.add(learnBtn); bar.add(regionsBtn);
        clearBtn.setEnabled(false);
        clearBtn.addActionListener(e -> { synchronized (om) { om.clear(); } chosen = new Chosen(); markMask(false); view.repaint(); }); bar.add(Ui.label("Detail", Ui.MUTED, 12)); bar.add(res);
        res.setSelectedIndex(resIdx);
        res.addActionListener(e -> { int r = res.getSelectedIndex(); if (r == resIdx) return; boolean was = active; if (was) stopBrain(true); resIdx = r; Ui.PREFS.putInt("objres", r); if (was) startBrain(); });
        bar.add(Ui.label("Brain size", Ui.MUTED, 12)); bar.add(size); size.setSelectedIndex(widthIdx);
        size.setToolTipText("Bigger brains see more but learn more slowly. Each detail and size keeps its own brain; taught objects are kept for all.");
        size.addActionListener(e -> { int w = size.getSelectedIndex(); if (w == widthIdx) return; boolean was = active; if (was) stopBrain(true); widthIdx = w; Ui.PREFS.putInt("objwidth", w); if (was) startBrain(); });
        teachBtn.addMouseListener(new MouseAdapter() {
            @Override public void mousePressed(MouseEvent e) { startTeach(); }
            @Override public void mouseReleased(MouseEvent e) { endTeach(); }
        });
        learnBtn.addActionListener(e -> { learning = !learning; learnBtn.setText(learning ? "Learning: on" : "Learning: off"); Ui.style(learnBtn, learning); });
        regionsBtn.addActionListener(e -> { showRegions = !showRegions; regionsBtn.setText(showRegions ? "Regions: on" : "Regions: off"); Ui.style(regionsBtn, showRegions); });
        shelf.setBackground(Ui.BG);
        JScrollPane sp = new JScrollPane(shelf); sp.setBorder(BorderFactory.createEmptyBorder()); sp.setPreferredSize(new Dimension(100, 112)); sp.getViewport().setBackground(Ui.BG);
        add(bar, BorderLayout.NORTH); add(view, BorderLayout.CENTER); add(sp, BorderLayout.SOUTH);
        loadObjects(); refreshShelf();
    }

    private static final String TEACH_SQUARE = "Hold to teach what's in the square (or Space)", TEACH_MASK = "Hold to teach the painted thing (or Space)";
    private volatile boolean hasMask = false;
    /** the buttons follow whether something is painted: Teach says what it will store, Clear mask only works with a mask */
    private void markMask(boolean has) {
        if (has == hasMask) return; hasMask = has;
        SwingUtilities.invokeLater(() -> { clearBtn.setEnabled(has); if (!teaching) teachBtn.setText(has ? TEACH_MASK : TEACH_SQUARE); });
    }
    /** dragging the mouse over the picture paints with a brush ~2 cells wide (of 32 across the square); right button: "not this" */
    private void paintAt(MouseEvent e) {
        if (!active || teaching) return;
        boolean erase = SwingUtilities.isRightMouseButton(e) || e.isControlDown();   // Ctrl-click: "not this" with a one-button mouse
        if (erase && !hasMask) return;
        float[] g = lastGrey; int[] sq = view.square(); if (g == null || sq[2] <= 0) return;
        boolean[] p = new boolean[ObjectMask.N * ObjectMask.N];
        ObjectMask.brush(p, (e.getX() - sq[0]) / (float) sq[2] * ObjectMask.N, (e.getY() - sq[1]) / (float) sq[2] * ObjectMask.N, 1.8f);
        boolean has; synchronized (om) { om.paint(p, g, !erase); has = om.mask() != null; }
        markMask(has); view.repaint();
    }

    void startTeach() { if (teaching || !active) return; synchronized (objLock) { pending.clear(); } droppedViews = 0; teaching = true; teachBtn.setText("Turn it slowly…"); }
    void endTeach() {
        if (!teaching) return; teaching = false; teachBtn.setText(hasMask ? TEACH_MASK : TEACH_SQUARE);
        List<byte[]> got; synchronized (objLock) { got = new ArrayList<>(pending); pending.clear(); }
        if (got.size() < 5) { snap.msg = droppedViews > got.size() ? "The mask lost the thing, so almost nothing was stored. Paint it again (or Clear mask) and turn it more slowly."
                : "Hold the button a little longer (at least half a second)."; return; }
        SwingUtilities.invokeLater(() -> {
            String name = JOptionPane.showInputDialog(this, "What is it? (" + got.size() + " views)", "Teach", JOptionPane.QUESTION_MESSAGE);
            if (name == null || name.isBlank()) return;
            name = name.trim();
            synchronized (objLock) {
                Obj o = null; for (Obj q : objects) if (q.name.equalsIgnoreCase(name)) o = q;
                if (o == null) { o = new Obj(); o.name = name; objects.add(o); }
                o.views.addAll(got); while (o.views.size() > 240) o.views.remove(0); o.emb = null;
            }
            saveObjects(); refreshShelf();
        });
    }

    private void refreshShelf() {
        shelf.removeAll();
        List<Obj> objs; synchronized (objLock) { objs = new ArrayList<>(objects); }
        if (objs.isEmpty()) shelf.add(Ui.label("Taught objects appear here. Right-click one to forget it.", Ui.MUTED, 12));
        for (Obj o : objs) {
            byte[] v; synchronized (objLock) { v = o.views.get(o.views.size() / 2); }
            JLabel l = new JLabel(o.name + " (" + o.views.size() + ")", new ImageIcon(Ui.img(v, ObjectViews.side(v)).getScaledInstance(72, 72, Image.SCALE_SMOOTH)), SwingConstants.CENTER);
            l.setVerticalTextPosition(SwingConstants.BOTTOM); l.setHorizontalTextPosition(SwingConstants.CENTER); l.setForeground(Ui.SOFT); l.setFont(Ui.BASE.deriveFont(11f));
            l.addMouseListener(new MouseAdapter() {
                @Override public void mousePressed(MouseEvent e) { if (e.isPopupTrigger()) menu(e); }
                @Override public void mouseReleased(MouseEvent e) { if (e.isPopupTrigger()) menu(e); }
                void menu(MouseEvent e) { JPopupMenu m = new JPopupMenu(); JMenuItem f = new JMenuItem("Forget " + o.name);
                    f.addActionListener(a -> { synchronized (objLock) { objects.remove(o); } saveObjects(); refreshShelf(); }); m.add(f); m.show(l, e.getX(), e.getY()); }
            });
            shelf.add(l);
        }
        shelf.revalidate(); shelf.repaint();
    }

    // ------------------------------------------------------------------ lifecycle
    void resume() { if (active) return; active = true; cam.addListener(this); startBrain(); }
    void pause() { if (!active) return; active = false; teaching = false; cam.removeListener(this); stopBrain(true); synchronized (om) { om.clear(); } chosen = new Chosen(); markMask(false); }
    private File brainFile() { return new File(Ui.dir(), ObjectViews.file("objbrain", resIdx, widthIdx)); }
    private void startBrain() {
        R = ObjectViews.frameSide(resIdx); VS = ObjectViews.viewSide(resIdx);
        synchronized (frameLock) { frames = new byte[MAXF][]; fN = 0; }
        // the brain the Learn tab is set to (same Detail and Brain size; null if it was never saved)
        shared = SharedSight.load(Ui.dir(), "brain_", Ui.PREFS.getInt("res", 1), Ui.PREFS.getInt("width", 1));
        brain = new WorldBrain(resIdx, widthIdx, 5, Ui.threads());
        DebugReport.log("Objects brain " + WorldBrain.RES_NAMES[resIdx] + " " + WorldBrain.WIDTH_NAMES[widthIdx] + ", " + brain.paramCount() + " parameters, " + ObjectViews.batchFor(resIdx, widthIdx) + " pairs per step");
        if (brainFile().exists()) try (DataInputStream in = new DataInputStream(new BufferedInputStream(new FileInputStream(brainFile())))) { brain.load(in); } catch (Exception ignored) { }
        else if (shared != null) shared.startWorld(brain);   // a new Objects brain starts from the edges and textures Learn found
        synchronized (objLock) { for (Obj o : objects) o.emb = null; }
        if (tooBig) { tooBig = false; learning = true; javax.swing.SwingUtilities.invokeLater(() -> { learnBtn.setText("Learning: on"); Ui.style(learnBtn, true); }); }
        running = true; worker = new Thread(this::loop, "objects"); worker.setPriority(Thread.NORM_PRIORITY - 1); worker.start();
    }
    void stopBrain(boolean save) {
        running = false; if (worker != null) try { worker.join(15000); } catch (InterruptedException ignored) { }
        if (save && brain != null) try { BrainBackup.atomic(brainFile(), brain::save); } catch (Exception e) { DebugReport.log("could not save the Objects brain", e); }
        if (brain != null) brain.shutdown(); brain = null;
        if (shared != null) shared.shutdown(); shared = null;
    }

    @Override public void onFrame(Webcam c, long t) {
        int n = R; byte[] f = Webcam.greySquare(c.latest(), n); if (f == null) return;
        synchronized (frameLock) { if (n != R) return; frames[(int) (fN % MAXF)] = f; fN++; }
        // follow the chosen object (every frame, so the motion between views stays small)
        float[] g = ObjectMask.grey(f, n); lastGrey = g;
        Chosen ch = new Chosen(); ch.frame = f; ch.n = n;
        synchronized (om) { om.track(g); boolean[] mk = om.mask(); ch.mask = mk == null ? null : mk.clone(); ch.lost = om.lost; }
        chosen = ch;
        markMask(ch.mask != null);
        long now = System.currentTimeMillis();
        if (teaching && now - lastTeach > 100) {
            int vs = VS;
            byte[] crop = ch.mask == null ? cropBytes(f, n, n / 4f, n / 4f, n / 2f, vs)   // the reticle: centre half of the square
                    : ch.lost ? null : ObjectMask.cutout(f, n, ch.mask, ObjectMask.box(ch.mask, 0.1f), vs, null);   // only the chosen thing
            if (crop != null) { lastTeach = now; synchronized (objLock) { if (pending.size() < 120) pending.add(crop); } }
            else { lastTeach = now; droppedViews++; }
        }
    }

    // ------------------------------------------------------------------ image helpers (same as the phone)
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
    /** Recognition description: own deep features + pixel template, joined with the Learn brain's (SharedSight), if one is trained. */
    private float[] embed(WorldBrain b, byte[] crop, int cropSide, boolean live) { return SharedSight.embed(b, crop, cropSide, shared, live); }
    private float[] jitter(byte[] c) { return toF(c, 0.8f + 0.4f * rnd.nextFloat(), (rnd.nextFloat() - 0.5f) * 0.2f); }
    private float[] augCrop(byte[] v, int side, int S) { float sc = side * (0.7f + 0.3f * rnd.nextFloat()), x0 = rnd.nextFloat() * (side - sc), y0 = rnd.nextFloat() * (side - sc); return jitter(cropBytes(v, side, x0, y0, sc, S)); }

    // ------------------------------------------------------------------ learning + recognition
    private void loop() {
        WorldBrain b = brain; final int B = ObjectViews.batchFor(b.resIdx, b.widthIdx); long t0 = System.currentTimeMillis(), s0 = b.steps(), lastRec = 0, lastEmb = 0, lastSave = System.currentTimeMillis();
        Seg.KMeans km = new Seg.KMeans(5, 0.4f); String label = "", detail = ""; int[] regions = null;
        while (running) {
            long now = System.currentTimeMillis(); long avail; int n = R; synchronized (frameLock) { avail = fN; }
            try {
                if (learning && avail > 60) {
                    float[][] xa = new float[B][], xb = new float[B][]; int S = b.S;
                    List<Obj> objs; synchronized (objLock) { objs = new ArrayList<>(objects); }
                    int fails = 0;
                    for (int k = 0; k < B && fails < 200; k++) {
                        if (!objs.isEmpty() && rnd.nextFloat() < 0.25f) {
                            Obj o = objs.get(rnd.nextInt(objs.size())); byte[] va, vb;
                            synchronized (objLock) { if (o.views.size() < 2) { k--; fails++; continue; } va = o.views.get(rnd.nextInt(o.views.size())); vb = o.views.get(rnd.nextInt(o.views.size())); }
                            xa[k] = augCrop(va, ObjectViews.side(va), S); xb[k] = augCrop(vb, ObjectViews.side(vb), S);
                        } else {
                            long lo = Math.max(0, avail - MAXF + 2), hi = avail - 2; long i = lo + (long) (rnd.nextDouble() * (hi - lo)), j = Math.min(hi + 1, i + 1 + rnd.nextInt(30));
                            byte[] fa, fb; synchronized (frameLock) { fa = frames[(int) (i % MAXF)]; fb = frames[(int) (j % MAXF)]; }
                            if (fa == null || fb == null || fa.length != n * n || fb.length != n * n) { k--; fails++; continue; }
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
                            learning = false; System.gc(); tooBig = true; javax.swing.SwingUtilities.invokeLater(() -> { learnBtn.setText("Learning: off"); Ui.style(learnBtn, false); });
                            DebugReport.log("Objects brain " + WorldBrain.RES_NAMES[b.resIdx] + " " + WorldBrain.WIDTH_NAMES[b.widthIdx] + " ran out of memory; learning stopped");
                        }
                    } else Thread.sleep(20);
                } else Thread.sleep(30);

                if (now - lastSave > 120_000) {   // every 2 minutes, so a crash loses at most that much
                    lastSave = now; final File bf = brainFile();
                    try { BrainBackup.atomic(bf, b::save); } catch (Exception e) { DebugReport.log("periodic Objects save failed", e); }
                }
                if (now - lastEmb > 3000) {
                    lastEmb = now; List<Obj> objs; synchronized (objLock) { objs = new ArrayList<>(objects); }
                    for (Obj o : objs) { List<byte[]> vs; synchronized (objLock) { vs = new ArrayList<>(o.views); }
                        float[][] em = new float[vs.size()][]; for (int k = 0; k < em.length; k++) em[k] = embed(b, vs.get(k), ObjectViews.side(vs.get(k)), false); o.emb = em; }
                }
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
                        if (objs.isEmpty()) { label = ""; detail = ""; }
                        else if (best > 0.80f && (objs.size() == 1 || best - second > 0.02f)) { label = bn; detail = String.format(Locale.US, "match %.2f · next %.2f", best, Math.max(0, second)); }
                        else { label = "?"; detail = String.format(Locale.US, "closest: %s (%.2f)", bn, best); }
                        if (showRegions) {
                            float[] full = toF(cropBytes(f, n, 0, 0, n, b.S), 1, 0);
                            float[] z = b.describeDeep(full); int C = b.C2, nn = WorldBrain.G * WorldBrain.G;
                            float[][] cells = new float[nn][C]; for (int k = 0; k < nn; k++) { for (int c = 0; c < C; c++) cells[k][c] = z[c * nn + k]; norm(cells[k]); }
                            regions = km.run(cells, WorldBrain.G, 6);
                        } else regions = null;
                    }
                    Snap s = new Snap(); s.label = label; s.detail = detail; s.regions = regions; s.steps = b.steps();
                    double secs = (now - t0) / 1000.0; s.sps = secs > 1 ? (b.steps() - s0) / secs : 0;
                    int np; synchronized (objLock) { np = pending.size(); }
                    Chosen cs = chosen;
                    s.msg = teaching ? (cs.mask != null && cs.lost ? "Lost it — nothing is stored until the mask finds it again; turn it back slowly" : "Teaching: " + np + " views, turn it slowly")
                            : cs.mask != null && cs.lost ? "Lost the painted thing — show it again, paint it again, or Clear mask" : null;
                    snap = s; view.repaint();
                }
            } catch (RuntimeException e) { return; } catch (InterruptedException e) { return; }
        }
    }

    private String sharedNote() { SharedSight sh = shared; return sh == null ? " · the Learn brain hasn't been saved yet" : String.format(Locale.US, " · also sees with the Learn brain (%s, %,d steps)", sh.name(), sh.steps()); }

    // ------------------------------------------------------------------ persistence (same format as the phone's objects.bin)
    private void saveObjects() {
        synchronized (objLock) {
            List<String> names = new ArrayList<>(); List<List<byte[]>> views = new ArrayList<>();
            for (Obj ob : objects) { names.add(ob.name); views.add(new ArrayList<>(ob.views)); }
            try { BrainBackup.atomic(new File(Ui.dir(), "objects.bin"), o -> ObjectViews.write(o, names, views)); }
            catch (Exception e) { DebugReport.log("could not save taught objects", e); }
        }
    }
    private void loadObjects() {
        File f = new File(Ui.dir(), "objects.bin"); if (!f.exists()) return;
        try (DataInputStream in = new DataInputStream(new BufferedInputStream(new FileInputStream(f)))) {
            List<ObjectViews.Saved> got = ObjectViews.read(in); if (got == null) return;
            synchronized (objLock) { for (ObjectViews.Saved sv : got) { Obj o = new Obj(); o.name = sv.name; o.views.addAll(sv.views); objects.add(o); } }
        } catch (Exception ignored) { }
    }

    // ------------------------------------------------------------------ drawing
    static final Color[] COL = {new Color(59, 227, 127, 102), new Color(255, 79, 163, 102), new Color(88, 200, 255, 102), new Color(255, 195, 77, 102), new Color(180, 140, 255, 102)};
    final class View extends JPanel {
        View() {
            setBackground(Ui.BG); new javax.swing.Timer(50, e -> { if (active) repaint(); }).start();
            MouseAdapter ma = new MouseAdapter() {
                @Override public void mousePressed(MouseEvent e) { paintAt(e); }
                @Override public void mouseDragged(MouseEvent e) { paintAt(e); }
            };
            addMouseListener(ma); addMouseMotionListener(ma);
        }
        /** where the analysed square is drawn: {x0, y0, side} */
        int[] square() { int W = getWidth(), H = getHeight(), side = Math.min(W - 40, H - 70); return new int[] {(W - side) / 2, 34, side}; }
        @Override protected void paintComponent(Graphics g0) {
            super.paintComponent(g0); Graphics2D g = (Graphics2D) g0; Ui.smooth(g);
            Snap s = snap; BufferedImage live = cam.latest(); int W = getWidth(), H = getHeight();
            int[] sq = square(); int side = sq[2], x0 = sq[0], y0 = sq[1];
            g.setColor(Color.BLACK); g.fillRect(x0, y0, side, side);
            if (live != null) {   // the analysed centre square of the camera, enlarged
                int lw = live.getWidth(), lh = live.getHeight(), ls = Math.min(lw, lh);
                g.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR);
                g.drawImage(live, x0, y0, x0 + side, y0 + side, (lw - ls) / 2, (lh - ls) / 2, (lw + ls) / 2, (lh + ls) / 2, null);
            }
            if (s.regions != null) { float cs = side / (float) WorldBrain.G;
                for (int k = 0; k < s.regions.length; k++) { g.setColor(COL[s.regions[k] % COL.length]); g.fillRect((int) (x0 + (k % WorldBrain.G) * cs), (int) (y0 + (k / WorldBrain.G) * cs), (int) Math.ceil(cs), (int) Math.ceil(cs)); } }
            int rx = x0 + side / 4, ry = y0 + side / 4, rs = side / 2;
            boolean known = s.label.length() > 0 && !s.label.equals("?");
            Chosen ch = chosen;
            if (ch.mask != null) {   // the chosen thing: its cells, its outline; the label goes over the square around it
                int N = ObjectMask.N; float cs = side / (float) N; boolean[] mk = ch.mask;
                Color line = ch.lost ? new Color(255, 154, 31) : teaching ? Ui.RED : Ui.ACCENT;
                g.setColor(new Color(line.getRed(), line.getGreen(), line.getBlue(), 85));
                for (int k = 0; k < mk.length; k++) if (mk[k]) g.fillRect((int) (x0 + (k % N) * cs), (int) (y0 + (k / N) * cs), (int) Math.ceil(cs), (int) Math.ceil(cs));
                g.setColor(line); g.setStroke(new BasicStroke(2.5f));
                for (int k = 0; k < mk.length; k++) { if (!mk[k]) continue; int x = k % N, y = k / N; int ax = (int) (x0 + x * cs), ay = (int) (y0 + y * cs), bx = (int) (x0 + (x + 1) * cs), by = (int) (y0 + (y + 1) * cs);
                    if (x == 0 || !mk[k - 1]) g.drawLine(ax, ay, ax, by); if (x == N - 1 || !mk[k + 1]) g.drawLine(bx, ay, bx, by);
                    if (y == 0 || !mk[k - N]) g.drawLine(ax, ay, bx, ay); if (y == N - 1 || !mk[k + N]) g.drawLine(ax, by, bx, by); }
                float[] bx = ObjectMask.box(mk, 0.1f); rx = (int) (x0 + bx[0] * side); ry = (int) (y0 + bx[1] * side); rs = (int) (bx[2] * side);
            } else {
                g.setStroke(new BasicStroke(4)); g.setColor(teaching ? Ui.RED : known ? Ui.ACCENT : new Color(255, 255, 255, 200));
                g.drawRoundRect(rx, ry, rs, rs, 24, 24);
            }
            if (!teaching) {   // what to do next, under the square: the steps of teaching with or without a mask
                String guide = ch.mask == null ? "① Drag over it to paint it, or just use the square  ·  ② Hold Teach / Space and turn it  ·  ③ Name it"
                        : ch.lost ? "The painted thing is lost: show it again, paint it again, or Clear mask"
                        : "① Painted ✓ (right-drag: not this)  ·  ② Hold Teach / Space and turn it slowly  ·  ③ Name it";
                g.setFont(Ui.BASE.deriveFont(12f)); g.setColor(Ui.SOFT); int gw = g.getFontMetrics().stringWidth(guide);
                g.drawString(guide, Math.max(8, x0 + side / 2 - gw / 2), Math.min(H - 6, y0 + side + 22));
            }
            String big = teaching ? "Teaching…" : s.label;
            if (big.length() > 0) { g.setFont(Ui.BASE.deriveFont(Font.BOLD, 26f)); int tw = g.getFontMetrics().stringWidth(big);
                g.setColor(new Color(11, 17, 14, 210)); g.fillRoundRect(x0 + side / 2 - tw / 2 - 14, ry - 50, tw + 28, 40, 14, 14);
                g.setColor(Color.WHITE); g.drawString(big, x0 + side / 2 - tw / 2, ry - 20); }
            String sub = s.msg != null ? s.msg : s.detail;
            g.setFont(Ui.BASE.deriveFont(12f));
            if (sub != null && sub.length() > 0) { int tw = g.getFontMetrics().stringWidth(sub);
                g.setColor(new Color(11, 17, 14, 210)); g.fillRoundRect(x0 + side / 2 - tw / 2 - 8, ry + rs + 8, tw + 16, 24, 10, 10);
                g.setColor(Ui.SOFT); g.drawString(sub, x0 + side / 2 - tw / 2, ry + rs + 25); }
            g.setColor(Ui.MUTED);
            g.drawString(String.format(Locale.US, "%s · %s brain · %,d learning steps · %.1f/s%s%s", cam.status, WorldBrain.RES_NAMES[resIdx], s.steps, s.sps, tooBig ? " · too big for this computer's memory: learning stopped, pick a smaller size" : learning ? " · learning from what it sees" : " · learning paused",
                    sharedNote()), 16, 20);
        }
    }
}
