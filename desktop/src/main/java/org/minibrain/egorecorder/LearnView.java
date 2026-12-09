package org.minibrain.egorecorder;

import javax.swing.BorderFactory;
import javax.swing.JButton;
import javax.swing.JComboBox;
import javax.swing.JOptionPane;
import javax.swing.JPanel;
import javax.swing.SwingUtilities;
import java.awt.BasicStroke;
import java.awt.BorderLayout;
import java.awt.Color;
import java.awt.FlowLayout;
import java.awt.Font;
import java.awt.Graphics;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.geom.Path2D;
import java.awt.image.BufferedImage;
import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.util.Arrays;
import java.util.Locale;
import java.util.Random;

/**
 * Learn, on a computer: the brain learns to predict what the camera will see 0.2 s ahead. A webcam doesn't move,
 * so there is no self-motion here (the phone version has it): what it learns is how the world in front of it moves
 * by itself: you, your hands, things you show it. "Imagine" lets it continue the scene on its own for 5 s.
 * From one still picture it can't tell which way things are going, so each view is first pushed on along the motion
 * it had since 0.2 s earlier (MotionAhead) and the brain learns what that push gets wrong; while imagining, the motion
 * between its last two imagined views pushes the next one, so movement carries on instead of freezing.
 */
final class LearnView extends JPanel implements Webcam.Listener {
    static final long HORIZON_NS = 200_000_000L;   // 0.2 s
    static final int MAXF = 900;                    // ≈30 s of views at 30 fps

    private final Webcam cam;
    private final JComboBox<String> detail = new JComboBox<>(Brain.RES_NAMES), size = new JComboBox<>(Brain.WIDTH_NAMES);
    private final JButton pauseBtn = Ui.pill("Pause", false), gpuBtn = Ui.pill("GPU", false), imagineBtn = Ui.pill("Imagine the next 5 s", false), freshBtn = Ui.pill("New brain", false), debugBtn = Ui.pill("Debug report", false), outlineBtn = Ui.pill("Outlines", false), hybridBtn = Ui.pill("Learning: pixels", false);
    private final Dash dash = new Dash();

    private final Object frameLock = new Object();
    private byte[][] frames = new byte[MAXF][]; private final long[] frameT = new long[MAXF]; private long fN = 0;
    /** each view pushed on by its motion since 0.2 s earlier (MotionAhead): what the brain is shown; null until known */
    private byte[][] ahead = new byte[MAXF][];
    private volatile int S = 32, resIdx, widthIdx;
    private volatile boolean active = false, paused = false, useGpu, dreamRequest = false;
    /** "Learning: hybrid": pixels plus JEPA-style latent prediction (Brain.setLatent); processor engine only */
    private volatile boolean hybrid;
    private Brain brain; private Thread trainer; private volatile boolean training = false;
    private final Random rnd = new Random();
    /** long-term memory: moments drawn evenly from everything seen; a share of every batch is replayed from it */
    private volatile Reservoir memory;
    private volatile boolean outlines;
    /** Outlines of still things in one view (StillSeg), taught by the outlines of what moves in front of the camera; one for
     *  every Detail and Brain size, kept in ~/MiniBrain/stillseg.bin and not erased by "New brain". */
    private StillSeg stillSeg;
    private File stillFile() { return new File(Ui.dir(), "stillseg.bin"); }
    private synchronized StillSeg stillSeg() {
        if (stillSeg == null) {
            stillSeg = new StillSeg(1);
            if (stillFile().exists()) try (DataInputStream in = new DataInputStream(new BufferedInputStream(new FileInputStream(stillFile())))) {
                if (!stillSeg.load(in)) stillSeg = new StillSeg(1);
            } catch (Exception e) { stillSeg = new StillSeg(1); DebugReport.log("could not load the still outlines", e); }
        }
        return stillSeg;
    }
    private void saveStillSeg() {
        StillSeg ss = stillSeg; if (ss == null || ss.steps() == 0) return;
        synchronized (ss) { try { BrainBackup.atomic(stillFile(), ss::save); } catch (Exception e) { DebugReport.log("could not save the still outlines", e); } }
    }

    static final class Snap {
        float[] now, imagined, surprise, filters; int S, C1, res, width, batch = 1; long steps; double sps;
        float[] hCopy = new float[0], hBrain = new float[0]; double eCopy, eBrain; String engine = "", msg = "Show it something that moves.";
        float[][] dream; long dreamStart;
        int[] regions, moving;   // outlines (S×S labels) and what moves by itself (S×S 0/1), or null
    }
    private volatile Snap snap = new Snap();

    LearnView(Webcam cam) {
        this.cam = cam;
        setLayout(new BorderLayout()); setBackground(Ui.BG);
        resIdx = Math.min(Brain.RES.length - 1, Ui.PREFS.getInt("res", 1)); widthIdx = Math.min(Brain.WIDTHS.length - 1, Ui.PREFS.getInt("width", 1));
        useGpu = Ui.PREFS.getBoolean("gpu", true); hybrid = Ui.PREFS.getBoolean("hybrid", false); outlines = Ui.PREFS.getBoolean("outlines", true);
        JPanel bar = new JPanel(new FlowLayout(FlowLayout.LEFT, 8, 8)); bar.setBackground(Ui.PANEL);
        bar.add(Ui.label("Detail", Ui.MUTED, 12)); bar.add(detail); bar.add(Ui.label("Brain size", Ui.MUTED, 12)); bar.add(size);
        bar.add(gpuBtn); bar.add(pauseBtn); bar.add(imagineBtn); bar.add(freshBtn); bar.add(hybridBtn); bar.add(outlineBtn); bar.add(debugBtn);
        markOutlines();
        outlineBtn.setToolTipText("White lines where one thing ends and another starts, pink over what moves by itself. Still things are outlined by a small learner taught by the outlines of what moves in front of the camera.");
        outlineBtn.addActionListener(e -> { outlines = !outlines; Ui.PREFS.putBoolean("outlines", outlines); markOutlines(); dash.repaint(); });
        markHybrid();
        hybridBtn.setToolTipText("Hybrid: besides drawing the next view, the brain predicts how it will itself describe it (JEPA-style). Recognises objects a bit better, predicts pixels a bit worse; processor only. Same brain: use New brain for a clean comparison.");
        hybridBtn.addActionListener(e -> { hybrid = !hybrid; Ui.PREFS.putBoolean("hybrid", hybrid); markHybrid(); DebugReport.log("learning switched to " + (hybrid ? "hybrid" : "pixels")); restart(true); });
        debugBtn.setToolTipText("Save a .zip (settings, engine, curves, last views, log, any crash, the brain) to ~/MiniBrain/debug to send for debugging");
        debugBtn.addActionListener(e -> saveDebugReport());
        detail.setSelectedIndex(resIdx); size.setSelectedIndex(widthIdx);
        detail.addActionListener(e -> switchConfig(detail.getSelectedIndex(), widthIdx));
        size.addActionListener(e -> switchConfig(resIdx, size.getSelectedIndex()));
        markGpu();
        gpuBtn.addActionListener(e -> {
            if (!DesktopGpu.available() && !MetalBrain.OK) { JOptionPane.showMessageDialog(this, "No usable graphics card engine: " + DesktopGpu.why() + " / Metal: " + MetalBrain.WHY + "\nThe processor engine is used instead."); return; }
            useGpu = !useGpu; Ui.PREFS.putBoolean("gpu", useGpu); markGpu(); restart(true);
        });
        pauseBtn.addActionListener(e -> { paused = !paused; pauseBtn.setText(paused ? "Resume" : "Pause"); Ui.style(pauseBtn, paused); });
        imagineBtn.addActionListener(e -> dreamRequest = true);
        freshBtn.addActionListener(e -> {
            if (JOptionPane.showConfirmDialog(this, "Erase what the " + Brain.RES_NAMES[resIdx] + " " + Brain.WIDTH_NAMES[widthIdx] + " brain has learned?", "New brain", JOptionPane.OK_CANCEL_OPTION) != JOptionPane.OK_OPTION) return;
            stopBrain(false); brainFile().delete(); historyFile().delete(); memoryFile().delete(); startBrain();
        });
        add(bar, BorderLayout.NORTH); add(dash, BorderLayout.CENTER);
    }
    /** Saves a debug report (DebugReport) to ~/MiniBrain/debug and shows where. */
    private void saveDebugReport() {
        final Snap s = snap; final Brain b = brain; debugBtn.setEnabled(false);
        new Thread(() -> {
            String msg;
            try {
                DebugReport r = new DebugReport("MiniBrain");
                r.put("screen", "Learn").put("detail", Brain.RES_NAMES[resIdx]).put("brain size", Brain.WIDTH_NAMES[widthIdx])
                 .put("GPU setting", useGpu).put("learning", hybrid ? "hybrid (latent weight " + Brain.HYBRID_W + ")" : "pixels").put("OpenGL engine", DesktopGpu.available() ? "available" : DesktopGpu.why()).put("Metal engine", MetalBrain.OK ? "available (" + MetalBrain.WHY + ")" : MetalBrain.WHY)
                 .put("camera", cam.status).put("paused", paused).put("engine", s.engine).put("message", s.msg)
                 .put("steps", s.steps).put("views/step", s.batch).put("steps/s", String.format(java.util.Locale.US, "%.2f", s.sps))
                 .put("error copy / brain", String.format(java.util.Locale.US, "%.6f / %.6f", s.eCopy, s.eBrain))
                 .put("long-term memory", memory == null ? "none" : "on");
                r.curve("copy", s.hCopy).curve("brain", s.hBrain);
                r.view("now", s.now, s.S).view("imagined", s.imagined, s.S).view("surprise", s.surprise, s.S);
                r.brain("learn", b, 16L << 20).objects(Ui.dir()).folder(Ui.dir());
                File dir = new File(Ui.dir(), "debug"); dir.mkdirs(); File f = new File(dir, DebugReport.fileName("MiniBrain"));
                try (java.io.OutputStream o = new java.io.FileOutputStream(f)) { r.write(o); }
                DebugReport.log("debug report saved: " + f);
                msg = "Saved " + f.getAbsolutePath() + " (" + Math.max(1, f.length() / 1024) + " kB).";
                try { if (java.awt.Desktop.isDesktopSupported()) java.awt.Desktop.getDesktop().open(dir); } catch (Exception ignored) { }
            } catch (Throwable e) { DebugReport.log("debug report failed", e); msg = "Could not save the debug report: " + e; }
            final String m = msg;
            javax.swing.SwingUtilities.invokeLater(() -> { debugBtn.setEnabled(true); JOptionPane.showMessageDialog(this, m, "Debug report", JOptionPane.INFORMATION_MESSAGE); });
        }, "debug-report").start();
    }
    private void markOutlines() { outlineBtn.setText(outlines ? "Outlines: on" : "Outlines: off"); Ui.style(outlineBtn, outlines); }
    private void markHybrid() { hybridBtn.setText(hybrid ? "Learning: hybrid" : "Learning: pixels"); Ui.style(hybridBtn, hybrid); }
    private void markGpu() { boolean has = DesktopGpu.available() || MetalBrain.OK; gpuBtn.setText(useGpu && has ? "GPU: on" : "GPU: off"); Ui.style(gpuBtn, useGpu && has); }

    // ------------------------------------------------------------------ lifecycle
    void resume() { if (active) return; active = true; cam.addListener(this); startBrain(); }
    void pause() { if (!active) return; active = false; cam.removeListener(this); stopBrain(true); }

    private File brainFile() { return new File(Ui.dir(), "brain_r" + resIdx + "_w" + widthIdx + ".bin"); }
    private File historyFile() { return new File(Ui.dir(), "history_r" + resIdx + "_w" + widthIdx + ".bin"); }
    private File memoryFile() { return new File(Ui.dir(), "memory_r" + resIdx + "_w" + widthIdx + ".bin"); }

    private void startBrain() {
        S = Brain.RES[resIdx];
        synchronized (frameLock) { frames = new byte[MAXF][]; ahead = new byte[MAXF][]; fN = 0; }
        brain = new Brain(resIdx, widthIdx, 1, Ui.threads());
        if (hybrid) brain.setLatent(Brain.HYBRID_W, false);
        Reservoir mem = new Reservoir(Reservoir.capFor(MAXF), Colour.bytes(S), System.nanoTime());
        if (memoryFile().exists()) try (DataInputStream in = new DataInputStream(new BufferedInputStream(new FileInputStream(memoryFile())))) { mem.load(in); } catch (Exception ignored) { }
        memory = mem;
        if (brainFile().exists()) try (DataInputStream in = new DataInputStream(new BufferedInputStream(new FileInputStream(brainFile())))) { brain.load(in); } catch (Exception ignored) { }
        Snap sn = new Snap(); sn.steps = brain.steps(); sn.res = resIdx; sn.width = widthIdx;
        if (historyFile().exists()) try (DataInputStream in = new DataInputStream(new BufferedInputStream(new FileInputStream(historyFile())))) {
            int n = in.readInt(); sn.hCopy = new float[n]; sn.hBrain = new float[n]; for (int k = 0; k < n; k++) sn.hCopy[k] = in.readFloat(); for (int k = 0; k < n; k++) sn.hBrain[k] = in.readFloat();
        } catch (Exception ignored) { }
        snap = sn;
        training = true; trainer = new Thread(this::trainLoop, "trainer"); trainer.setPriority(Thread.NORM_PRIORITY - 1); trainer.start();
    }

    void stopBrain(boolean save) {
        training = false;
        if (trainer != null) try { trainer.join(20000); } catch (InterruptedException ignored) { }
        if (brain != null && save) {
            if (brain.finite()) try { BrainBackup.atomic(brainFile(), brain::save); } catch (Exception e) { DebugReport.log("could not save the brain", e); }   // never overwrite a good brain with a blown-up one
            Snap s = snap;
            try (DataOutputStream o = new DataOutputStream(new BufferedOutputStream(new FileOutputStream(historyFile())))) {
                o.writeInt(s.hCopy.length); for (float v : s.hCopy) o.writeFloat(v); for (float v : s.hBrain) o.writeFloat(v);
            } catch (Exception ignored) { }
            saveStillSeg();
            Reservoir mem = memory;
            if (mem != null) try (DataOutputStream o = new DataOutputStream(new BufferedOutputStream(new FileOutputStream(memoryFile())))) { mem.save(o); } catch (Exception ignored) { }
        }
        if (brain != null) brain.shutdown(); brain = null;
    }

    private void restart(boolean save) { if (!active) return; stopBrain(save); startBrain(); }

    private void switchConfig(int ri, int wi) {
        if (ri == resIdx && wi == widthIdx) return;
        boolean was = active; if (was) stopBrain(true);
        resIdx = ri; widthIdx = wi; Ui.PREFS.putInt("res", ri); Ui.PREFS.putInt("width", wi);
        if (was) startBrain();
    }

    @Override public void onFrame(Webcam c, long t) {
        int s = S; byte[] f = Webcam.colourSquare(c.latest(), s);
        if (f == null) return;
        long j; byte[] before;
        synchronized (frameLock) { if (s != S) return; j = fN; int k = (int) (j % MAXF); frames[k] = f; frameT[k] = t; ahead[k] = null; fN++;
            long b = back(j); before = b < 0 ? null : frames[(int) (b % MAXF)]; }
        if (before == null || before.length != f.length || (s > 128 && j % 2 == 1)) return;   // at 256 px (~14 ms each) every other view is enough
        byte[] a = MotionAhead.ahead(before, f, s);   // a few ms, once per view (not per learning step)
        synchronized (frameLock) { int k = (int) (j % MAXF); if (frames[k] == f) ahead[k] = a; }
    }
    /** index of the frame closest to t(j) − 0.2 s, or −1 (call holding frameLock) */
    private long back(long j) {
        long tj = frameT[(int) (j % MAXF)], best = -1, bd = Long.MAX_VALUE;
        for (long i = j - 1; i >= Math.max(0, j - 40) && i > fN - MAXF; i--) { long d = Math.abs(tj - HORIZON_NS - frameT[(int) (i % MAXF)]); if (d < bd) { bd = d; best = i; } }
        return bd < 60_000_000L ? best : -1;
    }

    // ------------------------------------------------------------------ learning
    private void trainLoop() {
        Brain br = brain; final int B = Brain.batchFor(resIdx, widthIdx);
        GpuApi gpu = null; Trainer gb = null; MetalBrain metal = null; String engine = NativeConv.OK ? "processor, native C" : "processor, Java";
        if (useGpu && hybrid) engine += " (hybrid learning runs on the processor only)";
        if (useGpu && !hybrid && MetalBrain.OK) {   // a Mac: Apple's Metal (MPSGraph) on the graphics chip
            try {
                metal = new MetalBrain(br, B); String err = selfTest(br, metal, B);
                if (err != null) throw new IllegalStateException(err);
                // some Macs (older Intel graphics, virtual machines) are slower on the GPU than on the processor: keep the faster
                double[] vps = speeds(br, metal, B);
                if (vps[0] < vps[1]) throw new IllegalStateException(String.format(Locale.US, "slower here: %.0f vs %.0f views/s", vps[0], vps[1]));
                gb = metal; engine = String.format(Locale.US, "graphics chip, Metal (%s), %.0f× the processor", MetalBrain.WHY, vps[0] / vps[1]);
            } catch (Throwable e) {
                if (metal != null) metal.close(); metal = null; gb = null;
                engine += " (Metal off: " + e.getMessage() + ")";
            }
        }
        if (gb == null && useGpu && !hybrid && DesktopGpu.available()) {
            try {
                String err = null;
                GpuBrain gl = null;
                for (int k : new int[]{GpuBrain.TILED, GpuBrain.TEXTURE, GpuBrain.SIMPLE}) {   // first set that matches the CPU maths
                    try { gpu = new DesktopGpu(); gl = new GpuBrain(br, gpu, B, k); gb = gl; err = selfTest(br, gl, B); } catch (Throwable t) { err = String.valueOf(t.getMessage()); }
                    if (err == null) break;
                    if (gpu != null) try { gpu.release(); } catch (Throwable ignored) { }
                    gpu = null; gb = null;
                }
                if (err != null) throw new IllegalStateException(err);
                engine = "graphics card, " + GpuBrain.KIND_NAMES[gl.kind] + " kernels (" + gpu.renderer() + ")";
            } catch (Throwable e) {
                if (gpu != null) try { gpu.release(); } catch (Throwable ignored) { }
                gpu = null; gb = null; engine += " (GPU off: " + e.getMessage() + ")";
            }
        }
        DebugReport.log("learning " + Brain.RES_NAMES[resIdx] + " " + Brain.WIDTH_NAMES[widthIdx] + " on: " + engine + ", batch " + B);
        try { body(br, gb, B, engine); }
        finally {
            if (gb != null) try { gb.syncAll(); } catch (Throwable ignored) { }
            if (gpu != null) try { gpu.release(); } catch (Throwable ignored) { }
            if (metal != null) metal.close();
        }
    }

    /** views per second on {trainer, processor}, timed on blank views without changing the brain */
    static double[] speeds(Brain br, MetalBrain m, int B) {
        int n = br.cin.ci * br.S * br.S; float[][] x = new float[B][n], a = new float[B][Brain.A];
        int t0 = br.t; m.train(x, a, x);
        long s0 = System.nanoTime(); int steps = 0; while (steps < 3 || (steps < 20 && System.nanoTime() - s0 < 1_000_000_000L)) { m.train(x, a, x); steps++; }
        double gpu = steps * B / ((System.nanoTime() - s0) / 1e9);
        m.which = 0; MetalBrain.setState(m.h, 0, br.P, br.m, br.v); br.t = t0;   // undo: the Brain itself was not touched
        float[] P = br.P.clone(), mm = br.m.clone(), vv = br.v.clone();
        long c0 = System.nanoTime(); br.train(x, a, x); double cpu = B / ((System.nanoTime() - c0) / 1e9);
        System.arraycopy(P, 0, br.P, 0, P.length); System.arraycopy(mm, 0, br.m, 0, mm.length); System.arraycopy(vv, 0, br.v, 0, vv.length); br.t = t0;
        return new double[]{gpu, cpu};
    }

    static String selfTest(Brain b, Trainer g, int B) {
        Random r = new Random(5); int n = b.K * b.S * b.S;
        float[][] xs = new float[B][n], ys = new float[B][n], as = new float[B][Brain.A];
        for (int i = 0; i < B; i++) for (int k = 0; k < n; k++) { xs[i][k] = r.nextFloat(); ys[i][k] = r.nextFloat(); }
        float[] gc = new float[b.P.length];
        for (int i = 0; i < B; i++) { Brain.Pass p = b.new Pass(xs[i], as[i]); p.forward(); p.backward(ys[i], gc); }
        float[] gg = g.gradients(xs, as, ys);
        double num = 0, den = 0; for (int k = 0; k < gc.length; k++) { double d = gc[k] - gg[k]; num += d * d; den += (double) gc[k] * gc[k]; }
        double rel = Math.sqrt(num / Math.max(den, 1e-30));
        return rel < 1e-3 ? null : String.format(Locale.US, "self-test mismatch %.1e", rel);
    }

    /** index of the frame closest to t(i) + 0.2 s, or −1 */
    private long partner(long i, long avail) {
        long ti = frameT[(int) (i % MAXF)], best = -1, bd = Long.MAX_VALUE;
        for (long j = i + 1; j < avail && j < i + 40; j++) {
            long d = Math.abs(frameT[(int) (j % MAXF)] - ti - HORIZON_NS);
            if (d < bd) { bd = d; best = j; }
        }
        return bd < 60_000_000L ? best : -1;
    }

    private void body(Brain br, Trainer gb, int B, String engine) {
        Snap prev = snap; double eC = prev.eCopy, eB = prev.eBrain; long steps = br.steps(), s0 = steps, t0 = System.currentTimeMillis(), lastViz = 0, lastHist = 0, lastSave = System.currentTimeMillis();
        float[] hC = prev.hCopy, hB = prev.hBrain; String msg = prev.msg; float[] zero = new float[Brain.A];
        float[][] dream = null; long dreamStart = 0;
        final Guard guard = new Guard(br);   // if learning blows up (NaN), go back to the last good copy and slow down
        final ParallaxSeg pseg = new ParallaxSeg(6);   // what moves by itself in front of the still camera
        final StillSeg still = stillSeg();             // taught by pseg's outlines of what moves, outlines still things too
        String segNote = "";
        long offered; synchronized (frameLock) { offered = fN - 1; }   // frames up to here have been offered to long-term memory
        while (training) {
            long now = System.currentTimeMillis(); long avail; synchronized (frameLock) { avail = fN; }
            if (dreamRequest) {
                dreamRequest = false;
                byte[] last, before; synchronized (frameLock) { last = avail > 0 ? frames[(int) ((avail - 1) % MAXF)] : null; long b = avail > 0 ? back(avail - 1) : -1; before = b < 0 ? null : frames[(int) (b % MAXF)]; }
                if (last != null && last.length == Colour.bytes(br.S)) {
                    if (gb != null) gb.syncParams();
                    dream = new float[26][]; dream[0] = Colour.toF(last, br.S);
                    // each imagined view is pushed on by the motion between the two before it, then the brain corrects it
                    float[] prevD = before != null && before.length == last.length ? Colour.toF(before, br.S) : dream[0];
                    for (int k = 1; k < dream.length; k++) {
                        float[] x = br.predict(MotionAhead.ahead(prevD, dream[k - 1], br.S), zero); for (int q = 0; q < x.length; q++) x[q] = Math.max(0, Math.min(1, x[q]));
                        prevD = dream[k - 1]; dream[k] = x; }
                    dreamStart = System.currentTimeMillis();
                }
            }
            boolean trained = false;
            if (!paused && avail > 40) {
                float[][] xs = new float[B][], ys = new float[B][], as = new float[B][], plain = new float[B][]; int got = 0;   // plain: the view as seen (for the copying curve)
                Reservoir mem = memory;
                if (mem != null) {
                    // every new moment is offered once to long-term memory (once its view 0.2 s later has arrived)
                    for (long i = Math.max(offered + 1, avail - MAXF + 2); i < avail - 2; i++) {
                        long j; byte[] xb, yb;
                        synchronized (frameLock) { if (frameT[(int) ((avail - 1) % MAXF)] - frameT[(int) (i % MAXF)] < HORIZON_NS + 60_000_000L) break;
                            j = partner(i, avail); xb = ahead[(int) (i % MAXF)]; yb = j < 0 ? null : frames[(int) (j % MAXF)]; }
                        offered = i;
                        if (xb != null && yb != null) mem.offer(xb, zero, yb);
                    }
                    // a share of the batch replayed from long-term memory, the rest from the last half minute
                    for (int q = mem.share(B); got < q; ) {
                        byte[][] m = mem.sample(new float[Brain.A]); if (m == null) break;
                        xs[got] = Colour.toF(m[0], br.S); ys[got] = Colour.toF(m[1], br.S); as[got] = zero; got++;
                    }
                }
                for (int tries = 0; tries < B * 6 && got < B; tries++) {
                    long lo = Math.max(0, avail - MAXF + 2), hi = avail - 2; if (hi <= lo) break;
                    long i = lo + (long) (rnd.nextDouble() * (hi - lo)), j; byte[] xb, yb, pb;
                    synchronized (frameLock) { j = partner(i, avail); if (j < 0) continue; xb = ahead[(int) (i % MAXF)]; pb = frames[(int) (i % MAXF)]; yb = frames[(int) (j % MAXF)]; }
                    if (xb == null || yb == null || pb == null || xb.length != Colour.bytes(br.S) || yb.length != xb.length || pb.length != xb.length) continue;
                    xs[got] = Colour.toF(xb, br.S); ys[got] = Colour.toF(yb, br.S); plain[got] = Colour.toF(pb, br.S); as[got] = zero; got++;
                }
                if (got == B) {
                    float lb;
                    try { lb = gb != null ? gb.train(xs, as, ys) : br.train(xs, as, ys); if (guard.check(lb, gb)) lb = (float) eB; } catch (RuntimeException e) { return; }
                    double lc = 0; int nc = 0;   // copying the view as seen (not the pushed one): the no-learning baseline
                    for (int b = 0; b < B; b++) { if (plain[b] == null) continue; nc++; for (int k = 0; k < xs[b].length; k++) { double e = plain[b][k] - ys[b][k]; lc += e * e; } }
                    lc = nc == 0 ? eC : lc / (nc * (double) xs[0].length);
                    double al = eC == 0 ? 1 : steps - s0 < 30 ? 0.3 : 0.02;
                    eC += al * (lc - eC); eB += al * (lb - eB); steps++; trained = true; msg = null;
                    if (steps % 10 == 0 || now - lastHist > 2000) { lastHist = now; hC = append(hC, (float) eC); hB = append(hB, (float) eB); }
                    if (now - lastSave > 120_000) {   // every 2 minutes, so a crash loses at most that much
                        lastSave = now;
                        try { if (gb != null) gb.syncAll(); if (br.finite()) BrainBackup.atomic(brainFile(), br::save); saveStillSeg(); } catch (Exception e) { DebugReport.log("periodic save failed", e); }
                    }
                }
            }
            if (!trained) {
                msg = paused ? "Learning paused." : avail <= 40 ? "Gathering the first views…" : msg;
                try { Thread.sleep(30); } catch (InterruptedException e) { return; }
            }
            if (now - lastViz > 120) {
                lastViz = now; Snap sn = new Snap(); byte[] cur = null, old = null, oldAhead = null;
                synchronized (frameLock) {
                    long j = fN - 1;
                    if (j > 10) { long ti = frameT[(int) (j % MAXF)] - HORIZON_NS, bi = -1, bd = Long.MAX_VALUE;
                        for (long i = j - 1; i >= Math.max(0, j - 40); i--) { long d = Math.abs(frameT[(int) (i % MAXF)] - ti); if (d < bd) { bd = d; bi = i; } }
                        if (bi >= 0 && bd < 60_000_000L) { cur = frames[(int) (j % MAXF)]; old = frames[(int) (bi % MAXF)]; oldAhead = ahead[(int) (bi % MAXF)]; } }
                }
                if (cur != null && old != null && cur.length == Colour.bytes(br.S) && old.length == cur.length) {
                    float[] c = Colour.toF(cur, br.S), o = Colour.toF(oldAhead != null && oldAhead.length == old.length ? oldAhead : old, br.S);
                    try { sn.imagined = gb != null ? gb.predict(o, zero) : br.predict(o, zero); } catch (RuntimeException e) { return; }
                    sn.now = c; sn.surprise = Colour.surprise(sn.imagined, c, br.S);
                    if (outlines) {
                        // A webcam doesn't move: only what moves by itself shows where it ends. Teach the still-view learner
                        // there, and only there (elsewhere "no edge" just means "nothing moved"); once it has learned enough,
                        // it outlines the still things too.
                        ParallaxSeg.Result pr = pseg.update(Colour.toF(old, br.S), c, br.S, 1f, null, true);
                        sn.moving = pr.at(pr.moving, br.S);
                        int[] care = StillSeg.nearMoving(pr.moving, 3);
                        synchronized (still) {
                            if (care != null && pseg.calls >= 2) still.learn(c, br.S, pr.labels, care);
                            sn.regions = still.steps() >= StillSeg.READY ? StillSeg.at(still.segment(c, br.S, 6), br.S) : pr.at(pr.labels, br.S);
                            segNote = still.steps() < StillSeg.READY ? String.format(Locale.US, " · still outlines: learning from what moves %d/%d", still.steps(), StillSeg.READY) : " · outlines from the still view";
                        }
                    } else segNote = "";
                }
                try { sn.filters = gb != null ? gb.firstFilters() : br.firstFilters(); } catch (RuntimeException e) { return; }
                sn.S = br.S; sn.C1 = br.C1; sn.res = resIdx; sn.width = widthIdx; sn.batch = B; sn.engine = engine + guard.note() + segNote + (br.latent() ? String.format(Locale.US, " · hybrid learning, latent error %.3f", br.latentLoss()) : ""); sn.steps = steps;
                double secs = (now - t0) / 1000.0; sn.sps = secs > 1 ? (steps - s0) / secs : 0;
                sn.hCopy = hC; sn.hBrain = hB; sn.eCopy = eC; sn.eBrain = eB; sn.msg = msg; sn.dream = dream; sn.dreamStart = dreamStart;
                snap = sn; dash.repaint();
            }
        }
    }

    private static float[] append(float[] a, float v) {
        if (a.length >= 600) { float[] b = new float[300]; for (int k = 0; k < 300; k++) b[k] = a[2 * k + 1]; a = b; }
        float[] b = Arrays.copyOf(a, a.length + 1); b[a.length] = v; return b;
    }

    // ------------------------------------------------------------------ drawing
    final class Dash extends JPanel {
        Dash() { setBackground(Ui.BG); setBorder(BorderFactory.createEmptyBorder()); new javax.swing.Timer(100, e -> { if (active) repaint(); }).start(); }

        void text(Graphics2D g, String s, float x, float y, Color c, float size, boolean bold) { g.setColor(c); g.setFont(Ui.BASE.deriveFont(bold ? Font.BOLD : Font.PLAIN, size)); g.drawString(s, x, y); }
        void view(Graphics2D g, BufferedImage im, int x, int y, int w, String title) {
            text(g, title, x, y - 6, Ui.SOFT, 12, false);
            g.setColor(Color.BLACK); g.fillRect(x, y, w, w);
            if (im != null) { g.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_NEAREST_NEIGHBOR); g.drawImage(im, x, y, w, w, null); }
        }

        @Override protected void paintComponent(Graphics g0) {
            super.paintComponent(g0); Graphics2D g = (Graphics2D) g0; Ui.smooth(g);
            Snap s = snap; int W = getWidth(), H = getHeight(), m = 16;
            // --- left: the camera, with the square the brain looks at
            int camW = Math.min(W / 2 - 2 * m, (H - 2 * m) * 4 / 3), camH = camW * 3 / 4;
            BufferedImage live = cam.latest();
            g.setColor(Color.BLACK); g.fillRect(m, m + 18, camW, camH);
            if (live != null) {
                g.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR);
                int ih = camW * live.getHeight() / live.getWidth(); g.drawImage(live, m, m + 18, camW, ih, null);
                int side = Math.min(camW, ih); g.setColor(new Color(255, 255, 255, 140)); g.setStroke(new BasicStroke(2));
                g.drawRect(m + (camW - side) / 2, m + 18 + (ih - side) / 2, side, side);
            }
            g.setFont(Ui.BASE.deriveFont(12f)); String cs = "Camera · " + cam.status;
            while (cs.length() > 10 && g.getFontMetrics().stringWidth(cs) > camW) cs = cs.substring(0, cs.length() - 2);
            if (!cs.equals("Camera · " + cam.status)) cs += "…";
            text(g, cs, m, m + 10, Ui.SOFT, 12, false);
            // dream / imagination under the camera
            int y2 = m + 18 + camH + 30;
            if (s.dream != null && y2 + 60 < H) {
                int dw = Math.min((camW - 12) / 2, H - y2 - m);
                long t = System.currentTimeMillis() - s.dreamStart; int k = (int) ((t / 200) % (s.dream.length + 5)); k = Math.min(k, s.dream.length - 1);
                view(g, Ui.img(s.dream[0], s.S, false), m, y2, dw, "Started from");
                view(g, Ui.img(s.dream[k], s.S, false), m + dw + 12, y2, dw, String.format(Locale.US, "Imagining · +%.1f s", k * 0.2));
            } else if (y2 + 40 < H) {
                text(g, "\"Imagine the next 5 s\": the brain continues the scene on its own,", m, y2, Ui.MUTED, 12, false);
                text(g, "feeding each guess back in. Things that moved keep moving for a while.", m, y2 + 18, Ui.MUTED, 12, false);
            }
            // --- right: three views, curves, stats, filters
            int x0 = m + camW + 2 * m, rw = W - x0 - m, gap = 10, tw = Math.max(40, Math.min((rw - 2 * gap) / 3, (H - 300) / 1)), y = m + 18;
            String[] names = {"Sees now", "Imagined 0.2 s ago", "Surprise"};
            float[][] vs = {s.now, s.imagined, s.surprise};
            for (int i = 0; i < 3; i++) view(g, vs[i] != null && s.S > 0 && vs[i].length >= s.S * s.S ? Ui.img(vs[i], s.S, i == 2) : null, x0 + i * (tw + gap), y, tw, names[i]);
            if (outlines && s.now != null) outline(g, s, x0, y, tw);
            y += tw + 30;
            int ch = Math.max(80, H - y - 150);
            text(g, "Prediction error (lower is better)", x0, y, Ui.TEXT, 13, true); y += 8;
            g.setColor(Ui.CHART); g.fillRect(x0, y, rw, ch);
            float[][] hs = {s.hCopy, s.hBrain}; Color[] cols = {Ui.WARM, Ui.ACCENT};
            float mx = 1e-6f, mn = 1e9f; for (float[] h : hs) for (float v : h) { mx = Math.max(mx, v); mn = Math.min(mn, v); } if (mn > mx) mn = 0;
            double lmx = Math.log10(mx * 1.2), lmn = Math.log10(Math.max(1e-5f, mn * 0.8)); if (lmx - lmn < 0.3) lmn = lmx - 0.3;
            g.setStroke(new BasicStroke(2.5f));
            for (int a = 0; a < 2; a++) { float[] h = hs[a]; if (h.length < 2) continue; Path2D p = new Path2D.Float();
                for (int k = 0; k < h.length; k++) { double px = x0 + (double) k * rw / (h.length - 1), py = y + ch - (Math.log10(Math.max(1e-6, h[k])) - lmn) / (lmx - lmn) * ch; if (k == 0) p.moveTo(px, py); else p.lineTo(px, py); }
                g.setColor(cols[a]); g.draw(p); }
            if (s.msg != null) text(g, s.msg, x0 + 10, y + 22, Ui.SOFT, 12, false);
            y += ch + 20;
            g.setColor(Ui.WARM); g.fillRect(x0, y - 10, 10, 10); text(g, String.format(Locale.US, "copy the last view %.4f", s.eCopy), x0 + 16, y, Ui.SOFT, 12, false);
            g.setColor(Ui.ACCENT); g.fillRect(x0 + rw / 2, y - 10, 10, 10); text(g, String.format(Locale.US, "brain %.4f", s.eBrain), x0 + rw / 2 + 16, y, Ui.SOFT, 12, false);
            y += 24;
            String head = s.eCopy > 0 && s.steps > 50 ? String.format(Locale.US, "Its guesses are %.0f%% closer than \"nothing changes\"", 100 * (1 - s.eBrain / s.eCopy)) : "Learning to predict the next view…";
            text(g, head, x0, y, Color.WHITE, 15, true); y += 20;
            text(g, String.format(Locale.US, "%s · %s brain (%s numbers) · %,d steps · %.1f steps/s (%.0f views/s)", Brain.RES_NAMES[s.res], Brain.WIDTH_NAMES[s.width], human(Brain.paramsFor(s.res, s.width)), s.steps, s.sps, s.sps * s.batch), x0, y, Ui.MUTED, 12, false); y += 16;
            text(g, "Engine: " + s.engine, x0, y, Ui.MUTED, 12, false); y += 14;
            if (s.filters != null && y + 30 < H) {
                int per = Math.min(s.C1, 24), fs = Math.max(8, Math.min(30, rw / per - 4));
                for (int f = 0; f < s.C1; f++) {
                    int fx0 = x0 + (f % per) * (fs + 4), fy0 = y + (f / per) * (fs + 4); if (fy0 + fs > H) break;
                    float mxa = 1e-6f; for (int k = 0; k < 9; k++) mxa = Math.max(mxa, Math.abs(s.filters[f * 9 + k]));
                    for (int k = 0; k < 9; k++) { float v = s.filters[f * 9 + k] / mxa;
                        g.setColor(v > 0 ? new Color((int) (59 + 196 * v), (int) (227 * v + 20) % 256, (int) (127 * v + 20)) : new Color((int) (-255 * v), (int) (-79 * v), (int) (-163 * v)));
                        g.fillRect(fx0 + (k % 3) * fs / 3, fy0 + (k / 3) * fs / 3, fs / 3 + 1, fs / 3 + 1); }
                }
            }
        }
    }
    /** white lines where the region changes, pink over what moves by itself, on a view drawn at (x, y), side w */
    static void outline(Graphics2D g, Snap s, int x, int y, int w) {
        int S = s.S; float cs = w / (float) S;
        if (s.moving != null && s.moving.length == S * S) { g.setColor(new Color(255, 79, 163, 90));
            for (int q = 0; q < S * S; q++) if (s.moving[q] != 0) g.fillRect(x + (int) (q % S * cs), y + (int) (q / S * cs), (int) Math.ceil(cs), (int) Math.ceil(cs)); }
        if (s.regions != null && s.regions.length == S * S) { g.setColor(Color.WHITE); int line = Math.max(1, Math.round(cs / 3));
            for (int yy = 0; yy < S; yy++) for (int xx = 0; xx < S; xx++) { int q = yy * S + xx;
                if (xx < S - 1 && s.regions[q] != s.regions[q + 1]) g.fillRect(x + (int) ((xx + 1) * cs) - line / 2, y + (int) (yy * cs), line, (int) Math.ceil(cs));
                if (yy < S - 1 && s.regions[q] != s.regions[q + S]) g.fillRect(x + (int) (xx * cs), y + (int) ((yy + 1) * cs) - line / 2, (int) Math.ceil(cs), line); } }
    }
    static String human(long n) { return n >= 1_000_000 ? String.format(Locale.US, "%.1fM", n / 1e6) : n >= 1000 ? (n / 1000) + "k" : String.valueOf(n); }
}
