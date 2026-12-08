package org.minibrain.egorecorder;

import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.File;
import java.io.FileInputStream;

/**
 * What the Learn brain has learned, lent to Objects.
 *
 * Learn trains a predictor (Brain) for minutes or hours on the live camera; until now none of that helped recognition,
 * because Objects has its own brain (WorldBrain). Here Objects borrows the predictor's *encoder* (the layers that turn a
 * view into its 8×8 core, before movement and prediction come in): to predict how a scene moves, those layers had to
 * learn edges, textures and parts, which is just what tells one thing from another.
 *
 * Use: the encoder runs frozen (read-only, never trained here) on the same crop Objects already describes; its core is
 * averaged over the crop (so the description doesn't depend on where in the crop things are) and centred by a slowly
 * moving average of everything it has described (so features that are high on every view stop making all views look
 * alike). The result is joined to Objects' own description. Cost: one encoder pass per description (about a quarter of
 * one prediction; ~2–10 M multiply-adds at 32–64 px), only when describing, never in the learning loop.
 *
 * Which brain: the one Learn is set to (its current Detail and Brain size), whatever its detail, so Objects always sees
 * with the brain you are training. Brains at 128 or 256 px look at the crop at 64 px (the crop is about half the view, so
 * at 128 px that is the scale the brain learned at); it costs about what a 64 px brain of the same size costs. Taught
 * views are described once and remembered (the lent brain never changes while Objects runs), so only the live view
 * costs an encoder pass. Objects keeps working without a Learn brain; the description is then exactly what it was before.
 *
 * Measured (tests/src/SharedSightTest.java on COIL-100: both brains learn on 80 objects, recognition of 20 unseen ones
 * from 1 or 4 taught views, plain and cluttered backgrounds; mean of 4 runs): Objects alone 74.6%, with the borrowed
 * description 79.3% (+4.7, better in every run; from 1 view on a plain background +7). Part of the gain comes from having a
 * second, centred description at all (an untrained Learn brain gives 78.1%); a trained one adds the rest, though it varies
 * from run to run.
 */
public final class SharedSight {
    final Brain b;
    public final int S, C;
    final float[] mean; int seen = 0;
    /** weight of the borrowed description against Objects' own deep features (both normalised) */
    public static float W = 1f;

    /** largest side the encoder looks at a crop at: the brain's own detail, at most 128 px. A crop is looked at at its own
     *  side within that (at least 64 px): 64 px views as before, 128 px views (taught at 128/256 px) in more detail. */
    final int side;
    /** raw descriptions (before centring) of taught views, by array identity; dropped with the view */
    private final java.util.Map<byte[], float[]> raw = java.util.Collections.synchronizedMap(new java.util.WeakHashMap<>());

    SharedSight(Brain b) { this.b = b; S = b.S; side = Math.min(S, 128); C = b.C2 + b.C2; mean = new float[C]; }

    /** Learning steps of the borrowed brain (for the status line). */
    public int steps() { return b.steps(); }
    public String name() { return Brain.RES_NAMES[b.resIdx] + " " + Brain.WIDTH_NAMES[b.widthIdx]; }

    /**
     * Finds and loads the most trained Learn brain in dir whose file is named prefix + "r<res>_w<width>.bin"
     * (Android: "brain_motion_", desktop: "brain_"), at 32 or 64 px. Returns null if there is none.
     */
    public static SharedSight load(File dir, String prefix) {
        int br = -1, bw = -1, bs = 199;   // fewer than 200 learning steps: not worth lending yet
        for (int r = 0; r <= 1; r++) for (int w = 0; w < Brain.WIDTHS.length; w++) {
            File f = new File(dir, prefix + "r" + r + "_w" + w + ".bin");
            if (!f.exists()) continue;
            // header only: magic, detail, size, number of parameters, learning steps
            try (DataInputStream in = new DataInputStream(new BufferedInputStream(new FileInputStream(f)))) {
                in.readInt(); if (in.readInt() != r || in.readInt() != w) continue; in.readInt(); int t = in.readInt();
                if (t > bs) { bs = t; br = r; bw = w; }
            } catch (Exception ignored) { }
        }
        if (br < 0) return null;
        return open(dir, prefix, br, bw);
    }
    /**
     * Loads the Learn brain set to this detail and size (prefix + "r<res>_w<width>.bin"), the one Learn is running, at any
     * detail and however little it has learned. Returns null if it has never been saved.
     */
    public static SharedSight load(File dir, String prefix, int res, int width) {
        if (res < 0 || res >= Brain.RES.length || width < 0 || width >= Brain.WIDTHS.length) return null;
        return open(dir, prefix, res, width);
    }
    private static SharedSight open(File dir, String prefix, int r, int w) {
        File f = new File(dir, prefix + "r" + r + "_w" + w + ".bin"); if (!f.exists()) return null;
        Brain b = new Brain(r, w, 1, 1); boolean ok = false;
        try (DataInputStream in = new DataInputStream(new BufferedInputStream(new FileInputStream(f)))) { ok = b.load(in); } catch (Exception ignored) { }
        if (!ok) { b.shutdown(); return null; }
        return new SharedSight(b);
    }
    /**
     * A new Objects brain (nothing saved yet) starts its encoder from this Learn brain when their shapes match (same detail,
     * Medium size: the Learn default). A small head start (on COIL-100 after 500 steps: +0.5 points on average, never worse
     * by more than 0.1). False if the shapes differ.
     */
    public boolean startWorld(WorldBrain w) { return w.initFrom(b); }
    /** Wraps a brain that is already in memory (tests). */
    public static SharedSight of(Brain b) { return new SharedSight(b); }

    /**
     * Borrowed description of a grey view (side×side bytes). The colour planes are set to neutral, so a colour brain sees
     * a grey picture. Returns C numbers (centred, L2-normalised); observe=true also updates the running centre.
     */
    public float[] describe(byte[] grey, int side, boolean observe) {
        float[] d = observe ? null : raw.get(grey);
        if (d == null) { d = rawDescribe(grey, side); if (!observe) raw.put(grey, d); }
        d = d.clone();
        synchronized (mean) {
            if (observe) { seen++; float r = Math.max(0.01f, 1f / seen); for (int c = 0; c < C; c++) mean[c] += r * (d[c] - mean[c]); }
            for (int c = 0; c < C; c++) d[c] -= mean[c];
        }
        double s = 1e-9; for (float v : d) s += v * v; float inv = (float) (1 / Math.sqrt(s));
        for (int c = 0; c < C; c++) d[c] *= inv;
        return d;
    }
    /** the encoder's pooled core (and the level above it) for a grey view, before centring */
    float[] rawDescribe(byte[] grey, int gside) {
        int H = Math.min(side, Math.max(64, gside)), n = H * H, K = b.K; float[] x = new float[K * n];
        for (int y = 0; y < H; y++) for (int xx = 0; xx < H; xx++) x[y * H + xx] = sample(grey, gside, (xx + 0.5f) * gside / H - 0.5f, (y + 0.5f) * gside / H - 0.5f) / 255f;
        for (int k = n; k < K * n; k++) x[k] = 0.5f;
        float[] e = b.cin.fwd(b.P, x, H); Brain.relu(e);
        float[] prev = e; int h = H, hp = H;
        for (int k = 1; k <= b.L && h >= 2; k++) { prev = e; hp = h; e = b.down[k].fwd(b.P, e, h); h /= 2; Brain.relu(e); }
        // average the core and the level above it over the whole crop
        float[] d = new float[C]; int nc = h * h, np = hp * hp;
        int cp = hp == H ? b.C1 : b.C2;   // the level above the core has C1 channels only when it is the first layer
        for (int c = 0; c < b.C2; c++) { float s = 0; for (int k = 0; k < nc; k++) s += e[c * nc + k]; d[c] = s / nc; }
        for (int c = 0; c < Math.min(cp, b.C2); c++) { float s = 0; for (int k = 0; k < np; k++) s += prev[c * np + k]; d[b.C2 + c] = s / np; }
        for (int c = 0; c < C; c++) d[c] = (float) Math.sqrt(Math.max(0, d[c]));   // square root: no single strong feature dominates
        return d;
    }
    static float sample(byte[] im, int n, float u, float v) {
        u = Math.max(0, Math.min(n - 1.001f, u)); v = Math.max(0, Math.min(n - 1.001f, v));
        int iu = (int) u, iv = (int) v; float fu = u - iu, fv = v - iv;
        return ((im[iv * n + iu] & 0xFF) * (1 - fu) + (im[iv * n + iu + 1] & 0xFF) * fu) * (1 - fv) + ((im[(iv + 1) * n + iu] & 0xFF) * (1 - fu) + (im[(iv + 1) * n + iu + 1] & 0xFF) * fu) * fv;
    }

    /** Joins Objects' own description (already normalised) with the borrowed one, and normalises the result. */
    public static float[] join(float[] own, float[] borrowed) {
        if (borrowed == null) return own;
        float[] o = new float[own.length + borrowed.length];
        System.arraycopy(own, 0, o, 0, own.length);
        for (int k = 0; k < borrowed.length; k++) o[own.length + k] = borrowed[k] * W;
        double s = 1e-9; for (float v : o) s += v * v; float inv = (float) (1 / Math.sqrt(s));
        for (int k = 0; k < o.length; k++) o[k] *= inv;
        return o;
    }

    /**
     * The description Objects recognises with (phone and computer): the WorldBrain's deep features averaged over the crop,
     * joined with a small normalised 16×16 pixel template, then (when a Learn brain is lent) joined with its description.
     * sh may be null (no Learn brain yet): the result is then the same as before sharing existed.
     */
    public static float[] embed(WorldBrain b, byte[] crop, int cropSide, SharedSight sh, boolean observe) {
        int S = b.S; byte[] c = cropSide == S ? crop : crop(crop, cropSide, 0, 0, cropSide, S);
        float[] x = new float[S * S]; for (int k = 0; k < x.length; k++) x[k] = (c[k] & 0xFF) / 255f;
        float[] z = b.describeDeep(x); int C = b.C2, nn = WorldBrain.G * WorldBrain.G;
        float[] e = new float[C]; for (int ch = 0; ch < C; ch++) { float s = 0; for (int k = 0; k < nn; k++) s += z[ch * nn + k]; e[ch] = s / nn; }
        norm(e);
        byte[] t = crop(c, S, 0, 0, S, 16); float[] tf = new float[256]; double m = 0;
        for (int k = 0; k < 256; k++) { tf[k] = (t[k] & 0xFF) / 255f; m += tf[k]; } m /= 256; for (int k = 0; k < 256; k++) tf[k] -= m; norm(tf);
        float[] out = new float[C + 256]; System.arraycopy(e, 0, out, 0, C); System.arraycopy(tf, 0, out, C, 256);
        norm(out);
        return sh == null ? out : join(out, sh.describe(crop, cropSide, observe));
    }
    static float[] norm(float[] e) { double s = 1e-9; for (float v : e) s += v * v; float inv = (float) (1 / Math.sqrt(s)); for (int k = 0; k < e.length; k++) e[k] *= inv; return e; }
    /** square crop (x0, y0, size sz) of an n×n grey image, resampled to out×out (bilinear) */
    public static byte[] crop(byte[] im, int n, float x0, float y0, float sz, int out) {
        byte[] o = new byte[out * out];
        for (int y = 0; y < out; y++) for (int x = 0; x < out; x++) o[y * out + x] = (byte) Math.round(sample(im, n, x0 + (x + 0.5f) * sz / out - 0.5f, y0 + (y + 0.5f) * sz / out - 0.5f));
        return o;
    }

    public void shutdown() { b.shutdown(); }
}
