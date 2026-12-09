package org.minibrain.egorecorder;

import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.util.Random;

/**
 * Outlines of things in a single still view, learned from motion (pure Java: phone and desktop).
 *
 * {@link ParallaxSeg} finds the edges of things only while the view moves: near things shift more than far ones, and
 * things moving by themselves don't fit the phone's movement. With a still phone, or a single picture, it has nothing to
 * go on. Babies get past this the same way: motion first tells them where things end ("common fate"), and they then
 * learn which still-image cues (a change of colour, of texture, of grain) tend to sit on those edges, so they can split
 * a still scene too (Spelke 1990; Pathak et al. 2017, "Learning features by watching objects move").
 *
 * Here: every time ParallaxSeg outlines the moving view, this small learner is shown the new view on its own and taught
 * to say, for each pair of neighbouring pixels, whether ParallaxSeg put them in different regions. Nobody gives it a
 * label; motion is the teacher. Once it has learned, {@link #segment} splits any still view with the same graph grouping
 * ParallaxSeg uses, from the learned edge strengths alone.
 *
 * What it sees, at 32×32 (every detail is shrunk first): for every pixel, 9 cues: colour (brightness and the two
 * colour-difference planes, 3×3 average), grain (the local spread of each plane, 5×5) and stripes (horizontal, vertical
 * and diagonal changes of brightness, 5×5), each normalised over the view. For a pair of neighbours it compares the cues
 * two pixels to either side of the pair and at the pair itself (18 inputs, same for horizontal and vertical pairs), and a
 * small network (18 → 16 → 1, ~320 weights) gives the chance that an edge runs between them. Learning costs ~0.6 ms per
 * call, segmenting ~0.9 ms (one core of a cloud server); saved, it takes ~4 KB.
 *
 * Measured (tests/src/StillSegTest.java, synthetic scenes of {@link SegSynth}, 64 px): taught only by ParallaxSeg on 900
 * moving views, then shown single still views of 40 new scenes: best overlap with still things 0.46 (colour k-means, today's
 * "Regions": 0.24; the same learner untrained: 0.35; taught by the true outlines: 0.55), with the thing that moves by itself
 * 0.34 (k-means 0.14), edge F1 0.69 (k-means 0.36) — as good at edges as ParallaxSeg itself with 4 moving views (0.69).
 * It needs colour: on brightness alone it drops to 0.28 / 0.16 / 0.46.
 * Not thread-safe.
 */
public final class StillSeg {
    public static final int N = 32, CUES = 9, IN = 2 * CUES, H = 16;
    /** learning steps before its outlines are shown (~1 minute of walking about at one step per 120 ms) */
    public static final int READY = 400;
    /** grouping threshold for {@link ParallaxSeg#graphSegment} on edge chances (0..1) */
    public float kThresh = 0.9f;
    final float[] W1 = new float[H * IN], b1 = new float[H], W2 = new float[H]; float b2;
    final float[] mW1 = new float[W1.length], vW1 = new float[W1.length], mb1 = new float[H], vb1 = new float[H],
        mW2 = new float[H], vW2 = new float[H]; float mb2, vb2;
    int t; float lastLoss = Float.NaN, lr = 3e-3f;
    /** examples learned from (pairs of neighbours) */
    long seen;

    public StillSeg(long seed) {
        Random r = new Random(seed); float s1 = (float) Math.sqrt(2.0 / IN), s2 = (float) Math.sqrt(1.0 / H);
        for (int k = 0; k < W1.length; k++) W1[k] = (float) (s1 * r.nextGaussian());
        for (int k = 0; k < H; k++) W2[k] = (float) (s2 * r.nextGaussian());
        b2 = -2f;   // edges are rare: start by saying "no edge"
    }

    public int steps() { return t; }
    public float loss() { return lastLoss; }

    /** Per-pixel cues of a view (K×S×S floats as from {@link Colour#toF}; K = 1 or 3), shrunk to N×N: CUES×N×N. */
    public static float[] cues(float[] v, int S) {
        int K = Math.max(1, Math.min(3, v.length / (S * S))), n = N * N;
        float[] p = shrink(v, S, K);
        float[] c = new float[CUES * n];
        for (int k = 0; k < 3; k++) {   // colour: 3×3 mean; grain: 5×5 spread
            int kk = Math.min(k, K - 1); float[] pl = new float[n]; System.arraycopy(p, kk * n, pl, 0, n);
            if (k >= K) java.util.Arrays.fill(pl, 0);
            float[] m3 = box(pl, 1), m5 = box(pl, 2), sq = new float[n];
            for (int i = 0; i < n; i++) sq[i] = pl[i] * pl[i];
            float[] q5 = box(sq, 2);
            for (int i = 0; i < n; i++) { c[k * n + i] = m3[i]; c[(3 + k) * n + i] = (float) Math.sqrt(Math.max(0, q5[i] - m5[i] * m5[i])); }
        }
        float[] gx = new float[n], gy = new float[n], gd = new float[n];   // stripes on brightness
        for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) {
            int i = y * N + x, xl = Math.max(0, x - 1), xr = Math.min(N - 1, x + 1), yu = Math.max(0, y - 1), yd = Math.min(N - 1, y + 1);
            gx[i] = Math.abs(p[y * N + xr] - p[y * N + xl]); gy[i] = Math.abs(p[yd * N + x] - p[yu * N + x]);
            gd[i] = Math.abs(p[yd * N + xr] - p[yu * N + xl]) - Math.abs(p[yd * N + xl] - p[yu * N + xr]);
        }
        System.arraycopy(box(gx, 2), 0, c, 6 * n, n); System.arraycopy(box(gy, 2), 0, c, 7 * n, n); System.arraycopy(box(gd, 2), 0, c, 8 * n, n);
        for (int k = 0; k < CUES; k++) {   // normalise each cue over the view, so lighting and contrast don't matter
            double s = 0, s2 = 0; for (int i = 0; i < n; i++) { float u = c[k * n + i]; s += u; s2 += u * u; }
            double mu = s / n, sd = Math.sqrt(Math.max(1e-8, s2 / n - mu * mu)) + 0.02;
            for (int i = 0; i < n; i++) c[k * n + i] = (float) ((c[k * n + i] - mu) / sd);
        }
        return c;
    }

    /** the 18 inputs for the pair of neighbours (x, y) and the one to its right (right = true) or below */
    static void pairInput(float[] c, int x, int y, boolean right, float[] out) {
        int n = N * N;
        int ax, ay, bx, by, jx = right ? x + 1 : x, jy = right ? y : y + 1;
        if (right) { ax = Math.max(0, x - 2); bx = Math.min(N - 1, x + 3); ay = by = y; } else { ay = Math.max(0, y - 2); by = Math.min(N - 1, y + 3); ax = bx = x; }
        int a = ay * N + ax, b = by * N + bx, i = y * N + x, j = jy * N + jx;
        for (int k = 0; k < CUES; k++) { out[k] = Math.abs(c[k * n + a] - c[k * n + b]); out[CUES + k] = Math.abs(c[k * n + i] - c[k * n + j]); }
    }

    /** Edge chances between neighbours: [0] to the right (N×N), [1] below. */
    public float[][] edges(float[] view, int S) {
        float[] c = cues(view, S); int n = N * N; float[] eh = new float[n], ev = new float[n], in = new float[IN], h = new float[H];
        for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) {
            int i = y * N + x;
            if (x < N - 1) { pairInput(c, x, y, true, in); eh[i] = forward(in, h); }
            if (y < N - 1) { pairInput(c, x, y, false, in); ev[i] = forward(in, h); }
        }
        return new float[][] {eh, ev};
    }

    float forward(float[] in, float[] h) {
        float z = b2;
        for (int u = 0; u < H; u++) { float s = b1[u]; int o = u * IN; for (int k = 0; k < IN; k++) s += W1[o + k] * in[k]; h[u] = s > 0 ? s : 0; z += W2[u] * h[u]; }
        return 1f / (1f + (float) Math.exp(-z));
    }

    /**
     * Splits a still view into up to maxRegions regions from the learned edges alone. Labels N×N, 0 = largest region
     * (use {@link ParallaxSeg.Result#at}-style nearest scaling to show it at another size).
     */
    public int[] segment(float[] view, int S, int maxRegions) {
        float[][] e = edges(view, S);
        return ParallaxSeg.graphSegment(e[0], e[1], N, kThresh, Math.max(4, N * N / 60), maxRegions);
    }

    /** 1 within r pixels of a moving pixel (moving: N×N 0/1, as {@link ParallaxSeg.Result#moving}); null if nothing moves */
    public static int[] nearMoving(int[] moving, int r) {
        if (moving == null || moving.length != N * N) return null;
        int[] o = new int[N * N]; boolean any = false;
        for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) { if (moving[y * N + x] == 0) continue; any = true;
            for (int yy = Math.max(0, y - r); yy <= Math.min(N - 1, y + r); yy++) for (int xx = Math.max(0, x - r); xx <= Math.min(N - 1, x + r); xx++) o[yy * N + xx] = 1; }
        return any ? o : null;
    }

    /** The learner saved in f, or null if there is none (or it can't be read). Read-only use: e.g. Objects borrowing Learn's. */
    public static StillSeg loadFile(java.io.File f) {
        if (f == null || !f.exists()) return null;
        try (DataInputStream in = new DataInputStream(new java.io.BufferedInputStream(new java.io.FileInputStream(f)))) {
            StillSeg s = new StillSeg(1); return s.load(in) ? s : null;
        } catch (IOException | RuntimeException e) { return null; }
    }

    /** has it learned enough for its outlines to be shown */
    public boolean ready() { return t >= READY; }

    /**
     * The region of labels (N×N) under (u, v) in 0..1 of the view, as a mask, or null if that region covers more than
     * maxShare of the view (most likely the background, not a thing).
     */
    public static boolean[] regionAt(int[] labels, float u, float v, float maxShare) {
        int x = Math.max(0, Math.min(N - 1, (int) (u * N))), y = Math.max(0, Math.min(N - 1, (int) (v * N))), l = labels[y * N + x];
        boolean[] m = new boolean[N * N]; int c = 0;
        for (int i = 0; i < N * N; i++) if (labels[i] == l) { m[i] = true; c++; }
        return c > maxShare * N * N ? null : m;
    }

    /** labels N×N scaled to S×S (nearest) */
    public static int[] at(int[] map, int S) {
        int[] o = new int[S * S];
        for (int y = 0; y < S; y++) for (int x = 0; x < S; x++) o[y * S + x] = map[(y * N / S) * N + x * N / S];
        return o;
    }

    /**
     * One learning step: the view (as seen now, K×S×S) and ParallaxSeg's regions for it (N×N labels, ParallaxSeg must run
     * at N = 32). Pairs within 2 pixels of the border are skipped (the motion there is guessed from inside). Edges are
     * rare, so they count as much in total as the pairs without an edge. Returns the loss, or NaN if skipped.
     */
    public float learn(float[] view, int S, int[] labels) { return learn(view, S, labels, null); }

    /**
     * As above, but only pairs where care (N×N, 0/1) is set on either side are learned from. With a still camera (desktop
     * webcam) only things moving by themselves are outlined: elsewhere, "no edge found" only means "nothing moved", so
     * learn only around what moved ({@link #nearMoving}).
     */
    public float learn(float[] view, int S, int[] labels, int[] care) {
        if (labels == null || labels.length != N * N) return Float.NaN;
        int regions = 0; for (int l : labels) regions = Math.max(regions, l + 1);
        if (regions < 2) return Float.NaN;   // nothing was found: says nothing about where edges are
        float[] c = cues(view, S);
        int m = 0; int maxPairs = 2 * N * N; float[][] ins = new float[maxPairs][]; float[] tg = new float[maxPairs];
        int pos = 0;
        for (int y = 2; y < N - 2; y++) for (int x = 2; x < N - 2; x++) {
            int i = y * N + x;
            for (int d = 0; d < 2; d++) {
                boolean right = d == 0; int j = right ? i + 1 : i + N;
                if (care != null && care[i] == 0 && care[j] == 0) continue;
                float[] in = new float[IN]; pairInput(c, x, y, right, in);
                ins[m] = in; tg[m] = labels[i] != labels[j] ? 1f : 0f; if (tg[m] > 0) pos++; m++;
            }
        }
        if (pos == 0 || pos == m) return Float.NaN;   // (also when care left nothing)
        float wPos = 0.5f * m / pos, wNeg = 0.5f * m / (m - pos);
        float[] gW1 = new float[W1.length], gb1 = new float[H], gW2 = new float[H]; float gb2 = 0;
        float[] h = new float[H]; double loss = 0;
        for (int e = 0; e < m; e++) {
            float p = forward(ins[e], h), y = tg[e], w = y > 0 ? wPos : wNeg;
            loss -= w * (y > 0 ? Math.log(p + 1e-7) : Math.log(1 - p + 1e-7));
            float dz = w * (p - y);
            gb2 += dz;
            for (int u = 0; u < H; u++) { gW2[u] += dz * h[u]; if (h[u] <= 0) continue; float dh = dz * W2[u]; gb1[u] += dh; int o = u * IN;
                for (int k = 0; k < IN; k++) gW1[o + k] += dh * ins[e][k]; }
        }
        float inv = 1f / m; t++;
        adam(W1, gW1, mW1, vW1, inv); adam(b1, gb1, mb1, vb1, inv); adam(W2, gW2, mW2, vW2, inv);
        float g = gb2 * inv; mb2 = 0.9f * mb2 + 0.1f * g; vb2 = 0.999f * vb2 + 0.001f * g * g;
        b2 -= lr * (mb2 / (1 - (float) Math.pow(0.9, t))) / ((float) Math.sqrt(vb2 / (1 - Math.pow(0.999, t))) + 1e-8f);
        seen += m; lastLoss = (float) (loss * inv);
        return lastLoss;
    }

    void adam(float[] p, float[] g, float[] m, float[] v, float scale) {
        float c1 = 1 - (float) Math.pow(0.9, t), c2 = 1 - (float) Math.pow(0.999, t);
        for (int k = 0; k < p.length; k++) { float gg = g[k] * scale; m[k] = 0.9f * m[k] + 0.1f * gg; v[k] = 0.999f * v[k] + 0.001f * gg * gg;
            p[k] -= lr * (m[k] / c1) / ((float) Math.sqrt(v[k] / c2) + 1e-8f); }
    }

    static float[] shrink(float[] v, int S, int K) {
        int n = N * N, sn = S * S; float[] o = new float[K * n];
        if (S == N) { System.arraycopy(v, 0, o, 0, K * n); return o; }
        for (int k = 0; k < K; k++) for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) {
            int y0 = y * S / N, y1 = Math.max(y0 + 1, (y + 1) * S / N), x0 = x * S / N, x1 = Math.max(x0 + 1, (x + 1) * S / N);
            float s = 0; for (int yy = y0; yy < y1; yy++) for (int xx = x0; xx < x1; xx++) s += v[k * sn + yy * S + xx];
            o[k * n + y * N + x] = s / ((y1 - y0) * (x1 - x0));
        }
        return o;
    }

    /** mean over a (2r+1)² window (clamped at the border), via an integral image */
    static float[] box(float[] a, int r) {
        int W = N + 1; double[] I = new double[W * W];
        for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) I[(y + 1) * W + x + 1] = a[y * N + x] + I[y * W + x + 1] + I[(y + 1) * W + x] - I[y * W + x];
        float[] o = new float[N * N];
        for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) {
            int y0 = Math.max(0, y - r), y1 = Math.min(N, y + r + 1), x0 = Math.max(0, x - r), x1 = Math.min(N, x + r + 1);
            o[y * N + x] = (float) ((I[y1 * W + x1] - I[y0 * W + x1] - I[y1 * W + x0] + I[y0 * W + x0]) / ((y1 - y0) * (x1 - x0)));
        }
        return o;
    }

    static final int MAGIC = 0x53544c31;   // "STL1"
    public void save(DataOutputStream o) throws IOException {
        o.writeInt(MAGIC); o.writeInt(t); o.writeLong(seen);
        for (float[] a : new float[][] {W1, b1, W2, mW1, vW1, mb1, vb1, mW2, vW2}) for (float f : a) o.writeFloat(f);
        o.writeFloat(b2); o.writeFloat(mb2); o.writeFloat(vb2);
    }
    /** false (and unchanged) if the stream doesn't hold a StillSeg or holds a broken one */
    public boolean load(DataInputStream in) throws IOException {
        if (in.readInt() != MAGIC) return false;
        StillSeg s = new StillSeg(0);
        s.t = in.readInt(); s.seen = in.readLong();
        for (float[] a : new float[][] {s.W1, s.b1, s.W2, s.mW1, s.vW1, s.mb1, s.vb1, s.mW2, s.vW2}) for (int k = 0; k < a.length; k++) a[k] = in.readFloat();
        s.b2 = in.readFloat(); s.mb2 = in.readFloat(); s.vb2 = in.readFloat();
        for (float[] a : new float[][] {s.W1, s.b1, s.W2}) for (float f : a) if (!Float.isFinite(f)) return false;
        if (!Float.isFinite(s.b2)) return false;
        for (float[][] pr : new float[][][] {{W1, s.W1}, {b1, s.b1}, {W2, s.W2}, {mW1, s.mW1}, {vW1, s.vW1}, {mb1, s.mb1}, {vb1, s.vb1}, {mW2, s.mW2}, {vW2, s.vW2}})
            System.arraycopy(pr[1], 0, pr[0], 0, pr[0].length);
        b2 = s.b2; mb2 = s.mb2; vb2 = s.vb2; t = s.t; seen = s.seen;
        return true;
    }
}
