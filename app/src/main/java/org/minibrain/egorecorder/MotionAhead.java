package org.minibrain.egorecorder;

/**
 * Lets a brain that sees one view at a time know how things are moving (pure Java: phone and desktop).
 *
 * The predictor sees the view now and must say what comes 0.2 s later. From a single still picture it can't tell
 * which way your hand is going, so its best guess under squared error is "everything stays put, a bit blurred"; chained
 * into a dream, the scene freezes and goes soft. With a still camera (a webcam) nothing else tells it about motion.
 *
 * So, like the turn correction ({@link EgoWarp}) does for the phone's own turning, the view is first pushed one more step
 * along the motion it just had: every pixel is matched to where it was 0.2 s earlier (block matching on brightness,
 * {@link ParallaxSeg}'s, on a 32×32 grid), and is pushed on by that same amount (constant speed); what moves is drawn over
 * what stays still, and where something moved away the gap is filled in from the still pixels around it. The brain is
 * given this pushed view and only has to learn what constant speed doesn't explain: things starting, stopping, turning,
 * what appears from behind. When dreaming, the motion between the last two imagined views pushes the next one, so
 * movement carries on instead of dying out.
 *
 * Cost: one 32×32 block matching (~1–3 ms) plus one lookup per pixel; do it once per camera frame, not per learning step.
 * The brain itself is unchanged (same network, same engines); only what it is shown changes.
 */
public final class MotionAhead {
    private MotionAhead() { }
    public static final int N = 32;

    /**
     * The view cur (K×S×S floats, as from {@link Colour#toF}) pushed on by the motion from prev (same shape, the view one
     * step earlier) to cur. Where nothing could be matched (flat areas) it stays as it is.
     */
    public static float[] ahead(float[] prev, float[] cur, int S) {
        int n = N * N, sn = S * S, K = cur.length / sn;
        float[] a = shrink(prev, S), b = shrink(cur, S);
        ParallaxSeg ps = new ParallaxSeg(N, 6);
        float[] fu = new float[n], fv = new float[n], conf = new float[n];
        ps.flow(b, a, 1, fu, fv, conf);          // cur cell i was at i + (fu, fv) in prev: it moves by −(fu, fv) per step
        ParallaxSeg.median3(fu); ParallaxSeg.median3(fv); ps.fillBorder(fu); ps.fillBorder(fv);
        for (int i = 0; i < n; i++) if (conf[i] < 0.004f) { fu[i] = 0; fv[i] = 0; }   // flat: no reliable motion
        ParallaxSeg.median3(fu); ParallaxSeg.median3(fv);
        // push every pixel along its own motion (splatted over its 4 nearest pixels); what moves is drawn over what
        // stays, and where nothing lands (behind something that left) the view stays as it was
        float sc = S / (float) N;
        float[] mv = new float[cur.length], wm = new float[sn], st = new float[cur.length], ws = new float[sn];
        for (int y = 0; y < S; y++) for (int x = 0; x < S; x++) {
            float gx = (x + 0.5f) / sc - 0.5f, gy = (y + 0.5f) / sc - 0.5f;
            float mx = -bil(fu, gx, gy) * sc, my = -bil(fv, gx, gy) * sc;   // its motion per step, in pixels
            boolean moving = mx * mx + my * my > 0.25f;
            float tx = x + mx, ty = y + my; int ix = (int) Math.floor(tx), iy = (int) Math.floor(ty); float ax = tx - ix, ay = ty - iy;
            float[] acc = moving ? mv : st, w = moving ? wm : ws;
            for (int c = 0; c < 4; c++) { int qx = ix + (c & 1), qy = iy + (c >> 1); if (qx < 0 || qy < 0 || qx >= S || qy >= S) continue;
                float wt = ((c & 1) == 1 ? ax : 1 - ax) * ((c >> 1) == 1 ? ay : 1 - ay); if (wt <= 0) continue;
                int q = qy * S + qx; w[q] += wt; for (int k = 0; k < K; k++) acc[k * sn + q] += wt * cur[k * sn + y * S + x]; }
        }
        // the still layer; where nothing still landed (something moved away from there), fill in from the still
        // pixels around it, so what left doesn't stay behind as a ghost
        float[] still = new float[cur.length]; boolean[] has = new boolean[sn]; int holes = 0;
        for (int i = 0; i < sn; i++) { has[i] = ws[i] > 0.3f; if (has[i]) for (int k = 0; k < K; k++) still[k * sn + i] = st[k * sn + i] / ws[i]; else holes++; }
        int[] hl = new int[holes]; int nh = 0; for (int i = 0; i < sn; i++) if (!has[i]) hl[nh++] = i;
        float[] acc = new float[K]; int[] done = new int[nh];
        for (int pass = 0; nh > 0 && pass < S; pass++) {   // grow inwards from the gap's edge, only visiting gap pixels
            int nd = 0, keep = 0;
            for (int h = 0; h < nh; h++) { int i = hl[h], x = i % S, y = i / S, c = 0; java.util.Arrays.fill(acc, 0);
                if (x > 0 && has[i - 1]) { c++; for (int k = 0; k < K; k++) acc[k] += still[k * sn + i - 1]; }
                if (x < S - 1 && has[i + 1]) { c++; for (int k = 0; k < K; k++) acc[k] += still[k * sn + i + 1]; }
                if (y > 0 && has[i - S]) { c++; for (int k = 0; k < K; k++) acc[k] += still[k * sn + i - S]; }
                if (y < S - 1 && has[i + S]) { c++; for (int k = 0; k < K; k++) acc[k] += still[k * sn + i + S]; }
                if (c > 0) { for (int k = 0; k < K; k++) still[k * sn + i] = acc[k] / c; done[nd++] = i; } else hl[keep++] = i; }
            if (nd == 0) break;
            for (int d = 0; d < nd; d++) has[done[d]] = true;   // filled this pass: usable from the next one
            nh = keep;
        }
        float[] o = new float[cur.length];
        for (int i = 0; i < sn; i++) {
            float cov = Math.min(1f, wm[i] / 0.5f);   // share covered by moving things
            for (int k = 0; k < K; k++) {
                float sv = has[i] ? still[k * sn + i] : cur[k * sn + i];
                float moved = wm[i] > 1e-4f ? mv[k * sn + i] / wm[i] : 0;
                o[k * sn + i] = cov * moved + (1 - cov) * sv;
            }
        }
        return o;
    }

    /**
     * For a camera that turns (the phone): prev is first turned to cur's viewpoint by the gyroscope's rotation between them
     * (aPrevToCur, the brain's action for prev → cur, as {@link EgoWarp} reads it), so only what moves by itself is measured
     * and carried on. The phone's own next turn is then undone by EgoWarp as before; without this, the turn just made would
     * be carried on as if the scene moved, and counted twice.
     */
    public static float[] aheadTurning(float[] prev, float[] aPrevToCur, float[] cur, int S, float focal, int signs) {
        return ahead(EgoWarp.warp(prev, S, focal, aPrevToCur, signs), cur, S);
    }

    /** Same, on stored views (Colour bytes); returns stored bytes. */
    public static byte[] ahead(byte[] prev, byte[] cur, int S) { return toBytes(ahead(Colour.toF(prev, S), Colour.toF(cur, S), S), S); }

    /** K×S×S floats → stored Colour bytes (Y full, colour planes averaged over 2×2) */
    public static byte[] toBytes(float[] v, int S) {
        int n = S * S, h = S / 2; byte[] b = new byte[Colour.bytes(S)];
        for (int k = 0; k < n; k++) b[k] = (byte) Colour.c255(v[k]);
        if (v.length >= 3 * n) for (int c = 0; c < 2; c++) for (int y = 0; y < h; y++) for (int x = 0; x < h; x++) {
            int p = (c + 1) * n + 2 * y * S + 2 * x;
            b[n + c * h * h + y * h + x] = (byte) Colour.c255((v[p] + v[p + 1] + v[p + S] + v[p + S + 1]) / 4);
        } else java.util.Arrays.fill(b, n, b.length, (byte) 128);
        return b;
    }

    /** brightness plane of a K×S×S view box-averaged to N×N */
    static float[] shrink(float[] v, int S) {
        float[] o = new float[N * N];
        for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) {
            int y0 = y * S / N, y1 = Math.max(y0 + 1, (y + 1) * S / N), x0 = x * S / N, x1 = Math.max(x0 + 1, (x + 1) * S / N);
            float s = 0; for (int yy = y0; yy < y1; yy++) for (int xx = x0; xx < x1; xx++) s += v[yy * S + xx];
            o[y * N + x] = s / ((y1 - y0) * (x1 - x0));
        }
        return o;
    }
    static float bil(float[] f, float u, float v) {
        u = Math.max(0, Math.min(N - 1.001f, u)); v = Math.max(0, Math.min(N - 1.001f, v));
        int iu = (int) u, iv = (int) v; float a = u - iu, b = v - iv;
        return (f[iv * N + iu] * (1 - a) + f[iv * N + iu + 1] * a) * (1 - b) + (f[(iv + 1) * N + iu] * (1 - a) + f[(iv + 1) * N + iu + 1] * a) * b;
    }
}
