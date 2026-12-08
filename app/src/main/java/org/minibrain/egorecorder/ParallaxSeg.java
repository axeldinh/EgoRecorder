package org.minibrain.egorecorder;

import java.util.Arrays;

/**
 * Splits the view into things, without being told what to look for, from how the image moves (pure Java: phone and desktop).
 *
 * Once {@link EgoWarp} has undone the phone's own turning, whatever still moves between the old view and the new one comes
 * from two causes only: the phone moving sideways (parallax: near things shift more than far ones) and things moving by
 * themselves. So the residual motion jumps exactly at the edges of things that stand in front of others (depth edges) and
 * around anything that moves on its own — the "common fate" cue babies use to find objects before they know any.
 *
 * Each call:
 *  1. shrinks both views to N×N (N ≤ 32) and finds, for every pixel, where its 5×5 neighbourhood went (block matching over
 *     ±R pixels on brightness + colour, box sums via integral images, sub-pixel by a parabola fit);
 *  2. estimates the direction of the phone's sideways movement from that motion (every still point must move along a line
 *     through one point; a robust search over directions), and marks pixels whose motion leaves their line as moving by
 *     themselves (things moving along their line can't be told from near still things by one step of motion);
 *  3. scores every neighbour pair by how different their motion is (plus a little colour difference to snap to visible
 *     edges), averages these scores over the last few calls for stability, and groups pixels with a graph segmentation
 *     (Felzenszwalb &amp; Huttenlocher 2004) into a few regions; the largest is labelled 0 (usually the background).
 *     The history is carried along with the turn and the motion, so it stays on the things it describes.
 *
 * The whole call takes ~5–8 ms on one core of a cloud server (every detail is shrunk to 32 px first), so run it at
 * display rate (e.g. every 120 ms), not every learning step.
 * With a still camera (desktop webcam) there is no parallax, so only things that move by themselves are split off.
 * Not thread-safe; use one instance per stream of views.
 */
public final class ParallaxSeg {
    public static final int R = 4;              // search radius (pixels at N)
    final int N; final int maxRegions;
    float kThresh = 1.5f, colourW = 0.6f, decay = 0.3f, regionShare = 0.3f, keepT = 0.8f;
    // accumulated edge scores (right neighbour, down neighbour) and moving-by-itself score, kept across calls
    final float[] eh, ev, mov;
    int calls;

    public ParallaxSeg(int maxRegions) { this(32, maxRegions); }
    public ParallaxSeg(int N, int maxRegions) {
        this.N = N; this.maxRegions = maxRegions;
        eh = new float[N * N]; ev = new float[N * N]; mov = new float[N * N];
    }

    /** What one call found. Maps are N×N, row-major; use {@link #at} to scale them to the view's size. */
    public static final class Result {
        public int N, regions;
        public int[] labels;          // region of each pixel, 0..regions-1, 0 = largest
        public int[] boundary;        // 1 where the region changes (right or below)
        public int[] moving;          // 1 where something moves by itself (not explained by the phone's movement)
        public boolean[] regionMoving; // per region: does it move by itself as a whole
        public float[] fu, fv;        // residual motion (pixels at N, new view → where it was in the old view)
        public float[] translation;   // estimated sideways movement direction (tx, ty, tz), unit length; null if too little
        public long micros;           // time taken
        /** a N×N int map scaled to S×S (nearest) */
        public int[] at(int[] map, int S) {
            int[] o = new int[S * S];
            for (int y = 0; y < S; y++) for (int x = 0; x < S; x++) o[y * S + x] = map[(y * N / S) * N + x * N / S];
            return o;
        }
    }

    /** Forget the accumulated history (call when the view jumps, e.g. after a pause or a detail change). */
    public void reset() { Arrays.fill(eh, 0); Arrays.fill(ev, 0); Arrays.fill(mov, 0); calls = 0; lastT = null; }

    /**
     * @param oldTurned the old view already turned by {@link EgoWarp} (K×S×S floats, as from {@link Colour#toF})
     * @param cur       the new view, same size
     * @param S         side of the views
     * @param focal     focal length in units of the view's side (as for EgoWarp)
     * @param R         the turn used to make oldTurned, or null; see the full version below
     */
    public Result update(float[] oldTurned, float[] cur, int S, float focal, float[] R) { return update(oldTurned, cur, S, focal, R, false); }

    /**
     * @param R           the turn used to make oldTurned ({@link EgoWarp#rotation}), or null if there was none: the history kept
     *                    from earlier calls is turned the same way so it stays on the things it was about
     * @param stillCamera true when the camera is known not to move (desktop webcam): then any residual motion means the
     *                    thing moves by itself. With a hand-held phone pass false: the phone's sideways movement is
     *                    estimated from the image and only motion it can't explain counts. (One moving thing in front of a
     *                    still phone looks just like a near thing seen by a moving phone; the fit then prefers whichever
     *                    explains more of the view.)
     */
    public Result update(float[] oldTurned, float[] cur, int S, float focal, float[] R, boolean stillCamera) {
        long t0 = System.nanoTime();
        int n = N * N, K = Math.max(1, Math.min(3, cur.length / (S * S)));
        float[] a = shrink(oldTurned, S, K), b = shrink(cur, S, K);
        Result r = new Result(); r.N = N;
        float[] fu = new float[n], fv = new float[n], conf = new float[n];
        flow(b, a, K, fu, fv, conf);
        median3(fu); median3(fv);
        fillBorder(fu); fillBorder(fv); fillBorder(conf);
        r.fu = fu; r.fv = fv;
        if (calls > 0) { if (R != null) turnHistory(focal, R); carry(fu, fv); }   // history follows the things as they move in the image

        // ---- the phone's own sideways movement, and what doesn't fit it
        float[] mag = new float[n]; for (int i = 0; i < n; i++) mag[i] = (float) Math.hypot(fu[i], fv[i]);
        float[] sorted = mag.clone(); Arrays.sort(sorted);
        float medMag = sorted[n / 2], p90 = sorted[(int) (n * 0.9)];
        float fp = focal * N, c = N * 0.5f;
        float tol = 0.6f + 0.35f * medMag;
        float[] T = !stillCamera && p90 > 0.5f ? translation(fu, fv, conf, fp) : null;
        float[] off = new float[n];   // motion not along the direction still things must move
        int outT = 0, outS = 0;
        for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) {
            int i = y * N + x;
            float still = mag[i];
            if (still > tol) outS++;
            if (T == null) { off[i] = still; continue; }
            float px = x + 0.5f - c, py = y + 0.5f - c;
            float dx = T[2] * px - fp * T[0], dy = T[2] * py - fp * T[1]; float dl = (float) Math.hypot(dx, dy);
            off[i] = dl < 1e-6f ? still : Math.abs(fu[i] * dy - fv[i] * dx) / dl;
            if (off[i] > tol) outT++;
        }
        if (T != null && outT > keepT * outS) { T = null; for (int i = 0; i < n; i++) off[i] = mag[i]; }   // translation doesn't help: treat as still
        r.translation = T;
        float md = calls == 0 ? 0 : decay;
        for (int i = 0; i < n; i++) mov[i] = md * mov[i] + (1 - md) * (off[i] > tol && conf[i] > 0.02f ? 1f : 0f);

        // ---- edge scores: motion difference (scaled by the scene's typical motion) + a little colour difference
        float scale = 0.35f + 0.5f * medMag;
        for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) {
            int i = y * N + x;
            float h = 0, v = 0;
            if (x < N - 1) h = edge(fu, fv, b, K, n, i, i + 1, scale);
            if (y < N - 1) v = edge(fu, fv, b, K, n, i, i + N, scale);
            eh[i] = md * eh[i] + (1 - md) * h; ev[i] = md * ev[i] + (1 - md) * v;
        }
        calls++;

        // ---- group
        int[] lab = graphSegment(eh, ev, N, kThresh, Math.max(4, n / 60), maxRegions);
        int L = 0; for (int l : lab) L = Math.max(L, l + 1);
        r.labels = lab; r.regions = L;
        int[] bd = new int[n];
        for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) { int i = y * N + x;
            if ((x < N - 1 && lab[i] != lab[i + 1]) || (y < N - 1 && lab[i] != lab[i + N])) bd[i] = 1; }
        r.boundary = bd;
        int[] mv = new int[n]; for (int i = 0; i < n; i++) mv[i] = mov[i] > 0.5f ? 1 : 0;
        Seg.dropSpecks(mv, N, 3);
        // a region (other than the largest) where many pixels move by themselves moves as a whole
        int[] cnt = new int[L], hit = new int[L]; for (int i = 0; i < n; i++) { cnt[lab[i]]++; hit[lab[i]] += mv[i]; }
        r.regionMoving = new boolean[L];
        for (int l = 1; l < L; l++) r.regionMoving[l] = hit[l] >= regionShare * cnt[l] && hit[l] >= 3;
        for (int i = 0; i < n; i++) if (r.regionMoving[lab[i]]) mv[i] = 1;
        r.moving = mv;
        r.micros = (System.nanoTime() - t0) / 1000;
        return r;
    }

    /** The outer band of width R/2 (where the search window leaves the view and the turned old view was padded) gets the motion of the nearest pixel inside. */
    void fillBorder(float[] f) {
        int m = Math.max(1, R / 2);
        for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) {
            int cx = Math.max(m, Math.min(N - 1 - m, x)), cy = Math.max(m, Math.min(N - 1 - m, y));
            if (cx != x || cy != y) f[y * N + x] = f[cy * N + cx];
        }
    }

    /** turns the accumulated maps with the camera (same warp as the views get) */
    void turnHistory(float focal, float[] R) {
        int n = N * N; float[] h = new float[3 * n];
        System.arraycopy(eh, 0, h, 0, n); System.arraycopy(ev, 0, h, n, n); System.arraycopy(mov, 0, h, 2 * n, n);
        float[] o = EgoWarp.warp(h, N, focal, R, null);
        System.arraycopy(o, 0, eh, 0, n); System.arraycopy(o, n, ev, 0, n); System.arraycopy(o, 2 * n, mov, 0, n);
    }

    /** moves the accumulated maps along with the image: new pixel i was at i + (fu, fv) in the previous view */
    void carry(float[] fu, float[] fv) {
        float[] h = eh.clone(), v = ev.clone(), m = mov.clone();
        for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) {
            int i = y * N + x, sx = Math.round(x + fu[i]), sy = Math.round(y + fv[i]);
            sx = Math.max(0, Math.min(N - 1, sx)); sy = Math.max(0, Math.min(N - 1, sy)); int j = sy * N + sx;
            eh[i] = h[j]; ev[i] = v[j]; mov[i] = m[j];
        }
    }

    float edge(float[] fu, float[] fv, float[] img, int K, int n, int i, int j, float scale) {
        float dm = (float) Math.hypot(fu[i] - fu[j], fv[i] - fv[j]) / scale;
        float dc = 0; for (int k = 0; k < K; k++) dc += Math.abs(img[k * n + i] - img[k * n + j]);
        return dm * (1 + colourW * 4 * dc) + colourW * dc;
    }

    /** box-average K planes of S×S down to N×N */
    float[] shrink(float[] v, int S, int K) {
        int n = N * N, sn = S * S; float[] o = new float[K * n];
        if (S == N) { System.arraycopy(v, 0, o, 0, K * n); return o; }
        for (int k = 0; k < K; k++) for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) {
            int y0 = y * S / N, y1 = Math.max(y0 + 1, (y + 1) * S / N), x0 = x * S / N, x1 = Math.max(x0 + 1, (x + 1) * S / N);
            float s = 0; for (int yy = y0; yy < y1; yy++) for (int xx = x0; xx < x1; xx++) s += v[k * sn + yy * S + xx];
            o[k * n + y * N + x] = s / ((y1 - y0) * (x1 - x0));
        }
        return o;
    }

    /**
     * For each pixel of b, the displacement (fu, fv) to where its 5×5 neighbourhood best matches in a (sum of absolute
     * differences over the planes; chroma counted half). conf = how much worse the second-best direction is (0 = flat).
     */
    void flow(float[] b, float[] a, int K, float[] fu, float[] fv, float[] conf) {
        int n = N * N, D = 2 * R + 1, H = 2;
        float[][] cost = new float[D * D][];
        float[] d = new float[n]; double[] ii = new double[(N + 1) * (N + 1)];
        for (int dy = -R; dy <= R; dy++) for (int dx = -R; dx <= R; dx++) {
            for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) {
                int sx = Math.min(N - 1, Math.max(0, x + dx)), sy = Math.min(N - 1, Math.max(0, y + dy));
                float s = 0; for (int k = 0; k < K; k++) s += (k == 0 ? 1f : 0.5f) * Math.abs(b[k * n + y * N + x] - a[k * n + sy * N + sx]);
                d[y * N + x] = s;
            }
            for (int y = 0; y < N; y++) { double row = 0; for (int x = 0; x < N; x++) { row += d[y * N + x]; ii[(y + 1) * (N + 1) + x + 1] = ii[y * (N + 1) + x + 1] + row; } }
            float[] c = new float[n];
            for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) {
                int y0 = Math.max(0, y - H), y1 = Math.min(N, y + H + 1), x0 = Math.max(0, x - H), x1 = Math.min(N, x + H + 1);
                double s = ii[y1 * (N + 1) + x1] - ii[y0 * (N + 1) + x1] - ii[y1 * (N + 1) + x0] + ii[y0 * (N + 1) + x0];
                c[y * N + x] = (float) (s / ((y1 - y0) * (x1 - x0))) + 1e-4f * (dx * dx + dy * dy);   // tiny bias to small motion
            }
            cost[(dy + R) * D + dx + R] = c;
        }
        for (int i = 0; i < n; i++) {
            int best = 0; float bc = Float.MAX_VALUE;
            for (int q = 0; q < D * D; q++) if (cost[q][i] < bc) { bc = cost[q][i]; best = q; }
            int by = best / D, bx = best % D;
            float su = bx - R, sv = by - R;
            if (bx > 0 && bx < D - 1) su += parabola(cost[best - 1][i], bc, cost[best + 1][i]);
            if (by > 0 && by < D - 1) sv += parabola(cost[best - D][i], bc, cost[best + D][i]);
            fu[i] = su; fv[i] = sv;
            float nb = Float.MAX_VALUE;   // best cost at least 2 steps away: texture/ambiguity
            for (int q = 0; q < D * D; q++) { int qy = q / D, qx = q % D; if (Math.abs(qy - by) + Math.abs(qx - bx) >= 2 && cost[q][i] < nb) nb = cost[q][i]; }
            conf[i] = nb - bc;
        }
    }

    static float parabola(float l, float c, float r) {
        float den = l - 2 * c + r; if (den <= 1e-9f) return 0;
        float o = 0.5f * (l - r) / den; return Math.max(-0.5f, Math.min(0.5f, o));
    }

    /**
     * Direction of the phone's movement from the residual motion. A still point's displacement lies along
     * (tz·p − fp·(tx, ty)), so for a candidate direction T each pixel's motion across that line is "unexplained".
     * Candidates cover the half-sphere (T and −T give the same lines); each is scored by the robust (capped) sum of squared
     * unexplained motion, so things moving by themselves can't drag the answer; the best one is then refined locally.
     */
    float[] translation(float[] fu, float[] fv, float[] conf, float fp) {
        int n = N * N; float c = N * 0.5f;
        // subsample pixels that move and are reliable (keeps it ~0.3 ms)
        int m = 0; int[] idx = new int[n]; float[] w = new float[n];
        for (int i = 0; i < n; i++) { float mg = (float) Math.hypot(fu[i], fv[i]); if (mg > 0.15f && conf[i] > 0.01f) { idx[m] = i; w[m] = Math.min(1f, conf[i] * 20f); m++; } }
        if (m < 12) return null;
        if (m > 256) { int step = (m + 255) / 256, k = 0; for (int j = 0; j < m; j += step) { idx[k] = idx[j]; w[k] = w[j]; k++; } m = k; }
        double[] best = null; double bc = Double.MAX_VALUE;
        if (lastT != null) { best = lastT; bc = cost(lastT, fu, fv, idx, w, m, fp, c); }   // the phone's movement changes smoothly
        int G = 160;
        for (int g = 0; g < G; g++) {   // Fibonacci points on the half-sphere tz ≥ 0
            double zz = (g + 0.5) / G, rr = Math.sqrt(1 - zz * zz), ph = g * 2.399963229728653;
            double[] T = {rr * Math.cos(ph), rr * Math.sin(ph), zz};
            double cst = cost(T, fu, fv, idx, w, m, fp, c); if (cst < bc) { bc = cst; best = T; }
        }
        for (double step = 0.06; step > 0.007; step *= 0.5) {   // local refinement
            boolean moved = true;
            for (int rep = 0; moved && rep < 4; rep++) { moved = false;
                for (int d = 0; d < 6; d++) {
                    double[] T = best.clone(); T[d / 2] += (d % 2 == 0 ? step : -step);
                    double l = Math.sqrt(T[0] * T[0] + T[1] * T[1] + T[2] * T[2]); for (int k = 0; k < 3; k++) T[k] /= l;
                    double cst = cost(T, fu, fv, idx, w, m, fp, c); if (cst < bc - 1e-12) { bc = cst; best = T; moved = true; }
                }
            }
        }
        lastT = best;
        return new float[] {(float) best[0], (float) best[1], (float) best[2]};
    }
    double[] lastT;

    static double cost(double[] T, float[] fu, float[] fv, int[] idx, float[] w, int m, float fp, float c) {
        int N = (int) (2 * c); double s = 0, cap = 0.36;   // cap: (0.6 px)²
        for (int j = 0; j < m; j++) { int i = idx[j];
            double px = (i % N) + 0.5 - c, py = (i / N) + 0.5 - c;
            double dx = T[2] * px - fp * T[0], dy = T[2] * py - fp * T[1], dl = Math.hypot(dx, dy);
            double res = dl < 1e-6 ? Math.hypot(fu[i], fv[i]) : (fu[i] * dy - fv[i] * dx) / dl;
            s += w[j] * Math.min(cap, res * res);
        }
        return s;
    }

    static void median3(float[] f) {
        int N = (int) Math.round(Math.sqrt(f.length)); float[] o = new float[f.length]; float[] w = new float[9];
        for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) { int c = 0;
            for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) { int yy = y + dy, xx = x + dx; if (yy >= 0 && xx >= 0 && yy < N && xx < N) w[c++] = f[yy * N + xx]; }
            Arrays.sort(w, 0, c); o[y * N + x] = w[c / 2]; }
        System.arraycopy(o, 0, f, 0, f.length);
    }

    /**
     * Graph segmentation of an N×N grid with edge weights eh (to the right) and ev (below): merge across the weakest edges
     * first while the edge is no stronger than either side's internal variation + k/size; then fold regions smaller than
     * minSize, and the weakest-bordered ones beyond maxRegions, into their neighbours. Labels: 0 = largest region.
     */
    static int[] graphSegment(float[] eh, float[] ev, int N, float k, int minSize, int maxRegions) {
        int n = N * N; int m = 0;
        long[] edges = new long[2 * n]; float[] wt = new float[2 * n];
        int[] ea = new int[2 * n], eb = new int[2 * n];
        for (int i = 0; i < n; i++) { int x = i % N, y = i / N;
            if (x < N - 1) { ea[m] = i; eb[m] = i + 1; wt[m] = eh[i]; m++; }
            if (y < N - 1) { ea[m] = i; eb[m] = i + N; wt[m] = ev[i]; m++; } }
        Integer[] ord = new Integer[m]; for (int e = 0; e < m; e++) ord[e] = e;
        final float[] W = wt; Arrays.sort(ord, (p, q) -> Float.compare(W[p], W[q]));
        int[] par = new int[n], size = new int[n]; float[] internal = new float[n];
        for (int i = 0; i < n; i++) { par[i] = i; size[i] = 1; }
        float kk = k * 1f;
        for (int e : ord) { int p = find(par, ea[e]), q = find(par, eb[e]); if (p == q) continue;
            float w = wt[e];
            if (w <= Math.min(internal[p] + kk / size[p], internal[q] + kk / size[q])) { int r = union(par, size, p, q); internal[r] = Math.max(w, Math.max(internal[p], internal[q])); } }
        for (int e : ord) { int p = find(par, ea[e]), q = find(par, eb[e]); if (p != q && (size[p] < minSize || size[q] < minSize)) union(par, size, p, q); }
        // too many regions: merge along the weakest remaining boundaries (mean weight)
        while (true) {
            int count = 0; for (int i = 0; i < n; i++) if (find(par, i) == i) count++;
            if (count <= maxRegions) break;
            java.util.HashMap<Long, float[]> bw = new java.util.HashMap<>();
            for (int e = 0; e < m; e++) { int p = find(par, ea[e]), q = find(par, eb[e]); if (p == q) continue;
                long key = Math.min(p, q) * (long) n + Math.max(p, q); float[] s = bw.computeIfAbsent(key, z -> new float[2]); s[0] += wt[e]; s[1]++; }
            long bestK = -1; float bestW = Float.MAX_VALUE;
            for (java.util.Map.Entry<Long, float[]> en : bw.entrySet()) { float w = en.getValue()[0] / en.getValue()[1]; if (w < bestW) { bestW = w; bestK = en.getKey(); } }
            if (bestK < 0) break;
            union(par, size, (int) (bestK / n), (int) (bestK % n));
        }
        // relabel by size, largest = 0
        int[] root = new int[n]; for (int i = 0; i < n; i++) root[i] = find(par, i);
        int[] cnt = new int[n]; for (int i = 0; i < n; i++) cnt[root[i]]++;
        Integer[] roots = Arrays.stream(root).distinct().boxed().toArray(Integer[]::new);
        Arrays.sort(roots, (p, q) -> cnt[q] - cnt[p]);
        int[] id = new int[n]; for (int j = 0; j < roots.length; j++) id[roots[j]] = j;
        int[] lab = new int[n]; for (int i = 0; i < n; i++) lab[i] = id[root[i]];
        return lab;
    }
    static int find(int[] par, int i) { while (par[i] != i) { par[i] = par[par[i]]; i = par[i]; } return i; }
    static int union(int[] par, int[] size, int p, int q) { if (size[p] < size[q]) { int t = p; p = q; q = t; } par[q] = p; size[p] += size[q]; return p; }
}
