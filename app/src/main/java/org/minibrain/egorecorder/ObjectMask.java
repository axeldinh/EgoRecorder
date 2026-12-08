package org.minibrain.egorecorder;

/**
 * The object you chose, as a mask that stays on it while you move (pure Java: phone and desktop).
 *
 * Choosing: you colour the thing in with your finger (or the mouse) on a 32×32 grid over the analysed square, and paint
 * "not this" over what spilled; holes inside are filled. (Snapping the paint to brightness edges was tried and dropped:
 * at this resolution, in grey, it moved the outline onto clutter as often as onto the object.)
 *
 * Following: every new view is matched cell by cell against a key view a few frames back (block matching, the same as
 * {@link ParallaxSeg}'s; tiny frame-to-frame shifts are measured badly and their errors add up), the mask is carried along
 * with that motion as a soft map (a yes/no mask would round away sub-cell shifts and never move), and its edge is pulled a
 * little towards where the motion and brightness change (a two-sided geodesic competition in a thin band around it,
 * after Bai &amp; Sapiro 2007: a thing moves as a whole). If the mask suddenly halves, doubles or empties (the object left
 * the view, or matching failed), the step is refused and {@link #lost} is set; the caller stops storing views until it
 * holds again, and the mask is dropped after {@link #maxLost} refusals in a row.
 *
 * Measured (tests/src/ObjectMaskTest.java, a thing sliding over clutter and turning 5° per view): mean overlap with the
 * object 0.52 over 40 views, against 0.31 for a mask left where it was painted; ~3 ms per view on one core.
 * Not thread-safe; use one instance per stream of views (lock it if painting comes from another thread).
 */
public final class ObjectMask {
    public static final int N = 32;
    /** path costs: base cost per step, brightness change, motion jump (pixels at N) */
    static float STEP = 0.03f, BRIGHT = 1f, MOTION = 1.5f;
    static boolean REFINE = true; static float PULL = 0.25f; static int KEY_EVERY = 8;

    private final ParallaxSeg match = new ParallaxSeg(N, 6);   // borrowed for its block matching only
    private float[] prev;              // last view, N×N brightness 0..1
    private boolean[] m;               // the mask, N×N; null = nothing chosen
    private boolean[] yes, no;         // what was painted as object / as "not this" on the view being chosen
    /** true when the last step could not follow the object (the mask was kept as it was) */
    public boolean lost;
    private int lostRun;
    /** how many views in a row may fail before the mask is dropped */
    public int maxLost = 20;

    /** the current mask (N×N, row-major) or null */
    public boolean[] mask() { return m; }
    public boolean active() { return m != null; }
    public int area() { return m == null ? 0 : count(m); }
    public void clear() { m = null; soft = null; keyG = null; yes = null; no = null; lost = false; lostRun = 0; }

    /** a grey side×side byte view shrunk to N×N brightness (0..1) */
    public static float[] grey(byte[] im, int side) {
        float[] o = new float[N * N];
        for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) {
            int y0 = y * side / N, y1 = Math.max(y0 + 1, (y + 1) * side / N), x0 = x * side / N, x1 = Math.max(x0 + 1, (x + 1) * side / N);
            float s = 0; for (int yy = y0; yy < y1; yy++) for (int xx = x0; xx < x1; xx++) s += im[yy * side + xx] & 0xFF;
            o[y * N + x] = s / ((y1 - y0) * (x1 - x0) * 255f);
        }
        return o;
    }

    /**
     * Add paint over the view g (N×N, from {@link #grey}): object=true paints the thing, false paints "not this".
     * The mask is recomputed from all the paint so far; paint is forgotten once the mask starts following.
     */
    public void paint(boolean[] painted, float[] g, boolean object) {
        int n = N * N;
        if (yes == null) { yes = new boolean[n]; no = new boolean[n]; if (m != null) System.arraycopy(m, 0, yes, 0, n); }
        for (int i = 0; i < n; i++) if (painted[i]) { if (object) { yes[i] = true; no[i] = false; } else { no[i] = true; yes[i] = false; } }
        prev = g;
        boolean[] o = new boolean[n]; for (int i = 0; i < n; i++) o[i] = yes[i] && !no[i];
        fillHoles(o);
        m = count(o) == 0 ? null : o; soft = null; keyG = null;
        lost = false; lostRun = 0;
    }
    public void paint(boolean[] painted, float[] g) { paint(painted, g, true); }

    /**
     * Follow the mask into a new view (N×N brightness, from {@link #grey}); call on every view, chosen or not, so the
     * previous view is always the one just before. Returns true when the mask is valid for this view.
     * The mask is carried as a soft map (0..1): views a moment apart differ by a fraction of a cell, which a yes/no mask
     * would round away every time and never move.
     */
    public boolean track(float[] g) {
        float[] old = prev; prev = g;
        if (m == null) return false;
        yes = null; no = null;   // following now: the paint belonged to an older view
        int n = N * N;
        if (old == null) { lost = false; return true; }
        if (soft == null) { soft = new float[n]; for (int i = 0; i < n; i++) soft[i] = m[i] ? 1 : 0; }
        if (keyG == null) { keyG = old; keySoft = soft; sinceKey = 0; }
        // match against a key view a few frames back: tiny per-frame shifts are measured badly and their errors add up
        float[] fu = new float[n], fv = new float[n], conf = new float[n];
        match.flow(g, keyG, 1, fu, fv, conf);
        ParallaxSeg.median3(fu); ParallaxSeg.median3(fv); match.fillBorder(fu); match.fillBorder(fv);
        // carry: new cell i was at i + (fu, fv) in the old view
        float[] moved = new float[n];
        for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) { int i = y * N + x; moved[i] = sampleF(keySoft, x + fu[i], y + fv[i]); }
        boolean[] next = new boolean[n]; for (int i = 0; i < n; i++) next[i] = moved[i] >= 0.5f;
        if (REFINE && count(next) >= 4) {   // pull the soft edge a little towards the motion edges
            boolean[] in = erode(next), out = dilate(next); for (int i = 0; i < n; i++) out[i] = !out[i];
            if (count(in) > 0) { boolean[] c = compete(in, out, g, fu, fv); for (int i = 0; i < n; i++) moved[i] = (1 - PULL) * moved[i] + PULL * (c[i] ? 1 : 0); }
            for (int i = 0; i < n; i++) next[i] = moved[i] >= 0.5f;
        }
        int a0 = count(m), a = count(next);
        boolean ok = a >= 4 && a <= 0.8f * n && a >= 0.5f * a0 && a <= 2f * a0;
        if (ok) {
            m = next; soft = moved; lost = false; lostRun = 0;
            double sh = 0; int k = 0; for (int i = 0; i < n; i++) if (next[i]) { sh += Math.hypot(fu[i], fv[i]); k++; }
            if (++sinceKey >= KEY_EVERY || sh / Math.max(1, k) > 0.6 * ParallaxSeg.R) { keyG = g; keySoft = moved; sinceKey = 0; }
            return true; }
        keyG = null;   // start a fresh key from this view
        lost = true; if (++lostRun > maxLost) clear();
        return false;
    }
    private float[] soft, keyG, keySoft; private int sinceKey;

    /**
     * Two-sided geodesic competition: every cell goes to the seed set it reaches by the cheaper path. A step costs
     * STEP + BRIGHT·|brightness change| (+ MOTION·|motion change| when motion is given). Cells reached by neither: background.
     */
    static boolean[] compete(boolean[] obj, boolean[] bg, float[] g, float[] fu, float[] fv) {
        int n = N * N; float[] d = new float[n]; byte[] lab = new byte[n];
        java.util.Arrays.fill(d, Float.MAX_VALUE);
        // brightness changes count relative to the view's typical change, so faint and contrasty views behave alike
        double tc = 0; int tn = 0;
        for (int i = 0; i < n; i++) { if (i % N < N - 1) { tc += Math.abs(g[i] - g[i + 1]); tn++; } if (i + N < n) { tc += Math.abs(g[i] - g[i + N]); tn++; } }
        float bscale = BRIGHT / (float) Math.max(0.004, tc / tn) * 0.05f;
        java.util.PriorityQueue<long[]> pq = new java.util.PriorityQueue<>((p, q) -> Long.compare(p[0], q[0]));
        for (int i = 0; i < n; i++) { if (obj[i]) { d[i] = 0; lab[i] = 1; pq.add(new long[] {0, i}); } else if (bg[i]) { d[i] = 0; lab[i] = 2; pq.add(new long[] {0, i}); } }
        boolean[] done = new boolean[n];
        while (!pq.isEmpty()) {
            long[] e = pq.poll(); int i = (int) e[1]; if (done[i]) continue; done[i] = true;
            int x = i % N, y = i / N;
            for (int k = 0; k < 4; k++) {
                int j = k == 0 ? (x > 0 ? i - 1 : -1) : k == 1 ? (x < N - 1 ? i + 1 : -1) : k == 2 ? (y > 0 ? i - N : -1) : (y < N - 1 ? i + N : -1);
                if (j < 0 || done[j]) continue;
                float c = STEP + bscale * Math.abs(g[i] - g[j]);
                if (fu != null) c += MOTION * (float) Math.hypot(fu[i] - fu[j], fv[i] - fv[j]);
                float nd = d[i] + c;
                if (nd < d[j]) { d[j] = nd; lab[j] = lab[i]; pq.add(new long[] {(long) (nd * 1e6), j}); }
            }
        }
        boolean[] o = new boolean[n]; for (int i = 0; i < n; i++) o[i] = lab[i] == 1; return o;
    }

    /**
     * Square around the mask, as fractions of the view: {x0, y0, side}, padded by pad (0.15 = 15%) and kept inside the view.
     * Null if there is no mask.
     */
    public float[] box(float pad) { return m == null ? null : box(m, pad); }
    public static float[] box(boolean[] m, float pad) {
        int x0 = N, y0 = N, x1 = -1, y1 = -1;
        for (int i = 0; i < m.length; i++) if (m[i]) { int x = i % N, y = i / N; x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
        if (x1 < 0) return null;
        float cx = (x0 + x1 + 1) * 0.5f / N, cy = (y0 + y1 + 1) * 0.5f / N, s = Math.max(x1 - x0 + 1, y1 - y0 + 1) / (float) N;
        s = Math.min(1f, Math.max(4f / N, s * (1 + 2 * pad)));
        float bx = Math.max(0, Math.min(1 - s, cx - s / 2)), by = Math.max(0, Math.min(1 - s, cy - s / 2));
        return new float[] {bx, by, s};
    }

    /**
     * What gets stored and described for a masked view: the square around the mask cut from the n×n view and resized to
     * out×out, with everything outside the mask (slightly widened) set to the object's own mean brightness, so the
     * background can't count. Also returns the mask at out×out in maskOut (may be null).
     */
    public static byte[] cutout(byte[] im, int n, boolean[] m, float[] box, int out, boolean[] maskOut) {
        float x0 = box[0] * n, y0 = box[1] * n, sz = box[2] * n;
        byte[] c = SharedSight.crop(im, n, x0, y0, sz, out);
        boolean[] mm = new boolean[out * out]; boolean[] wide = dilate(m);
        double s = 0; int k = 0;
        for (int y = 0; y < out; y++) for (int x = 0; x < out; x++) {
            float u = (box[0] + (x + 0.5f) / out * box[2]) * N - 0.5f, v = (box[1] + (y + 0.5f) / out * box[2]) * N - 0.5f;
            boolean in = sample(wide, u, v) >= 0.5f; mm[y * out + x] = in;
            if (in) { s += c[y * out + x] & 0xFF; k++; }
        }
        byte fill = (byte) (k == 0 ? 128 : Math.round(s / k));
        for (int i = 0; i < c.length; i++) if (!mm[i]) c[i] = fill;
        if (maskOut != null) System.arraycopy(mm, 0, maskOut, 0, mm.length);
        return c;
    }

    // ---------------------------------------------------------------- helpers
    static int count(boolean[] b) { int c = 0; for (boolean v : b) if (v) c++; return c; }
    /** bilinear value of a boolean N×N map at (u, v), 0 outside */
    static float sample(boolean[] m, float u, float v) {
        int iu = (int) Math.floor(u), iv = (int) Math.floor(v); float fu = u - iu, fv = v - iv;
        return at(m, iu, iv) * (1 - fu) * (1 - fv) + at(m, iu + 1, iv) * fu * (1 - fv) + at(m, iu, iv + 1) * (1 - fu) * fv + at(m, iu + 1, iv + 1) * fu * fv;
    }
    static float sampleF(float[] m, float u, float v) {
        int iu = (int) Math.floor(u), iv = (int) Math.floor(v); float fu = u - iu, fv = v - iv;
        return atF(m, iu, iv) * (1 - fu) * (1 - fv) + atF(m, iu + 1, iv) * fu * (1 - fv) + atF(m, iu, iv + 1) * (1 - fu) * fv + atF(m, iu + 1, iv + 1) * fu * fv;
    }
    static float atF(float[] m, int x, int y) { return x < 0 || y < 0 || x >= N || y >= N ? 0 : m[y * N + x]; }
    static float at(boolean[] m, int x, int y) { return x < 0 || y < 0 || x >= N || y >= N ? 0 : m[y * N + x] ? 1 : 0; }
    static boolean[] erode(boolean[] m) {
        boolean[] o = new boolean[m.length];
        for (int y = 1; y < N - 1; y++) for (int x = 1; x < N - 1; x++) { int i = y * N + x; o[i] = m[i] && m[i - 1] && m[i + 1] && m[i - N] && m[i + N]; }
        return o;
    }
    static boolean[] dilate(boolean[] m) {
        boolean[] o = m.clone();
        for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) if (m[y * N + x]) {
            if (x > 0) o[y * N + x - 1] = true; if (x < N - 1) o[y * N + x + 1] = true; if (y > 0) o[(y - 1) * N + x] = true; if (y < N - 1) o[(y + 1) * N + x] = true; }
        return o;
    }
    /** background cells not reachable from the border become mask (objects have no holes we care about) */
    static void fillHoles(boolean[] m) {
        int n = N * N; boolean[] out = new boolean[n]; int[] st = new int[n]; int sp = 0;
        for (int i = 0; i < n; i++) { int x = i % N, y = i / N; if ((x == 0 || y == 0 || x == N - 1 || y == N - 1) && !m[i]) { out[i] = true; st[sp++] = i; } }
        while (sp > 0) { int i = st[--sp], x = i % N, y = i / N;
            int[] nb = {x > 0 ? i - 1 : -1, x < N - 1 ? i + 1 : -1, y > 0 ? i - N : -1, y < N - 1 ? i + N : -1};
            for (int j : nb) if (j >= 0 && !m[j] && !out[j]) { out[j] = true; st[sp++] = j; } }
        for (int i = 0; i < n; i++) if (!out[i]) m[i] = true;
    }
    /** intersection over union of two masks */
    public static float iou(boolean[] a, boolean[] b) {
        int i = 0, u = 0; for (int k = 0; k < a.length; k++) { if (a[k] && b[k]) i++; if (a[k] || b[k]) u++; }
        return u == 0 ? 1 : i / (float) u;
    }
    /** a round brush of radius r (cells) painted at (x, y) into p */
    public static void brush(boolean[] p, float x, float y, float r) {
        for (int yy = (int) Math.floor(y - r); yy <= Math.ceil(y + r); yy++) for (int xx = (int) Math.floor(x - r); xx <= Math.ceil(x + r); xx++) {
            if (xx < 0 || yy < 0 || xx >= N || yy >= N) continue;
            float dx = xx + 0.5f - x, dy = yy + 0.5f - y; if (dx * dx + dy * dy <= r * r) p[yy * N + xx] = true; }
    }
}
