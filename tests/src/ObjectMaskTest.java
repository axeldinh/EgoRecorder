package org.minibrain.egorecorder;

import java.util.Random;

/**
 * Choosing an object with a mask instead of the fixed reticle (ObjectMask).
 *
 * Scenes: a procedural 3-D object (as in SharedSightTest) of varying size, roughly centred (as when you point the phone
 * at it), over a plain or a cluttered background, in a 64×64 view.
 *  1. Choosing: the mask is what you paint, minus what you mark "not this", with holes filled.
 *  2. Following: the object slides across a cluttered background while turning 5° per view; the mask painted (with an
 *     imperfect outline) on the first view is followed for 40 views and compared with the true object on every one,
 *     against a mask simply left where it was painted.
 *  3. Recognition of unseen objects from 1 and 4 taught views: what the reticle sees (centre half of the view) vs the
 *     cut-out around the mask (the true mask, and an imperfectly painted one), plain and cluttered; and objects taught
 *     with a mask but asked about through the reticle.
 *
 * Measured (seed 1): following keeps a mean overlap of 0.52 (left in place: 0.31), ~3 ms per view on one core;
 * recognition, mean of the four columns: reticle 14.9%, painted mask 28.3%, true mask 39.9%; taught with a mask but asked
 * through the reticle 11.3% (so recognition must look through the mask too).
 *
 * Fails if: painting / "not this" / hole filling misbehave; the followed mask's mean overlap is below 0.45 or not clearly
 * better than leaving it in place; or a painted mask doesn't beat the reticle by 5 points.
 */
public final class ObjectMaskTest {
    static final int F = 64, V = 72;   // view side, views per object

    /** one scene: the object (view v of object o) at size sz, centre (cx, cy), over bg (null = plain) */
    static byte[] scene(int o, int v, int sz, float cx, float cy, byte[] bg, boolean[] truth) {
        SharedSightTest.Obj3 ob = obj(o);
        byte[] im = ob.render(2 * Math.PI * v / V, 0.15, sz);
        byte[] out = bg == null ? new byte[F * F] : bg.clone();
        int x0 = Math.round(cx - sz / 2f), y0 = Math.round(cy - sz / 2f);
        boolean[] fine = new boolean[F * F];
        for (int y = 0; y < sz; y++) for (int x = 0; x < sz; x++) { int X = x0 + x, Y = y0 + y; if (X < 0 || Y < 0 || X >= F || Y >= F) continue;
            if ((im[y * sz + x] & 0xFF) > 18) { out[Y * F + X] = im[y * sz + x]; fine[Y * F + X] = true; } }
        if (truth != null) { int s = F / ObjectMask.N;   // a cell is object when most of it is
            for (int y = 0; y < ObjectMask.N; y++) for (int x = 0; x < ObjectMask.N; x++) { int c = 0;
                for (int yy = 0; yy < s; yy++) for (int xx = 0; xx < s; xx++) if (fine[(y * s + yy) * F + x * s + xx]) c++;
                truth[y * ObjectMask.N + x] = c * 2 >= s * s; } }
        return out;
    }
    static final java.util.Map<Integer, SharedSightTest.Obj3> cache = new java.util.HashMap<>();
    static SharedSightTest.Obj3 obj(int o) { return cache.computeIfAbsent(o, k -> new SharedSightTest.Obj3(k < 20 ? k : 900_000 + k)); }
    static byte[] clutter(Random q) {   // SharedSightTest's clutter at 64 px
        int keep = SharedSightTest.N; SharedSightTest.N = F; byte[] b = SharedSightTest.clutter(q); SharedSightTest.N = keep; return b;
    }

    /**
     * How a person colours an object in with a finger, imperfectly: the true mask with its outline wobbling by a cell in
     * or out here and there (each outline cell spills out or falls short with probability wobble/2).
     */
    static boolean[] paint(boolean[] truth, Random q, float wobble) {
        int n = ObjectMask.N; boolean[] p = truth.clone();
        for (int y = 0; y < n; y++) for (int x = 0; x < n; x++) { int i = y * n + x;
            boolean edge = false; for (int d = 0; d < 4; d++) { int xx = x + (d == 0 ? -1 : d == 1 ? 1 : 0), yy = y + (d == 2 ? -1 : d == 3 ? 1 : 0);
                if (xx >= 0 && yy >= 0 && xx < n && yy < n && truth[yy * n + xx] != truth[i]) edge = true; }
            if (edge && q.nextFloat() < wobble / 2) p[i] = !truth[i]; }
        return p;
    }

    public static void main(String[] args) {
        long t0 = System.currentTimeMillis(); Random q = new Random(Long.getLong("seed", 1));
        boolean fail = false;

        // ---- 1. choosing: the mask is what was painted, minus what was marked "not this", without holes
        { int n = ObjectMask.N; boolean[] p = new boolean[n * n]; float[] g = new float[n * n];
          ObjectMask om = new ObjectMask(); ObjectMask.brush(p, 16, 16, 6); om.paint(p, g, true);
          int a0 = om.area(); boolean[] e = new boolean[n * n]; ObjectMask.brush(e, 22, 16, 2.5f); om.paint(e, g, false);
          boolean[] ring = new boolean[n * n]; ObjectMask.brush(ring, 5, 5, 4); boolean[] hole = new boolean[n * n]; ObjectMask.brush(hole, 5, 5, 1.5f);
          for (int i = 0; i < ring.length; i++) ring[i] &= !hole[i];
          ObjectMask om2 = new ObjectMask(); om2.paint(ring, g, true);
          boolean ok = a0 > 100 && om.area() < a0 - 5 && om2.mask()[5 * n + 5];
          System.out.printf("1. choosing: painted %d cells, %d after \"not this\"; a hole inside the paint is filled: %s%n", a0, om.area(), om2.mask()[5 * n + 5]);
          if (!ok) { System.out.println("FAIL: painting / \"not this\" / hole filling"); fail = true; } }

        // ---- 2. following while the object slides and turns over clutter (5° per view), from an imperfect painting
        double sumT = 0, sumStill = 0; int nT = 0, lostN = 0; long tt = 0;
        for (int run = 0; run < 12; run++) {
            Random r = new Random(100 + run); byte[] bg = clutter(r); int o = 20 + run % 10, sz = 26 + r.nextInt(12), v0 = r.nextInt(V);
            float cx = 32, cy = 32, vx = (r.nextFloat() - 0.5f) * 1.6f, vy = (r.nextFloat() - 0.5f) * 1.6f;
            boolean[] truth = new boolean[ObjectMask.N * ObjectMask.N];
            byte[] im = scene(o, v0, sz, cx, cy, bg, truth);
            ObjectMask om = new ObjectMask(); om.track(ObjectMask.grey(im, F)); om.paint(paint(truth, r, 0.5f), ObjectMask.grey(im, F));
            boolean[] still = om.mask().clone();
            for (int s = 1; s <= 40; s++) {
                cx += vx; cy += vy; if (cx < 22 || cx > 42) vx = -vx; if (cy < 22 || cy > 42) vy = -vy;
                im = scene(o, (v0 + s) % V, sz, cx, cy, bg, truth);
                long a = System.nanoTime(); om.track(ObjectMask.grey(im, F)); tt += System.nanoTime() - a;
                if (om.lost) lostN++;
                sumT += om.mask() == null ? 0 : ObjectMask.iou(om.mask(), truth); sumStill += ObjectMask.iou(still, truth); nT++;
            }
        }
        double trackIoU = sumT / nT;
        System.out.printf("2. following: mean overlap with the object over %d views %.2f (a mask left where it was painted: %.2f), refused steps %d, %.2f ms per view%n",
                nT, trackIoU, sumStill / nT, lostN, tt / 1e6 / nT);
        if (trackIoU < 0.45 || trackIoU < sumStill / nT + 0.15) { System.out.println("FAIL: the mask does not stay on the object"); fail = true; }

        // ---- 3. recognition: reticle vs cut-out
        SharedSightTest.makeSynthetic();
        int threads = Math.max(1, Runtime.getRuntime().availableProcessors());
        WorldBrain wb = new WorldBrain(0, 1, 6, threads); SharedSightTest.trainWorld(wb, Integer.getInteger("steps.world", 300), new Random(2));
        System.out.println("3. recognition of unseen objects, %        plain 1 | plain 4 | cluttered 1 | cluttered 4");
        double[] ret = recog(wb, 0), cut = recog(wb, 1), painted = recog(wb, 2); recog(wb, 3);
        if (painted[4] < ret[4] + 5) { System.out.println("FAIL: a painted mask recognises no better than the reticle"); fail = true; }
        System.out.printf(fail ? "FAILED (%.0f s)%n" : "OK (%.0f s)%n", (System.currentTimeMillis() - t0) / 1000.0);
        System.exit(fail ? 1 : 0);
    }

    /** how: 0 = reticle, 1 = cut-out around the true mask, 2 = around an imperfectly painted mask,
     *  3 = taught with painted masks but recognised through the reticle (no mask chosen at recognition time) */
    static double[] recog(WorldBrain wb, int how) {
        double[] r = new double[5]; int col = 0;
        for (boolean clut : new boolean[] {false, true}) for (int taught : new int[] {1, 4}) {
            int O = 10; float[][][] e = new float[O][V][]; Random q = new Random(5);
            for (int o = 0; o < O; o++) for (int v = 0; v < V; v++) {
                boolean[] truth = new boolean[ObjectMask.N * ObjectMask.N];
                byte[] im = scene(20 + o, v, 20 + q.nextInt(26), 32 + q.nextInt(9) - 4, 32 + q.nextInt(9) - 4, clut ? clutter(q) : null, truth);
                byte[] c; boolean taughtView = v % (V / taught) == 0;
                if (how == 0 || (how == 3 && !taughtView)) c = SharedSight.crop(im, F, F / 4f, F / 4f, F / 2f, SharedSightTest.MEM);
                else { boolean[] m = how == 1 ? truth : paint(truth, q, 0.5f);
                    c = ObjectMask.cutout(im, F, m, ObjectMask.box(m, 0.1f), SharedSightTest.MEM, null); }
                e[o][v] = SharedSight.embed(wb, c, SharedSightTest.MEM, null, false);
            }
            int ok = 0, all = 0, st = V / taught;
            for (int o = 0; o < O; o++) for (int v = 0; v < V; v++) { if (v % st == 0) continue;
                int best = -1; float bs = -9;
                for (int p = 0; p < O; p++) for (int t = 0; t < V; t += st) { float s = 0; for (int k = 0; k < e[o][v].length; k++) s += e[o][v][k] * e[p][t][k]; if (s > bs) { bs = s; best = p; } }
                if (best == o) ok++; all++; }
            r[col++] = 100.0 * ok / all;
        }
        r[4] = (r[0] + r[1] + r[2] + r[3]) / 4;
        System.out.printf("  %-36s %6.1f %6.1f %6.1f %6.1f   mean %.1f%n", new String[] {"reticle (before)", "cut-out, true mask", "cut-out, painted mask", "taught masked, asked by reticle"}[how], r[0], r[1], r[2], r[3], r[4]);
        return r;
    }
}
