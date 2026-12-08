package org.minibrain.egorecorder;

import java.util.Random;

/**
 * JEPA-style learning for the Learn brain (Brain.setLatent), against learning from pixels as before.
 *
 * 1. Gradients: the hand-written backward pass is checked against finite differences, for the hybrid loss
 *    (pixel + w·latent) and for pure JEPA (encoder and core: latent loss only; decoder: pixel loss only).
 * 2. Benchmark on SharedSightTest's turning objects: a Learn brain is trained the same number of steps with
 *    pixels / hybrid / JEPA, then lent to Objects to recognise unseen objects; plus its pixel error on held-out moments
 *    (against copying the view) and its time per step. -Dsteps.learn, -Dsteps.world, -Dseed, -Dlatent.w.
 *
 * Fails if a gradient is wrong, if JEPA learning blows up, or if its encoder collapses (all views described alike).
 */
public final class LatentTest {
    static int bad = 0;

    static float[] rnd(Random r, int n) { float[] a = new float[n]; for (int k = 0; k < n; k++) a[k] = r.nextFloat(); return a; }

    /** compares analytic and numerical gradients on the parameters [from, to) with the largest analytic gradients */
    static void check(String name, Brain b, float[] g, int from, int to, java.util.function.DoubleSupplier f) {
        Integer[] idx = new Integer[to - from]; for (int k = 0; k < idx.length; k++) idx[k] = from + k;
        java.util.Arrays.sort(idx, (p, q) -> Float.compare(Math.abs(g[q]), Math.abs(g[p])));
        int n = Math.min(12, idx.length), ok = 0; double worst = 0;
        for (int i = 0; i < n; i++) {
            int k = idx[i]; float p0 = b.P[k], h = Math.max(1e-3f, Math.abs(p0) * 1e-2f);
            b.P[k] = p0 + h; double lp = f.getAsDouble(); b.P[k] = p0 - h; double lm = f.getAsDouble(); b.P[k] = p0;
            double num = (lp - lm) / (2 * h), rel = Math.abs(num - g[k]) / Math.max(1e-7, Math.abs(num) + Math.abs(g[k]));
            worst = Math.max(worst, rel); if (rel < 0.05) ok++;
        }
        boolean pass = ok >= n - 1;   // float finite differences: one unlucky kink at a relu allowed
        System.out.printf("  %-44s %2d/%d agree (worst rel. diff %.3f)%s%n", name, ok, n, worst, pass ? "" : "  FAIL");
        if (!pass) bad++;
    }

    static void gradients() {
        Random r = new Random(4);
        Brain b = new Brain(0, 0, 9, 1);
        // train a few steps so relus aren't all at their initial state and the target differs from the online encoder
        b.setLatent(1f, false);
        for (int s = 0; s < 20; s++) { float[][] xs = {rnd(r, Colour.K * b.S * b.S)}, as = {rnd(r, Brain.A)}, ys = {rnd(r, Colour.K * b.S * b.S)}; b.train(xs, as, ys); }
        float[] x = rnd(r, Colour.K * b.S * b.S), a = rnd(r, Brain.A), y = rnd(r, Colour.K * b.S * b.S);
        int decFrom = b.up[b.L].off;   // up path and last conv come after cb2
        System.out.println("1. gradients (finite differences)");
        final float w = 0.7f; b.setLatent(w, false);
        float[] g = b.gradOf(x, a, y);
        java.util.function.DoubleSupplier hybrid = () -> b.pixelLossOf(x, a, y) + w * b.latentLossOf(x, a, y);
        check("hybrid: encoder", b, g, 0, b.encEnd, hybrid);
        check("hybrid: core (movement + 2 convs)", b, g, b.encEnd, decFrom, hybrid);
        check("hybrid: decoder", b, g, decFrom, b.P.length, hybrid);
        b.setLatent(w, true);
        float[] gj = b.gradOf(x, a, y);
        java.util.function.DoubleSupplier lat = () -> w * b.latentLossOf(x, a, y), pix = () -> b.pixelLossOf(x, a, y);
        check("JEPA: encoder ← latent loss only", b, gj, 0, b.encEnd, lat);
        check("JEPA: core ← latent loss only", b, gj, b.encEnd, decFrom, lat);
        check("JEPA: decoder ← pixel loss only", b, gj, decFrom, b.P.length, pix);
        b.shutdown();
    }

    /** spread of the encoder's description across views (0 = collapsed: every view described alike) */
    static double spread(Brain b) {
        Random q = new Random(11); int n = 60; float[][] d = new float[n][];
        SharedSight sh = SharedSight.of(b);
        for (int i = 0; i < n; i++) d[i] = sh.rawDescribe(SharedSight.crop(SharedSightTest.objs[q.nextInt(SharedSightTest.objs.length)][q.nextInt(SharedSightTest.V)], SharedSightTest.N, 0, 0, SharedSightTest.N, SharedSightTest.MEM), SharedSightTest.MEM);
        double tot = 0, nrm = 1e-9; int C = d[0].length;
        for (int c = 0; c < C; c++) { double m = 0; for (float[] v : d) m += v[c]; m /= n; for (float[] v : d) { tot += (v[c] - m) * (v[c] - m); nrm += v[c] * v[c]; } }
        return Math.sqrt(tot / nrm);
    }
    /** held-out pixel error ×1000 of the brain, and of copying the view */
    static double[] heldOut(Brain b) {
        Random q = new Random(21); double e = 0, c = 0; int n = 120, S = b.S;
        for (int i = 0; i < n; i++) {
            int o = SharedSightTest.nTrain + q.nextInt(SharedSightTest.objs.length - SharedSightTest.nTrain), v = q.nextInt(SharedSightTest.V), d = q.nextInt(7) - 3;
            int N = SharedSightTest.N;
            float[] x = SharedSightTest.colour(SharedSightTest.f(SharedSight.crop(SharedSightTest.objs[o][v], N, 0, 0, N, S)));
            float[] y = SharedSightTest.colour(SharedSightTest.f(SharedSight.crop(SharedSightTest.objs[o][(v + d + SharedSightTest.V) % SharedSightTest.V], N, 0, 0, N, S)));
            float[] a = new float[Brain.A]; a[1] = d / 3f;
            e += b.pixelLossOf(x, a, y); for (int k = 0; k < x.length; k++) c += (x[k] - y[k]) * (x[k] - y[k]) / x.length;
        }
        return new double[]{1000 * e / n, 1000 * c / n};
    }

    public static void main(String[] args) {
        gradients();
        String coil = System.getProperty("coil");   // same data option as SharedSightTest
        if (coil != null) { try { SharedSightTest.loadCoil(coil); } catch (Exception e) { throw new RuntimeException(e); } } else SharedSightTest.makeSynthetic();
        int sl = Integer.getInteger("steps.learn", 400), sw = Integer.getInteger("steps.world", 300);
        long seed = Long.getLong("seed", 1); float lw = Float.parseFloat(System.getProperty("latent.w", "0.05"));
        int threads = Math.max(1, Runtime.getRuntime().availableProcessors());
        System.out.println("2. benchmark: " + (System.getProperty("coil") != null ? "COIL-100" : "synthetic turning objects") + ", " + sl + " Learn steps, conv engine: " + NativeConv.STATUS);
        WorldBrain wb = new WorldBrain(0, 1, 5 + seed, threads); SharedSightTest.trainWorld(wb, sw, new Random(seed));
        System.out.println("recognition of unseen objects, %     plain 1 view | plain 4 | cluttered 1 | cluttered 4");
        SharedSightTest.row("Objects alone", wb, null);
        String[] names = {"pixels (as before)", "hybrid (pixels + " + lw + "·latent)", "JEPA (latent; decoder detached)"};
        for (int mode = 0; mode < 3; mode++) {
            Brain lb = new Brain(0, 1, 2 + seed, threads);
            if (mode == 1) lb.setLatent(lw, false); else if (mode == 2) lb.setLatent(1f, true);
            long t0 = System.nanoTime(); SharedSightTest.trainLearn(lb, sl, new Random(seed + 1)); double ms = (System.nanoTime() - t0) / 1e6 / sl;
            double[] r = SharedSightTest.row("+ Learn brain, " + names[mode], wb, SharedSightTest.lend(lb));
            double[] h = heldOut(lb); double sp = spread(lb);
            System.out.printf("      pixel error ×1000 %.2f (copy %.2f), latent loss %.3f, spread %.3f, %.1f ms/step%n", h[0], h[1], lb.latentLoss(), sp, ms);
            if (!lb.finite()) { System.out.println("FAIL: " + names[mode] + " blew up"); bad++; }
            if (mode == 2 && sp < 0.02) { System.out.println("FAIL: JEPA encoder collapsed"); bad++; }
            lb.shutdown();
        }
        if (bad > 0) { System.out.println("FAILED (" + bad + ")"); System.exit(1); }
        System.out.println("OK"); System.exit(0);
    }
}
