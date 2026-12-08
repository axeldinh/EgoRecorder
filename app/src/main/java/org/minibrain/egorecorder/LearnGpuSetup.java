package org.minibrain.egorecorder;

import java.util.Locale;
import java.util.Random;

/** Learn screen's GPU set-up helpers: time the kernel sets and batch sizes on this phone, profile a step, self-test the GPU gradients. */
final class LearnGpuSetup {
    private LearnGpuSetup() { }

    /** Times each batch size worth trying with the chosen kernels; keeps a bigger one only if it learns ≥15% more views/s. */
    static int chooseBatch(Brain br, int kind) {
        int[] opts = Brain.batchOptions(br.resIdx, br.widthIdx); int best = opts[0]; double bestV = 0; int t0 = br.t;
        for (int B : opts) {
            GpuApi g = null; double v = 0;
            try {
                g = new AndroidGpu(); GpuBrain gb = new GpuBrain(br, g, B, kind);
                int n = br.K * br.S * br.S; float[][] xs = new float[B][n], ys = new float[B][n], as = new float[B][Brain.A];
                gb.train(xs, as, ys); g.finish();
                long s0 = System.nanoTime(); int steps = 0;
                while (steps < 2 || (steps < 20 && System.nanoTime() - s0 < 1_500_000_000L)) { gb.train(xs, as, ys); g.finish(); steps++; }
                v = steps * B / ((System.nanoTime() - s0) / 1e9);
            } catch (Throwable e) { v = 0; }
            finally { if (g != null) try { g.release(); } catch (Throwable ignored) { } br.t = t0; }
            if (bestV == 0 && B == opts[0]) bestV = v;
            else if (v >= 1.15 * bestV) { best = B; bestV = v; }
        }
        return best;
    }

    /** Result of timing the three GPU kernel sets: views learned per second (0 = failed, with the reason). */
    static final class Bench { double[] sps = new double[3]; String[] err = new String[3]; int best = -1; }

    /** Times every GPU kernel set on this brain (on GPU copies; the brain itself is untouched). */
    static Bench bench(Brain br, int B) {
        Bench r = new Bench(); int t0 = br.t; double bestS = 0;
        for (int k = 0; k < 3; k++) {
            GpuApi g = null;
            try {
                g = new AndroidGpu(); GpuBrain gb = new GpuBrain(br, g, B, k);
                int n = br.K * br.S * br.S; Random rr = new Random(1);
                float[][] xs = new float[B][n], ys = new float[B][n], as = new float[B][Brain.A];
                for (int b = 0; b < B; b++) for (int q = 0; q < n; q++) { xs[b][q] = rr.nextFloat(); ys[b][q] = rr.nextFloat(); }
                gb.train(xs, as, ys); g.finish();
                long s0 = System.nanoTime(); int steps = 0;
                while (steps < 2 || (steps < 20 && System.nanoTime() - s0 < 1_500_000_000L)) { gb.train(xs, as, ys); g.finish(); steps++; }
                r.sps[k] = steps * B / ((System.nanoTime() - s0) / 1e9);
                if (r.sps[k] > bestS) { bestS = r.sps[k]; r.best = k; }
            } catch (Throwable e) { r.sps[k] = 0; r.err[k] = e.getMessage() == null ? e.getClass().getSimpleName() : e.getMessage(); }
            finally { if (g != null) try { g.release(); } catch (Throwable ignored) { } br.t = t0; }
        }
        if (r.best < 0 && r.err[1] == null) r.err[1] = "no kernel set ran";
        return r;
    }

    /** Where one learning step's GPU time goes, kernel by kernel. */
    static String profile(Brain br, int B, int kind) {
        GpuApi g = null; int t0 = br.t;
        try {
            g = new AndroidGpu(); ProfGpu pg = new ProfGpu(g); GpuBrain gb = new GpuBrain(br, pg, B, kind);
            int n = br.K * br.S * br.S; Random rr = new Random(1);
            float[][] xs = new float[B][n], ys = new float[B][n], as = new float[B][Brain.A];
            for (int b = 0; b < B; b++) for (int q = 0; q < n; q++) { xs[b][q] = rr.nextFloat(); ys[b][q] = rr.nextFloat(); }
            gb.train(xs, as, ys); pg.reset();
            for (int s = 0; s < 3; s++) gb.train(xs, as, ys);
            return pg.report(3, 8);
        } catch (Throwable e) { return "profile failed: " + e.getMessage(); }
        finally { if (g != null) try { g.release(); } catch (Throwable ignored) { } br.t = t0; }
    }

    /** Compares the GPU gradients with the verified CPU engine on a random batch; returns null if they agree. */
    static String gpuSelfTest(Brain b, GpuBrain g, int B) {
        Random r = new Random(5); int n = b.K * b.S * b.S;
        float[][] xs = new float[B][n], ys = new float[B][n], as = new float[B][Brain.A];
        for (int i = 0; i < B; i++) { for (int k = 0; k < n; k++) { xs[i][k] = r.nextFloat(); ys[i][k] = r.nextFloat(); } for (int k = 0; k < Brain.A; k++) as[i][k] = (float) r.nextGaussian() * 0.3f; }
        float[] gc = new float[b.P.length];
        for (int i = 0; i < B; i++) { Brain.Pass p = b.new Pass(xs[i], as[i]); p.forward(); p.backward(ys[i], gc); }
        float[] gg = g.gradients(xs, as, ys);
        double num = 0, den = 0; for (int k = 0; k < gc.length; k++) { double d = gc[k] - gg[k]; num += d * d; den += (double) gc[k] * gc[k]; }
        double rel = Math.sqrt(num / Math.max(den, 1e-30));
        return rel < 1e-3 ? null : String.format(Locale.US, "self-test mismatch %.1e", rel);
    }

    /** Views per second with the GPU and the processor learning together (GpuBrain.trainShared), the processor taking bc views
     *  per step beside the GPU's B. The brain is put back as it was. */
    static double benchShared(Brain br, int B, int kind, int bc) {
        GpuApi g = null; int t0 = br.t; float[] P0 = br.P.clone(), m0 = br.m.clone(), v0 = br.v.clone();
        try {
            g = new AndroidGpu(); GpuBrain gb = new GpuBrain(br, g, B, kind);
            int n = br.K * br.S * br.S; Random rr = new Random(2);
            float[][] xs = new float[B][n], ys = new float[B][n], as = new float[B][Brain.A], cx = new float[bc][n], cy = new float[bc][n], ca = new float[bc][Brain.A];
            for (int b = 0; b < B; b++) for (int q = 0; q < n; q++) { xs[b][q] = rr.nextFloat(); ys[b][q] = rr.nextFloat(); }
            for (int b = 0; b < bc; b++) for (int q = 0; q < n; q++) { cx[b][q] = rr.nextFloat(); cy[b][q] = rr.nextFloat(); }
            java.util.function.Function<float[], float[]> cpu = gg -> new float[]{br.gradSum(cx, ca, cy, gg), bc};
            gb.trainShared(xs, as, ys, cpu);   // warm-up
            long s0 = System.nanoTime(); int steps = 0;
            while (steps < 2 || (steps < 20 && System.nanoTime() - s0 < 1_500_000_000L)) { gb.trainShared(xs, as, ys, cpu); steps++; }
            return steps * (double) (B + bc) / ((System.nanoTime() - s0) / 1e9);
        } catch (Throwable e) { return 0; }
        finally {
            if (g != null) try { g.release(); } catch (Throwable ignored) { }
            br.t = t0; System.arraycopy(P0, 0, br.P, 0, P0.length); System.arraycopy(m0, 0, br.m, 0, m0.length); System.arraycopy(v0, 0, br.v, 0, v0.length);
        }
    }
}
