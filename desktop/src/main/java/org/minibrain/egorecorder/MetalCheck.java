package org.minibrain.egorecorder;

import java.util.Random;

/** Build check on a Mac: the Metal engine must reproduce the processor engine's gradients, predictions and a learning step. */
public final class MetalCheck {
    public static void main(String[] args) {
        System.out.println("Metal: " + MetalBrain.WHY + " · native conv: " + NativeConv.STATUS);
        if (!MetalBrain.OK) { System.out.println("no Metal here: skipped"); System.exit(args.length > 0 && args[0].equals("--require") ? 1 : 0); }
        int[][] cfg = {{0, 0}, {1, 1}, {2, 2}, {3, 0}, {1, 4}};
        boolean ok = true;
        for (int[] c : cfg) {
            Brain cpu = new Brain(c[0], c[1], 7, 2), mb = new Brain(c[0], c[1], 7, 2); int n = cpu.cin.ci * cpu.S * cpu.S, B = 2;
            Random r = new Random(3); for (int k = 0; k < cpu.P.length; k++) { cpu.P[k] += (float) r.nextGaussian() * 0.02f; mb.P[k] = cpu.P[k]; }
            float[][] xs = new float[B][n], ys = new float[B][n], as = new float[B][Brain.A];
            for (int b = 0; b < B; b++) { for (int k = 0; k < n; k++) { xs[b][k] = r.nextFloat(); ys[b][k] = r.nextFloat(); } for (int k = 0; k < Brain.A; k++) as[b][k] = (float) r.nextGaussian(); }
            MetalBrain m = new MetalBrain(mb, B);
            float[] gc = new float[cpu.P.length]; for (int b = 0; b < B; b++) { Brain.Pass p = cpu.new Pass(xs[b], as[b]); p.forward(); p.backward(ys[b], gc); }
            float[] gg = m.gradients(xs, as, ys);
            double num = 0, den = 0; for (int k = 0; k < gc.length; k++) { double d = gc[k] - gg[k]; num += d * d; den += (double) gc[k] * gc[k]; }
            if (Math.sqrt(num / den) >= 1e-3) {   // where does it differ? per layer: weights, bias; then movement modulation
                java.util.List<Brain.Conv> cs = cpu.convs();
                for (int q = 0; q < cs.size(); q++) { Brain.Conv cv = cs.get(q);
                    System.out.printf("    conv %d (ci %d co %d st %d): weights %.1e  bias %.1e%n", q, cv.ci, cv.co, cv.st, rel(gc, gg, cv.off, cv.co * cv.ci * 9), rel(gc, gg, cv.bOff, cv.co)); }
                System.out.printf("    FiLM G %.1e Gb %.1e B %.1e Bb %.1e%n", rel(gc, gg, cpu.offG, cpu.C2 * Brain.A), rel(gc, gg, cpu.offGb, cpu.C2), rel(gc, gg, cpu.offB, cpu.C2 * Brain.A), rel(gc, gg, cpu.offBb, cpu.C2));
                Brain.Conv c0 = cs.get(0); System.out.printf("    first weights cpu %s%n    first weights metal %s%n", java.util.Arrays.toString(java.util.Arrays.copyOfRange(gc, c0.off, c0.off + 6)), java.util.Arrays.toString(java.util.Arrays.copyOfRange(gg, c0.off, c0.off + 6)));
            }
            float[] pc = cpu.predict(xs[1], as[1]), pg = m.predict(xs[1], as[1]); double pd = 0; for (int k = 0; k < pc.length; k++) pd = Math.max(pd, Math.abs(pc[k] - pg[k]));
            // one Adam step each, then compare parameters
            cpu.train(xs, as, ys); m.train(xs, as, ys); m.syncAll();
            double sd = 0; for (int k = 0; k < cpu.P.length; k++) sd += Math.abs(cpu.P[k] - mb.P[k]); sd /= cpu.P.length;   // mean: Adam's first step is ±lr where a gradient is ~0
            double rel = Math.sqrt(num / den); boolean good = rel < 1e-3 && pd < 1e-3 && sd < 1e-4; ok &= good;
            System.out.printf("%s %-6s: gradient rel. error %.1e, prediction diff %.1e, after one step (mean) %.1e %s%n", Brain.RES_NAMES[c[0]], Brain.WIDTH_NAMES[c[1]], rel, pd, sd, good ? "OK" : "MISMATCH");
            // speed
            int Bt = Brain.batchFor(c[0], c[1]); MetalBrain ms = new MetalBrain(mb, Bt);
            float[][] X = new float[Bt][n], Y = new float[Bt][n], Aa = new float[Bt][Brain.A];
            for (int s = 0; s < 3; s++) ms.train(X, Aa, Y);
            long t0 = System.nanoTime(); int steps = 20; for (int s = 0; s < steps; s++) ms.train(X, Aa, Y);
            double sec = (System.nanoTime() - t0) / 1e9;
            long t1 = System.nanoTime(); cpu.train(X, Aa, Y); double cs = (System.nanoTime() - t1) / 1e9;
            System.out.printf("    speed: Metal %.0f views/s, processor %.0f views/s%n", steps * Bt / sec, Bt / cs);
            ms.close(); m.close(); cpu.shutdown(); mb.shutdown();
        }
        System.exit(ok ? 0 : 1);
    }
    static double rel(float[] a, float[] b, int off, int len) { double n = 0, d = 0; for (int k = off; k < off + len; k++) { double e = a[k] - b[k]; n += e * e; d += (double) a[k] * a[k]; } return Math.sqrt(n / Math.max(d, 1e-30)); }
}
