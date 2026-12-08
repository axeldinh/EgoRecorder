package org.minibrain.egorecorder;

import java.util.Random;

/** Build check: the desktop GPU engine must reproduce the CPU engine's gradients and predictions. Exit code 1 if not. */
public final class DesktopGpuCheck {
    public static void main(String[] args) {
        DesktopGpu.init();
        if (!DesktopGpu.available()) { System.out.println("no GPU: " + DesktopGpu.why()); System.exit(2); }
        System.out.println("native conv: " + NativeConv.STATUS);
        int[][] cfg = {{0, 0}, {1, 1}, {2, 2}, {3, 0}, {1, 4}};
        boolean ok = true;
        for (int[] c : cfg) for (int kind = 0; kind < 3; kind++) {
            Brain cpu = new Brain(c[0], c[1], 7, 2), gb = new Brain(c[0], c[1], 7, 2); int n = cpu.K * cpu.S * cpu.S, B = 2;
            Random r = new Random(3); for (int k = 0; k < cpu.P.length; k++) { cpu.P[k] += (float) r.nextGaussian() * 0.02f; gb.P[k] = cpu.P[k]; }
            float[][] xs = new float[B][n], ys = new float[B][n], as = new float[B][Brain.A];
            for (int b = 0; b < B; b++) { for (int k = 0; k < n; k++) { xs[b][k] = r.nextFloat(); ys[b][k] = r.nextFloat(); } for (int k = 0; k < Brain.A; k++) as[b][k] = (float) r.nextGaussian(); }
            DesktopGpu gpu = new DesktopGpu(); GpuBrain g = new GpuBrain(gb, gpu, B, kind);
            float[] gc = new float[cpu.P.length]; for (int b = 0; b < B; b++) { Brain.Pass p = cpu.new Pass(xs[b], as[b]); p.forward(); p.backward(ys[b], gc); }
            float[] gg = g.gradients(xs, as, ys);
            double num = 0, den = 0; for (int k = 0; k < gc.length; k++) { double d = gc[k] - gg[k]; num += d * d; den += (double) gc[k] * gc[k]; }
            float[] pc = cpu.predict(xs[1], as[1]), pg = g.predict(xs[1], as[1]); double pd = 0; for (int k = 0; k < pc.length; k++) pd = Math.max(pd, Math.abs(pc[k] - pg[k]));
            double rel = Math.sqrt(num / den); boolean good = rel < 1e-3 && pd < 1e-3; ok &= good;
            System.out.printf("%s %-6s %s: gradient rel. error %.1e, prediction diff %.1e %s  [%s]%n", Brain.RES_NAMES[c[0]], Brain.WIDTH_NAMES[c[1]], String.format("%-7s", GpuBrain.KIND_NAMES[kind]), rel, pd, good ? "OK" : "MISMATCH", gpu.renderer());
            gpu.release(); cpu.shutdown(); gb.shutdown();
        }
        System.exit(ok ? 0 : 1);
    }
}
