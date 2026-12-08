package org.minibrain.egorecorder;

import java.util.Arrays;
import java.util.Random;

/**
 * The GPU + processor step splits a batch: each side sums the gradient of its share, the sums are added, and Adam steps
 * once over all views. Checks on the processor that this equals one ordinary step on the whole batch (same maths as
 * GpuBrain.trainShared: gradient sums added, Adam with 1/views).
 */
public final class SharedStepTest {
    public static void main(String[] args) {
        boolean ok = true;
        for (int res = 0; res <= 1; res++) {
            Brain a = new Brain(res, 1, 7, 3), b = new Brain(res, 1, 7, 2);
            int n = a.K * a.S * a.S, B = 6, Bg = 4; Random r = new Random(3 + res);
            float[][] xs = new float[B][n], ys = new float[B][n], as = new float[B][Brain.A];
            for (int i = 0; i < B; i++) { for (int k = 0; k < n; k++) { xs[i][k] = r.nextFloat(); ys[i][k] = r.nextFloat(); } for (int k = 0; k < Brain.A; k++) as[i][k] = (float) r.nextGaussian() * 0.3f; }
            double worst = 0;
            for (int step = 0; step < 5; step++) {
                float la = a.train(xs, as, ys);
                // split: "GPU" share = first Bg views, "processor" share = the rest
                float[] g1 = new float[b.P.length], g2 = new float[b.P.length];
                float l1 = b.gradSum(Arrays.copyOf(xs, Bg), Arrays.copyOf(as, Bg), Arrays.copyOf(ys, Bg), g1);
                float l2 = b.gradSum(Arrays.copyOfRange(xs, Bg, B), Arrays.copyOfRange(as, Bg, B), Arrays.copyOfRange(ys, Bg, B), g2);
                for (int k = 0; k < g1.length; k++) g1[k] += g2[k];
                b.t++;
                float c1 = 1 - (float) Math.pow(0.9, b.t), c2 = 1 - (float) Math.pow(0.999, b.t);
                for (int k = 0; k < b.P.length; k++) {   // the ADAM shader's maths, with f[3] = 1/views
                    float g = g1[k] * (1f / B);
                    b.m[k] = 0.9f * b.m[k] + 0.1f * g; b.v[k] = 0.999f * b.v[k] + 0.001f * g * g;
                    b.P[k] -= b.lr * (b.m[k] / c1) / ((float) Math.sqrt(b.v[k] / c2) + 1e-8f);
                }
                float lb = (l1 + l2) / B;
                ok &= check(Brain.RES_NAMES[res] + " step " + step + ": loss " + la + " vs split " + lb, Math.abs(la - lb) < 1e-5 * Math.max(1, Math.abs(la)));
                double num = 0, den = 0; for (int k = 0; k < a.P.length; k++) { double d = a.P[k] - b.P[k]; num += d * d; den += (double) a.P[k] * a.P[k]; }
                worst = Math.max(worst, Math.sqrt(num / den));
            }
            ok &= check(Brain.RES_NAMES[res] + ": parameters after 5 steps agree (relative difference " + String.format("%.1e", worst) + ")", worst < 2e-4);   // float sums in another order; Adam magnifies tiny gradients
            a.shutdown(); b.shutdown();
        }
        if (!ok) System.exit(1);
        System.out.println("SharedStepTest ok");
    }
    static boolean check(String what, boolean c) { System.out.println((c ? "  ok   " : "  FAIL ") + what); return c; }
}
