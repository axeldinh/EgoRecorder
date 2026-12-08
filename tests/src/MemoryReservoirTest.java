package org.minibrain.egorecorder;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.util.Random;

/**
 * Long-term memory (Reservoir) against forgetting. A brain learns from a live stream that only keeps the last few
 * hundred views, as the app does: first in world A, then twice as long in a different-looking world B. Afterwards its error on
 * world A is measured, with and without replaying a share of each batch from long-term memory.
 * Also checks the reservoir's bookkeeping and that it survives a save and load.
 * Args: [steps in world A (world B gets twice as many)]
 */
public final class MemoryReservoirTest {
    public static void main(String[] args) {
        int steps = args.length > 0 ? Integer.parseInt(args[0]) : 500;
        boolean ok = bookkeeping();
        double[] without = run(false, steps), with = run(true, steps);
        double fWithout = without[1] - without[0], fWith = with[1] - with[0];   // how much worse at A it got while learning B
        System.out.printf("error on world A: after A %.5f / %.5f, after B %.5f / %.5f (without / with long-term memory): forgetting %.5f vs %.5f (%+.0f%%); error on world B %.5f / %.5f%n",
            without[0], with[0], without[1], with[1], fWithout, fWith, 100 * (fWith / fWithout - 1), without[2], with[2]);
        boolean less = fWith < 0.75 * fWithout && with[1] < without[1], bOk = with[2] < without[2] * 1.15;
        ok &= less && bOk;
        System.out.println("MemoryReservoirTest: " + (ok ? "OK" : "FAILED") + (less ? "" : " (forgets as much)") + (bOk ? "" : " (world B learned notably worse)"));
        System.exit(ok ? 0 : 1);
    }

    static byte[] bytes(float[] v, int S) {   // K×S×S floats → stored view (Y full, colour planes at half detail)
        int n = S * S, h = S / 2; byte[] b = new byte[Colour.bytes(S)];
        for (int k = 0; k < n; k++) b[k] = (byte) Math.round(Math.max(0, Math.min(1, v[k])) * 255);
        for (int c = 0; c < 2; c++) for (int y = 0; y < h; y++) for (int x = 0; x < h; x++) b[n + c * h * h + y * h + x] = (byte) Math.round(Math.max(0, Math.min(1, v[(c + 1) * n + 2 * y * S + 2 * x])) * 255);
        return b;
    }

    static boolean bookkeeping() {
        boolean ok = true; int S = 8, nb = Colour.bytes(S);
        Reservoir r = new Reservoir(100, nb, 1); float[] a = new float[Brain.A];
        for (int t = 0; t < 10000; t++) { byte[] x = new byte[nb]; x[0] = (byte) (t & 0x7F); a[0] = t; r.offer(x, a, x); }
        ok &= r.size() == 100 && r.seen() == 10000;
        // evenly spread over the whole stream (mean index ≈ 5000 ± 290), not just the recent moments
        double mean = 0; for (int k = 0; k < r.size(); k++) mean += r.as[k][0]; mean /= r.size();
        ok &= mean > 4000 && mean < 6000;
        ok &= r.share(8) == 2 && new Reservoir(100, nb, 1).share(8) == 0;
        try {
            ByteArrayOutputStream bo = new ByteArrayOutputStream(); r.save(new DataOutputStream(bo));
            Reservoir q = new Reservoir(100, nb, 2); ok &= q.load(new DataInputStream(new ByteArrayInputStream(bo.toByteArray())));
            ok &= q.size() == 100 && q.seen() == 10000 && q.as[3][0] == r.as[3][0] && q.xs[3][0] == r.xs[3][0];
            Reservoir sm = new Reservoir(10, nb, 2); ok &= sm.load(new DataInputStream(new ByteArrayInputStream(bo.toByteArray()))) && sm.size() == 10;   // a smaller memory keeps what fits
            Reservoir w = new Reservoir(100, Colour.bytes(16), 2); ok &= !w.load(new DataInputStream(new ByteArrayInputStream(bo.toByteArray())));   // other view size: ignored
        } catch (Exception e) { ok = false; }
        System.out.println("reservoir bookkeeping, save/load: " + (ok ? "OK" : "FAILED") + String.format(" (mean index kept %.0f of 0..9999)", mean));
        return ok;
    }

    /** returns {error on A after learning A, error on A after learning B, error on B} */
    static double[] run(boolean longTerm, int steps) {
        int S = 32, B = 8, LIVE = 300, Kh = 1;
        Brain br = new Brain(0, 1, 7, Math.max(1, Math.min(4, Runtime.getRuntime().availableProcessors())));
        br.lr = Brain.lrFor(B);
        Reservoir mem = new Reservoir(Reservoir.capFor(LIVE * 6) , Colour.bytes(S), 3);
        Random r = new Random(9);
        byte[][] live = new byte[LIVE][]; float[][] liveA = new float[LIVE][]; long n = 0;
        SharpSceneTest A = new SharpSceneTest(S, 31, 0), Bw = new SharpSceneTest(S, 32, 1);
        double eA0 = 0;
        for (int phase = 0; phase < 2; phase++) {
            SharpSceneTest sc = phase == 0 ? A : Bw;
            for (int s = 0; s < (phase == 0 ? steps : 2 * steps); s++) {
                // the world moves on: one new view per step, the live memory keeps the last LIVE
                live[(int) (n % LIVE)] = bytes(sc.view(), S); liveA[(int) (n % LIVE)] = sc.action(); sc.step(); n++;
                if (longTerm && n > Kh + 1) { long i = n - 1 - Kh; mem.offer(live[(int) (i % LIVE)], liveA[(int) (i % LIVE)], live[(int) ((i + Kh) % LIVE)]); }
                if (n < 30) continue;
                float[][] xs = new float[B][], as = new float[B][], ys = new float[B][]; int got = 0;
                if (longTerm) for (int q = mem.share(B); got < q; got++) { float[] a = new float[Brain.A]; byte[][] m = mem.sample(a); xs[got] = Colour.toF(m[0], S); ys[got] = Colour.toF(m[1], S); as[got] = a; }
                for (; got < B; got++) {
                    long lo = Math.max(0, n - LIVE), hi = n - 1 - Kh; long i = lo + (long) (r.nextDouble() * (hi - lo));
                    xs[got] = Colour.toF(live[(int) (i % LIVE)], S); ys[got] = Colour.toF(live[(int) ((i + Kh) % LIVE)], S); as[got] = liveA[(int) (i % LIVE)];
                }
                br.train(xs, as, ys);
            }
            if (phase == 0) eA0 = eval(br, new SharpSceneTest(S, 31, 0), S);
        }
        double eA = eval(br, new SharpSceneTest(S, 31, 0), S), eB = eval(br, new SharpSceneTest(S, 32, 1), S);
        br.shutdown();
        return new double[]{eA0, eA, eB};
    }
    /** mean 1-step squared error over 300 moments of a world (views stored as bytes, like the app) */
    static double eval(Brain br, SharpSceneTest sc, int S) {
        for (int t = 0; t < 50; t++) sc.step();
        double e = 0; int T = 300;
        for (int t = 0; t < T; t++) { float[] x = Colour.toF(bytes(sc.view(), S), S), a = sc.action(); sc.step(); float[] y = Colour.toF(bytes(sc.view(), S), S); e += SharpSceneTest.mse(br.predict(x, a), y); }
        return e / T;
    }
}
