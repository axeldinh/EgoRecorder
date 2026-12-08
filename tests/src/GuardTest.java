package org.minibrain.egorecorder;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.util.Arrays;
import java.util.Random;

/** Learning that blows up (NaN) goes back to its last good copy and slows down; a blown-up saved brain is refused on load. */
public final class GuardTest {
    public static void main(String[] args) throws Exception {
        boolean ok = true;
        Brain br = new Brain(0, 0, 3, 2);
        int n = br.K * br.S * br.S, B = 4; Random r = new Random(1);
        float[][] xs = new float[B][n], ys = new float[B][n], as = new float[B][Brain.A];
        for (int b = 0; b < B; b++) for (int k = 0; k < n; k++) { xs[b][k] = r.nextFloat(); ys[b][k] = r.nextFloat(); }
        Guard g = new Guard(br);
        for (int s = 0; s < 120; s++) g.check(br.train(xs, as, ys), null);          // healthy: keeps a copy at step 100
        float[] good = br.P.clone(); int tGood = br.t; float lr = br.lr;
        // simulate a step that blew up: every parameter NaN, loss NaN
        Arrays.fill(br.P, Float.NaN);
        boolean back = g.check(Float.NaN, null);
        ok &= check("went back after NaN", back && br.finite());
        ok &= check("went back to the copy kept at step 100", br.t == 100 && br.t <= tGood);
        ok &= check("learning rate halved", Math.abs(br.lr - lr / 2) < 1e-9);
        float l = br.train(xs, as, ys);
        ok &= check("learns on afterwards (loss " + l + ")", Float.isFinite(l) && br.finite());
        ok &= check("absurd loss also counts as blowing up", g.check(1e6f, null) && g.recoveries == 2);
        // a saved brain with NaN inside is refused, and the brain loading it stays as it was
        Brain bad = new Brain(0, 0, 4, 1); Arrays.fill(bad.P, Float.NaN);
        ByteArrayOutputStream bo = new ByteArrayOutputStream(); bad.save(new DataOutputStream(bo));
        Brain fresh = new Brain(0, 0, 5, 1); float[] p0 = fresh.P.clone();
        boolean loaded = fresh.load(new DataInputStream(new ByteArrayInputStream(bo.toByteArray())));
        ok &= check("NaN brain refused on load", !loaded && Arrays.equals(p0, fresh.P) && fresh.finite());
        ByteArrayOutputStream go = new ByteArrayOutputStream(); br.save(new DataOutputStream(go));
        ok &= check("healthy brain still loads", fresh.load(new DataInputStream(new ByteArrayInputStream(go.toByteArray()))) && Arrays.equals(fresh.P, br.P));
        br.shutdown(); bad.shutdown(); fresh.shutdown();
        if (!ok) System.exit(1);
        System.out.println("GuardTest ok (" + Arrays.hashCode(good) % 10 + ")");
    }
    static boolean check(String what, boolean c) { System.out.println((c ? "  ok   " : "  FAIL ") + what); return c; }
}
