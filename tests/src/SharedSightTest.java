package org.minibrain.egorecorder;

import java.io.File;
import java.nio.file.Files;
import java.util.Arrays;
import java.util.Random;

/**
 * Does the Learn brain help Objects recognise things from other sides? (SharedSight)
 *
 * Objects seen turning all the way round (72 views, 5° apart). Both brains learn on some objects, as on the phone:
 * Learn predicts a view a moment later from the view now and the turn; Objects learns that views close in time belong
 * together. Then, on objects neither brain has seen, from 1 or 4 taught views, every other view is recognised by best
 * match, on a plain and on a cluttered background. Compared: Objects alone (as before), plus an untrained Learn brain,
 * plus a trained one; and a new Objects brain started from scratch vs from the Learn brain (SharedSight.startWorld).
 *
 * Data: by default procedurally made 3-D objects (textured ellipsoids; runs anywhere, ~1 min). With
 * -Dcoil=/path/COIL100.bin it uses COIL-100 (real photos): 7200 grey 32×32 images as raw bytes, object-major, 72 views
 * each in angle order (e.g. converted from Data/COIL100.mat of github.com/panji1990/Deep-subspace-clustering-networks);
 * then 80 objects to learn on and 20 unseen to test. Sizes: -Dsteps.learn, -Dsteps.world, -Dsteps.start; -Dseed.
 *
 * Fails if: without a Learn brain the description differs from the one Objects used before; or the trained Learn brain
 * makes recognition worse on average (by more than 1 point).
 */
public final class SharedSightTest {
    static final int MEM = 64, V = 72;
    static int N;                 // image side of the data
    static byte[][][] objs;       // object × view × N²  (background = 0)
    static int nTrain;

    // ------------------------------------------------------------------ data
    static byte[] clutter(Random q) {
        byte[] b = new byte[N * N]; double f1 = q.nextDouble(), f2 = q.nextDouble(), f3 = q.nextDouble(), p = q.nextDouble() * 6, k = 32.0 / N;
        for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) {
            double s = 0.45 + 0.25 * Math.sin(k * (x * (0.3 + f1) + y * (f2 - 0.5)) + p) + 0.2 * Math.sin(k * y * (0.4 + f3) + p * 2) * Math.sin(k * x * 0.5 * f2);
            b[y * N + x] = (byte) Math.max(0, Math.min(255, s * 255));
        }
        return b;
    }
    /** the object over a background (pixels darker than 19 count as background) */
    static byte[] comp(byte[] o, byte[] bg) { if (bg == null) return o; byte[] r = new byte[N * N]; for (int k = 0; k < r.length; k++) r[k] = (o[k] & 0xFF) > 18 ? o[k] : bg[k]; return r; }
    static float[] f(byte[] c) { float[] r = new float[c.length]; for (int k = 0; k < r.length; k++) r[k] = (c[k] & 0xFF) / 255f; return r; }
    static float[] colour(float[] g) { int n = g.length; float[] x = new float[Colour.K * n]; System.arraycopy(g, 0, x, 0, n); Arrays.fill(x, n, x.length, 0.5f); return x; }

    static void loadCoil(String path) throws Exception {
        byte[] all = Files.readAllBytes(new File(path).toPath()); N = 32; int O = all.length / (V * N * N);
        objs = new byte[O][V][]; for (int o = 0; o < O; o++) for (int v = 0; v < V; v++) objs[o][v] = Arrays.copyOfRange(all, (o * V + v) * N * N, (o * V + v + 1) * N * N);
        nTrain = O * 4 / 5;
    }
    static void makeSynthetic() {
        N = 32; objs = new byte[30][V][]; nTrain = 20;
        for (int o = 0; o < objs.length; o++) { Obj3 ob = new Obj3(o < nTrain ? o : 900_000 + o); for (int v = 0; v < V; v++) objs[o][v] = ob.render(2 * Math.PI * v / V, 0.15, N); }
    }
    /** a procedural 3-D object: 2–4 textured ellipsoids, lit from the upper left */
    static final class Obj3 {
        final int m; final double[][] c, r, f, ph; final double[] base, amp;
        Obj3(long seed) {
            Random q = new Random(seed); m = 2 + q.nextInt(3);
            c = new double[m][3]; r = new double[m][3]; f = new double[m][9]; ph = new double[m][3]; base = new double[m]; amp = new double[m];
            for (int i = 0; i < m; i++) {
                for (int k = 0; k < 3; k++) { c[i][k] = (q.nextDouble() - 0.5) * (i == 0 ? 0.2 : 0.7); r[i][k] = 0.18 + 0.32 * q.nextDouble(); ph[i][k] = q.nextDouble() * 6.3; }
                for (int k = 0; k < 9; k++) f[i][k] = (q.nextDouble() - 0.5) * 30;
                base[i] = 0.3 + 0.5 * q.nextDouble(); amp[i] = 0.1 + 0.25 * q.nextDouble();
            }
        }
        byte[] render(double yaw, double pitch, int S) {
            byte[] out = new byte[S * S];
            double cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch), lx = -0.4, ly = -0.5, lz = -0.75, ln = Math.sqrt(lx * lx + ly * ly + lz * lz);
            for (int py = 0; py < S; py++) for (int px = 0; px < S; px++) {
                double u = (px + 0.5) / S * 2 - 1, v = (py + 0.5) / S * 2 - 1;
                double y1 = cp * v - sp * 3, z1 = -sp * v - cp * 3, ox = cy * u - sy * z1, oy = y1, oz = sy * u + cy * z1;   // ray origin, object space
                double dy1 = sp, dz1 = cp, dx = -sy * dz1, dyy = dy1, dz = cy * dz1;                                         // ray direction
                double bt = 1e9; int bi = -1;
                for (int i = 0; i < m; i++) {
                    double ax = (ox - c[i][0]) / r[i][0], ay = (oy - c[i][1]) / r[i][1], az = (oz - c[i][2]) / r[i][2], ex = dx / r[i][0], ey = dyy / r[i][1], ez = dz / r[i][2];
                    double A = ex * ex + ey * ey + ez * ez, B = 2 * (ax * ex + ay * ey + az * ez), C = ax * ax + ay * ay + az * az - 1, D = B * B - 4 * A * C;
                    if (D < 0) continue; double t = (-B - Math.sqrt(D)) / (2 * A); if (t > 0 && t < bt) { bt = t; bi = i; }
                }
                if (bi < 0) continue;
                int i = bi; double qx = ox + bt * dx - c[i][0], qy = oy + bt * dyy - c[i][1], qz = oz + bt * dz - c[i][2];
                double nx = qx / (r[i][0] * r[i][0]), ny = qy / (r[i][1] * r[i][1]), nz = qz / (r[i][2] * r[i][2]);
                double wx = cy * nx + sy * nz, wz0 = -sy * nx + cy * nz, wy = cp * ny - sp * wz0, wz = sp * ny + cp * wz0;   // normal → camera space
                double lam = Math.max(0, -(wx * lx + wy * ly + wz * lz) / (ln * Math.sqrt(wx * wx + wy * wy + wz * wz)));
                double[] g = f[i];
                double tex = Math.sin(g[0] * qx + g[1] * qy + g[2] * qz + ph[i][0]) + 0.6 * Math.sin(g[3] * qx + g[4] * qy + g[5] * qz + ph[i][1]) + (Math.sin(g[6] * qx + g[7] * qy + g[8] * qz + ph[i][2]) > 0.3 ? 0.8 : -0.2);
                double alb = Math.max(0.05, Math.min(1, base[i] + amp[i] * tex));
                out[py * S + px] = (byte) Math.max(25, Math.round(Math.min(1, alb * (0.35 + 0.7 * lam)) * 255));
            }
            return out;
        }
    }

    // ------------------------------------------------------------------ learning (on the first nTrain objects)
    static void trainLearn(Brain b, int steps, Random q) {
        int B = 12, S = b.S;
        for (int s = 0; s < steps; s++) {
            float[][] xs = new float[B][], as = new float[B][], ys = new float[B][];
            for (int k = 0; k < B; k++) {
                int o = q.nextInt(nTrain), v = q.nextInt(V), d = q.nextInt(7) - 3; byte[] bg = q.nextBoolean() ? null : clutter(q);
                float sz = N * (0.75f + 0.25f * q.nextFloat()), x0 = q.nextFloat() * (N - sz), y0 = q.nextFloat() * (N - sz);
                xs[k] = colour(f(SharedSight.crop(comp(objs[o][v], bg), N, x0, y0, sz, S)));
                ys[k] = colour(f(SharedSight.crop(comp(objs[o][(v + d + V) % V], bg), N, x0, y0, sz, S)));
                as[k] = new float[Brain.A]; as[k][1] = d / 3f;   // the turn, where the gyroscope's yaw goes
            }
            b.train(xs, as, ys);
        }
    }
    static float[] aug(byte[] im, int S, Random q) { float sz = N * (0.75f + 0.25f * q.nextFloat()), x0 = q.nextFloat() * (N - sz), y0 = q.nextFloat() * (N - sz); return f(SharedSight.crop(im, N, x0, y0, sz, S)); }
    static void trainWorld(WorldBrain b, int steps, Random q) {
        int B = 24, S = b.S;
        for (int s = 0; s < steps; s++) {
            float[][] xa = new float[B][], xb = new float[B][];
            for (int k = 0; k < B; k++) {
                int o = q.nextInt(nTrain), v = q.nextInt(V), d = q.nextInt(13) - 6;
                xa[k] = aug(comp(objs[o][v], q.nextBoolean() ? null : clutter(q)), S, q);
                xb[k] = aug(comp(objs[o][(v + d + V) % V], q.nextBoolean() ? null : clutter(q)), S, q);
            }
            b.trainGlobal(xa, xb);
        }
    }

    // ------------------------------------------------------------------ recognition (on the unseen objects)
    static double recognise(WorldBrain wb, SharedSight sh, int taught, boolean clut) {
        int O = objs.length - nTrain; float[][][] e = new float[O][V][]; Random q = new Random(3);
        for (int o = 0; o < O; o++) for (int v = 0; v < V; v++)
            e[o][v] = SharedSight.embed(wb, SharedSight.crop(comp(objs[nTrain + o][v], clut ? clutter(q) : null), N, 0, 0, N, MEM), MEM, sh, false);
        int ok = 0, all = 0, st = V / taught;
        for (int o = 0; o < O; o++) for (int v = 0; v < V; v++) {
            if (v % st == 0) continue;
            int best = -1; float bs = -9;
            for (int p = 0; p < O; p++) for (int t = 0; t < V; t += st) { float s = 0; float[] a = e[o][v], b = e[p][t]; for (int k = 0; k < a.length; k++) s += a[k] * b[k]; if (s > bs) { bs = s; best = p; } }
            if (best == o) ok++; all++;
        }
        return 100.0 * ok / all;
    }
    /** the borrowed description's running centre comes from live views (here: views of the learning objects), as on the phone */
    static SharedSight lend(Brain b) {
        SharedSight sh = SharedSight.of(b); Random q = new Random(7);
        for (int k = 0; k < 300; k++) sh.describe(SharedSight.crop(comp(objs[q.nextInt(nTrain)][q.nextInt(V)], q.nextBoolean() ? null : clutter(q)), N, 0, 0, N, MEM), MEM, true);
        return sh;
    }
    static double[] row(String name, WorldBrain wb, SharedSight sh) {
        double[] r = {recognise(wb, sh, 1, false), recognise(wb, sh, 4, false), recognise(wb, sh, 1, true), recognise(wb, sh, 4, true), 0};
        r[4] = (r[0] + r[1] + r[2] + r[3]) / 4;
        System.out.printf("  %-34s %6.1f %6.1f %6.1f %6.1f   mean %.1f%n", name, r[0], r[1], r[2], r[3], r[4]);
        return r;
    }

    /** The description Objects used before sharing (copied from the old ObjectsActivity.embed). */
    static float[] oldEmbed(WorldBrain b, byte[] crop, int cropSide) {
        int S = b.S; byte[] c = cropSide == S ? crop : SharedSight.crop(crop, cropSide, 0, 0, cropSide, S);
        float[] z = b.describeDeep(f(c)); int C = b.C2, nn = WorldBrain.G * WorldBrain.G;
        float[] e = new float[C]; for (int ch = 0; ch < C; ch++) { float s = 0; for (int k = 0; k < nn; k++) s += z[ch * nn + k]; e[ch] = s / nn; }
        SharedSight.norm(e);
        byte[] t = SharedSight.crop(c, S, 0, 0, S, 16); float[] tf = new float[256]; double m = 0;
        for (int k = 0; k < 256; k++) { tf[k] = (t[k] & 0xFF) / 255f; m += tf[k]; } m /= 256; for (int k = 0; k < 256; k++) tf[k] -= m; SharedSight.norm(tf);
        float[] out = new float[C + 256]; System.arraycopy(e, 0, out, 0, C); System.arraycopy(tf, 0, out, C, 256);
        return SharedSight.norm(out);
    }

    public static void main(String[] args) throws Exception {
        String coil = System.getProperty("coil");
        if (coil != null) loadCoil(coil); else makeSynthetic();
        int sl = Integer.getInteger("steps.learn", coil != null ? 3000 : 400), sw = Integer.getInteger("steps.world", coil != null ? 2000 : 300), ss = Integer.getInteger("steps.start", coil != null ? 500 : 100);
        int threads = Math.max(1, Runtime.getRuntime().availableProcessors());
        System.out.println("SharedSightTest: " + (coil != null ? "COIL-100" : "synthetic objects") + ", " + nTrain + " objects to learn on, " + (objs.length - nTrain) + " unseen; conv engine: " + NativeConv.STATUS);
        long seed = Long.getLong("seed", 1); Random q = new Random(seed); long t0 = System.currentTimeMillis();

        WorldBrain wb = new WorldBrain(0, 1, 5 + seed, threads); trainWorld(wb, sw, q);
        // 1. without a Learn brain nothing changes
        for (int k = 0; k < 20; k++) {
            byte[] im = SharedSight.crop(objs[k % objs.length][(7 * k) % V], N, 0, 0, N, MEM);
            float[] a = oldEmbed(wb, im, MEM), b = SharedSight.embed(wb, im, MEM, null, false);
            for (int i = 0; i < a.length; i++) if (a.length != b.length || Math.abs(a[i] - b[i]) > 1e-5f) { System.out.println("FAIL: description changed without a Learn brain"); System.exit(1); }
        }
        // 2. recognition
        Brain raw = new Brain(0, 1, 1 + seed, threads), lb = new Brain(0, 1, 2 + seed, threads); trainLearn(lb, sl, q);
        System.out.printf("learned: Objects %d steps, Learn %d steps (%.0f s)%n", sw, sl, (System.currentTimeMillis() - t0) / 1000.0);
        System.out.println("recognition of unseen objects, %     plain 1 view | plain 4 | cluttered 1 | cluttered 4");
        double[] alone = row("Objects alone (before)", wb, null);
        row("+ untrained Learn brain", wb, lend(raw));
        double[] shared = row("+ trained Learn brain", wb, lend(lb));
        // 3. finding the Learn brain on disk: the most trained one at 32/64 px, none if too little trained
        File dir = Files.createTempDirectory("sharedsight").toFile();
        if (SharedSight.load(dir, "brain_motion_") != null) { System.out.println("FAIL: lent a brain from an empty folder"); System.exit(1); }
        Brain decoy = new Brain(1, 0, 1, 1);
        try (java.io.DataOutputStream o = new java.io.DataOutputStream(new java.io.FileOutputStream(new File(dir, "brain_motion_r1_w0.bin")))) { decoy.save(o); }
        if (SharedSight.load(dir, "brain_motion_") != null) { System.out.println("FAIL: lent an untrained brain"); System.exit(1); }
        try (java.io.DataOutputStream o = new java.io.DataOutputStream(new java.io.FileOutputStream(new File(dir, "brain_motion_r0_w1.bin")))) { lb.save(o); }
        SharedSight found = SharedSight.load(dir, "brain_motion_");
        if (found == null || found.steps() != lb.steps() || !found.name().equals("32 px Medium")) { System.out.println("FAIL: did not find the trained Learn brain"); System.exit(1); }
        found.shutdown();
        // 3b. the brain Learn is set to is lent, whatever its detail and however little it learned
        if (SharedSight.load(dir, "brain_motion_", 2, 1) != null) { System.out.println("FAIL: lent a Learn brain that was never saved"); System.exit(1); }
        SharedSight chosenB = SharedSight.load(dir, "brain_motion_", 1, 0);
        if (chosenB == null || !chosenB.name().equals("64 px Small")) { System.out.println("FAIL: did not lend the selected (untrained) Learn brain"); System.exit(1); }
        chosenB.shutdown();
        for (int r = 2; r <= 3; r++) {   // 128 and 256 px brains look at a 64 px crop at 64 px (and a 128 px crop at 128)
            Brain big = new Brain(r, 4, 3, 1);
            try (java.io.DataOutputStream o = new java.io.DataOutputStream(new java.io.FileOutputStream(new File(dir, "brain_motion_r" + r + "_w4.bin")))) { big.save(o); }
            SharedSight bs = SharedSight.load(dir, "brain_motion_", r, 4);
            if (bs == null || bs.side != 128) { System.out.println("FAIL: did not lend the " + Brain.RES_NAMES[r] + " brain at up to 128 px"); System.exit(1); }
            byte[] view = SharedSight.crop(comp(objs[0][0], null), N, 0, 0, N, MEM);
            long tb = System.nanoTime(); float[] d1 = bs.describe(view, MEM, false); double ms = (System.nanoTime() - tb) / 1e6;
            float[] d2 = bs.describe(view, MEM, false), d3 = bs.describe(view.clone(), MEM, false);   // remembered, and described afresh
            double n2 = 0; for (float v : d1) { if (!Float.isFinite(v)) { System.out.println("FAIL: non-finite description"); System.exit(1); } n2 += v * v; }
            for (int k = 0; k < d1.length; k++) if (Math.abs(d1[k] - d2[k]) > 1e-6 || Math.abs(d1[k] - d3[k]) > 1e-5) { System.out.println("FAIL: remembered description differs"); System.exit(1); }
            System.out.printf("lent %s Giant brain: %d numbers, norm %.3f, %.1f ms per description%n", Brain.RES_NAMES[r], d1.length, Math.sqrt(n2), ms);
            bs.shutdown(); big.shutdown();
        }
        decoy.shutdown();
        for (File x : dir.listFiles()) x.delete(); dir.delete();
        // 4. a new Objects brain started from Learn's encoder
        WorldBrain w0 = new WorldBrain(0, 1, 5, threads), w1 = new WorldBrain(0, 1, 5, threads);
        if (!SharedSight.of(lb).startWorld(w1)) { System.out.println("FAIL: startWorld refused matching shapes"); System.exit(1); }
        trainWorld(w0, ss, new Random(2)); trainWorld(w1, ss, new Random(2));
        row("new Objects brain, " + ss + " steps, scratch", w0, null);
        row("new Objects brain, " + ss + " steps, from Learn", w1, null);

        if (shared[4] < alone[4] - 1) { System.out.println("FAIL: the Learn brain made recognition worse"); System.exit(1); }
        System.out.printf("OK (%.0f s)%n", (System.currentTimeMillis() - t0) / 1000.0);
        System.exit(0);
    }
}
