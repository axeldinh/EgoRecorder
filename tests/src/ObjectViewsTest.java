package org.minibrain.egorecorder;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;

/**
 * Objects at any detail and size (ObjectViews): objects.bin written before sizes (64 px views) still loads; views of
 * different sides round-trip; batch sizes shrink for big brains; every Objects brain size learns a step with views of
 * any side and is described by a lent Learn brain of the same size.
 */
public final class ObjectViewsTest {
    static void fail(String m) { System.out.println("FAIL: " + m); System.exit(1); }

    public static void main(String[] args) throws Exception {
        Random r = new Random(1);
        // 1. the old format (0x0B1E: 64×64 views, no side) still loads
        ByteArrayOutputStream bo = new ByteArrayOutputStream(); DataOutputStream o = new DataOutputStream(bo);
        byte[] old = new byte[64 * 64]; r.nextBytes(old);
        o.writeInt(0x0B1E); o.writeInt(1); o.writeUTF("mug"); o.writeInt(1); o.write(old);
        List<ObjectViews.Saved> got = ObjectViews.read(new DataInputStream(new ByteArrayInputStream(bo.toByteArray())));
        if (got == null || got.size() != 1 || !got.get(0).name.equals("mug") || !Arrays.equals(got.get(0).views.get(0), old)) fail("old objects.bin not read");
        // 2. mixed sides round-trip
        byte[] big = new byte[128 * 128]; r.nextBytes(big);
        List<byte[]> vs = new ArrayList<>(Arrays.asList(old, big));
        bo = new ByteArrayOutputStream(); ObjectViews.write(new DataOutputStream(bo), Arrays.asList("mug"), Arrays.asList(vs));
        got = ObjectViews.read(new DataInputStream(new ByteArrayInputStream(bo.toByteArray())));
        if (got == null || got.get(0).views.size() != 2 || !Arrays.equals(got.get(0).views.get(1), big) || ObjectViews.side(got.get(0).views.get(1)) != 128) fail("sized views don't round-trip");
        // 3. sizes
        if (!ObjectViews.file("objbrain", 1, 1).equals("objbrain_r1.bin") || !ObjectViews.file("objbrain", 3, 4).equals("objbrain_r3_w4.bin")) fail("file names");
        System.out.println("pairs per step (rows: detail, columns: Small..Giant), stored view side, camera square side:");
        for (int ri = 0; ri < WorldBrain.RES.length; ri++) {
            StringBuilder s = new StringBuilder(String.format("  %-7s", WorldBrain.RES_NAMES[ri]));
            for (int wi = 0; wi < WorldBrain.WIDTHS.length; wi++) { int b = ObjectViews.batchFor(ri, wi); if (b < 4 || b > 24 || b % 2 != 0) fail("batch " + b); s.append(String.format("%4d", b)); }
            System.out.println(s + "   views " + ObjectViews.viewSide(ri) + " px, camera " + ObjectViews.frameSide(ri) + " px");
        }
        if (ObjectViews.batchFor(1, 1) != 24) fail("64 px Medium must keep 24 pairs (as before)");
        // 4. every size learns a step from views of mixed sides (64 and 128 px) and is described by a lent Learn brain
        for (int wi = 0; wi < WorldBrain.WIDTHS.length; wi++) {
            int ri = 1; WorldBrain w = new WorldBrain(ri, wi, 5, 2); int B = 4, S = w.S;
            float[][] xa = new float[B][], xb = new float[B][];
            for (int k = 0; k < B; k++) { byte[] v = k % 2 == 0 ? old : big; int sd = ObjectViews.side(v); xa[k] = f(SharedSight.crop(v, sd, 0, 0, sd, S)); xb[k] = f(SharedSight.crop(v, sd, 2, 2, sd - 4, S)); }
            float l = w.trainGlobal(xa, xb);
            Brain lb = new Brain(ri, wi, 3, 1); SharedSight sh = SharedSight.of(lb);
            if (!sh.startWorld(new WorldBrain(ri, wi, 6, 1))) fail("Learn brain doesn't start an Objects brain of the same size " + WorldBrain.WIDTH_NAMES[wi]);
            float[] e1 = SharedSight.embed(w, old, 64, sh, false), e2 = SharedSight.embed(w, big, 128, sh, false);
            if (!Float.isFinite(l) || e1.length != e2.length) fail("size " + WorldBrain.WIDTH_NAMES[wi]);
            for (float x : e2) if (!Float.isFinite(x)) fail("non-finite description");
            System.out.printf("  64 px %-6s %,9d parameters, loss %.2f, description %d numbers%n", WorldBrain.WIDTH_NAMES[wi], w.paramCount(), l, e1.length);
            w.shutdown(); lb.shutdown();
        }
        System.out.println("OK"); System.exit(0);
    }
    static float[] f(byte[] c) { float[] r = new float[c.length]; for (int k = 0; k < r.length; k++) r[k] = (c[k] & 0xFF) / 255f; return r; }
}
