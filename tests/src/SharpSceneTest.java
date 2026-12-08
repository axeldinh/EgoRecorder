package org.minibrain.egorecorder;

import java.util.Random;

/**
 * A synthetic moving scene for tests: a large world of sharp-edged coloured shapes on a textured background, seen
 * through an S×S window that pans (the "phone" turns; its movement is given as the action) while one shape moves by
 * itself. Views are K×S×S floats in [0,1], channel-major, like Colour.toF. Used by MemoryReservoirTest;
 * main() only checks the scene itself.
 */
final class SharpSceneTest {
    final int S, W; final float[][] world; final Random r;
    float px, py, vx, vy, ox, oy, ovx, ovy; final float[] obj; final int os;

    SharpSceneTest(int S, long seed) { this(S, seed, 0); }
    /** style 0 / 1: two different looking worlds (for forgetting tests) */
    SharpSceneTest(int S, long seed, int style) {
        this.S = S; W = 3 * S; r = new Random(seed); world = new float[Colour.K][W * W];
        for (int k = 0; k < Colour.K; k++) for (int i = 0; i < W * W; i++) world[k][i] = 0.5f + (r.nextFloat() - 0.5f) * 0.05f;
        int shapes = 3 * W * W / (S * S) * 3;
        for (int s = 0; s < shapes; s++) {
            int cx = r.nextInt(W), cy = r.nextInt(W), rad = 2 + r.nextInt(Math.max(2, S / 5));
            float[] col = {r.nextFloat(), style == 0 ? 0.2f + 0.6f * r.nextFloat() : 0.5f, style == 0 ? 0.5f : 0.2f + 0.6f * r.nextFloat()};
            boolean disc = style == 0 ? r.nextBoolean() : false; boolean stripes = style == 1;
            for (int y = cy - rad; y <= cy + rad; y++) for (int x = cx - rad; x <= cx + rad; x++) {
                if (x < 0 || y < 0 || x >= W || y >= W) continue;
                if (disc && (x - cx) * (x - cx) + (y - cy) * (y - cy) > rad * rad) continue;
                float c0 = stripes && ((x + y) / 2) % 2 == 0 ? 1 - col[0] : col[0];
                world[0][y * W + x] = c0; world[1][y * W + x] = col[1]; world[2][y * W + x] = col[2];
            }
        }
        os = Math.max(3, S / 6); obj = new float[]{r.nextFloat(), r.nextFloat(), r.nextFloat()};
        px = S; py = S; ox = S / 2f; oy = S / 2f; newVel();
    }
    void newVel() { vx = (r.nextFloat() - 0.5f) * 2.4f; vy = (r.nextFloat() - 0.5f) * 2.4f; ovx = (r.nextFloat() - 0.5f) * 2f; ovy = (r.nextFloat() - 0.5f) * 2f; }

    /** the movement for the next step, as the brain's action vector */
    float[] action() { float[] a = new float[Brain.A]; a[0] = vx / 2f; a[1] = vy / 2f; return a; }
    void step() {
        if (r.nextFloat() < 0.08f) newVel();
        px += vx; py += vy; if (px < 0 || px > W - S - 1) { vx = -vx; px += 2 * vx; } if (py < 0 || py > W - S - 1) { vy = -vy; py += 2 * vy; }
        ox += ovx; oy += ovy; if (ox < 0 || ox > S - os) { ovx = -ovx; ox += 2 * ovx; } if (oy < 0 || oy > S - os) { ovy = -ovy; oy += 2 * ovy; }
    }
    float[] view() {
        int n = S * S; float[] v = new float[Colour.K * n]; int bx = Math.round(px), by = Math.round(py), qx = Math.round(ox), qy = Math.round(oy);
        for (int k = 0; k < Colour.K; k++) for (int y = 0; y < S; y++) for (int x = 0; x < S; x++) {
            float c = world[k][(by + y) * W + bx + x];
            if (x >= qx && x < qx + os && y >= qy && y < qy + os) c = obj[k];
            v[k * n + y * S + x] = c;
        }
        return v;
    }

    /** mean absolute difference between neighbouring pixels (right and below), all planes: how sharp a view is */
    static double sharpness(float[] v, int S) {
        int S2 = S * S; double s = 0; int c = 0;
        for (int k = 0; k < v.length; k++) { int p = k % S2, x = p % S, y = p / S;
            if (x < S - 1) { s += Math.abs(v[k + 1] - v[k]); c++; } if (y < S - 1) { s += Math.abs(v[k + S] - v[k]); c++; } }
        return s / c;
    }
    static double mse(float[] a, float[] b) { double s = 0; for (int k = 0; k < a.length; k++) { double e = a[k] - b[k]; s += e * e; } return s / a.length; }

    public static void main(String[] args) {
        SharpSceneTest sc = new SharpSceneTest(32, 1); boolean ok = true;
        for (int t = 0; t < 200; t++) { float[] v = sc.view(); for (float f : v) ok &= f >= 0 && f <= 1; ok &= v.length == Colour.K * 32 * 32; sc.step(); }
        ok &= sharpness(sc.view(), 32) > 0.01;
        System.out.println("SharpSceneTest: " + (ok ? "OK" : "FAILED")); System.exit(ok ? 0 : 1);
    }
}
