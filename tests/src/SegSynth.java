package org.minibrain.egorecorder;

import java.util.Random;

/**
 * Synthetic moving-camera scenes with known answers, for testing segmentation (not a test itself).
 * World = the first camera's axes (X right, Y down, Z forward). A textured far wall, two still textured things at
 * different depths, and one thing that moves on its own. The camera turns and moves sideways a little every 0.2 s;
 * the turn is also given as the action EgoWarp expects (so its correction can be applied as on the phone).
 */
final class SegSynth {
    final int S; final float focal; final Random r;
    static final float WALL = 6f;
    // objects: 0 = wall; 1, 2 = still; 3 = moves by itself.  shape 0 = rectangle (cx, cy, hw, hh), 1 = disc (cx, cy, rad)
    final float[] z = new float[4], cx = new float[4], cy = new float[4], hw = new float[4], hh = new float[4];
    final int[] shape = new int[4];
    final float[][] tex = new float[4][];        // per object: 3 planes × 6 waves × (fx, fy, phase, amp)
    float vx, vy;                                // own movement of object 3 per step (world units)
    float[] Rc = {1, 0, 0, 0, 1, 0, 0, 0, 1}, C = {0, 0, 0};
    int step; float[] lastShift;

    SegSynth(int S, float focal, long seed) {
        this.S = S; this.focal = focal; r = new Random(seed);
        z[0] = WALL;
        z[1] = 0.9f + 0.4f * r.nextFloat(); z[2] = 1.8f + 0.6f * r.nextFloat(); z[3] = 2.6f + 0.6f * r.nextFloat();
        for (int o = 1; o < 4; o++) {
            float half = 0.5f / focal * z[o];             // half the field of view at that depth
            shape[o] = r.nextInt(2);
            hw[o] = half * (0.18f + 0.12f * r.nextFloat()); hh[o] = shape[o] == 1 ? hw[o] : half * (0.2f + 0.15f * r.nextFloat());
            cx[o] = half * (-0.55f + 1.1f * r.nextFloat()); cy[o] = half * (-0.5f + 1.0f * r.nextFloat());
        }
        // keep the still things apart a bit horizontally so each stays visible
        cx[1] = -Math.abs(cx[1]) - 0.05f * z[1]; cx[2] = Math.abs(cx[2]) + 0.05f * z[2];
        float sp = 0.06f * z[3]; double ang = r.nextDouble() * 2 * Math.PI; vx = (float) (sp * Math.cos(ang)); vy = (float) (sp * Math.sin(ang));
        for (int o = 0; o < 4; o++) {
            float[] t = new float[3 * 6 * 4]; float base = 0.3f + 0.4f * r.nextFloat(), cb = 0.35f + 0.3f * r.nextFloat(), cr = 0.35f + 0.3f * r.nextFloat();
            for (int p = 0; p < 3; p++) for (int w = 0; w < 6; w++) {
                int q = (p * 6 + w) * 4; float period = (3f + 8f * r.nextFloat()) / (S * focal) * z[o];   // 3–11 px in the image
                double a = r.nextDouble() * Math.PI; float fr = (float) (2 * Math.PI / period);
                t[q] = fr * (float) Math.cos(a); t[q + 1] = fr * (float) Math.sin(a); t[q + 2] = (float) (r.nextDouble() * 2 * Math.PI);
                t[q + 3] = (p == 0 ? 0.08f : 0.04f) * (0.5f + r.nextFloat());
            }
            tex[o] = t; baseC[o] = new float[] {base, cb, cr};
        }
    }
    final float[][] baseC = new float[4][];

    /** Moves the camera one 0.2 s step; returns the gyroscope action (EgoWarp's convention) for the turn. */
    float[] move(float turnDeg, float shift) {
        float th = (float) Math.toRadians(turnDeg);
        double ax = r.nextGaussian(), ay = r.nextGaussian(), az = 0.3 * r.nextGaussian(), l = Math.sqrt(ax * ax + ay * ay + az * az);
        float[] a = {(float) (4 * th * ax / l), (float) (4 * th * ay / l), (float) (4 * th * az / l)};
        float[] Rs = EgoWarp.rotation(a, EgoWarp.DEFAULT_SIGNS);    // new camera → old camera
        Rc = mul(Rc, Rs);
        double sx = r.nextGaussian(), sy = 0.6 * r.nextGaussian(), sz = 0.3 * r.nextGaussian(), sl = Math.sqrt(sx * sx + sy * sy + sz * sz);
        float[] dCam = {(float) (shift * sx / sl), (float) (shift * sy / sl), (float) (shift * sz / sl)};
        float[] dW = apply(Rc, dCam); for (int k = 0; k < 3; k++) C[k] += dW[k];
        lastShift = dCam;
        step++;
        return a;
    }

    /** Renders the current view (3×S×S floats, like Colour.toF) and writes the true object ids into ids (S×S). */
    float[] render(int[] ids, float noise) {
        int n = S * S; float[] v = new float[3 * n]; float fp = focal * S, c = S * 0.5f;
        int[] votes = new int[4];
        for (int y = 0; y < S; y++) for (int x = 0; x < S; x++) {
            float[] acc = new float[3]; java.util.Arrays.fill(votes, 0);
            for (int sy = 0; sy < 2; sy++) for (int sx = 0; sx < 2; sx++) {
                float[] d = apply(Rc, new float[] {(x + 0.25f + 0.5f * sx - c) / fp, (y + 0.25f + 0.5f * sy - c) / fp, 1});
                int hit = 0; float bt = Float.MAX_VALUE, hx = 0, hy = 0;
                for (int o = 0; o < 4; o++) {
                    if (d[2] <= 1e-6f) continue;
                    float t = (z[o] - C[2]) / d[2]; if (t <= 0 || t >= bt) continue;
                    float px = C[0] + t * d[0], py = C[1] + t * d[1];
                    if (o > 0 && !inside(o, px, py)) continue;
                    bt = t; hit = o; hx = px; hy = py;
                }
                votes[hit]++;
                float[] col = colour(hit, hx, hy); for (int k = 0; k < 3; k++) acc[k] += col[k] * 0.25f;
            }
            int best = 0; for (int o = 1; o < 4; o++) if (votes[o] > votes[best]) best = o;
            if (ids != null) ids[y * S + x] = best;
            for (int k = 0; k < 3; k++) v[k * n + y * S + x] = clamp(acc[k] + (float) (noise * r.nextGaussian()));
        }
        return v;
    }

    boolean inside(int o, float px, float py) {
        float ox = cx[o] + (o == 3 ? vx * step : 0), oy = cy[o] + (o == 3 ? vy * step : 0);
        float dx = px - ox, dy = py - oy;
        return shape[o] == 1 ? dx * dx + dy * dy <= hw[o] * hw[o] : Math.abs(dx) <= hw[o] && Math.abs(dy) <= hh[o];
    }

    float[] colour(int o, float px, float py) {
        if (o == 3) { px -= vx * step; py -= vy * step; }   // texture moves with the thing
        float[] t = tex[o]; float[] out = new float[3];
        for (int p = 0; p < 3; p++) { float s = baseC[o][p];
            for (int w = 0; w < 6; w++) { int q = (p * 6 + w) * 4; s += t[q + 3] * (float) Math.sin(t[q] * px + t[q + 1] * py + t[q + 2]); }
            out[p] = s; }
        return out;
    }

    static float clamp(float x) { return x < 0 ? 0 : x > 1 ? 1 : x; }
    static float[] apply(float[] R, float[] v) { return new float[] {R[0] * v[0] + R[1] * v[1] + R[2] * v[2], R[3] * v[0] + R[4] * v[1] + R[5] * v[2], R[6] * v[0] + R[7] * v[1] + R[8] * v[2]}; }
    static float[] mul(float[] A, float[] B) {
        float[] o = new float[9];
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) { float s = 0; for (int k = 0; k < 3; k++) s += A[i * 3 + k] * B[k * 3 + j]; o[i * 3 + j] = s; }
        return o;
    }

    // ---------------- scoring ----------------

    /** For each true object (1..3), the best IoU with any predicted region; returns {iou1, iou2, iou3}. */
    static float[] bestIoU(int[] truth, int[] pred, int S) {
        int L = 0; for (int p : pred) L = Math.max(L, p + 1);
        float[] out = new float[3];
        for (int o = 1; o <= 3; o++) {
            int[] inter = new int[L], predN = new int[L]; int tn = 0;
            for (int i = 0; i < S * S; i++) { predN[pred[i]]++; if (truth[i] == o) { tn++; inter[pred[i]]++; } }
            float best = 0; if (tn == 0) { out[o - 1] = Float.NaN; continue; }
            for (int l = 0; l < L; l++) if (predN[l] > 0) best = Math.max(best, inter[l] / (float) (tn + predN[l] - inter[l]));
            out[o - 1] = best;
        }
        return out;
    }

    static float iou(int[] mask, int[] truth, int obj) {
        int a = 0, u = 0; for (int i = 0; i < mask.length; i++) { boolean t = truth[i] == obj, m = mask[i] == 1; if (t && m) a++; if (t || m) u++; }
        return u == 0 ? 1 : a / (float) u;
    }

    static int[] edges(int[] lab, int S) {
        int[] b = new int[S * S];
        for (int y = 0; y < S; y++) for (int x = 0; x < S; x++) { int i = y * S + x;
            if ((x < S - 1 && lab[i] != lab[i + 1]) || (y < S - 1 && lab[i] != lab[i + S])) b[i] = 1; }
        return b;
    }

    /** boundary F1 with a tolerance of tol pixels */
    static float boundaryF1(int[] pred, int[] truth, int S, int tol) {
        int tp = 0, pn = 0, rc = 0, tn = 0;
        for (int i = 0; i < S * S; i++) {
            if (pred[i] == 1) { pn++; if (near(truth, i, S, tol)) tp++; }
            if (truth[i] == 1) { tn++; if (near(pred, i, S, tol)) rc++; }
        }
        if (pn == 0 || tn == 0) return 0;
        float p = tp / (float) pn, rr = rc / (float) tn; return p + rr == 0 ? 0 : 2 * p * rr / (p + rr);
    }
    static boolean near(int[] m, int i, int S, int tol) {
        int x = i % S, y = i / S;
        for (int dy = -tol; dy <= tol; dy++) for (int dx = -tol; dx <= tol; dx++) { int xx = x + dx, yy = y + dy;
            if (xx >= 0 && yy >= 0 && xx < S && yy < S && m[yy * S + xx] == 1) return true; }
        return false;
    }

    /** connected components of a 0/1 mask as regions (0 = outside the mask) */
    static int[] components(int[] m, int S) {
        int[] lab = new int[S * S]; int L = 0; int[] st = new int[S * S];
        for (int i = 0; i < S * S; i++) if (m[i] == 1 && lab[i] == 0) { L++; int sp = 0; st[sp++] = i; lab[i] = L;
            while (sp > 0) { int q = st[--sp]; int x = q % S, y = q / S;
                int[] nb = {y > 0 ? q - S : -1, y < S - 1 ? q + S : -1, x > 0 ? q - 1 : -1, x < S - 1 ? q + 1 : -1};
                for (int rr : nb) if (rr >= 0 && m[rr] == 1 && lab[rr] == 0) { lab[rr] = L; st[sp++] = rr; } } }
        return lab;
    }
}
