package org.minibrain.egorecorder;

/**
 * Undoes the phone's own turning before the brain predicts: the previous view is re-projected as if the camera had already
 * rotated the way the gyroscope says it did (a pure-rotation homography, exact for far-away things whatever the depth).
 * The brain then only has to learn what a turn cannot explain: things that move by themselves, and parallax (near things
 * shift more than far ones when the phone moves sideways). Costs one bilinear lookup per pixel, on the CPU, outside the network.
 *
 * Conventions: the image is the upright, centre-square S×S view; camera axes X right, Y down, Z forward.
 * The rotation is given as the brain's action: a[0..2] = 4 × the integrated gyroscope rotation (rad) in the phone's axes
 * (x right, y up, z out of the screen). The camera on the back looks along −z, so by default camera = (x, −y, −z);
 * {@link Calib} checks this against what the camera actually sees and can flip any axis.
 */
public final class EgoWarp {
    private EgoWarp() { }

    /** Sign patterns for (x, y, z) of the rotation in camera axes; index 0..7, bit i set = flip axis i relative to the phone's. */
    public static final int DEFAULT_SIGNS = 0b110;   // camera = (x, −y, −z)
    static float sign(int signs, int axis) { return ((signs >> axis) & 1) != 0 ? -1f : 1f; }

    /** Rotation (camera at t1 → camera at t0) for an action, with the given sign pattern. Row-major 3×3. */
    public static float[] rotation(float[] a, int signs) {
        double rx = sign(signs, 0) * a[0] / 4.0, ry = sign(signs, 1) * a[1] / 4.0, rz = sign(signs, 2) * a[2] / 4.0;
        double th = Math.sqrt(rx * rx + ry * ry + rz * rz);
        float[] R = new float[9];
        if (th < 1e-9) { R[0] = R[4] = R[8] = 1; return R; }
        double kx = rx / th, ky = ry / th, kz = rz / th, c = Math.cos(th), s = Math.sin(th), v = 1 - c;   // Rodrigues
        R[0] = (float) (c + kx * kx * v);      R[1] = (float) (kx * ky * v - kz * s); R[2] = (float) (kx * kz * v + ky * s);
        R[3] = (float) (ky * kx * v + kz * s); R[4] = (float) (c + ky * ky * v);      R[5] = (float) (ky * kz * v - kx * s);
        R[6] = (float) (kz * kx * v - ky * s); R[7] = (float) (kz * ky * v + kx * s); R[8] = (float) (c + kz * kz * v);
        return R;
    }

    /** Angle of the turn in an action (rad). */
    public static float angle(float[] a) { return (float) Math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]) / 4f; }

    /**
     * The view x (S×S) as the camera should see it after rotating by R; f = focal length in units of the view's side.
     * Pixels the old view never saw take the nearest edge value. out may be null.
     */
    public static float[] warp(float[] x, int S, float f, float[] R, float[] out) {
        if (out == null) out = new float[x.length];
        float fp = f * S, c = S * 0.5f; int n = S * S, K = x.length / n;   // every colour plane moves the same way
        for (int v = 0; v < S; v++) {
            float Y = (v + 0.5f - c) / fp;
            for (int u = 0; u < S; u++) {
                float X = (u + 0.5f - c) / fp;
                float X0 = R[0] * X + R[1] * Y + R[2], Y0 = R[3] * X + R[4] * Y + R[5], Z0 = R[6] * X + R[7] * Y + R[8];
                float su, sv;
                if (Z0 < 1e-3f) { su = c; sv = c; }   // behind the old camera: nothing sensible to show
                else { su = fp * X0 / Z0 + c - 0.5f; sv = fp * Y0 / Z0 + c - 0.5f; }
                for (int k = 0; k < K; k++) out[k * n + v * S + u] = bilinear(x, k * n, S, su, sv);
            }
        }
        return out;
    }

    static float bilinear(float[] x, int o, int S, float su, float sv) {
        if (su < 0) su = 0; else if (su > S - 1) su = S - 1;
        if (sv < 0) sv = 0; else if (sv > S - 1) sv = S - 1;
        int u0 = (int) su, v0 = (int) sv, u1 = Math.min(S - 1, u0 + 1), v1 = Math.min(S - 1, v0 + 1);
        float fu = su - u0, fv = sv - v0;
        float top = x[o + v0 * S + u0] * (1 - fu) + x[o + v0 * S + u1] * fu, bot = x[o + v1 * S + u0] * (1 - fu) + x[o + v1 * S + u1] * fu;
        return top * (1 - fv) + bot * fv;
    }

    /** Warp for an action (convenience). */
    public static float[] warp(float[] x, int S, float f, float[] a, int signs) { return warp(x, S, f, rotation(a, signs), null); }

    /**
     * Learns, from what the camera sees, which way the gyroscope's axes map onto the image: tries all 8 sign patterns on moments
     * with a clear turn and keeps the one whose warp best matches the later view. Cheap (a few warps per learning step).
     */
    public static final class Calib {
        final double[] err = new double[8]; double copyErr; int n;
        int signs;
        public Calib(int signs) { this.signs = signs; }
        public int signs() { return signs; }
        public int samples() { return n; }
        /** True once enough turning was seen to trust the choice. */
        public boolean settled() { return n >= 60; }
        /** How much better the best warp is than copying the old view (0..1), for display. */
        public double gain() { return copyErr > 0 ? 1 - err[signs] / copyErr : 0; }

        /** Feed one moment (old view, action, later view). Returns true if the chosen pattern changed. */
        public boolean add(float[] x, float[] a, float[] y, int S, float f) {
            if (angle(a) < 0.03f) return false;   // under ~2°: too little turning to tell
            float[] w = new float[x.length];
            for (int s = 0; s < 8; s++) { warp(x, S, f, rotation(a, s), w); err[s] += mse(w, y, S); }
            copyErr += mse(x, y, S);
            n++;
            int best = signs; for (int s = 0; s < 8; s++) if (err[s] < err[best]) best = s;
            if (n >= 20 && best != signs && err[best] < 0.9 * err[signs]) { signs = best; return true; }
            return false;
        }
        /** error over the central part of the brightness plane (edges are guesswork for every pattern) */
        static double mse(float[] p, float[] y, int S) {
            int m = S / 8; double e = 0; int c = 0;
            for (int v = m; v < S - m; v++) for (int u = m; u < S - m; u++) { double d = p[v * S + u] - y[v * S + u]; e += d * d; c++; }
            return e / c;
        }
    }
}
