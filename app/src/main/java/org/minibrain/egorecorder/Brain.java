package org.minibrain.egorecorder;

import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

/**
 * A small convolutional "visual cortex" that learns to predict what the camera will see a moment later,
 * given the current view and how the phone moved (action). Pure Java, no Android dependencies.
 *
 * Architecture (S = 32):
 *   x (1×S×S) → conv 16 → relu → [e1]
 *            → conv 32 stride 2 → relu → [e2]  (S/2)
 *            → conv 32 stride 2 → relu → [e3]  (S/4)
 *   FiLM: e3 · (1 + G·a) + B·a        (the movement modulates every channel)
 *            → conv 32 → relu → conv 32 → relu
 *            → up×2 → conv 32 + e2 → relu → up×2 → conv 16 + e1 → relu → conv 1 = Δ
 *   prediction = x + Δ
 */
public final class Brain {
    public static final int A = 6;
    /** Model sizes offered in the app: name, image side, channels layer 1, channels deeper layers. */
    public static final String[] SIZE_NAMES = {"Small", "Medium", "Large"};
    public static final int[][] SIZES = {{32, 8, 16}, {32, 16, 32}, {48, 24, 48}};
    public final int S, C1, C2, sizeIndex;

    final float[] P;           // all parameters
    final float[] m, v;        // Adam moments
    int t = 0;
    float lr = 1e-3f;

    final Conv c1, c2, c3, c4, c5, c6, c7, c8;
    final int offG, offGb, offB, offBb;

    final ExecutorService pool;
    final int threads;

    public Brain(int sizeIndex, long seed, int threads) {
        this.sizeIndex = sizeIndex;
        S = SIZES[sizeIndex][0]; C1 = SIZES[sizeIndex][1]; C2 = SIZES[sizeIndex][2];
        int off = 0;
        c1 = new Conv(1, C1, 1, off); off += c1.size();
        c2 = new Conv(C1, C2, 2, off); off += c2.size();
        c3 = new Conv(C2, C2, 2, off); off += c3.size();
        c4 = new Conv(C2, C2, 1, off); off += c4.size();
        c5 = new Conv(C2, C2, 1, off); off += c5.size();
        c6 = new Conv(C2, C2, 1, off); off += c6.size();
        c7 = new Conv(C2, C1, 1, off); off += c7.size();
        c8 = new Conv(C1, 1, 1, off); off += c8.size();
        offG = off; off += C2 * A;
        offGb = off; off += C2;
        offB = off; off += C2 * A;
        offBb = off; off += C2;
        P = new float[off]; m = new float[off]; v = new float[off];
        Random r = new Random(seed);
        for (Conv c : new Conv[]{c1, c2, c3, c4, c5, c6, c7}) c.init(P, r, 1f);
        c8.init(P, r, 0.05f);
        this.threads = Math.max(1, threads);
        pool = Executors.newFixedThreadPool(this.threads);
    }

    public int paramCount() { return P.length; }

    // ------------------------------------------------------------------ conv layer (3×3, pad 1)
    static final class Conv {
        final int ci, co, st, off, bOff;
        Conv(int ci, int co, int st, int off) { this.ci = ci; this.co = co; this.st = st; this.off = off; this.bOff = off + co * ci * 9; }
        int size() { return co * ci * 9 + co; }
        void init(float[] P, Random r, float gain) {
            float sd = (float) Math.sqrt(2.0 / (ci * 9)) * gain;
            for (int k = 0; k < co * ci * 9; k++) P[off + k] = (float) r.nextGaussian() * sd;
        }
        /** in: ci×H×H → out: co×(H/st)×(H/st) */
        float[] fwd(float[] P, float[] in, int H) {
            int Ho = H / st; float[] out = new float[co * Ho * Ho];
            for (int o = 0; o < co; o++) {
                int ob = o * Ho * Ho; float b = P[bOff + o];
                for (int k = 0; k < Ho * Ho; k++) out[ob + k] = b;
                for (int i = 0; i < ci; i++) {
                    int ib = i * H * H, wb = off + (o * ci + i) * 9;
                    for (int ky = 0; ky < 3; ky++) for (int kx = 0; kx < 3; kx++) {
                        float w = P[wb + ky * 3 + kx];
                        for (int y = 0; y < Ho; y++) {
                            int iy = y * st + ky - 1; if (iy < 0 || iy >= H) continue;
                            int orow = ob + y * Ho, irow = ib + iy * H;
                            for (int x = 0; x < Ho; x++) {
                                int ix = x * st + kx - 1; if (ix < 0 || ix >= H) continue;
                                out[orow + x] += w * in[irow + ix];
                            }
                        }
                    }
                }
            }
            return out;
        }
        /** accumulates weight grads into g; returns d(in) */
        float[] bwd(float[] P, float[] g, float[] in, int H, float[] dout) {
            int Ho = H / st; float[] din = new float[ci * H * H];
            for (int o = 0; o < co; o++) {
                int ob = o * Ho * Ho; float sb = 0;
                for (int k = 0; k < Ho * Ho; k++) sb += dout[ob + k];
                g[bOff + o] += sb;
                for (int i = 0; i < ci; i++) {
                    int ib = i * H * H, wb = off + (o * ci + i) * 9;
                    for (int ky = 0; ky < 3; ky++) for (int kx = 0; kx < 3; kx++) {
                        float w = P[wb + ky * 3 + kx], gw = 0;
                        for (int y = 0; y < Ho; y++) {
                            int iy = y * st + ky - 1; if (iy < 0 || iy >= H) continue;
                            int orow = ob + y * Ho, irow = ib + iy * H;
                            for (int x = 0; x < Ho; x++) {
                                int ix = x * st + kx - 1; if (ix < 0 || ix >= H) continue;
                                float d = dout[orow + x];
                                gw += d * in[irow + ix];
                                din[irow + ix] += w * d;
                            }
                        }
                        g[wb + ky * 3 + kx] += gw;
                    }
                }
            }
            return din;
        }
    }

    public float[] firstFilters() { return filters(); }

    static void relu(float[] a) { for (int k = 0; k < a.length; k++) if (a[k] < 0) a[k] = 0; }
    static void reluBack(float[] d, float[] act) { for (int k = 0; k < d.length; k++) if (act[k] <= 0) d[k] = 0; }
    static float[] up(float[] a, int C, int H) {
        int H2 = H * 2; float[] o = new float[C * H2 * H2];
        for (int c = 0; c < C; c++) for (int y = 0; y < H2; y++) for (int x = 0; x < H2; x++)
            o[(c * H2 + y) * H2 + x] = a[(c * H + y / 2) * H + x / 2];
        return o;
    }
    static float[] upBack(float[] d, int C, int H) {
        int H2 = H * 2; float[] o = new float[C * H * H];
        for (int c = 0; c < C; c++) for (int y = 0; y < H2; y++) for (int x = 0; x < H2; x++)
            o[(c * H + y / 2) * H + x / 2] += d[(c * H2 + y) * H2 + x];
        return o;
    }

    // ------------------------------------------------------------------ one sample, forward (+ optional backward)
    final class Pass {
        float[] x, a, e1, e2, e3, f, gam, b1, b2, u1, d1, u2, d2, out;
        Pass(float[] x, float[] a) { this.x = x; this.a = a; }
        float[] forward() {
            int H = S, H2 = S / 2, H4 = S / 4;
            e1 = c1.fwd(P, x, H); relu(e1);
            e2 = c2.fwd(P, e1, H); relu(e2);
            e3 = c3.fwd(P, e2, H2); relu(e3);
            gam = new float[C2]; float[] bet = new float[C2];
            for (int c = 0; c < C2; c++) {
                float gs = 1 + P[offGb + c], bs = P[offBb + c];
                for (int k = 0; k < A; k++) { gs += P[offG + c * A + k] * a[k]; bs += P[offB + c * A + k] * a[k]; }
                gam[c] = gs; bet[c] = bs;
            }
            f = new float[e3.length];
            for (int c = 0; c < C2; c++) for (int k = 0; k < H4 * H4; k++) f[c * H4 * H4 + k] = e3[c * H4 * H4 + k] * gam[c] + bet[c];
            b1 = c4.fwd(P, f, H4); relu(b1);
            b2 = c5.fwd(P, b1, H4); relu(b2);
            u1 = up(b2, C2, H4);
            d1 = c6.fwd(P, u1, H2); for (int k = 0; k < d1.length; k++) d1[k] += e2[k]; relu(d1);
            u2 = up(d1, C2, H2);
            d2 = c7.fwd(P, u2, H); for (int k = 0; k < d2.length; k++) d2[k] += e1[k]; relu(d2);
            out = c8.fwd(P, d2, H);
            for (int k = 0; k < out.length; k++) out[k] += x[k];
            return out;
        }
        /** MSE loss vs target y; accumulates grads into g; returns loss */
        float backward(float[] y, float[] g) {
            int H = S, H2 = S / 2, H4 = S / 4, n = S * S;
            float[] dOut = new float[n]; float loss = 0;
            for (int k = 0; k < n; k++) { float e = out[k] - y[k]; loss += e * e; dOut[k] = 2 * e / n; }
            float[] dd2 = c8.bwd(P, g, d2, H, dOut); reluBack(dd2, d2);
            float[] de1 = dd2.clone();
            float[] du2 = c7.bwd(P, g, u2, H, dd2);
            float[] dd1 = upBack(du2, C2, H2); reluBack(dd1, d1);
            float[] de2 = dd1.clone();
            float[] du1 = c6.bwd(P, g, u1, H2, dd1);
            float[] db2 = upBack(du1, C2, H4); reluBack(db2, b2);
            float[] db1 = c5.bwd(P, g, b1, H4, db2); reluBack(db1, b1);
            float[] df = c4.bwd(P, g, f, H4, db1);
            float[] de3 = new float[e3.length];
            for (int c = 0; c < C2; c++) {
                float dg = 0, db = 0;
                for (int k = 0; k < H4 * H4; k++) { int q = c * H4 * H4 + k; dg += df[q] * e3[q]; db += df[q]; de3[q] = df[q] * gam[c]; }
                g[offGb + c] += dg; g[offBb + c] += db;
                for (int k = 0; k < A; k++) { g[offG + c * A + k] += dg * a[k]; g[offB + c * A + k] += db * a[k]; }
            }
            reluBack(de3, e3);
            float[] de2b = c3.bwd(P, g, e2, H2, de3);
            for (int k = 0; k < de2.length; k++) de2[k] += de2b[k];
            reluBack(de2, e2);
            float[] de1b = c2.bwd(P, g, e1, H, de2);
            for (int k = 0; k < de1.length; k++) de1[k] += de1b[k];
            reluBack(de1, e1);
            c1.bwd(P, g, x, H, de1);
            return loss / n;
        }
    }

    /** Prediction for one sample (thread-safe with respect to other predictions, not with train()). */
    public float[] predict(float[] x, float[] a) { return new Pass(x, a).forward(); }

    /** One Adam step on a batch; returns mean MSE before the step. */
    public float train(float[][] xs, float[][] as, float[][] ys) {
        final int B = xs.length, T = Math.min(threads, B);
        List<Future<float[]>> fs = new ArrayList<>();
        final float[] lossOut = new float[T];
        for (int w = 0; w < T; w++) {
            final int wi = w;
            fs.add(pool.submit(() -> {
                float[] g = new float[P.length]; float l = 0;
                for (int b = wi; b < B; b += T) { Pass p = new Pass(xs[b], as[b]); p.forward(); l += p.backward(ys[b], g); }
                lossOut[wi] = l;
                return g;
            }));
        }
        float[] G = new float[P.length]; float loss = 0;
        try {
            for (int w = 0; w < T; w++) { float[] g = fs.get(w).get(); for (int k = 0; k < G.length; k++) G[k] += g[k]; loss += lossOut[w]; }
        } catch (Exception e) { throw new RuntimeException(e); }
        t++;
        final float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
        float c1b = 1 - (float) Math.pow(b1, t), c2b = 1 - (float) Math.pow(b2, t);
        for (int k = 0; k < P.length; k++) {
            float gk = G[k] / B;
            m[k] = b1 * m[k] + (1 - b1) * gk; v[k] = b2 * v[k] + (1 - b2) * gk * gk;
            P[k] -= lr * (m[k] / c1b) / ((float) Math.sqrt(v[k] / c2b) + eps);
        }
        return loss / B;
    }

    /** First-layer filters (C1 × 3×3), for display. */
    public float[] filters() { float[] f = new float[C1 * 9]; System.arraycopy(P, c1.off, f, 0, f.length); return f; }

    public void save(DataOutputStream o) throws IOException {
        o.writeInt(0xB7A2); o.writeInt(sizeIndex); o.writeInt(P.length); o.writeInt(t);
        for (float p : P) o.writeFloat(p);
        for (float p : m) o.writeFloat(p);
        for (float p : v) o.writeFloat(p);
    }
    public boolean load(DataInputStream in) throws IOException {
        if (in.readInt() != 0xB7A2 || in.readInt() != sizeIndex || in.readInt() != P.length) return false;
        t = in.readInt();
        for (int k = 0; k < P.length; k++) P[k] = in.readFloat();
        for (int k = 0; k < P.length; k++) m[k] = in.readFloat();
        for (int k = 0; k < P.length; k++) v[k] = in.readFloat();
        return true;
    }
    public void shutdown() { pool.shutdownNow(); }
}
