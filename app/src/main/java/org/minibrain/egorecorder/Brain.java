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
 * from the current view and how the phone moved (action). Pure Java, no Android dependencies.
 *
 * Sees in colour: K channels (brightness + two colour differences, see {@link Colour}); predicts all of them.
 * U-shaped network whose depth grows with resolution so that its core is always 8×8
 * (32 px → 2 levels, 64 px → 3, 128 px → 4):
 *   x → conv C1 → relu = enc0
 *     → [conv C2 stride 2 → relu] × L = enc1..encL
 *   FiLM: encL · (1 + G·a) + B·a        (the movement modulates every channel of the core)
 *     → conv → relu → conv → relu = decL
 *     → for each level, up ×2 → conv + skip(enc) → relu
 *     → conv 1 = Δ ;  prediction = x + Δ
 */
public final class Brain {
    public static final int A = 6;
    public static final int[] RES = {32, 64, 128, 256};
    public static final String[] RES_NAMES = {"32 px", "64 px", "128 px", "256 px"};
    public static final int[][] WIDTHS = {{8, 16}, {16, 32}, {24, 48}, {32, 64}, {48, 96}};
    public static final String[] WIDTH_NAMES = {"Small", "Medium", "Large", "Huge", "Giant"};

    /** Number of learnable numbers in a brain of this size (same layout as the constructor). */
    public static long paramsFor(int resIdx, int widthIdx) {
        int S = RES[resIdx], c1 = WIDTHS[widthIdx][0], c2 = WIDTHS[widthIdx][1], L = 0; for (int s = S; s > 8; s /= 2) L++;
        long n = conv(Colour.K, c1) + 2 * conv(c2, c2) + conv(c1, Colour.K) + 2L * (c2 * A + c2);
        for (int k = 1; k <= L; k++) n += conv(k == 1 ? c1 : c2, c2) + conv(c2, k == 1 ? c1 : c2);
        return n;
    }
    private static long conv(int ci, int co) { return (long) co * ci * 9 + co; }

    /** Batch size that keeps the GPU's activation memory around 256 MB however big the brain gets (at most 12). */
    public static int batchFor(int resIdx, int widthIdx) { return (int) Math.max(2, Math.min(12, maxBatch(resIdx, widthIdx))); }
    /** the most views per step that fit in ~256 MB of GPU activations */
    static long maxBatch(int resIdx, int widthIdx) {
        int S = RES[resIdx]; long per = 0; int c1 = WIDTHS[widthIdx][0], c2 = WIDTHS[widthIdx][1];
        for (int s = S, k = 0; s >= 8; s /= 2, k++) per += (long) (k == 0 ? c1 : c2) * s * s * (k == 0 ? 4 : 6);   // enc, dec, grads, upsampled copies
        per *= 4; per += (long) Colour.K * S * S * 4 * 5;
        return 256L * 1024 * 1024 / per;
    }
    /** Batch sizes worth trying on a GPU: bigger batches cost the GPU few extra passes, so it learns more views per second.
     *  Tested: per view learned, batches of 12, 24 and 48 teach about the same (with the learning rate scaled by √(B/12)). */
    public static int[] batchOptions(int resIdx, int widthIdx) {
        long mx = maxBatch(resIdx, widthIdx); int b0 = batchFor(resIdx, widthIdx);
        java.util.List<Integer> l = new java.util.ArrayList<>(); l.add(b0);
        for (int b : new int[]{24, 48}) if (b > b0 && b <= mx) l.add(b);
        int[] o = new int[l.size()]; for (int i = 0; i < o.length; i++) o[i] = l.get(i); return o;
    }
    /** learning rate for a batch size (Adam; √ scaling from the 12-view default) */
    public static float lrFor(int batch) { return (float) (1e-3 * Math.sqrt(Math.max(1, batch) / 12.0)); }

    public final int S, C1, C2, L, K, resIdx, widthIdx;
    final float[] P, m, v;
    int t = 0;
    float lr = 1e-3f;

    final Conv cin, cb1, cb2, cout;
    final Conv[] down, up;          // index 1..L
    final int offG, offGb, offB, offBb;
    final ExecutorService pool;
    final int threads;

    // ------------------------------------------------------------------ JEPA-style learning (off by default)
    /** Weight of the latent loss: the core (after the movement, before its relu) must predict the next view's encoding by a
     *  slowly-moving copy of the encoder (exponential average of its weights, no gradient; LayerNorm per position), as in
     *  BYOL / I-JEPA / V-JEPA. 0 = off (pixel learning only, as before). Processor engine only. */
    float latentW = 0f;
    /** latent weight of the "Hybrid" learning setting in the apps (best on COIL-100 of those tried, see LatentTest) */
    public static final float HYBRID_W = 0.05f;
    /** true: the pixel error only teaches the decoder (up path and last conv) how to draw; the encoder and the movement core
     *  learn only from the latent loss (pure JEPA). false: both losses shape everything (hybrid). */
    boolean detach = false;
    float ema = 0.99f;
    /** target encoder: same layout as P[0, encEnd) */
    float[] T;
    final int encEnd;
    volatile float lastLatent = 0f;
    /** Turns latent learning on (w > 0) or off. The target encoder starts as a copy of the current encoder. */
    public void setLatent(float w, boolean detachPixels) {
        latentW = w; detach = w > 0 && detachPixels;
        if (w > 0 && T == null) T = java.util.Arrays.copyOf(P, encEnd);
    }
    public boolean latent() { return latentW > 0; }
    /** mean latent loss of the last learning step (0 when off) */
    public float latentLoss() { return lastLatent; }

    public Brain(int resIdx, int widthIdx, long seed, int threads) { this(resIdx, widthIdx, seed, threads, Colour.K); }
    /** channels = 1: the older grey brains (only to read their saved files) */
    Brain(int resIdx, int widthIdx, long seed, int threads, int channels) {
        this.resIdx = resIdx; this.widthIdx = widthIdx; this.K = channels;
        S = RES[resIdx]; C1 = WIDTHS[widthIdx][0]; C2 = WIDTHS[widthIdx][1];
        int l = 0; for (int s = S; s > 8; s /= 2) l++; L = l;
        int off = 0;
        cin = new Conv(K, C1, 1, off); off += cin.size();
        down = new Conv[L + 1]; up = new Conv[L + 1];
        for (int k = 1; k <= L; k++) { down[k] = new Conv(k == 1 ? C1 : C2, C2, 2, off); off += down[k].size(); }
        encEnd = off;
        cb1 = new Conv(C2, C2, 1, off); off += cb1.size();
        cb2 = new Conv(C2, C2, 1, off); off += cb2.size();
        for (int k = L; k >= 1; k--) { up[k] = new Conv(C2, k == 1 ? C1 : C2, 1, off); off += up[k].size(); }
        cout = new Conv(C1, K, 1, off); off += cout.size();
        offG = off; off += C2 * A; offGb = off; off += C2; offB = off; off += C2 * A; offBb = off; off += C2;
        P = new float[off]; m = new float[off]; v = new float[off];
        Random r = new Random(seed);
        for (Conv c : convs()) c.init(P, r, c == cout ? 0.05f : 1f);
        this.threads = Math.max(1, threads);
        pool = Executors.newFixedThreadPool(this.threads);
    }

    List<Conv> convs() {
        List<Conv> l = new ArrayList<>(); l.add(cin);
        for (int k = 1; k <= L; k++) l.add(down[k]);
        l.add(cb1); l.add(cb2);
        for (int k = L; k >= 1; k--) l.add(up[k]);
        l.add(cout); return l;
    }

    public int paramCount() { return P.length; }
    int ch(int level) { return level == 0 ? C1 : C2; }
    int hs(int level) { return S >> level; }

    // ------------------------------------------------------------------ conv layer (3×3, pad 1)
    static final class Conv {
        final int ci, co, st, off, bOff;
        Conv(int ci, int co, int st, int off) { this.ci = ci; this.co = co; this.st = st; this.off = off; this.bOff = off + co * ci * 9; }
        int size() { return co * ci * 9 + co; }
        void init(float[] P, Random r, float gain) {
            float sd = (float) Math.sqrt(2.0 / (ci * 9)) * gain;
            for (int k = 0; k < co * ci * 9; k++) P[off + k] = (float) r.nextGaussian() * sd;
        }
        static float[] pad(float[] in, int c, int H) {
            int Hp = H + 2; float[] p = new float[c * Hp * Hp];
            for (int i = 0; i < c; i++) for (int y = 0; y < H; y++) System.arraycopy(in, (i * H + y) * H, p, (i * Hp + y + 1) * Hp + 1, H);
            return p;
        }
        float[] fwd(float[] P, float[] in, int H) {
            if (NativeConv.OK) { int Ho = H / st; float[] out = new float[co * Ho * Ho]; NativeConv.fwd(P, off, bOff, ci, co, st, in, H, out); return out; }
            return fwdJava(P, in, H);
        }
        float[] bwd(float[] P, float[] g, float[] in, int H, float[] dout) {
            if (NativeConv.OK) { float[] din = new float[ci * H * H]; NativeConv.bwd(P, g, off, bOff, ci, co, st, in, H, dout, din); return din; }
            return bwdJava(P, g, in, H, dout);
        }
        /** Weight gradients only (for the first layer: nobody needs the gradient of the camera image). */
        void bwdWeights(float[] P, float[] g, float[] in, int H, float[] dout) {
            if (NativeConv.OK) NativeConv.bwd(P, g, off, bOff, ci, co, st, in, H, dout, null); else bwdJava(P, g, in, H, dout);
        }
        float[] fwdJava(float[] P, float[] in, int H) {
            int Ho = H / st, Hp = H + 2; float[] pin = pad(in, ci, H); float[] out = new float[co * Ho * Ho];
            for (int o = 0; o < co; o++) {
                int ob = o * Ho * Ho; float bias = P[bOff + o];
                for (int k = 0; k < Ho * Ho; k++) out[ob + k] = bias;
                for (int i = 0; i < ci; i++) {
                    int wb = off + (o * ci + i) * 9;
                    float w0 = P[wb], w1 = P[wb + 1], w2 = P[wb + 2], w3 = P[wb + 3], w4 = P[wb + 4], w5 = P[wb + 5], w6 = P[wb + 6], w7 = P[wb + 7], w8 = P[wb + 8];
                    int ib = i * Hp * Hp;
                    for (int y = 0; y < Ho; y++) {
                        int r0 = ib + (y * st) * Hp, r1 = r0 + Hp, r2 = r1 + Hp, orow = ob + y * Ho;
                        if (st == 1) {
                            for (int x = 0; x < Ho; x++)
                                out[orow + x] += w0 * pin[r0 + x] + w1 * pin[r0 + x + 1] + w2 * pin[r0 + x + 2]
                                        + w3 * pin[r1 + x] + w4 * pin[r1 + x + 1] + w5 * pin[r1 + x + 2]
                                        + w6 * pin[r2 + x] + w7 * pin[r2 + x + 1] + w8 * pin[r2 + x + 2];
                        } else {
                            for (int x = 0; x < Ho; x++) {
                                int c = 2 * x;
                                out[orow + x] += w0 * pin[r0 + c] + w1 * pin[r0 + c + 1] + w2 * pin[r0 + c + 2]
                                        + w3 * pin[r1 + c] + w4 * pin[r1 + c + 1] + w5 * pin[r1 + c + 2]
                                        + w6 * pin[r2 + c] + w7 * pin[r2 + c + 1] + w8 * pin[r2 + c + 2];
                            }
                        }
                    }
                }
            }
            return out;
        }
        float[] bwdJava(float[] P, float[] g, float[] in, int H, float[] dout) {
            int Ho = H / st, Hp = H + 2; float[] pin = pad(in, ci, H); float[] dpin = new float[ci * Hp * Hp];
            for (int o = 0; o < co; o++) {
                int ob = o * Ho * Ho; float sb = 0;
                for (int k = 0; k < Ho * Ho; k++) sb += dout[ob + k];
                g[bOff + o] += sb;
                for (int i = 0; i < ci; i++) {
                    int wb = off + (o * ci + i) * 9, ib = i * Hp * Hp;
                    float w0 = P[wb], w1 = P[wb + 1], w2 = P[wb + 2], w3 = P[wb + 3], w4 = P[wb + 4], w5 = P[wb + 5], w6 = P[wb + 6], w7 = P[wb + 7], w8 = P[wb + 8];
                    float g0 = 0, g1 = 0, g2 = 0, g3 = 0, g4 = 0, g5 = 0, g6 = 0, g7 = 0, g8 = 0;
                    for (int y = 0; y < Ho; y++) {
                        int r0 = ib + (y * st) * Hp, r1 = r0 + Hp, r2 = r1 + Hp, orow = ob + y * Ho;
                        for (int x = 0; x < Ho; x++) {
                            float d = dout[orow + x]; if (d == 0f) continue;
                            int c = st * x, a0 = r0 + c, a1 = r1 + c, a2 = r2 + c;
                            g0 += d * pin[a0]; g1 += d * pin[a0 + 1]; g2 += d * pin[a0 + 2];
                            g3 += d * pin[a1]; g4 += d * pin[a1 + 1]; g5 += d * pin[a1 + 2];
                            g6 += d * pin[a2]; g7 += d * pin[a2 + 1]; g8 += d * pin[a2 + 2];
                            dpin[a0] += w0 * d; dpin[a0 + 1] += w1 * d; dpin[a0 + 2] += w2 * d;
                            dpin[a1] += w3 * d; dpin[a1 + 1] += w4 * d; dpin[a1 + 2] += w5 * d;
                            dpin[a2] += w6 * d; dpin[a2 + 1] += w7 * d; dpin[a2 + 2] += w8 * d;
                        }
                    }
                    g[wb] += g0; g[wb + 1] += g1; g[wb + 2] += g2; g[wb + 3] += g3; g[wb + 4] += g4; g[wb + 5] += g5; g[wb + 6] += g6; g[wb + 7] += g7; g[wb + 8] += g8;
                }
            }
            float[] din = new float[ci * H * H];
            for (int i = 0; i < ci; i++) for (int y = 0; y < H; y++) System.arraycopy(dpin, (i * Hp + y + 1) * Hp + 1, din, (i * H + y) * H, H);
            return din;
        }
    }

    static void relu(float[] a) { for (int k = 0; k < a.length; k++) if (a[k] < 0) a[k] = 0; }
    static void reluBack(float[] d, float[] act) { for (int k = 0; k < d.length; k++) if (act[k] <= 0) d[k] = 0; }
    static float[] upS(float[] a, int C, int H) {
        int H2 = H * 2; float[] o = new float[C * H2 * H2];
        for (int c = 0; c < C; c++) for (int y = 0; y < H2; y++) { int src = (c * H + y / 2) * H, dst = (c * H2 + y) * H2; for (int x = 0; x < H2; x++) o[dst + x] = a[src + x / 2]; }
        return o;
    }
    static float[] upBack(float[] d, int C, int H) {
        int H2 = H * 2; float[] o = new float[C * H * H];
        for (int c = 0; c < C; c++) for (int y = 0; y < H2; y++) { int dst = (c * H + y / 2) * H, src = (c * H2 + y) * H2; for (int x = 0; x < H2; x++) o[dst + x / 2] += d[src + x]; }
        return o;
    }

    // ------------------------------------------------------------------ one sample
    final class Pass {
        final float[] x, a; float[][] enc, dec, ups; float[] f, gam, b1, out, z; float lat;
        Pass(float[] x, float[] a) { this.x = x; this.a = a; }
        float[] forward() {
            enc = new float[L + 1][]; dec = new float[L + 1][]; ups = new float[L + 1][];
            enc[0] = cin.fwd(P, x, S); relu(enc[0]);
            for (int k = 1; k <= L; k++) { enc[k] = down[k].fwd(P, enc[k - 1], hs(k - 1)); relu(enc[k]); }
            int Hc = hs(L), n = Hc * Hc;
            gam = new float[C2]; float[] bet = new float[C2];
            for (int c = 0; c < C2; c++) {
                float gs = 1 + P[offGb + c], bs = P[offBb + c];
                for (int k = 0; k < A; k++) { gs += P[offG + c * A + k] * a[k]; bs += P[offB + c * A + k] * a[k]; }
                gam[c] = gs; bet[c] = bs;
            }
            f = new float[C2 * n];
            for (int c = 0; c < C2; c++) for (int k = 0; k < n; k++) f[c * n + k] = enc[L][c * n + k] * gam[c] + bet[c];
            b1 = cb1.fwd(P, f, Hc); relu(b1);
            dec[L] = cb2.fwd(P, b1, Hc); if (latentW > 0) z = dec[L].clone(); relu(dec[L]);
            for (int k = L; k >= 1; k--) {
                ups[k] = upS(dec[k], C2, hs(k));
                float[] d = up[k].fwd(P, ups[k], hs(k - 1)), e = enc[k - 1];
                for (int q = 0; q < d.length; q++) d[q] += e[q];
                relu(d); dec[k - 1] = d;
            }
            out = cout.fwd(P, dec[0], S);
            for (int k = 0; k < out.length; k++) out[k] += x[k];
            return out;
        }
        float backward(float[] y, float[] g) {
            int n = out.length; float[] dOut = new float[n]; float loss = 0;
            for (int k = 0; k < n; k++) { float e = out[k] - y[k]; loss += e * e; dOut[k] = 2 * e / n; }
            float[][] dEnc = new float[L + 1][];
            float[] dDec = cout.bwd(P, g, dec[0], S, dOut);
            reluBack(dDec, dec[0]);
            dEnc[0] = detach ? new float[dDec.length] : dDec.clone();   // skip into enc0
            for (int k = 1; k <= L; k++) {
                float[] dU = up[k].bwd(P, g, ups[k], hs(k - 1), dDec);
                dDec = upBack(dU, C2, hs(k));
                reluBack(dDec, dec[k]);
                if (k < L) dEnc[k] = detach ? new float[dDec.length] : dDec.clone();   // skip into enc_k
            }
            if (detach) java.util.Arrays.fill(dDec, 0f);              // the drawing doesn't shape the core
            if (latentW > 0) {                                        // the core predicts the target encoding of the next view
                float[] tg = targetEncode(y); int nz = z.length; float sl = 0;
                for (int q = 0; q < nz; q++) { float e = z[q] - tg[q]; sl += e * e; dDec[q] += latentW * 2 * e / nz; }
                lat = sl / nz;
            }
            float[] db1 = cb2.bwd(P, g, b1, hs(L), dDec); reluBack(db1, b1);
            float[] df = cb1.bwd(P, g, f, hs(L), db1);
            int Hc = hs(L), nc = Hc * Hc; float[] de = new float[C2 * nc];
            for (int c = 0; c < C2; c++) {
                float dg = 0, dbb = 0;
                for (int k = 0; k < nc; k++) { int q = c * nc + k; dg += df[q] * enc[L][q]; dbb += df[q]; de[q] = df[q] * gam[c]; }
                g[offGb + c] += dg; g[offBb + c] += dbb;
                for (int k = 0; k < A; k++) { g[offG + c * A + k] += dg * a[k]; g[offB + c * A + k] += dbb * a[k]; }
            }
            dEnc[L] = de;
            for (int k = L; k >= 1; k--) {
                reluBack(dEnc[k], enc[k]);
                float[] dIn = down[k].bwd(P, g, enc[k - 1], hs(k - 1), dEnc[k]);
                float[] t0 = dEnc[k - 1]; for (int q = 0; q < t0.length; q++) t0[q] += dIn[q];
            }
            reluBack(dEnc[0], enc[0]);
            cin.bwdWeights(P, g, x, S, dEnc[0]);
            return loss / n;
        }
    }

    public float[] predict(float[] x, float[] a) { return new Pass(x, a).forward(); }

    /** The slow (target) encoder's core for a view, LayerNorm'd across channels at each of its positions. */
    float[] targetEncode(float[] y) {
        float[] e = cin.fwd(T, y, S); relu(e);
        for (int k = 1; k <= L; k++) { e = down[k].fwd(T, e, hs(k - 1)); relu(e); }
        int n = hs(L) * hs(L);
        for (int p = 0; p < n; p++) {
            float mu = 0; for (int c = 0; c < C2; c++) mu += e[c * n + p]; mu /= C2;
            float var = 0; for (int c = 0; c < C2; c++) { float d = e[c * n + p] - mu; var += d * d; } var /= C2;
            float inv = (float) (1 / Math.sqrt(var + 1e-5));
            for (int c = 0; c < C2; c++) e[c * n + p] = (e[c * n + p] - mu) * inv;
        }
        return e;
    }
    /** Latent loss of one moment with the current parameters (tests). */
    float latentLossOf(float[] x, float[] a, float[] y) {
        Pass p = new Pass(x, a); p.forward(); float[] tg = targetEncode(y); float s = 0;
        for (int q = 0; q < tg.length; q++) { float e = p.z[q] - tg[q]; s += e * e; } return s / tg.length;
    }
    /** Pixel loss of one moment with the current parameters (tests). */
    float pixelLossOf(float[] x, float[] a, float[] y) {
        float[] o = predict(x, a); float s = 0; for (int q = 0; q < o.length; q++) { float e = o[q] - y[q]; s += e * e; } return s / o.length;
    }
    /** Gradient of one moment's losses (pixel + latentW·latent, with detach as set) into a fresh array (tests). */
    float[] gradOf(float[] x, float[] a, float[] y) { float[] g = new float[P.length]; Pass p = new Pass(x, a); p.forward(); p.backward(y, g); return g; }

    private float[][] grads;
    /** Summed gradient of the batch loss into gOut (zeroed first) with the current parameters, without learning; returns the summed loss.
     *  Used when the processor learns alongside the GPU: each computes the gradient of its share of the batch. */
    public float gradSum(float[][] xs, float[][] as, float[][] ys, float[] gOut) {
        final int B = xs.length, T = Math.min(threads, B);
        if (grads == null || grads.length < T) grads = new float[T][P.length];
        List<Future<Float>> fs = new ArrayList<>();
        for (int w = 0; w < T; w++) {
            final int wi = w;
            fs.add(pool.submit(() -> {
                float[] g = grads[wi]; java.util.Arrays.fill(g, 0f); float l = 0;
                for (int b = wi; b < B; b += T) { Pass p = new Pass(xs[b], as[b]); p.forward(); l += p.backward(ys[b], g); }
                return l;
            }));
        }
        float loss = 0;
        try { for (Future<Float> f : fs) loss += f.get(); } catch (Exception e) { throw new RuntimeException(e); }
        java.util.Arrays.fill(gOut, 0f);
        for (int w = 0; w < T; w++) { float[] g = grads[w]; for (int k = 0; k < P.length; k++) gOut[k] += g[k]; }
        return loss;
    }
    /** One Adam step on a batch; returns mean MSE before the step. */
    public float train(float[][] xs, float[][] as, float[][] ys) {
        final int B = xs.length, T = Math.min(threads, B);
        if (grads == null || grads.length < T) grads = new float[T][P.length];
        final float[] lats = new float[T];
        List<Future<Float>> fs = new ArrayList<>();
        for (int w = 0; w < T; w++) {
            final int wi = w;
            fs.add(pool.submit(() -> {
                float[] g = grads[wi]; java.util.Arrays.fill(g, 0f); float l = 0;
                for (int b = wi; b < B; b += T) { Pass p = new Pass(xs[b], as[b]); p.forward(); l += p.backward(ys[b], g); lats[wi] += p.lat; }
                return l;
            }));
        }
        float loss = 0, lt = 0;
        try { for (Future<Float> f : fs) loss += f.get(); } catch (Exception e) { throw new RuntimeException(e); }
        for (float x : lats) lt += x; lastLatent = lt / B;
        t++;
        final float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
        float c1b = 1 - (float) Math.pow(b1, t), c2b = 1 - (float) Math.pow(b2, t);
        for (int k = 0; k < P.length; k++) {
            float gk = 0; for (int w = 0; w < T; w++) gk += grads[w][k]; gk /= B;
            m[k] = b1 * m[k] + (1 - b1) * gk; v[k] = b2 * v[k] + (1 - b2) * gk * gk;
            P[k] -= lr * (m[k] / c1b) / ((float) Math.sqrt(v[k] / c2b) + eps);
        }
        if (latentW > 0) { float[] tt = this.T; for (int k = 0; k < encEnd; k++) tt[k] = ema * tt[k] + (1 - ema) * P[k]; }
        return loss / B;
    }

    /** Per-pixel learned features (early, middle (upsampled) and last decoder layer), L2-normalised. */
    public float[][] pixelFeatures(float[] x, float[] a) {
        Pass p = new Pass(x, a); p.forward();
        int n = S * S, H2 = S / 2, D = C1 + C2 + C1; float[][] f = new float[n][D];
        for (int y = 0; y < S; y++) for (int xx = 0; xx < S; xx++) {
            float[] v = f[y * S + xx]; int q = 0;
            for (int c = 0; c < C1; c++) v[q++] = p.enc[0][(c * S + y) * S + xx];
            for (int c = 0; c < C2; c++) v[q++] = p.enc[1][(c * H2 + y / 2) * H2 + xx / 2];
            for (int c = 0; c < C1; c++) v[q++] = p.dec[0][(c * S + y) * S + xx];
            double nn = 1e-6; for (float u : v) nn += u * u; float inv = (float) (1 / Math.sqrt(nn));
            for (int k = 0; k < D; k++) v[k] *= inv;
        }
        return f;
    }

    /** First-layer filters on brightness (C1 × 3×3), for display. */
    public float[] firstFilters() { return brightnessFilters(P, cin.off, C1, K); }
    static float[] brightnessFilters(float[] P, int off, int C1, int K) {
        float[] f = new float[C1 * 9]; for (int o = 0; o < C1; o++) System.arraycopy(P, off + o * K * 9, f, o * 9, 9); return f;
    }
    public int steps() { return t; }

    static final int MAGIC_GREY = 0xB7A3, MAGIC_COLOUR = 0xB7C3;
    public void save(DataOutputStream o) throws IOException {
        o.writeInt(K == 1 ? MAGIC_GREY : MAGIC_COLOUR); o.writeInt(resIdx); o.writeInt(widthIdx); o.writeInt(P.length); o.writeInt(t);
        for (float p : P) o.writeFloat(p);
        for (float p : m) o.writeFloat(p);
        for (float p : v) o.writeFloat(p);
    }
    /** Loads a saved brain. A grey brain from before colour vision is carried over: it keeps seeing brightness as before,
     *  and starts with no use of colour (those connections at zero) and no colour prediction of its own. */
    public boolean load(DataInputStream in) throws IOException {
        int magic = in.readInt();
        if (magic == MAGIC_GREY && K != 1) {
            Brain g = new Brain(resIdx, widthIdx, 1, 1, 1);
            try { if (in.readInt() != resIdx || in.readInt() != widthIdx || in.readInt() != g.P.length || !g.readBody(in)) return false; migrate(g); return true; }
            finally { g.shutdown(); }
        }
        if (magic != (K == 1 ? MAGIC_GREY : MAGIC_COLOUR) || in.readInt() != resIdx || in.readInt() != widthIdx || in.readInt() != P.length) return false;
        return readBody(in);
    }
    /** reads parameters and Adam moments; a saved brain whose learning had blown up (NaN/infinity) is refused and this one is left as it was */
    private boolean readBody(DataInputStream in) throws IOException {
        int t1 = in.readInt(); float[] p = new float[P.length], m1 = new float[P.length], v1 = new float[P.length];
        for (int k = 0; k < P.length; k++) p[k] = in.readFloat();
        for (int k = 0; k < P.length; k++) m1[k] = in.readFloat();
        for (int k = 0; k < P.length; k++) v1[k] = in.readFloat();
        if (!allFinite(p) || !allFinite(m1) || !allFinite(v1)) return false;
        t = t1; System.arraycopy(p, 0, P, 0, P.length); System.arraycopy(m1, 0, m, 0, P.length); System.arraycopy(v1, 0, v, 0, P.length);
        if (T != null) System.arraycopy(P, 0, T, 0, encEnd);   // the slow encoder isn't saved: it restarts from the loaded one
        return true;
    }
    static boolean allFinite(float[] a) { for (float x : a) if (!Float.isFinite(x)) return false; return true; }
    /** false once learning has blown up (some parameter or Adam moment is NaN/infinite) */
    public boolean finite() { return allFinite(P) && allFinite(m) && allFinite(v); }
    /** copy a grey brain's knowledge into this colour brain (same sizes): brightness in, brightness out; colour starts at zero */
    void migrate(Brain g) {
        java.util.Arrays.fill(m, 0); java.util.Arrays.fill(v, 0); t = g.t;
        List<Conv> a = convs(), b = g.convs();
        for (int q = 0; q < a.size(); q++) {
            Conv c = a.get(q), o = b.get(q);
            for (int co = 0; co < c.co; co++) {
                P[c.bOff + co] = co < o.co ? g.P[o.bOff + co] : 0;
                for (int ci = 0; ci < c.ci; ci++) for (int k = 0; k < 9; k++)
                    P[c.off + (co * c.ci + ci) * 9 + k] = co < o.co && ci < o.ci ? g.P[o.off + (co * o.ci + ci) * 9 + k] : 0;
            }
        }
        System.arraycopy(g.P, g.offG, P, offG, offBb + C2 - offG);   // movement modulation (FiLM): same layout
    }
    public void shutdown() { pool.shutdownNow(); }
}
