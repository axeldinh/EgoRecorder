package org.minibrain.egorecorder;

import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

/**
 * A brain that learns *descriptions* of what it sees, not pixels (a dense joint-embedding predictive architecture).
 *
 * Encoder: image (S×S) → 8×8 grid of D-dimensional descriptions (one per patch of the view).
 * Predictor: descriptions now + the phone's movement → descriptions 0.1–0.5 s later.
 * Loss (VICReg; Bardes, Ponce & LeCun 2022), over all patches of the batch:
 *   invariance  : predicted descriptions should match the actual later ones
 *   variance    : every feature must keep a spread (std ≥ 1) across patches — prevents collapse
 *   covariance  : features must not duplicate each other
 * Because the later view shows the same things from a slightly different angle and light, the descriptions learn
 * what stays the same about a thing as the viewpoint changes — the basis for recognising it from other sides,
 * and for grouping patches that belong together (segmentation) without being told what to look for.
 */
public final class WorldBrain {
    public static final int G = 8;                    // description grid
    public static final int[] RES = Brain.RES;
    public static final String[] RES_NAMES = Brain.RES_NAMES;
    public static final int[][] WIDTHS = {{8, 16, 16}, {16, 32, 32}, {24, 48, 48}, {32, 64, 64}, {48, 96, 96}};   // C1, C2, D (same C1, C2 as Brain's sizes)
    public static final String[] WIDTH_NAMES = Brain.WIDTH_NAMES;
    static final float LAM = 25f, MU = 25f, NU = 1f;

    public final int S, C1, C2, D, L, resIdx, widthIdx;
    final float[] P, m, v; int t = 0; float lr = 1e-3f;
    final Brain.Conv cin, proj, p1, p2, p3; final Brain.Conv[] down;
    final int offG, offGb, offB, offBb, E, offW1, offB1, offW2, offB2;
    final ExecutorService pool; final int threads;
    private float[][] grads;
    public float lastInv, lastVar, lastCov;

    public WorldBrain(int resIdx, int widthIdx, long seed, int threads) {
        this.resIdx = resIdx; this.widthIdx = widthIdx;
        S = RES[resIdx]; C1 = WIDTHS[widthIdx][0]; C2 = WIDTHS[widthIdx][1]; D = WIDTHS[widthIdx][2];
        int l = 0; for (int s = S; s > G; s /= 2) l++; L = l;
        int off = 0;
        cin = new Brain.Conv(1, C1, 1, off); off += cin.size();
        down = new Brain.Conv[L + 1];
        for (int k = 1; k <= L; k++) { down[k] = new Brain.Conv(k == 1 ? C1 : C2, C2, 2, off); off += down[k].size(); }
        proj = new Brain.Conv(C2, D, 1, off); off += proj.size();
        p1 = new Brain.Conv(D, C2, 1, off); off += p1.size();
        p2 = new Brain.Conv(C2, C2, 1, off); off += p2.size();
        p3 = new Brain.Conv(C2, D, 1, off); off += p3.size();
        offG = off; off += D * Brain.A; offGb = off; off += D; offB = off; off += D * Brain.A; offBb = off; off += D;
        E = 4 * D;   // expander (VICReg): the rules act on a wider projection; the description itself is what we keep
        offW1 = off; off += E * D; offB1 = off; off += E; offW2 = off; off += E * E; offB2 = off; off += E;
        P = new float[off]; m = new float[off]; v = new float[off];
        Random r = new Random(seed);
        for (Brain.Conv c : convs()) c.init(P, r, c == p3 ? 0.1f : 1f);
        for (int k = 0; k < E * D; k++) P[offW1 + k] = (float) (r.nextGaussian() * Math.sqrt(2.0 / D));
        for (int k = 0; k < E * E; k++) P[offW2 + k] = (float) (r.nextGaussian() * Math.sqrt(1.0 / E));
        this.threads = Math.max(1, threads);
        pool = Executors.newFixedThreadPool(this.threads);
    }

    List<Brain.Conv> convs() {
        List<Brain.Conv> l = new ArrayList<>(); l.add(cin);
        for (int k = 1; k <= L; k++) l.add(down[k]);
        l.add(proj); l.add(p1); l.add(p2); l.add(p3); return l;
    }
    public int paramCount() { return P.length; }
    int hs(int k) { return S >> k; }

    // ------------------------------------------------------------------ encoder
    final class Enc {
        final float[] x; float[][] e; float[] z;
        Enc(float[] x) { this.x = x; }
        float[] forward() {
            e = new float[L + 1][];
            e[0] = cin.fwd(P, x, S); Brain.relu(e[0]);
            for (int k = 1; k <= L; k++) { e[k] = down[k].fwd(P, e[k - 1], hs(k - 1)); Brain.relu(e[k]); }
            z = proj.fwd(P, e[L], G);
            return z;
        }
        void backward(float[] dz, float[] g) {
            float[] d = proj.bwd(P, g, e[L], G, dz);
            for (int k = L; k >= 1; k--) { Brain.reluBack(d, e[k]); d = down[k].bwd(P, g, e[k - 1], hs(k - 1), d); }
            Brain.reluBack(d, e[0]);
            cin.bwdWeights(P, g, x, S, d);
        }
    }

    // ------------------------------------------------------------------ predictor (descriptions + movement → later descriptions)
    final class Pred {
        final float[] z, a; float[] gam, f, h1, h2, out;
        Pred(float[] z, float[] a) { this.z = z; this.a = a; }
        float[] forward() {
            int n = G * G; gam = new float[D]; float[] bet = new float[D];
            for (int c = 0; c < D; c++) {
                float gs = 1 + P[offGb + c], bs = P[offBb + c];
                for (int k = 0; k < Brain.A; k++) { gs += P[offG + c * Brain.A + k] * a[k]; bs += P[offB + c * Brain.A + k] * a[k]; }
                gam[c] = gs; bet[c] = bs;
            }
            f = new float[D * n];
            for (int c = 0; c < D; c++) for (int k = 0; k < n; k++) f[c * n + k] = z[c * n + k] * gam[c] + bet[c];
            h1 = p1.fwd(P, f, G); Brain.relu(h1);
            h2 = p2.fwd(P, h1, G); Brain.relu(h2);
            out = p3.fwd(P, h2, G);
            for (int k = 0; k < out.length; k++) out[k] += z[k];
            return out;
        }
        /** returns d(z) */
        float[] backward(float[] dout, float[] g) {
            int n = G * G;
            float[] dh2 = p3.bwd(P, g, h2, G, dout); Brain.reluBack(dh2, h2);
            float[] dh1 = p2.bwd(P, g, h1, G, dh2); Brain.reluBack(dh1, h1);
            float[] df = p1.bwd(P, g, f, G, dh1);
            float[] dz = dout.clone();
            for (int c = 0; c < D; c++) {
                float dg = 0, db = 0;
                for (int k = 0; k < n; k++) { int q = c * n + k; dg += df[q] * z[q]; db += df[q]; dz[q] += df[q] * gam[c]; }
                g[offGb + c] += dg; g[offBb + c] += db;
                for (int k = 0; k < Brain.A; k++) { g[offG + c * Brain.A + k] += dg * a[k]; g[offB + c * Brain.A + k] += db * a[k]; }
            }
            return dz;
        }
    }

    /** VICReg variance + covariance on a set of descriptions (rows = all patches of the batch). Adds gradients into dz; returns {var, cov}. */
    float[] regularise(float[][] zs, float[][] dz, int n) { return regularise(zs, dz, n, D); }
    float[] regularise(float[][] zs, float[][] dz, int n, int D) {
        int B = zs.length, N = B * n;
        double[] mean = new double[D];
        for (float[] z : zs) for (int c = 0; c < D; c++) for (int k = 0; k < n; k++) mean[c] += z[c * n + k];
        for (int c = 0; c < D; c++) mean[c] /= N;
        double[][] C = new double[D][D];
        for (float[] z : zs) for (int k = 0; k < n; k++) for (int c = 0; c < D; c++) {
            double xc = z[c * n + k] - mean[c]; if (xc == 0) continue;
            for (int c2 = c; c2 < D; c2++) C[c][c2] += xc * (z[c2 * n + k] - mean[c2]);
        }
        for (int c = 0; c < D; c++) for (int c2 = c; c2 < D; c2++) { C[c][c2] /= (N - 1); C[c2][c] = C[c][c2]; }
        double var = 0, cov = 0; double[] std = new double[D];
        for (int c = 0; c < D; c++) { std[c] = Math.sqrt(C[c][c] + 1e-4); var += Math.max(0, 1 - std[c]); }
        for (int c = 0; c < D; c++) for (int c2 = 0; c2 < D; c2++) if (c != c2) cov += C[c][c2] * C[c][c2];
        var /= D; cov /= D;
        for (int b = 0; b < B; b++) {
            float[] z = zs[b], g = dz[b];
            for (int k = 0; k < n; k++) for (int c = 0; c < D; c++) {
                double xc = z[c * n + k] - mean[c];
                double gr = 0;
                if (std[c] < 1) gr += -MU / D * xc / ((N - 1) * std[c]);
                double s = 0; for (int c2 = 0; c2 < D; c2++) if (c2 != c) s += C[c][c2] * (z[c2 * n + k] - mean[c2]);
                gr += NU * 4.0 / (D * (N - 1.0)) * s;
                g[c * n + k] += (float) gr;
            }
        }
        return new float[]{(float) var, (float) cov};
    }

    /** Full loss and gradient for a batch of (view, movement, later view). G (length P) receives the summed gradient. Returns total loss. */
    float lossAndGrad(float[][] xa, float[][] as, float[][] xb, float[] Gout) {
        final int B = xa.length, T = Math.min(threads, B);
        if (grads == null || grads.length < T || grads[0].length != P.length) grads = new float[T][P.length];
        final Enc[] ea = new Enc[B], eb = new Enc[B]; final Pred[] pr = new Pred[B];
        final float[][] za = new float[B][], zb = new float[B][], zh = new float[B][];
        runParallel(T, wi -> { for (int b = wi; b < B; b += T) {
            ea[b] = new Enc(xa[b]); za[b] = ea[b].forward(); eb[b] = new Enc(xb[b]); zb[b] = eb[b].forward();
            pr[b] = new Pred(za[b], as[b]); zh[b] = pr[b].forward(); } });
        int n = G * G;
        final float[][] dzh = new float[B][D * n], dza = new float[B][D * n], dzb = new float[B][D * n];
        double inv = 0;
        for (int b = 0; b < B; b++) for (int q = 0; q < D * n; q++) {
            float e = zh[b][q] - zb[b][q]; inv += e * e;
            float gq = 2 * e * LAM / (B * n); dzh[b][q] = gq; dzb[b][q] = -gq;
        }
        inv /= B * n;
        float[] ra = regularise(za, dza, n), rb = regularise(zb, dzb, n);
        lastInv = (float) inv; lastVar = (ra[0] + rb[0]) / 2; lastCov = (ra[1] + rb[1]) / 2;
        float loss = (float) (LAM * inv) + MU * (ra[0] + rb[0]) + NU * (ra[1] + rb[1]);
        runParallel(T, wi -> { float[] g = grads[wi]; Arrays.fill(g, 0f);
            for (int b = wi; b < B; b += T) {
                float[] dz = pr[b].backward(dzh[b], g);
                for (int q = 0; q < dz.length; q++) dz[q] += dza[b][q];
                ea[b].backward(dz, g); eb[b].backward(dzb[b], g);
            } });
        Arrays.fill(Gout, 0f);
        for (int w = 0; w < T; w++) { float[] g = grads[w]; for (int k = 0; k < P.length; k++) Gout[k] += g[k]; }
        return loss;
    }

    /**
     * Temporal-contiguity objective: two crops of the view, up to a second apart, should get the same overall description
     * (average over the 8×8 grid), while descriptions stay varied (variance) and non-redundant (covariance) across the batch.
     */
    float lossAndGradGlobal(float[][] xa, float[][] xb, float[] Gout) {
        final int B = xa.length, T = Math.min(threads, B), n = G * G;
        if (grads == null || grads.length < T || grads[0].length != P.length) grads = new float[T][P.length];
        final Enc[] ea = new Enc[B], eb = new Enc[B];
        final float[][] pa = new float[B][D], pb = new float[B][D];
        runParallel(T, wi -> { for (int b = wi; b < B; b += T) {
            ea[b] = new Enc(xa[b]); float[] za = ea[b].forward(); eb[b] = new Enc(xb[b]); float[] zb = eb[b].forward();
            for (int c = 0; c < D; c++) { float sa = 0, sb = 0; for (int k = 0; k < n; k++) { sa += za[c * n + k]; sb += zb[c * n + k]; } pa[b][c] = sa / n; pb[b][c] = sb / n; } } });
        final float[][] ha = new float[B][E], hb = new float[B][E], qa = new float[B][E], qb = new float[B][E];
        for (int b = 0; b < B; b++) { expand(pa[b], ha[b], qa[b]); expand(pb[b], hb[b], qb[b]); }
        final float[][] dqa = new float[B][E], dqb = new float[B][E];
        double inv = 0;
        for (int b = 0; b < B; b++) for (int c = 0; c < E; c++) { float e = qa[b][c] - qb[b][c]; inv += e * e; float gq = 2 * e * LAM / B; dqa[b][c] = gq; dqb[b][c] = -gq; }
        inv /= B;
        float[] ra = regularise(qa, dqa, 1, E), rb = regularise(qb, dqb, 1, E);
        float[] Gexp = new float[P.length];
        final float[][] dpa = new float[B][], dpb = new float[B][];
        for (int b = 0; b < B; b++) { dpa[b] = expandBack(pa[b], ha[b], dqa[b], Gexp); dpb[b] = expandBack(pb[b], hb[b], dqb[b], Gexp); }
        lastInv = (float) inv; lastVar = (ra[0] + rb[0]) / 2; lastCov = (ra[1] + rb[1]) / 2;
        float loss = (float) (LAM * inv) + MU * (ra[0] + rb[0]) + NU * (ra[1] + rb[1]);
        runParallel(T, wi -> { float[] g = grads[wi]; Arrays.fill(g, 0f);
            for (int b = wi; b < B; b += T) {
                float[] dza = new float[D * n], dzb = new float[D * n];
                for (int c = 0; c < D; c++) for (int k = 0; k < n; k++) { dza[c * n + k] = dpa[b][c] / n; dzb[c * n + k] = dpb[b][c] / n; }
                ea[b].backward(dza, g); eb[b].backward(dzb, g);
            } });
        System.arraycopy(Gexp, 0, Gout, 0, P.length);
        for (int w = 0; w < T; w++) { float[] g = grads[w]; for (int k = 0; k < P.length; k++) Gout[k] += g[k]; }
        return loss;
    }

    void expand(float[] p, float[] h, float[] q) {
        for (int i = 0; i < E; i++) { float s = P[offB1 + i]; for (int j = 0; j < D; j++) s += P[offW1 + i * D + j] * p[j]; h[i] = s > 0 ? s : 0; }
        for (int i = 0; i < E; i++) { float s = P[offB2 + i]; for (int j = 0; j < E; j++) s += P[offW2 + i * E + j] * h[j]; q[i] = s; }
    }
    /** accumulates expander grads into g; returns d(p) */
    float[] expandBack(float[] p, float[] h, float[] dq, float[] g) {
        float[] dh = new float[E], dp = new float[D];
        for (int i = 0; i < E; i++) { float d = dq[i]; g[offB2 + i] += d; for (int j = 0; j < E; j++) { g[offW2 + i * E + j] += d * h[j]; dh[j] += P[offW2 + i * E + j] * d; } }
        for (int i = 0; i < E; i++) { if (h[i] <= 0) continue; float d = dh[i]; g[offB1 + i] += d; for (int j = 0; j < D; j++) { g[offW1 + i * D + j] += d * p[j]; dp[j] += P[offW1 + i * D + j] * d; } }
        return dp;
    }

    /**
     * One step of learning which sights go with which sounds: views x (whole frames) and what was heard then.
     * The head's gradient trains the head; its pull on the patch descriptions trains this encoder. Returns the loss.
     */
    public float trainAudio(float[][] x, float[][] snd, AudioHead h) {
        final int B = x.length, T = Math.min(threads, B), n = G * G;
        if (grads == null || grads.length < T || grads[0].length != P.length) grads = new float[T][P.length];
        if (Gbuf == null) Gbuf = new float[P.length];
        final Enc[] en = new Enc[B]; final float[][] z = new float[B][];
        runParallel(T, wi -> { for (int b = wi; b < B; b += T) { en[b] = new Enc(x[b]); z[b] = en[b].forward(); } });
        final float[][] dz = new float[B][D * n]; float[] gh = new float[h.paramCount()];
        float loss = h.lossAndGrad(z, snd, dz, gh);
        runParallel(T, wi -> { float[] g = grads[wi]; Arrays.fill(g, 0f); for (int b = wi; b < B; b += T) en[b].backward(dz[b], g); });
        Arrays.fill(Gbuf, 0f);
        for (int w = 0; w < T; w++) { float[] g = grads[w]; for (int k = 0; k < P.length; k++) Gbuf[k] += g[k]; }
        adam(); h.adam(gh);
        return loss;
    }

    /** One Adam step of the temporal-contiguity objective. */
    public float trainGlobal(float[][] xa, float[][] xb) {
        if (Gbuf == null) Gbuf = new float[P.length];
        float loss = lossAndGradGlobal(xa, xb, Gbuf);
        adam();
        return loss;
    }

    private void adam() {
        t++;
        final float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
        float c1b = 1 - (float) Math.pow(b1, t), c2b = 1 - (float) Math.pow(b2, t);
        for (int k = 0; k < P.length; k++) {
            float gk = Gbuf[k];
            m[k] = b1 * m[k] + (1 - b1) * gk; v[k] = b2 * v[k] + (1 - b2) * gk * gk;
            P[k] -= lr * (m[k] / c1b) / ((float) Math.sqrt(v[k] / c2b) + eps);
        }
    }

    interface Job { void run(int worker); }
    void runParallel(int T, Job j) {
        List<Future<?>> fs = new ArrayList<>();
        for (int w = 0; w < T; w++) { final int wi = w; fs.add(pool.submit(() -> j.run(wi))); }
        try { for (Future<?> f : fs) f.get(); } catch (Exception e) { throw new RuntimeException(e); }
    }

    private float[] Gbuf;
    /** One Adam step; returns the total loss. */
    public float train(float[][] xa, float[][] as, float[][] xb) {
        if (Gbuf == null) Gbuf = new float[P.length];
        float loss = lossAndGrad(xa, as, xb, Gbuf);
        t++;
        final float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
        float c1b = 1 - (float) Math.pow(b1, t), c2b = 1 - (float) Math.pow(b2, t);
        for (int k = 0; k < P.length; k++) {
            float gk = Gbuf[k];
            m[k] = b1 * m[k] + (1 - b1) * gk; v[k] = b2 * v[k] + (1 - b2) * gk * gk;
            P[k] -= lr * (m[k] / c1b) / ((float) Math.sqrt(v[k] / c2b) + eps);
        }
        return loss;
    }

    /** Descriptions of a view: D × 8 × 8 (channel-major). */
    public float[] describe(float[] x) { return new Enc(x).forward(); }
    /** Deeper encoder features before the projection: C2 × 8 × 8 (often better for recognition). */
    public float[] describeDeep(float[] x) { Enc e = new Enc(x); e.forward(); return e.e[L]; }

    public float[] firstFilters() { float[] f = new float[C1 * 9]; System.arraycopy(P, cin.off, f, 0, f.length); return f; }
    public int steps() { return t; }

    public void save(DataOutputStream o) throws IOException {
        o.writeInt(0xB7B1); o.writeInt(resIdx); o.writeInt(widthIdx); o.writeInt(P.length); o.writeInt(t);
        for (float p : P) o.writeFloat(p); for (float p : m) o.writeFloat(p); for (float p : v) o.writeFloat(p);
    }
    public boolean load(DataInputStream in) throws IOException {
        if (in.readInt() != 0xB7B1 || in.readInt() != resIdx || in.readInt() != widthIdx || in.readInt() != P.length) return false;
        t = in.readInt();
        for (int k = 0; k < P.length; k++) P[k] = in.readFloat();
        for (int k = 0; k < P.length; k++) m[k] = in.readFloat();
        for (int k = 0; k < P.length; k++) v[k] = in.readFloat();
        return true;
    }
    /**
     * Starts this encoder from a Learn brain's (same detail and layer widths): its first layer's brightness filters and its
     * downsampling layers are copied, so a new Objects brain begins with the edges and textures Learn already found.
     * Returns false (nothing changed) if the shapes differ.
     */
    public boolean initFrom(Brain b) {
        if (b.S != S || b.C1 != C1 || b.C2 != C2 || b.L != L) return false;
        for (int o = 0; o < C1; o++) {
            System.arraycopy(b.P, b.cin.off + o * b.K * 9, P, cin.off + o * 9, 9);
            float bias = b.P[b.cin.bOff + o];   // a grey view has neutral (0.5) colour planes: fold them into the bias
            for (int k = 9; k < b.K * 9; k++) bias += 0.5f * b.P[b.cin.off + o * b.K * 9 + k];
            P[cin.bOff + o] = bias;
        }
        for (int k = 1; k <= L; k++) System.arraycopy(b.P, b.down[k].off, P, down[k].off, down[k].size());
        return true;
    }

    public void shutdown() { pool.shutdownNow(); }
}
