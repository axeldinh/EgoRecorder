package org.minibrain.egorecorder;

import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.util.Random;

/**
 * Learns which sights go with which sounds (audio-visual correspondence; Arandjelović & Zisserman 2017/2018),
 * without labels: in a batch of moments, each view should match the sound heard at that moment better than the sounds
 * of the other moments (contrastive, both directions).
 *
 * The view side keeps its 8×8 grid: each patch's description is compared with the sound, and the match of a view is a
 * soft maximum over its patches. So the brain has to find *where* in the view the sound comes from, and the per-patch
 * match is a map of the sound's source (a dog barking, a tap running, a voice) — a grouping cue for segmentation that
 * needs no movement. Gradients flow into the shared visual encoder (WorldBrain), so sounding things shape its descriptions.
 *
 * Its own small set of parameters and Adam state, saved separately so older brains still load.
 */
public final class AudioHead {
    public static final int E = 32, H = 64, IN = Hearing.DIM;
    static final float TAU = 0.1f;
    public final int D, n;           // description width, patches per view
    final float[] P, m, v; int t = 0; float lr = 1e-3f;
    final int oW1, oB1, oW2, oB2, oWv, oBv;
    public float lastLoss, lastAcc;  // running match rate: how often a view picks its own sound out of the batch

    public AudioHead(int D, int n, long seed) {
        this.D = D; this.n = n;
        int o = 0; oW1 = o; o += H * IN; oB1 = o; o += H; oW2 = o; o += E * H; oB2 = o; o += E; oWv = o; o += E * D; oBv = o; o += E;
        P = new float[o]; m = new float[o]; v = new float[o];
        Random r = new Random(seed);
        for (int k = 0; k < H * IN; k++) P[oW1 + k] = (float) (r.nextGaussian() * Math.sqrt(2.0 / IN));
        for (int k = 0; k < E * H; k++) P[oW2 + k] = (float) (r.nextGaussian() * Math.sqrt(1.0 / H));
        for (int k = 0; k < E * D; k++) P[oWv + k] = (float) (r.nextGaussian() * Math.sqrt(1.0 / D));
    }
    public int paramCount() { return P.length; }

    // ---- sound → unit vector
    final class Snd { final float[] f, h = new float[H], a = new float[E]; float na; Snd(float[] f) { this.f = f; } }
    Snd sound(float[] f) {
        Snd s = new Snd(f);
        for (int i = 0; i < H; i++) { float q = P[oB1 + i]; int w = oW1 + i * IN; for (int j = 0; j < IN; j++) q += P[w + j] * f[j]; s.h[i] = q > 0 ? q : 0; }
        double nn = 1e-12;
        for (int i = 0; i < E; i++) { float q = P[oB2 + i]; int w = oW2 + i * H; for (int j = 0; j < H; j++) q += P[w + j] * s.h[j]; s.a[i] = q; nn += q * q; }
        s.na = (float) Math.sqrt(nn); for (int i = 0; i < E; i++) s.a[i] /= s.na;
        return s;
    }
    // ---- patch descriptions (D × n, channel-major) → n unit vectors (n × E)
    final class Vis { final float[] z; final float[][] u; final float[] nu; Vis(float[] z) { this.z = z; u = new float[n][E]; nu = new float[n]; } }
    Vis view(float[] z) {
        Vis s = new Vis(z);
        for (int k = 0; k < n; k++) {
            float[] u = s.u[k]; double nn = 1e-12;
            for (int i = 0; i < E; i++) { float q = P[oBv + i]; int w = oWv + i * D; for (int c = 0; c < D; c++) q += P[w + c] * z[c * n + k]; u[i] = q; nn += q * q; }
            s.nu[k] = (float) Math.sqrt(nn); for (int i = 0; i < E; i++) u[i] /= s.nu[k];
        }
        return s;
    }

    /**
     * Contrastive loss for a batch of (patch descriptions, sound). Adds d(loss)/d(z) into dz[b] and the head's own gradient
     * into g (length paramCount()). Returns the loss.
     */
    public float lossAndGrad(float[][] zs, float[][] snd, float[][] dz, float[] g) {
        final int B = zs.length;
        Vis[] V = new Vis[B]; Snd[] A = new Snd[B];
        for (int b = 0; b < B; b++) { V[b] = view(zs[b]); A[b] = sound(snd[b]); }
        // S[i][j] = log mean_k exp(sim_ijk),  sim_ijk = (u_ik · a_j) / TAU ;  p[i][j][k] = softmax over k
        double[][] S = new double[B][B]; float[][][] p = new float[B][B][n];
        for (int i = 0; i < B; i++) for (int j = 0; j < B; j++) {
            float[] pk = p[i][j]; float mx = -1e30f;
            for (int k = 0; k < n; k++) { float s = 0; float[] u = V[i].u[k], a = A[j].a; for (int e = 0; e < E; e++) s += u[e] * a[e]; pk[k] = s / TAU; mx = Math.max(mx, pk[k]); }
            double z = 0; for (int k = 0; k < n; k++) { pk[k] = (float) Math.exp(pk[k] - mx); z += pk[k]; }
            for (int k = 0; k < n; k++) pk[k] /= z;
            S[i][j] = mx + Math.log(z / n);
        }
        // symmetric cross-entropy: each view picks its sound, each sound picks its view
        double[][] G = new double[B][B]; double loss = 0; int hit = 0;
        for (int i = 0; i < B; i++) {   // rows
            double mx = -1e30; for (int j = 0; j < B; j++) mx = Math.max(mx, S[i][j]);
            double z = 0; for (int j = 0; j < B; j++) z += Math.exp(S[i][j] - mx);
            loss += -(S[i][i] - mx - Math.log(z));
            int best = 0; for (int j = 0; j < B; j++) { G[i][j] += 0.5 / B * (Math.exp(S[i][j] - mx) / z - (i == j ? 1 : 0)); if (S[i][j] > S[i][best]) best = j; }
            if (best == i) hit++;
        }
        for (int j = 0; j < B; j++) {   // columns
            double mx = -1e30; for (int i = 0; i < B; i++) mx = Math.max(mx, S[i][j]);
            double z = 0; for (int i = 0; i < B; i++) z += Math.exp(S[i][j] - mx);
            loss += -(S[j][j] - mx - Math.log(z));
            for (int i = 0; i < B; i++) G[i][j] += 0.5 / B * (Math.exp(S[i][j] - mx) / z - (i == j ? 1 : 0));
        }
        loss *= 0.5 / B;
        // back through the similarities to the unit vectors
        float[][][] du = new float[B][n][E]; float[][] da = new float[B][E];
        for (int i = 0; i < B; i++) for (int j = 0; j < B; j++) {
            float gij = (float) G[i][j]; if (gij == 0) continue; float[] pk = p[i][j], a = A[j].a;
            for (int k = 0; k < n; k++) { float ds = gij * pk[k] / TAU; if (ds == 0) continue; float[] u = V[i].u[k], dk = du[i][k], dj = da[j];
                for (int e = 0; e < E; e++) { dk[e] += ds * a[e]; dj[e] += ds * u[e]; } }
        }
        // views: normalisation, projection → dz and head gradients
        for (int i = 0; i < B; i++) {
            float[] z = zs[i], dzi = dz[i];
            for (int k = 0; k < n; k++) {
                float[] u = V[i].u[k], d = du[i][k]; float dot = 0; for (int e = 0; e < E; e++) dot += u[e] * d[e];
                for (int e = 0; e < E; e++) {
                    float dv = (d[e] - u[e] * dot) / V[i].nu[k]; if (dv == 0) continue;
                    g[oBv + e] += dv; int w = oWv + e * D;
                    for (int c = 0; c < D; c++) { g[w + c] += dv * z[c * n + k]; dzi[c * n + k] += dv * P[w + c]; }
                }
            }
        }
        // sounds: normalisation, two layers
        for (int j = 0; j < B; j++) {
            Snd s = A[j]; float[] d = da[j]; float dot = 0; for (int e = 0; e < E; e++) dot += s.a[e] * d[e];
            float[] dh = new float[H];
            for (int e = 0; e < E; e++) { float dq = (d[e] - s.a[e] * dot) / s.na; g[oB2 + e] += dq; int w = oW2 + e * H; for (int q = 0; q < H; q++) { g[w + q] += dq * s.h[q]; dh[q] += dq * P[w + q]; } }
            for (int q = 0; q < H; q++) { if (s.h[q] <= 0) continue; float dq = dh[q]; g[oB1 + q] += dq; int w = oW1 + q * IN; for (int f = 0; f < IN; f++) g[w + f] += dq * s.f[f]; }
        }
        lastLoss = (float) loss;
        float acc = (float) hit / B; lastAcc = lastAcc == 0 ? acc : lastAcc + 0.05f * (acc - lastAcc);
        return (float) loss;
    }

    void adam(float[] g) {
        t++; final float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
        float c1 = 1 - (float) Math.pow(b1, t), c2 = 1 - (float) Math.pow(b2, t);
        for (int k = 0; k < P.length; k++) { m[k] = b1 * m[k] + (1 - b1) * g[k]; v[k] = b2 * v[k] + (1 - b2) * g[k] * g[k]; P[k] -= lr * (m[k] / c1) / ((float) Math.sqrt(v[k] / c2) + eps); }
    }

    /** Where in the view the sound seems to come from: one weight per patch (sums to 1). */
    public float[] where(float[] z, float[] snd) {
        Vis V = view(z); Snd A = sound(snd); float[] w = new float[n]; float mx = -1e30f;
        for (int k = 0; k < n; k++) { float s = 0; for (int e = 0; e < E; e++) s += V.u[k][e] * A.a[e]; w[k] = s / TAU; mx = Math.max(mx, w[k]); }
        double tot = 0; for (int k = 0; k < n; k++) { w[k] = (float) Math.exp(w[k] - mx); tot += w[k]; }
        for (int k = 0; k < n; k++) w[k] /= tot;
        return w;
    }

    public void save(DataOutputStream o) throws IOException {
        o.writeInt(0xA0D1); o.writeInt(D); o.writeInt(n); o.writeInt(P.length); o.writeInt(t); o.writeFloat(lastAcc);
        for (float x : P) o.writeFloat(x); for (float x : m) o.writeFloat(x); for (float x : v) o.writeFloat(x);
    }
    public boolean load(DataInputStream in) throws IOException {
        if (in.readInt() != 0xA0D1 || in.readInt() != D || in.readInt() != n || in.readInt() != P.length) return false;
        t = in.readInt(); lastAcc = in.readFloat();
        for (int k = 0; k < P.length; k++) P[k] = in.readFloat(); for (int k = 0; k < P.length; k++) m[k] = in.readFloat(); for (int k = 0; k < P.length; k++) v[k] = in.readFloat();
        return true;
    }
    public int steps() { return t; }
}
