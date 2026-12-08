package org.minibrain.egorecorder;
import java.util.Random;
/** Unsupervised segmentation from a predictive brain. Pure Java (shared by app and tests). */
public final class Seg {
    /** Objects that move on their own: where prediction error stands out from the frame's typical error. Returns 0/1 mask. */
    public static int[] surpriseMask(float[] surprise, int S, float k) {
        int n = S * S; float[] sm = new float[n];
        for (int y = 0; y < S; y++) for (int x = 0; x < S; x++) {
            float acc = 0; int c = 0;
            for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) { int yy = y + dy, xx = x + dx; if (yy < 0 || xx < 0 || yy >= S || xx >= S) continue; acc += surprise[yy * S + xx]; c++; }
            sm[y * S + x] = acc / c;
        }
        float[] sorted = sm.clone(); java.util.Arrays.sort(sorted);
        float med = sorted[n / 2], p90 = sorted[(int) (n * 0.9)];
        float thr = Math.max(k * med, med + 1.5f * (p90 - med)) + 1e-3f;
        int[] m = new int[n]; for (int i = 0; i < n; i++) m[i] = sm[i] > thr ? 1 : 0;
        return dropSpecks(m, S, 4);
    }

    /** Removes connected blobs (4-neighbour) of 1s smaller than minSize pixels from a 0/1 mask, in place; returns it. */
    public static int[] dropSpecks(int[] m, int S, int minSize) {
        int n = S * S; int[] lab = new int[n]; int L = 0; int[] st = new int[n], members = new int[n];
        for (int i = 0; i < n; i++) if (m[i] == 1 && lab[i] == 0) {
            L++; int sp = 0, cnt = 0; st[sp++] = i; lab[i] = L;
            while (sp > 0) { int q = st[--sp]; members[cnt++] = q; int y = q / S, x = q % S;
                int[] nb = {y > 0 ? q - S : -1, y < S - 1 ? q + S : -1, x > 0 ? q - 1 : -1, x < S - 1 ? q + 1 : -1};
                for (int r : nb) if (r >= 0 && m[r] == 1 && lab[r] == 0) { lab[r] = L; st[sp++] = r; } }
            if (cnt < minSize) for (int c = 0; c < cnt; c++) m[members[c]] = 0;
        }
        return m;
    }

    /** Surprise discounted where errors are expected anyway: along strong edges of the prediction. */
    public static float[] edgeNormalised(float[] surprise, float[] pred, int S) {
        float[] o = new float[S * S];
        for (int y = 0; y < S; y++) for (int x = 0; x < S; x++) {
            int i = y * S + x; float gx = 0, gy = 0;
            if (x > 0 && x < S - 1) gx = (pred[i + 1] - pred[i - 1]) * 0.5f;
            if (y > 0 && y < S - 1) gy = (pred[i + S] - pred[i - S]) * 0.5f;
            o[i] = surprise[i] / (0.06f + (float) Math.sqrt(gx * gx + gy * gy));
        }
        return o;
    }

    /** k-means on per-pixel features plus a little position, warm-started from previous centres for stable colours. */
    public static final class KMeans {
        final int K; float[][] cent; final float posW; final Random r = new Random(3);
        public KMeans(int K, float posW) { this.K = K; this.posW = posW; }
        public int[] run(float[][] f, int S, int iters) {
            int n = f.length, D = f[0].length + 2;
            float[][] z = new float[n][D];
            for (int i = 0; i < n; i++) { System.arraycopy(f[i], 0, z[i], 0, D - 2); z[i][D - 2] = posW * (i % S) / S; z[i][D - 1] = posW * (i / S) / S; }
            if (cent == null || cent[0].length != D) { // k-means++ init
                cent = new float[K][]; cent[0] = z[r.nextInt(n)].clone();
                for (int k = 1; k < K; k++) { double[] d = new double[n]; double tot = 0;
                    for (int i = 0; i < n; i++) { double best = 1e18; for (int j = 0; j < k; j++) best = Math.min(best, dist(z[i], cent[j])); d[i] = best; tot += best; }
                    double u = r.nextDouble() * tot; int pick = n - 1; for (int i = 0; i < n; i++) { u -= d[i]; if (u <= 0) { pick = i; break; } }
                    cent[k] = z[pick].clone(); }
            }
            int[] lab = new int[n];
            for (int it = 0; it < iters; it++) {
                float[][] sum = new float[K][D]; int[] cnt = new int[K];
                for (int i = 0; i < n; i++) { int b = 0; double bd = 1e18; for (int k = 0; k < K; k++) { double d = dist(z[i], cent[k]); if (d < bd) { bd = d; b = k; } }
                    lab[i] = b; cnt[b]++; for (int q = 0; q < D; q++) sum[b][q] += z[i][q]; }
                for (int k = 0; k < K; k++) if (cnt[k] > 0) for (int q = 0; q < D; q++) cent[k][q] = sum[k][q] / cnt[k];
                    else cent[k] = z[r.nextInt(n)].clone();
            }
            return lab;
        }
        static double dist(float[] a, float[] b) { double s = 0; for (int q = 0; q < a.length; q++) { double d = a[q] - b[q]; s += d * d; } return s; }
    }
}
