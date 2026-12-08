package org.minibrain.egorecorder;

/**
 * The ear: turns microphone samples into a short "sound picture" (a log-mel spectrogram, like the cochlea's frequency bands)
 * and remembers the last ~25 s of it with timestamps, so each remembered view can be paired with what was heard at that moment.
 * Pure Java (no Android), fed by whatever records the sound.
 */
public final class Hearing {
    public static final int RATE = 16000, HOP = 512, NFFT = 1024, BANDS = 24;
    /** a moment's sound: 4 slices of ~128 ms (0.5 s in all, ending ~0.13 s after the view) × 24 bands */
    public static final int SLICES = 4, PER_SLICE = 4, DIM = SLICES * BANDS;
    static final int MAXM = 800;   // remembered mel frames (32 ms each): ~25 s

    private final float[][] mel = new float[MAXM][];
    private final long[] melT = new long[MAXM];
    private long mN = 0;
    private final float[] win = new float[NFFT], re = new float[NFFT], im = new float[NFFT];
    private final float[][] fb = new float[BANDS][NFFT / 2 + 1];
    private final short[] hist = new short[NFFT]; private int histFill = 0;
    // running statistics per band, to present the brain with normalised sound (and to know what "quiet" is here)
    private final double[] mean = new double[BANDS], var = new double[BANDS];
    private double loudMean = 0, loudVar = 1; private long seen = 0;

    public Hearing() {
        for (int i = 0; i < NFFT; i++) win[i] = (float) (0.5 - 0.5 * Math.cos(2 * Math.PI * i / NFFT));
        double lo = mel(60), hi = mel(7600); double[] edges = new double[BANDS + 2];
        for (int b = 0; b < BANDS + 2; b++) edges[b] = imel(lo + (hi - lo) * b / (BANDS + 1)) * NFFT / RATE;
        for (int b = 0; b < BANDS; b++) for (int k = 0; k <= NFFT / 2; k++) {
            double w = k < edges[b + 1] ? (k - edges[b]) / (edges[b + 1] - edges[b]) : (edges[b + 2] - k) / (edges[b + 2] - edges[b + 1]);
            fb[b][k] = (float) Math.max(0, w);
        }
        for (int b = 0; b < BANDS; b++) var[b] = 1;
    }
    static double mel(double f) { return 2595 * Math.log10(1 + f / 700); }
    static double imel(double m) { return 700 * (Math.pow(10, m / 2595) - 1); }

    /** Feed HOP new samples (16 kHz mono) that ended at time tEndNs (elapsed-realtime clock). */
    public void add(short[] pcm, int off, long tEndNs) {
        System.arraycopy(hist, HOP, hist, 0, NFFT - HOP);
        System.arraycopy(pcm, off, hist, NFFT - HOP, HOP);
        histFill = Math.min(NFFT, histFill + HOP);
        if (histFill < NFFT) return;
        for (int i = 0; i < NFFT; i++) { re[i] = hist[i] / 32768f * win[i]; im[i] = 0; }
        fft(re, im);
        float[] m = new float[BANDS]; double loud = 0;
        for (int b = 0; b < BANDS; b++) {
            double e = 1e-10; float[] w = fb[b];
            for (int k = 0; k <= NFFT / 2; k++) if (w[k] > 0) e += w[k] * (re[k] * re[k] + im[k] * im[k]);
            m[b] = (float) Math.log(e); loud += m[b];
        }
        loud /= BANDS;
        synchronized (this) {
            // slow running stats (~30 s memory), quick start
            double a = Math.max(1.0 / 1000, 1.0 / (seen + 1)); seen++;
            for (int b = 0; b < BANDS; b++) { double d = m[b] - mean[b]; mean[b] += a * d; var[b] += a * (d * d - var[b]); }
            double d = loud - loudMean; loudMean += a * d; loudVar += a * (d * d - loudVar);
            int k = (int) (mN % MAXM); mel[k] = m; melT[k] = tEndNs - (long) (HOP * 1e9 / RATE); mN++;
        }
    }

    /** What was heard around time tNs (the view's time): DIM normalised numbers, or null if not heard (yet / any more). */
    public float[] around(long tNs) { return around(tNs, null); }
    /** also returns, in loud[0], how much louder than usual that moment was (in standard deviations) */
    public synchronized float[] around(long tNs, float[] loud) {
        if (mN < SLICES * PER_SLICE + 2) return null;
        long lo = Math.max(0, mN - MAXM + 1);
        // index of the last frame at or before tNs + 128 ms
        long tEnd = tNs + 128_000_000L, end = -1;
        for (long q = mN - 1; q >= lo; q--) { if (melT[(int) (q % MAXM)] <= tEnd) { end = q; break; } }
        if (end < 0 || end - lo < SLICES * PER_SLICE - 1 || tEnd - melT[(int) (end % MAXM)] > 100_000_000L) return null;
        float[] o = new float[DIM]; double ld = 0;
        long start = end - SLICES * PER_SLICE + 1;
        for (int s = 0; s < SLICES; s++) for (int p = 0; p < PER_SLICE; p++) {
            float[] m = mel[(int) ((start + s * PER_SLICE + p) % MAXM)];
            double l = 0; for (int b = 0; b < BANDS; b++) { o[s * BANDS + b] += (float) ((m[b] - mean[b]) / Math.sqrt(var[b] + 1e-3) / PER_SLICE); l += m[b]; }
            ld = Math.max(ld, (l / BANDS - loudMean) / Math.sqrt(loudVar + 1e-3));
        }
        if (loud != null) loud[0] = (float) ld;
        return o;
    }
    public synchronized long frames() { return mN; }

    /** in-place radix-2 FFT (n a power of two) */
    static void fft(float[] re, float[] im) {
        int n = re.length;
        for (int i = 1, j = 0; i < n; i++) { int bit = n >> 1; for (; (j & bit) != 0; bit >>= 1) j ^= bit; j ^= bit;
            if (i < j) { float t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; } }
        for (int len = 2; len <= n; len <<= 1) {
            double ang = -2 * Math.PI / len; float wr = (float) Math.cos(ang), wi = (float) Math.sin(ang);
            for (int i = 0; i < n; i += len) { float cr = 1, ci = 0;
                for (int k = 0; k < len / 2; k++) {
                    int a = i + k, b = a + len / 2;
                    float xr = re[b] * cr - im[b] * ci, xi = re[b] * ci + im[b] * cr;
                    re[b] = re[a] - xr; im[b] = im[a] - xi; re[a] += xr; im[a] += xi;
                    float t = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = t;
                } }
        }
    }
}
