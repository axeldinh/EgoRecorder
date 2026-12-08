package org.minibrain.egorecorder;

/**
 * Trains the Learn brain on a Mac's graphics chip through Apple's Metal Performance Shaders Graph (native library
 * brainmetal, desktop/src/main/native/brainmetal.m). Same maths as Brain; checked against it at start-up.
 * (The Neural Engine can't be used: Apple only lets finished Core ML models run on it, not learning.)
 */
final class MetalBrain implements Trainer {
    static final boolean OK; static final String WHY;
    static {
        boolean ok = false; String why;
        if (!System.getProperty("os.name", "").toLowerCase().contains("mac")) why = "not a Mac";
        else try { System.loadLibrary("brainmetal"); String d = device(); ok = d != null; why = ok ? d : "no Metal device"; }
        catch (Throwable t) { why = "Metal library unavailable (" + t.getClass().getSimpleName() + ")"; }
        OK = ok; WHY = why;
    }
    static native String device();
    static native long create(int S, int K, int A, int B, int L, int nP, int[] convs, int[] film);
    static native void release(long h);
    static native void setState(long h, int which, float[] P, float[] m, float[] v);
    static native void getState(long h, int which, float[] P, float[] m, float[] v);
    static native float train(long h, int which, float[] x, float[] y, float[] a, float lr, float c1, float c2);
    static native void gradients(long h, int which, float[] x, float[] y, float[] a, float[] out);
    static native void predict(long h, int which, float[] x, float[] a, float[] out);

    final Brain br; final int B, n; long h; int which = 0;

    MetalBrain(Brain br, int batch) {
        this.br = br; this.B = batch; this.n = br.cin.ci * br.S * br.S;
        java.util.List<Brain.Conv> cs = br.convs(); int[] cv = new int[cs.size() * 5];
        for (int i = 0; i < cs.size(); i++) { Brain.Conv c = cs.get(i); cv[5 * i] = c.off; cv[5 * i + 1] = c.bOff; cv[5 * i + 2] = c.ci; cv[5 * i + 3] = c.co; cv[5 * i + 4] = c.st; }
        h = create(br.S, br.cin.ci, Brain.A, B, br.L, br.P.length, cv, new int[]{br.offG, br.offGb, br.offB, br.offBb, br.C2});
        if (h == 0) throw new IllegalStateException("Metal: could not create the brain");
        setState(h, 0, br.P, br.m, br.v);
    }

    private float[] pack(float[][] v, int per) { float[] o = new float[B * per]; for (int b = 0; b < B; b++) System.arraycopy(v[b], 0, o, b * per, per); return o; }

    @Override public float train(float[][] xs, float[][] as, float[][] ys) {
        br.t++;
        float c1 = 1 - (float) Math.pow(0.9, br.t), c2 = 1 - (float) Math.pow(0.999, br.t);
        float loss = train(h, which, pack(xs, n), pack(ys, n), pack(as, Brain.A), br.lr, c1, c2);
        which ^= 1;
        return loss;
    }
    @Override public float[] predict(float[] x, float[] a) { float[] o = new float[n]; predict(h, which, x, a, o); return o; }
    @Override public float[] firstFilters() { syncParams(); return br.firstFilters(); }
    @Override public float[] gradients(float[][] xs, float[][] as, float[][] ys) { float[] g = new float[br.P.length]; gradients(h, which, pack(xs, n), pack(ys, n), pack(as, Brain.A), g); return g; }
    @Override public void syncAll() { getState(h, which, br.P, br.m, br.v); }
    @Override public void uploadAll() { setState(h, which, br.P, br.m, br.v); }
    @Override public void syncParams() { getState(h, which, br.P, null, null); }
    void close() { if (h != 0) release(h); h = 0; }
}
