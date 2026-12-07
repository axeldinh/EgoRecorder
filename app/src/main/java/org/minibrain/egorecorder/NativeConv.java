package org.minibrain.egorecorder;

import java.util.Random;

/** Native (C, vectorised) 3×3 convolutions. Used only if the library loads and passes a self-test against the Java version. */
public final class NativeConv {
    public static final boolean OK;
    public static final String STATUS;
    static native void fwd(float[] P, int off, int bOff, int ci, int co, int st, float[] in, int H, float[] out);
    static native void bwd(float[] P, float[] g, int off, int bOff, int ci, int co, int st, float[] in, int H, float[] dout, float[] din);

    static {
        boolean ok = false; String why;
        try {
            System.loadLibrary("brainnative");
            why = selfTest();
            ok = why == null;
            if (ok) why = "native (vectorised C)";
        } catch (Throwable t) { why = "Java (native library unavailable: " + t.getClass().getSimpleName() + ")"; }
        OK = ok; STATUS = ok ? why : (why.startsWith("Java") ? why : "Java (native self-test failed: " + why + ")");
    }

    /** Compares native and Java results on random data for both strides; returns null if they agree. */
    static String selfTest() {
        Random r = new Random(1);
        for (int st : new int[]{1, 2}) {
            int ci = 5, co = 7, H = 16, Ho = H / st;
            Brain.Conv c = new Brain.Conv(ci, co, st, 3);
            float[] P = new float[3 + c.size()]; for (int k = 0; k < P.length; k++) P[k] = (float) r.nextGaussian();
            float[] in = new float[ci * H * H], dout = new float[co * Ho * Ho];
            for (int k = 0; k < in.length; k++) in[k] = (float) r.nextGaussian();
            for (int k = 0; k < dout.length; k++) dout[k] = (float) r.nextGaussian();
            float[] outJ = c.fwdJava(P, in, H), outN = new float[outJ.length];
            fwd(P, c.off, c.bOff, ci, co, st, in, H, outN);
            float[] gJ = new float[P.length], gN = new float[P.length];
            float[] dinJ = c.bwdJava(P, gJ, in, H, dout), dinN = new float[dinJ.length];
            bwd(P, gN, c.off, c.bOff, ci, co, st, in, H, dout, dinN);
            String e = cmp(outJ, outN, "forward"); if (e == null) e = cmp(gJ, gN, "weight grads"); if (e == null) e = cmp(dinJ, dinN, "input grads");
            if (e != null) return e + " (stride " + st + ")";
        }
        return null;
    }
    static String cmp(float[] a, float[] b, String what) {
        for (int k = 0; k < a.length; k++) if (Math.abs(a[k] - b[k]) > 1e-3f * (1 + Math.abs(a[k]))) return what + " differ at " + k;
        return null;
    }
}
