package org.minibrain.egorecorder;

/** Known-answer checks for the turn correction (EgoWarp): rotations, the warp itself, and the live axis calibration. */
public class EgoWarpTest {
    static int fails = 0;
    static void check(boolean ok, String what) { System.out.println((ok ? "ok   " : "FAIL ") + what); if (!ok) fails++; }

    public static void main(String[] args) {
        // rotations: identity for no turn, orthonormal, and a turn back undoes a turn
        float[] I = EgoWarp.rotation(new float[] {0, 0, 0}, EgoWarp.DEFAULT_SIGNS);
        check(I[0] == 1 && I[4] == 1 && I[8] == 1 && I[1] == 0 && I[5] == 0, "no turn gives the identity");
        java.util.Random r = new java.util.Random(1); double worstOrtho = 0, worstBack = 0;
        for (int t = 0; t < 50; t++) {
            float[] a = {(float) r.nextGaussian(), (float) r.nextGaussian(), (float) r.nextGaussian()};
            float[] R = EgoWarp.rotation(a, r.nextInt(8));
            float[] RtR = SegSynth.mul(transpose(R), R);
            for (int k = 0; k < 9; k++) worstOrtho = Math.max(worstOrtho, Math.abs(RtR[k] - (k % 4 == 0 ? 1 : 0)));
            int s = r.nextInt(8);
            float[] back = SegSynth.mul(EgoWarp.rotation(a, s), EgoWarp.rotation(new float[] {-a[0], -a[1], -a[2]}, s));
            for (int k = 0; k < 9; k++) worstBack = Math.max(worstBack, Math.abs(back[k] - (k % 4 == 0 ? 1 : 0)));
        }
        check(worstOrtho < 1e-5, "rotations are orthonormal (worst " + worstOrtho + ")");
        check(worstBack < 1e-5, "turning back undoes a turn (worst " + worstBack + ")");
        check(Math.abs(EgoWarp.angle(new float[] {0.4f, 0, 0}) - 0.1f) < 1e-6, "angle() reads the action as 4 × radians");

        // warping by no turn returns the view unchanged
        int S = 32; float[] x = new float[3 * S * S]; for (int i = 0; i < x.length; i++) x[i] = r.nextFloat();
        float[] same = EgoWarp.warp(x, S, 1f, I, null); double d = 0; for (int i = 0; i < x.length; i++) d = Math.max(d, Math.abs(same[i] - x[i]));
        check(d < 1e-5, "warp by no turn is the identity (max diff " + d + ")");

        // on a rendered scene turned (not moved), the warp predicts the new view far better than copying the old one
        double ratio = 0; int scenes = 10;
        for (int sc = 0; sc < scenes; sc++) {
            SegSynth w = new SegSynth(64, 1f, 300 + sc); w.vx = 0; w.vy = 0;
            float[] old = w.render(null, 0); float[] a = w.move(4f, 0f); float[] now = w.render(null, 0);
            float[] turned = EgoWarp.warp(old, 64, 1f, a, EgoWarp.DEFAULT_SIGNS);
            ratio += EgoWarp.Calib.mse(turned, now, 64) / EgoWarp.Calib.mse(old, now, 64);
        }
        ratio /= scenes;
        check(ratio < 0.15, String.format("turned old view vs copy, error ratio %.3f (pure turn, 4 deg)", ratio));

        // calibration finds the right axis signs starting from a wrong guess
        EgoWarp.Calib cal = new EgoWarp.Calib(0);
        SegSynth w = new SegSynth(32, 1f, 77); w.vx = 0; w.vy = 0;
        float[] prev = w.render(null, 0);
        for (int t = 0; t < 60; t++) { float[] a = w.move(4f, 0f); float[] now = w.render(null, 0); cal.add(prev, a, now, 32, 1f); prev = now; }
        check(cal.signs() == EgoWarp.DEFAULT_SIGNS, "calibration settles on the true axis signs (got " + cal.signs() + ")");

        if (fails > 0) { System.out.println(fails + " check(s) failed"); System.exit(1); }
    }

    static float[] transpose(float[] R) { return new float[] {R[0], R[3], R[6], R[1], R[4], R[7], R[2], R[5], R[8]}; }
}
