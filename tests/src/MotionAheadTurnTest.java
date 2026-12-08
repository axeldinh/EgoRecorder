package org.minibrain.egorecorder;

/**
 * The phone version of MotionAhead: the camera turns, so the view 0.2 s earlier must first be turned to the current
 * viewpoint (gyroscope, EgoWarp) before motion is measured, or the turn just made is carried on as if the scene moved,
 * and then undone a second time by the turn correction.
 *
 * Scenes (SegSynth): the phone keeps turning at a steady rate, nothing moves by itself. From views 0 and 1 and the turns
 * 0→1 and 1→2, the input the brain gets for view 2 is compared with view 2 itself:
 *  - turn correction alone (as before): EgoWarp(view 1, turn 1→2)
 *  - aheadTurning then turn correction (what the phone now does)
 *  - ahead without removing the turn, then turn correction (the double count)
 * Fails unless aheadTurning stays close to the turn correction alone and clearly beats the double count.
 */
public final class MotionAheadTurnTest {
    public static void main(String[] args) {
        int S = 32; float f = 1f; double eTurn = 0, eRight = 0, eDouble = 0; int n = 12;
        for (int sc = 0; sc < n; sc++) {
            SegSynth w = new SegSynth(S, f, 700 + sc); w.vx = 0; w.vy = 0;
            float[] v0 = w.render(null, 0); float[] a01 = w.move(3f, 0f); float[] v1 = w.render(null, 0); float[] a12 = w.move(3f, 0f); float[] v2 = w.render(null, 0);
            int sg = EgoWarp.DEFAULT_SIGNS;
            eTurn += EgoWarp.Calib.mse(EgoWarp.warp(v1, S, f, a12, sg), v2, S);
            eRight += EgoWarp.Calib.mse(EgoWarp.warp(MotionAhead.aheadTurning(v0, a01, v1, S, f, sg), S, f, a12, sg), v2, S);
            eDouble += EgoWarp.Calib.mse(EgoWarp.warp(MotionAhead.ahead(v0, v1, S), S, f, a12, sg), v2, S);
        }
        eTurn /= n; eRight /= n; eDouble /= n;
        System.out.printf("error ×1000 for view 2 (pure steady turn): turn correction alone %.2f, aheadTurning %.2f, turn counted twice %.2f%n", 1000 * eTurn, 1000 * eRight, 1000 * eDouble);
        boolean ok = eRight < 1.5 * eTurn && eRight < 0.7 * eDouble;
        System.out.println(ok ? "ok" : "FAIL");
        if (!ok) System.exit(1);
    }
}
