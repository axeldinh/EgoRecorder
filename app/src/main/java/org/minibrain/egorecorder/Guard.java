package org.minibrain.egorecorder;

/**
 * Keeps a brain's learning from blowing up. Every 100 healthy steps it keeps a copy of the brain (parameters and Adam
 * moments); if a step's loss comes back as NaN/infinity (or absurdly large), the brain goes back to that copy, the
 * learning rate is halved, and learning carries on. Without this, one bad step (a too-large learning rate for a big
 * batch, an odd movement reading) turns every parameter into NaN for good, and the saved brain with it.
 * Pure Java (shared by app, desktop and tests).
 */
public final class Guard {
    /** per-pixel squared error can't honestly exceed ~1 (views are in [0, 1]); far above that the brain is diverging */
    static final float MAX_LOSS = 4f;
    static final int EVERY = 100;

    final Brain br; final float lr0;
    private float[] P, m, v; private int t;
    private long good = 0;
    /** how many times it had to go back */
    public int recoveries = 0;

    /** the brain must be healthy now (a freshly made or successfully loaded one is) */
    public Guard(Brain br) { this.br = br; this.lr0 = br.lr; keep(); }

    private void keep() { P = br.P.clone(); m = br.m.clone(); v = br.v.clone(); t = br.t; }

    /**
     * Call after every learning step with its loss. tr = the engine that holds the live parameters (GPU / Metal),
     * or null when the brain learns on the processor. Returns true if the brain had to go back to its last good copy.
     */
    public boolean check(float loss, Trainer tr) {
        if (Float.isFinite(loss) && loss < MAX_LOSS) {
            if (++good % EVERY == 0) {
                if (tr != null) tr.syncAll();
                if (br.finite()) keep();
            }
            return false;
        }
        System.arraycopy(P, 0, br.P, 0, P.length); System.arraycopy(m, 0, br.m, 0, m.length); System.arraycopy(v, 0, br.v, 0, v.length);
        br.t = t;
        br.lr = Math.max(lr0 / 64f, br.lr * 0.5f);
        if (tr != null) tr.uploadAll();
        recoveries++;
        DebugReport.log("guard: learning blew up (loss " + loss + ") at step " + t + ", went back to the last good copy, learning rate now " + br.lr);
        return true;
    }

    /** a short note for the screen, or "" if it never had to step in */
    public String note() {
        return recoveries == 0 ? "" : " · learning blew up " + recoveries + "×, went back and slowed down";
    }
}
