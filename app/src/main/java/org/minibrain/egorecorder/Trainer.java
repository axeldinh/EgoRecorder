package org.minibrain.egorecorder;

/** Something that trains a {@link Brain} faster than its own processor code: the GPU engines (OpenGL compute, Apple Metal). */
interface Trainer {
    /** one learning step on a batch; returns a recent loss */
    float train(float[][] xs, float[][] as, float[][] ys);
    /** prediction for one view + movement with the current parameters */
    float[] predict(float[] x, float[] a);
    /** first-layer filters, for display */
    float[] firstFilters();
    /** gradient of the summed batch loss (start-up check against the processor), without changing the brain */
    float[] gradients(float[][] xs, float[][] as, float[][] ys);
    /** bring parameters and Adam moments back into the Brain (before saving) */
    void syncAll();
    /** send the Brain's parameters and Adam moments to the engine (after going back to a good copy) */
    void uploadAll();
    /** bring parameters back into the Brain */
    void syncParams();
}
