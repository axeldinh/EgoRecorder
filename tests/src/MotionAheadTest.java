package org.minibrain.egorecorder;

import java.util.Random;

/**
 * Does pushing the view along its recent motion (MotionAhead) let the brain carry movement on, with a still camera
 * (a webcam)?
 *
 * Scene: a still textured background (SharpSceneTest's world, no panning) and one striped square gliding at constant
 * speed (1.5–3.5 px per 0.2 s at 32 px, new direction now and then, bouncing off the edges). Two brains of the same size
 * learn the same moments for the same number of steps: one sees the view now (as before), one sees it pushed ahead by
 * the motion since the view 0.2 s earlier. Then, from moments they never learned on:
 *  - one-step error (0.2 s ahead), against copying the view;
 *  - dreams of 5 and 10 steps (1 s, 2 s), each step fed the last imagined views: how far the square's imagined position
 *    is from where it really went, against a dream that stays frozen.
 *
 * Measured (2500 steps): one step, error ×1000: copy 2.67, plain brain 1.67, pushed brain 1.59. Dreams, distance from
 * where the square really went at 1 s | 2 s (px at 32 px): frozen 9.05 | 12.69, plain brain 8.98 | 12.47 (it barely moves
 * anything), pushed brain 7.98 | 11.98, pushing alone without a brain 7.41 | 11.47 (in long dreams the brain still blurs a
 * little, which slows the motion it can measure).
 *
 * Fails if the pushed brain does not beat the plain one on the 1-s dream position, or if its dream doesn't move the
 * square closer to the truth than freezing does.
 */
public final class MotionAheadTest {
    static final int S = 32;

    static final class Scene {
        final float[] bg; final Random r; float ox, oy, vx, vy; final int os = 7; final float[] col;
        Scene(long seed) {
            r = new Random(seed);
            SharpSceneTest w = new SharpSceneTest(S, seed); bg = w.view();
            col = new float[] {0.85f, 0.25f + 0.5f * r.nextFloat(), 0.25f + 0.5f * r.nextFloat()};
            ox = 4 + r.nextFloat() * (S - os - 8); oy = 4 + r.nextFloat() * (S - os - 8); newVel();
        }
        void newVel() { double a = r.nextDouble() * 2 * Math.PI, sp = 1.5 + 2 * r.nextDouble(); vx = (float) (sp * Math.cos(a)); vy = (float) (sp * Math.sin(a)); }
        void step() {
            if (r.nextFloat() < 0.06f) newVel();
            ox += vx; oy += vy;
            if (ox < 0 || ox > S - os) { vx = -vx; ox += 2 * vx; } if (oy < 0 || oy > S - os) { vy = -vy; oy += 2 * vy; }
        }
        /** the view, the square drawn with soft (sub-pixel) edges and stripes so its motion can be seen */
        float[] view() {
            int n = S * S; float[] v = bg.clone();
            for (int y = 0; y < S; y++) for (int x = 0; x < S; x++) {
                float cx = Math.max(0, Math.min(1, Math.min(x + 1 - ox, ox + os - x))), cy = Math.max(0, Math.min(1, Math.min(y + 1 - oy, oy + os - y)));
                float a = cx * cy; if (a <= 0) continue;
                float stripe = ((int) Math.floor((x - ox) / 2) % 2 == 0) ? 1f : 0.55f;
                for (int k = 0; k < Colour.K; k++) { float c = k == 0 ? col[0] * stripe : col[k]; v[k * n + y * S + x] = v[k * n + y * S + x] * (1 - a) + c * a; }
            }
            return v;
        }
        float[] pos() { return new float[] {ox + os / 2f, oy + os / 2f}; }
    }

    /** where the square seems to be in a view: centroid of the pixels that differ clearly from the background and have
     *  the square's colour (so leftovers of the background don't count) */
    static float[] where(float[] v, float[] bg, float[] col) {
        int n = S * S; double sx = 0, sy = 0, sw = 0;
        for (int i = 0; i < n; i++) { float d = 0; for (int k = 0; k < Colour.K; k++) d += Math.abs(v[k * n + i] - bg[k * n + i]);
            float cd = Math.abs(v[n + i] - col[1]) + Math.abs(v[2 * n + i] - col[2]);
            if (d > 0.15f && cd < 0.12f) { float w = d * (0.12f - cd); sx += w * (i % S + 0.5); sy += w * (i / S + 0.5); sw += w; } }
        return sw < 1e-6 ? null : new float[] {(float) (sx / sw), (float) (sy / sw)};
    }
    static float dist(float[] a, float[] b) { return a == null || b == null ? S / 2f : (float) Math.hypot(a[0] - b[0], a[1] - b[1]); }
    static void clamp(float[] v) { for (int k = 0; k < v.length; k++) v[k] = Math.max(0, Math.min(1, v[k])); }

    public static void main(String[] args) {
        long t0 = System.currentTimeMillis(); int steps = Integer.getInteger("steps", 2500), B = 12;
        int threads = Math.max(1, Runtime.getRuntime().availableProcessors());
        // a long recording to learn from (many scenes) and separate scenes to test on
        int T = 300; Scene[] learn = new Scene[16]; float[][][] lv = new float[learn.length][T][];
        for (int s = 0; s < learn.length; s++) { learn[s] = new Scene(10 + s); for (int t = 0; t < T; t++) { lv[s][t] = learn[s].view(); learn[s].step(); } }
        float[][][] la = new float[learn.length][T][];
        for (int s = 0; s < learn.length; s++) for (int t = 1; t < T; t++) la[s][t] = MotionAhead.ahead(lv[s][t - 1], lv[s][t], S);

        Brain plain = new Brain(0, 1, 3, threads), pushed = new Brain(0, 1, 3, threads);
        Random q = new Random(1); float[] zero = new float[Brain.A];
        for (int it = 0; it < steps; it++) {
            float[][] xa = new float[B][], xb = new float[B][], ys = new float[B][], as = new float[B][];
            for (int b = 0; b < B; b++) { int s = q.nextInt(learn.length), t = 1 + q.nextInt(T - 2); xa[b] = lv[s][t]; xb[b] = la[s][t]; ys[b] = lv[s][t + 1]; as[b] = zero; }
            plain.train(xa, as, ys); pushed.train(xb, as, ys);
        }
        System.out.printf("MotionAheadTest: two 32 px Medium brains, %d learning steps each (%.0f s)%n", steps, (System.currentTimeMillis() - t0) / 1000.0);

        // ---- test on unseen scenes
        double eCopy = 0, ePlain = 0, ePushed = 0, eAheadOnly = 0; int nE = 0;
        double[] dFrozen = new double[2], dPlain = new double[2], dPushed = new double[2], dAhead = new double[2]; int nD = 0;
        int[] H = {5, 10};
        for (int s = 0; s < 12; s++) {
            Scene sc = new Scene(500 + s); float[][] v = new float[60][]; float[][] pos = new float[60][];
            for (int t = 0; t < 60; t++) { v[t] = sc.view(); pos[t] = sc.pos(); sc.step(); }
            for (int t = 1; t < 59; t++) {
                float[] ah = MotionAhead.ahead(v[t - 1], v[t], S);
                eCopy += SharpSceneTest.mse(v[t], v[t + 1]); ePlain += SharpSceneTest.mse(plain.predict(v[t], zero), v[t + 1]);
                ePushed += SharpSceneTest.mse(pushed.predict(ah, zero), v[t + 1]); eAheadOnly += SharpSceneTest.mse(ah, v[t + 1]); nE++;
            }
            for (int t0d = 1; t0d + 10 < 60; t0d += 6) {
                float[] pa = v[t0d], pb = v[t0d], qa = v[t0d - 1], qb = v[t0d], ra = v[t0d - 1], rb = v[t0d];
                for (int k = 1; k <= 10; k++) {
                    float[] np = plain.predict(pa, zero); clamp(np); pa = np;
                    float[] nq = pushed.predict(MotionAhead.ahead(qa, qb, S), zero); clamp(nq); qa = qb; qb = nq;
                    float[] nr = MotionAhead.ahead(ra, rb, S); ra = rb; rb = nr;
                    for (int h = 0; h < 2; h++) if (k == H[h]) {
                        float[] truth = pos[t0d + k];
                        dFrozen[h] += dist(where(v[t0d], sc.bg, sc.col), truth); dPlain[h] += dist(where(pa, sc.bg, sc.col), truth);
                        dPushed[h] += dist(where(qb, sc.bg, sc.col), truth); dAhead[h] += dist(where(rb, sc.bg, sc.col), truth);
                    }
                }
                nD++;
            }
        }
        System.out.printf("one step (0.2 s), error ×1000:  copy %.2f · plain brain %.2f · pushed only %.2f · pushed brain %.2f%n",
                1000 * eCopy / nE, 1000 * ePlain / nE, 1000 * eAheadOnly / nE, 1000 * ePushed / nE);
        System.out.println("dreams: how far the imagined square is from where it really went (px at 32 px), 1 s | 2 s");
        String[] names = {"frozen (nothing moves)", "plain brain (before)", "pushing only, no brain", "pushed brain (new)"};
        double[][] d = {dFrozen, dPlain, dAhead, dPushed};
        for (int k = 0; k < 4; k++) System.out.printf("  %-26s %5.2f %5.2f%n", names[k], d[k][0] / nD, d[k][1] / nD);
        boolean ok = dPushed[0] < dPlain[0] && dPushed[0] < dFrozen[0];
        System.out.printf((ok ? "OK" : "FAILED: the pushed brain does not carry the movement on better") + " (%.0f s)%n", (System.currentTimeMillis() - t0) / 1000.0);
        plain.shutdown(); pushed.shutdown();
        System.exit(ok ? 0 : 1);
    }
}
