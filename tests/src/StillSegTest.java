package org.minibrain.egorecorder;

/**
 * Can motion teach still vision? {@link StillSeg} learns only from {@link ParallaxSeg}'s outlines on moving synthetic
 * scenes ({@link SegSynth}; no true labels are ever used for learning), then is shown single still views of new scenes,
 * where ParallaxSeg has nothing to go on.
 *
 * Compared on those still views (64 px, scored like SegBenchTest: best IoU of a region with each thing, boundary F1):
 *  - colour k-means: today's "Regions" (Seg.KMeans, 5 groups) on colour;
 *  - StillSeg untrained (random weights);
 *  - StillSeg taught by motion (ParallaxSeg's regions only);
 *  - StillSeg taught by the true outlines (informative upper bound for what this small learner can do).
 * Also shown: ParallaxSeg itself on the same scenes after 4 moving steps (it needs the motion). Fails if the
 * motion-taught StillSeg doesn't clearly beat colour k-means and its untrained self on still views.
 */
public class StillSegTest {
    public static void main(String[] args) {
        int S = 64, train = args.length > 0 ? Integer.parseInt(args[0]) : 150, test = 40; float focal = 1f;
        StillSeg motion = new StillSeg(1), oracle = new StillSeg(1), untrained = new StillSeg(1);
        long learnMicros = 0; int learnCalls = 0;
        for (int ep = 0; ep < 2; ep++) for (int sc = 0; sc < train; sc++) {
            SegSynth w = new SegSynth(S, focal, 20000 + sc); int[] ids = new int[S * S];
            float[] prev = w.render(ids, 0.01f); ParallaxSeg ps = new ParallaxSeg(6);
            for (int st = 0; st < 4; st++) {
                float[] a = w.move(3f, 0.07f); float[] cur = w.render(ids, 0.01f);
                float[] R = EgoWarp.rotation(a, EgoWarp.DEFAULT_SIGNS);
                ParallaxSeg.Result res = ps.update(EgoWarp.warp(prev, S, focal, R, null), cur, S, focal, R);
                if (st >= 1) {   // after one step the accumulated motion edges are still thin
                    long t0 = System.nanoTime(); motion.learn(cur, S, res.labels); learnMicros += (System.nanoTime() - t0) / 1000; learnCalls++;
                    oracle.learn(cur, S, shrinkLabels(ids, S));
                }
                prev = cur;
            }
        }
        String[] names = {"colour k-means", "StillSeg untrained", "StillSeg by motion", "StillSeg by truth", "ParallaxSeg (moving)"};
        int M = names.length; double[] still = new double[M], mov = new double[M], bf = new double[M]; int[] ns = new int[M], nm = new int[M];
        long segMicros = 0; double[] grey = new double[3]; int[] gn = new int[2];
        for (int sc = 0; sc < test; sc++) {
            SegSynth w = new SegSynth(S, focal, 90000 + sc); int[] ids = new int[S * S];
            float[] view = w.render(ids, 0.01f); int[] ids0 = ids.clone();
            float[][] f = new float[S * S][3]; for (int i = 0; i < S * S; i++) for (int k = 0; k < 3; k++) f[i][k] = view[k * S * S + i];
            int[] km = new Seg.KMeans(5, 0.4f).run(f, S, 6);
            long t0 = System.nanoTime(); int[] mo = StillSeg.at(motion.segment(view, S, 6), S); segMicros += (System.nanoTime() - t0) / 1000;
            int[][] lab = {km, StillSeg.at(untrained.segment(view, S, 6), S), mo, StillSeg.at(oracle.segment(view, S, 6), S), null};
            // ParallaxSeg needs motion: same scene, 4 moving steps, scored on its last view
            float[] prev = view; ParallaxSeg ps = new ParallaxSeg(6); ParallaxSeg.Result res = null; int[] idsP = new int[S * S];
            for (int st = 0; st < 4; st++) { float[] a = w.move(3f, 0.07f); float[] cur = w.render(idsP, 0.01f); float[] R = EgoWarp.rotation(a, EgoWarp.DEFAULT_SIGNS);
                res = ps.update(EgoWarp.warp(prev, S, focal, R, null), cur, S, focal, R); prev = cur; }
            lab[4] = res.at(res.labels, S);
            int[] gl = StillSeg.at(motion.segment(java.util.Arrays.copyOf(view, S * S), S, 6), S);
            float[] gb = SegSynth.bestIoU(ids0, gl, S);
            for (int o = 0; o < 2; o++) if (!Float.isNaN(gb[o])) { grey[0] += gb[o]; gn[0]++; }
            if (!Float.isNaN(gb[2])) { grey[1] += gb[2]; gn[1]++; }
            grey[2] += SegSynth.boundaryF1(SegSynth.edges(gl, S), SegSynth.edges(ids0, S), S, 2);
            for (int m = 0; m < M; m++) {
                int[] truth = m == 4 ? idsP : ids0;
                float[] b = SegSynth.bestIoU(truth, lab[m], S);
                for (int o = 0; o < 2; o++) if (!Float.isNaN(b[o])) { still[m] += b[o]; ns[m]++; }
                if (!Float.isNaN(b[2])) { mov[m] += b[2]; nm[m]++; }
                bf[m] += SegSynth.boundaryF1(SegSynth.edges(lab[m], S), SegSynth.edges(truth, S), S, 2);
            }
        }
        System.out.printf("Still views of %d new scenes, %d px; StillSeg learned from %d moving views (%d scenes x 3, twice)%n", test, S, learnCalls, train);
        System.out.printf("%-22s %10s %12s %10s%n", "", "still IoU", "mover IoU", "edge F1");
        double[] th = new double[M], bF = new double[M];
        for (int m = 0; m < M; m++) { th[m] = (still[m] / Math.max(1, ns[m]) + mov[m] / Math.max(1, nm[m])) / 2; bF[m] = bf[m] / test;
            System.out.printf("%-22s %10.3f %12.3f %10.3f%n", names[m], still[m] / Math.max(1, ns[m]), mov[m] / Math.max(1, nm[m]), bF[m]); }
        System.out.printf("StillSeg by motion on brightness only (as Objects sees): still IoU %.3f, mover IoU %.3f, edge F1 %.3f%n", grey[0] / Math.max(1, gn[0]), grey[1] / Math.max(1, gn[1]), grey[2] / test);
        System.out.printf("StillSeg: learning %.2f ms per view, segmenting %.2f ms per view (this machine)%n", learnMicros / 1000.0 / learnCalls, segMicros / 1000.0 / test);
        // save/load round trip
        try {
            java.io.ByteArrayOutputStream bo = new java.io.ByteArrayOutputStream(); motion.save(new java.io.DataOutputStream(bo));
            StillSeg back = new StillSeg(7); boolean ok = back.load(new java.io.DataInputStream(new java.io.ByteArrayInputStream(bo.toByteArray())));
            SegSynth w = new SegSynth(S, focal, 4242); float[] v = w.render(null, 0.01f);
            if (!ok || !java.util.Arrays.equals(motion.segment(v, S, 6), back.segment(v, S, 6))) { System.out.println("FAIL: save/load changed the learner"); System.exit(1); }
            System.out.printf("saved size: %d bytes%n", bo.size());
        } catch (java.io.IOException e) { throw new RuntimeException(e); }
        // still camera (desktop webcam): only the thing moving by itself is outlined, so learn only around it
        StillSeg cam = new StillSeg(1); int camLessons = 0;
        for (int ep = 0; ep < 2; ep++) for (int sc = 0; sc < train; sc++) {
            SegSynth w = new SegSynth(S, focal, 20000 + sc); int[] ids = new int[S * S];
            float[] prev = w.render(ids, 0.01f); ParallaxSeg ps = new ParallaxSeg(6);
            for (int st = 0; st < 4; st++) { w.move(0f, 0f); float[] cur = w.render(ids, 0.01f);
                ParallaxSeg.Result r = ps.update(prev, cur, S, focal, null, true);
                int[] care = StillSeg.nearMoving(r.moving, 3);
                if (st >= 1 && care != null && !Float.isNaN(cam.learn(cur, S, r.labels, care))) camLessons++;
                prev = cur; }
        }
        double cStill = 0, cBf = 0; int cn = 0;
        for (int sc = 0; sc < test; sc++) { SegSynth w = new SegSynth(S, focal, 90000 + sc); int[] ids = new int[S * S];
            float[] v = w.render(ids, 0.01f); int[] l = StillSeg.at(cam.segment(v, S, 6), S);
            float[] b = SegSynth.bestIoU(ids, l, S); for (int o = 0; o < 2; o++) if (!Float.isNaN(b[o])) { cStill += b[o]; cn++; }
            cBf += SegSynth.boundaryF1(SegSynth.edges(l, S), SegSynth.edges(ids, S), S, 2); }
        cStill /= Math.max(1, cn); cBf /= test;
        System.out.printf("Still camera (webcam), taught only around what moves by itself (%d lessons): still IoU %.3f, edge F1 %.3f%n", camLessons, cStill, cBf);
        boolean ok = th[2] > th[0] + 0.05 && th[2] > th[1] + 0.05 && bF[2] > bF[0] && bF[2] > bF[1]
            && cStill > still[0] / Math.max(1, ns[0]) + 0.1 && cBf > bF[0] + 0.1;
        if (!ok) { System.out.println("FAIL: motion-taught StillSeg doesn't clearly beat colour k-means / untrained on still views"); System.exit(1); }
        System.out.println("OK");
    }

    /** true ids at S → N×N labels (nearest), as the oracle's teacher */
    static int[] shrinkLabels(int[] ids, int S) {
        int N = StillSeg.N; int[] o = new int[N * N];
        for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) o[y * N + x] = ids[(y * S / N + S / N / 2) * S + x * S / N + S / N / 2];
        return o;
    }
}
