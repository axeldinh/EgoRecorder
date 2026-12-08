package org.minibrain.egorecorder;

/**
 * Segmentation benchmark on synthetic scenes with known answers ({@link SegSynth}): a moving, turning camera looking at
 * a textured wall, two still things at different depths and one thing that moves by itself. Each scene runs 4 steps of
 * 0.2 s (so methods that accumulate over time can), and is scored on the last view at 64 px.
 *
 * Compared:
 *  - surprise mask: today's pink outlines (Seg.surpriseMask). Without a trained brain, the "prediction" is the old view
 *    turned by EgoWarp — what a brain predicts before it has learned parallax. Its blobs count as regions.
 *  - colour k-means: today's "Regions" (Seg.KMeans, 5 groups) on colour, standing in for untrained brain features.
 *  - ParallaxSeg: grouping by residual motion after the turn correction.
 * Scores: best IoU of a region with each still thing and with the moving thing, IoU of the "moves by itself" mask with
 * the moving thing, and boundary F1 (2 px tolerance). Fails if ParallaxSeg stops clearly beating the old methods.
 */
public class SegBenchTest {
    public static void main(String[] args) {
        int S = 64, scenes = args.length > 0 ? Integer.parseInt(args[0]) : 30; float focal = 1f;
        String[] names = {"surprise mask", "colour k-means", "ParallaxSeg"};
        double[] still = new double[3], movObj = new double[3], bf = new double[3]; int[] nStill = new int[3], nMov = new int[3];
        double maskIoUOld = 0, maskIoUNew = 0; long micros = 0; int calls = 0; int nScenes = 0;
        for (int sc = 0; sc < scenes; sc++) {
            SegSynth w = new SegSynth(S, focal, 1000 + sc);
            int[] ids = new int[S * S];
            float[] prev = w.render(ids, 0.01f);
            ParallaxSeg ps = new ParallaxSeg(6); Seg.KMeans km = new Seg.KMeans(5, 0.4f);
            int[] oldMask = null, kmLab = null; ParallaxSeg.Result res = null;
            for (int st = 0; st < 4; st++) {
                float[] a = w.move(3f, 0.07f);
                float[] cur = w.render(ids, 0.01f);
                float[] R = EgoWarp.rotation(a, EgoWarp.DEFAULT_SIGNS);
                float[] turned = EgoWarp.warp(prev, S, focal, R, null);
                oldMask = Seg.surpriseMask(Colour.surprise(turned, cur, S), S, 3f);
                float[][] f = new float[S * S][3]; for (int i = 0; i < S * S; i++) for (int k = 0; k < 3; k++) f[i][k] = cur[k * S * S + i];
                kmLab = km.run(f, S, 6);
                res = ps.update(turned, cur, S, focal, R); micros += res.micros; calls++;
                prev = cur;
            }
            int[] truthEdges = SegSynth.edges(ids, S);
            int[][] regions = {SegSynth.components(oldMask, S), kmLab, res.at(res.labels, S)};
            for (int m = 0; m < 3; m++) {
                float[] b = SegSynth.bestIoU(ids, regions[m], S);
                for (int o = 0; o < 2; o++) if (!Float.isNaN(b[o])) { still[m] += b[o]; nStill[m]++; }
                if (!Float.isNaN(b[2])) { movObj[m] += b[2]; nMov[m]++; }
                bf[m] += SegSynth.boundaryF1(SegSynth.edges(regions[m], S), truthEdges, S, 2);
            }
            maskIoUOld += SegSynth.iou(oldMask, ids, 3); maskIoUNew += SegSynth.iou(res.at(res.moving, S), ids, 3);
            nScenes++;
        }
        System.out.printf("Segmentation benchmark: %d synthetic scenes, %d px, 4 steps each (turn 3 deg, shift 0.07 per step)%n", nScenes, S);
        System.out.printf("%-16s %10s %10s %10s%n", "", "still IoU", "moving IoU", "edge F1");
        double[] sIoU = new double[3], bF = new double[3];
        for (int m = 0; m < 3; m++) { sIoU[m] = still[m] / Math.max(1, nStill[m]); bF[m] = bf[m] / nScenes;
            System.out.printf("%-16s %10.3f %10.3f %10.3f%n", names[m], sIoU[m], movObj[m] / Math.max(1, nMov[m]), bF[m]); }
        System.out.printf("'moves by itself' mask IoU: surprise mask %.3f, ParallaxSeg %.3f%n", maskIoUOld / nScenes, maskIoUNew / nScenes);
        System.out.printf("ParallaxSeg time: %.2f ms per view (this machine)%n", micros / 1000.0 / calls);
        // still camera (desktop webcam): no turn, no shift; only the thing that moves by itself should come out
        double stOld = 0, stNew = 0;
        for (int sc = 0; sc < scenes; sc++) {
            SegSynth w = new SegSynth(S, focal, 5000 + sc); int[] ids = new int[S * S];
            float[] prev = w.render(ids, 0.01f); ParallaxSeg ps = new ParallaxSeg(6); ParallaxSeg.Result res = null; int[] oldMask = null;
            for (int st = 0; st < 4; st++) {
                w.move(0f, 0f); float[] cur = w.render(ids, 0.01f);
                oldMask = Seg.surpriseMask(Colour.surprise(prev, cur, S), S, 3f);
                res = ps.update(prev, cur, S, focal, null, true); prev = cur;
            }
            stOld += SegSynth.iou(oldMask, ids, 3); stNew += SegSynth.iou(res.at(res.moving, S), ids, 3);
        }
        stOld /= scenes; stNew /= scenes;
        System.out.printf("Still camera, 'moves by itself' mask IoU: surprise mask %.3f, ParallaxSeg %.3f (informative only: with a still%n"
            + "  camera, frame difference already finds moving things; ParallaxSeg's gain is on a moving phone)%n", stOld, stNew);
        boolean ok = sIoU[2] > sIoU[0] + 0.1 && sIoU[2] > sIoU[1] + 0.1 && bF[2] > bF[0] && bF[2] > bF[1] && maskIoUNew > maskIoUOld;
        if (!ok) { System.out.println("FAIL: ParallaxSeg no longer clearly beats the older methods"); System.exit(1); }
        System.out.println("OK");
    }
}
