package org.minibrain.egorecorder;

/**
 * Finding things by itself ({@link Discovery}) on synthetic moving-camera scenes ({@link SegSynth}).
 * First a {@link StillSeg} learns from {@link ParallaxSeg}'s motion outlines (no true labels), as in Learn. Then for new
 * scenes the camera drifts slowly for 30 views (~4.5 s at 150 ms) while Discovery follows the still-view regions.
 * Each found thing is checked against the truth: which real thing most of its kept views show (its "identity"), how
 * many of its views show that thing (purity), and whether it is a real thing or a patch of the background wall.
 * Fails if found things are mostly impure or mostly background, or if it finds hardly anything.
 */
public class DiscoveryTest {
    public static void main(String[] args) {
        int S = 64, scenes = 40, views = Integer.getInteger("views", 60); float focal = 1f;
        StillSeg ss = new StillSeg(1);
        for (int ep = 0; ep < 2; ep++) for (int sc = 0; sc < 150; sc++) {
            SegSynth w = new SegSynth(S, focal, 20000 + sc); int[] ids = new int[S * S];
            float[] prev = w.render(ids, 0.01f); ParallaxSeg ps = new ParallaxSeg(6);
            for (int st = 0; st < 4; st++) { float[] a = w.move(3f, 0.07f); float[] cur = w.render(ids, 0.01f); float[] R = EgoWarp.rotation(a, EgoWarp.DEFAULT_SIGNS);
                ParallaxSeg.Result r = ps.update(EgoWarp.warp(prev, S, focal, R, null), cur, S, focal, R); if (st >= 1) ss.learn(cur, S, r.labels); prev = cur; }
        }
        int found = 0, real = 0, wall = 0; double purity = 0; int[] thingsFound = new int[4]; int thingScenes = 0, foundThings = 0, dupes = 0;
        long micros = 0; int calls = 0;
        for (int sc = 0; sc < scenes; sc++) {
            SegSynth w = new SegSynth(S, focal, 70000 + sc); Discovery d = new Discovery();
            if (System.getProperty("iou") != null) { d.minIoU = Float.parseFloat(System.getProperty("iou")); d.maxMissed = Integer.getInteger("miss"); d.maxColour = Float.parseFloat(System.getProperty("col")); d.maxShare = Float.parseFloat(System.getProperty("share")); d.minSeen = Integer.getInteger("seen"); d.maxBorder = Float.parseFloat(System.getProperty("border", "0.25")); }
            java.util.List<Discovery.Track> got = new java.util.ArrayList<>(); java.util.List<int[]> truthOf = new java.util.ArrayList<>();
            java.util.Map<Integer, int[]> idsAt = new java.util.HashMap<>();   // per track: the true ids at each kept view
            java.util.Map<Discovery.Track, java.util.List<int[]>> tv = new java.util.HashMap<>();
            for (int v = 0; v < views; v++) {
                if (v > 0) w.move(0.8f, 0.02f);
                int[] ids = new int[S * S]; float[] view = w.render(ids, 0.01f);
                byte[] frame = new byte[S * S]; for (int i = 0; i < S * S; i++) frame[i] = (byte) Math.round(view[i] * 255);
                long t0 = System.nanoTime();
                int[] lab = ss.segment(view, S, 6);
                java.util.List<Discovery.Track> done = d.update(lab, view, S, frame, S, 64);
                micros += (System.nanoTime() - t0) / 1000; calls++;
                for (Discovery.Track t : d.live) { java.util.List<int[]> l = tv.computeIfAbsent(t, k -> new java.util.ArrayList<>()); while (l.size() < t.viewMasks.size()) l.add(ids); }
                got.addAll(done);
            }
            for (Discovery.Track t : d.flush()) got.add(t);
            boolean[] seenThing = new boolean[4];
            for (Discovery.Track t : got) {
                java.util.List<int[]> tl = tv.get(t);
                int[] votes = new int[4]; int[] modal = new int[t.viewMasks.size()];
                for (int k = 0; k < t.viewMasks.size(); k++) { int[] ids = tl.get(Math.min(k, tl.size() - 1)); int[] c = new int[4]; boolean[] m = t.viewMasks.get(k);
                    for (int y = 0; y < S; y++) for (int x = 0; x < S; x++) if (m[(y * Discovery.N / S) * Discovery.N + x * Discovery.N / S]) c[ids[y * S + x]]++;
                    int b = 0; for (int o = 1; o < 4; o++) if (c[o] > c[b]) b = o; modal[k] = b; votes[b]++; }
                int idt = 0; for (int o = 1; o < 4; o++) if (votes[o] > votes[idt]) idt = o;
                found++; purity += votes[idt] / (double) t.viewMasks.size();
                if (idt == 0) wall++; else { real++; if (seenThing[idt]) dupes++; seenThing[idt] = true; }
            }
            for (int o = 1; o < 4; o++) if (seenThing[o]) foundThings++;
            thingScenes++;
        }
        double recall = foundThings / (3.0 * thingScenes), pur = purity / Math.max(1, found), wallShare = wall / (double) Math.max(1, found);
        System.out.printf("Discovery on %d new scenes, %d views each (camera drifting 0.8 deg + 0.02 per view)%n", scenes, views);
        System.out.printf("found %d things: %d real, %d patches of wall (%.0f%%), %d found twice; purity of their views %.0f%%%n", found, real, wall, 100 * wallShare, dupes, 100 * pur);
        System.out.printf("real things found: %.0f%% of all (3 per scene)%n", 100 * recall);
        System.out.printf("StillSeg + Discovery: %.2f ms per view (this machine)%n", micros / 1000.0 / calls);
        if (pur < 0.8 || wallShare > 0.15 || recall < 0.4) { System.out.println("FAIL"); System.exit(1); }
        System.out.println("OK");
    }
}
