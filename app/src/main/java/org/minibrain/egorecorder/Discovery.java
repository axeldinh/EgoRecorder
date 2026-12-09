package org.minibrain.egorecorder;

import java.util.ArrayList;
import java.util.List;

/**
 * Finding things without being shown them (pure Java: phone and desktop).
 *
 * Teaching an object used to need a person: paint it (or point the reticle at it), hold a button, move around it, name
 * it. But the app can already split a view into things by itself ({@link StillSeg}, taught by motion), and a thing you
 * keep in view while moving shows itself from many sides. So: every region that looks like a thing (not the
 * background, not a speck) is followed from view to view; whenever it is followed it leaves a view of itself (cut out
 * with its own mask, as a painted object would); a region followed for long enough, that then leaves the view or loses
 * its outline, is handed back as a found thing with all its views. The caller decides whether it is something already
 * known (and adds the views to it) or a new thing, and the person may name it later or never.
 *
 * Following: views come every ~150 ms, so a thing moves little between them: each region is matched to the region it
 * overlaps most in the previous view (IoU ≥ {@link #minIoU}) with a similar colour. Outlines flicker (a region can merge
 * with a neighbour for a view or two), so a track survives a few views without a match ({@link #maxMissed}).
 *
 * A region whose outline runs mostly along the view's edge is skipped: on test scenes that was almost always a patch of
 * the background wall cut off by the frame (it took wall patches from 20% to 7% of what was found).
 *
 * Measured (tests/src/DiscoveryTest.java: 40 new synthetic scenes, camera drifting for 60 views ≈ 9 s, StillSeg taught
 * by motion beforehand): 93% of what it found were real things (7% patches of wall), 89% of a found thing's views show
 * that same thing, and it found 52% of all the things in view (the rest weren't followed for long enough, mostly because
 * their outline merged with a neighbour too often). ~1 ms per view with StillSeg. Things found twice are left to the
 * caller (Objects merges them by how alike their views look).
 * Not thread-safe; one instance per camera stream.
 */
public final class Discovery {
    public static final int N = StillSeg.N;
    /** a region is a candidate thing if it covers between these shares of the view */
    public float minShare = 0.025f, maxShare = 0.35f;
    public float minIoU = 0.25f, maxColour = 0.12f;
    /** a region whose outline runs along the view's edge for more than this share is a patch of background cut off by the
     *  frame, not a thing seen whole (a thing half out of view isn't worth keeping views of either) */
    public float maxBorder = 0.25f;
    /** views a track survives without a match; views it must be followed to count as found; a view is kept every keepEvery */
    public int maxMissed = 4, minSeen = 20, keepEvery = 3, maxViews = 40, maxTracks = 8;

    /** a thing being followed */
    public static final class Track {
        public final int id; public boolean[] mask; float[] colour; public int seen, missed;
        public final List<byte[]> views = new ArrayList<>();
        /** the mask each kept view was cut out with (N×N), for tests */
        final List<boolean[]> viewMasks = new ArrayList<>();
        Track(int id) { this.id = id; }
    }
    final List<Track> live = new ArrayList<>();
    int nextId = 1;

    /** tracks followed long enough to be shown as "being found" */
    public List<boolean[]> following() {
        List<boolean[]> o = new ArrayList<>(); for (Track t : live) if (t.missed == 0 && t.seen >= 5) o.add(t.mask); return o;
    }

    /**
     * One view.
     * @param labels  regions of the view, N×N (from {@link StillSeg#segment})
     * @param colour  the view in colour, K×CS×CS floats ({@link Colour#toF}), for the region's colour
     * @param frame   the view as stored for objects (side n, brightness bytes), to cut views out of
     * @param vs      side of a kept view
     * @return the tracks that ended this view after being followed long enough (usually none)
     */
    public List<Track> update(int[] labels, float[] colour, int CS, byte[] frame, int n, int vs) {
        int L = 0; for (int l : labels) L = Math.max(L, l + 1);
        // candidate regions
        List<boolean[]> masks = new ArrayList<>(); List<float[]> cols = new ArrayList<>();
        for (int l = 0; l < L; l++) {
            boolean[] m = new boolean[N * N]; int c = 0;
            for (int i = 0; i < N * N; i++) if (labels[i] == l) { m[i] = true; c++; }
            if (c < minShare * N * N || c > maxShare * N * N || borderShare(m) > maxBorder) continue;
            masks.add(m); cols.add(meanColour(m, colour, CS));
        }
        // match each live track to its best candidate, best pairs first
        int T = live.size(), C = masks.size();
        float[][] sc = new float[T][C];
        for (int t = 0; t < T; t++) for (int c = 0; c < C; c++) {
            float iou = ObjectMask.iou(live.get(t).mask, masks.get(c));
            sc[t][c] = iou >= minIoU && dist(live.get(t).colour, cols.get(c)) <= maxColour ? iou : 0;
        }
        boolean[] tUsed = new boolean[T], cUsed = new boolean[C];
        while (true) {
            int bt = -1, bc = -1; float best = 0;
            for (int t = 0; t < T; t++) if (!tUsed[t]) for (int c = 0; c < C; c++) if (!cUsed[c] && sc[t][c] > best) { best = sc[t][c]; bt = t; bc = c; }
            if (bt < 0) break;
            tUsed[bt] = true; cUsed[bc] = true;
            Track tr = live.get(bt); tr.mask = masks.get(bc); tr.colour = cols.get(bc); tr.seen++; tr.missed = 0;
            if (tr.seen % keepEvery == 0 && frame != null) keep(tr, frame, n, vs);
        }
        List<Track> done = new ArrayList<>();
        for (int t = T - 1; t >= 0; t--) if (!tUsed[t]) { Track tr = live.get(t); if (++tr.missed > maxMissed) { live.remove(t); if (found(tr)) done.add(tr); } }
        for (int c = 0; c < C && live.size() < maxTracks; c++) if (!cUsed[c]) {
            Track tr = new Track(nextId++); tr.mask = masks.get(c); tr.colour = cols.get(c); tr.seen = 1; live.add(tr);
        }
        return done;
    }

    /** ends every track (e.g. when discovery is turned off); returns those followed long enough */
    public List<Track> flush() {
        List<Track> done = new ArrayList<>(); for (Track t : live) if (found(t)) done.add(t); live.clear(); return done;
    }

    boolean found(Track t) { return t.seen >= minSeen && t.views.size() >= 4; }

    void keep(Track tr, byte[] frame, int n, int vs) {
        if (tr.views.size() >= maxViews) { tr.views.remove(1); tr.viewMasks.remove(1); }   // keep the first, thin the rest
        tr.views.add(ObjectMask.cutout(frame, n, tr.mask, ObjectMask.box(tr.mask, 0.1f), vs, null)); tr.viewMasks.add(tr.mask);
    }

    /** share of the region's outline (its cells next to something else) that lies on the view's edge */
    static float borderShare(boolean[] m) {
        int edge = 0, out = 0;
        for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) { int i = y * N + x; if (!m[i]) continue;
            boolean onEdge = x == 0 || y == 0 || x == N - 1 || y == N - 1;
            boolean inner = !onEdge && m[i - 1] && m[i + 1] && m[i - N] && m[i + N];
            if (inner) continue; out++; if (onEdge) edge++; }
        return out == 0 ? 0 : edge / (float) out;
    }

    static float[] meanColour(boolean[] m, float[] v, int S) {
        int K = Math.max(1, Math.min(3, v.length / (S * S))); float[] o = new float[3]; int c = 0;
        for (int y = 0; y < S; y++) for (int x = 0; x < S; x++) { if (!m[(y * N / S) * N + x * N / S]) continue; c++;
            for (int k = 0; k < K; k++) o[k] += v[k * S * S + y * S + x]; }
        for (int k = 0; k < 3; k++) o[k] /= Math.max(1, c);
        return o;
    }
    static float dist(float[] a, float[] b) { float s = 0; for (int k = 0; k < 3; k++) s += Math.abs(a[k] - b[k]); return s / 3; }
}
