package org.minibrain.egorecorder;

import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.util.Random;

/**
 * Long-term memory for the Learn brain. The live memory only holds the last ~60 s of views, so a brain that only
 * replays it slowly forgets every place it has been before. This keeps a fixed number of past learning moments
 * (view, movement, view 0.2 s later) drawn evenly from everything it has ever seen (reservoir sampling: the n-th moment
 * offered is kept with chance size/n, replacing a random one), and a share of every batch is replayed from it,
 * like the hippocampus replaying old experience during learning. Pure Java (shared by app, desktop and tests).
 */
public final class Reservoir {
    /** share of each batch replayed from long-term memory (once it holds enough moments) */
    public static final float SHARE = 0.25f;
    static final int MAGIC = 0x4E5E4701;

    final int cap, bytes; final byte[][] xs, ys; final float[][] as; int size = 0; long seen = 0; final Random rnd;

    /** cap moments of views of `bytes` bytes each (Colour.bytes(S)) */
    public Reservoir(int cap, int bytes, long seed) {
        this.cap = Math.max(1, cap); this.bytes = bytes; xs = new byte[this.cap][]; ys = new byte[this.cap][]; as = new float[this.cap][]; rnd = new Random(seed);
    }
    /** how many moments to keep beside a live memory of liveFrames views: a third of its memory (two views per moment),
     *  so it follows the live memory's own limit for big views */
    public static int capFor(int liveFrames) { return Math.max(16, liveFrames / 6); }

    /** offers one moment (each moment should be offered once, in the order they happen); the arrays are kept, not copied */
    public synchronized void offer(byte[] x, float[] a, byte[] y) {
        if (x == null || y == null || x.length != bytes || y.length != bytes) return;
        seen++;
        if (size < cap) { xs[size] = x; as[size] = a.clone(); ys[size] = y; size++; return; }
        long j = (long) (rnd.nextDouble() * seen);
        if (j < cap) { int k = (int) j; xs[k] = x; as[k] = a.clone(); ys[k] = y; }
    }
    public synchronized int size() { return size; }
    public synchronized long seen() { return seen; }
    /** how many of a batch of B to take from here: SHARE of it once there are enough moments to vary (else 0) */
    public synchronized int share(int B) { return size >= Math.max(8, 2 * B) ? Math.max(1, Math.round(B * SHARE)) : 0; }
    /** a random remembered moment: {x, y} views (stored bytes) and its movement in a[0..] (copied into a), or null */
    public synchronized byte[][] sample(float[] aOut) {
        if (size == 0) return null;
        int k = rnd.nextInt(size); System.arraycopy(as[k], 0, aOut, 0, Math.min(aOut.length, as[k].length));
        return new byte[][]{xs[k], ys[k]};
    }

    public synchronized void save(DataOutputStream o) throws IOException {
        o.writeInt(MAGIC); o.writeInt(bytes); o.writeInt(size); o.writeLong(seen);
        for (int k = 0; k < size; k++) { o.write(xs[k]); o.write(ys[k]); o.writeInt(as[k].length); for (float v : as[k]) o.writeFloat(v); }
    }
    /** reads a saved memory (views of another size, or a damaged file, are skipped); returns whether anything was read */
    public synchronized boolean load(DataInputStream in) throws IOException {
        if (in.readInt() != MAGIC || in.readInt() != bytes) return false;
        int n = in.readInt(); long sn = in.readLong(); if (n < 0 || n > 1_000_000) return false;
        size = 0; seen = 0;
        for (int k = 0; k < n; k++) {
            byte[] x = new byte[bytes], y = new byte[bytes]; in.readFully(x); in.readFully(y);
            int na = in.readInt(); if (na < 0 || na > 64) return false; float[] a = new float[na]; for (int q = 0; q < na; q++) a[q] = in.readFloat();
            if (k < cap) { xs[k] = x; ys[k] = y; as[k] = a; size++; }
        }
        seen = Math.max(sn, size);
        return true;
    }
}
