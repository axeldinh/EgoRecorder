package org.minibrain.egorecorder;

import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;

/**
 * Sizes and the saved format shared by the phone's and the desktop's Objects screens.
 *
 * Objects can learn at any detail (32–256 px) and any brain size (Small–Giant). Taught views are stored at
 * {@link #viewSide} (64 px, or 128 px once the brain looks at 128 px or more), and each view keeps its own side (its
 * length is side²), so views taught at one detail are still used, resampled, at another. objects.bin:
 *   0x0B1E (old): int count, then per object: UTF name, int views, views of 64×64 bytes
 *   0x0B1F      : int count, then per object: UTF name, int views, per view: short side, side² bytes
 * Pure Java (no Android).
 */
public final class ObjectViews {
    private ObjectViews() { }
    static final int OLD = 0x0B1E, SIZED = 0x0B1F;

    /** side of a stored view (views are square: length = side²) */
    public static int side(byte[] v) { return (int) Math.round(Math.sqrt(v.length)); }
    /** side taught views are stored at for an Objects brain of this detail */
    public static int viewSide(int resIdx) { return Math.max(64, Math.min(128, WorldBrain.RES[resIdx])); }
    /** side of the camera square kept for learning (twice the detail, at most 256 px: ~40 MB for the last 20 s) */
    public static int frameSide(int resIdx) { return Math.min(256, 2 * WorldBrain.RES[resIdx]); }
    /** Saved brain file for this detail and size ("objbrain" / "objaudio"); Medium keeps the old name, so brains saved
     *  before sizes existed are still found. */
    public static String file(String kind, int resIdx, int widthIdx) { return kind + "_r" + resIdx + (widthIdx == 1 ? "" : "_w" + widthIdx) + ".bin"; }

    /** Pairs per learning step: 24 up to 64 px Medium, fewer for bigger brains so a step's activations stay ~150 MB
     *  (measured: 128 px Giant, 8 pairs, fits in 200 MB of Java heap). At least 4. */
    public static int batchFor(int resIdx, int widthIdx) {
        long S = WorldBrain.RES[resIdx], c1 = WorldBrain.WIDTHS[widthIdx][0];
        long b = (long) (24 * 64 * 64 * 16 * 1.5) / (S * S * c1);
        return (int) Math.max(4, Math.min(24, b & ~1L));
    }

    /** One saved object: name and views. */
    public static final class Saved { public final String name; public final List<byte[]> views; Saved(String n, List<byte[]> v) { name = n; views = v; } }

    public static void write(DataOutputStream o, List<String> names, List<List<byte[]>> views) throws IOException {
        o.writeInt(SIZED); o.writeInt(names.size());
        for (int i = 0; i < names.size(); i++) {
            o.writeUTF(names.get(i)); List<byte[]> vs = views.get(i); o.writeInt(vs.size());
            for (byte[] v : vs) { o.writeShort(side(v)); o.write(v); }
        }
    }
    /** Reads either format; null if the file isn't an objects file. */
    public static List<Saved> read(DataInputStream in) throws IOException {
        int magic = in.readInt(); if (magic != OLD && magic != SIZED) return null;
        int n = in.readInt(); List<Saved> out = new ArrayList<>();
        for (int i = 0; i < n; i++) {
            String name = in.readUTF(); int v = in.readInt(); List<byte[]> vs = new ArrayList<>();
            for (int k = 0; k < v; k++) {
                int s = magic == OLD ? 64 : in.readUnsignedShort();
                if (s < 8 || s > 1024) throw new IOException("bad view side " + s);
                byte[] b = new byte[s * s]; in.readFully(b); vs.add(b);
            }
            out.add(new Saved(name, vs));
        }
        return out;
    }
}
