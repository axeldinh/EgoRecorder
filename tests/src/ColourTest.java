package org.minibrain.egorecorder;

/** Known-answer and round-trip checks for the colour views (Colour). */
public class ColourTest {
    static int fails = 0;
    static void check(boolean ok, String what) { System.out.println((ok ? "ok   " : "FAIL ") + what); if (!ok) fails++; }

    public static void main(String[] args) {
        check(Colour.y(128, 128, 128) == 128 && Colour.cb(128, 128, 128) == 128 && Colour.cr(128, 128, 128) == 128, "grey has no colour difference");
        check(Colour.y(255, 255, 255) == 255 && Colour.y(0, 0, 0) == 0, "white and black brightness");
        check(Colour.cr(255, 0, 0) > 200 && Colour.cb(0, 0, 255) > 200 && Colour.cr(0, 255, 0) < 60, "red raises Cr, blue raises Cb, green lowers Cr");
        check(Colour.bytes(64) == 64 * 64 + 2 * 32 * 32, "stored size: full brightness + two half-size colour planes");

        // packed RGB → stored view → floats → RGB again, for flat colours
        int S = 32, worst = 0;
        int[][] cols = {{200, 30, 40}, {20, 180, 60}, {40, 70, 220}, {128, 128, 128}, {250, 240, 10}};
        for (int[] c : cols) {
            int[] rgb = new int[40 * 30]; java.util.Arrays.fill(rgb, (c[0] << 16) | (c[1] << 8) | c[2]);
            float[] v = Colour.toF(Colour.fromRgb(rgb, 40, 30, S), S);
            int back = Colour.argb(v, S, S * S / 2 + S / 2);
            int[] got = {(back >> 16) & 255, (back >> 8) & 255, back & 255};
            for (int k = 0; k < 3; k++) worst = Math.max(worst, Math.abs(got[k] - c[k]));
        }
        check(worst <= 4, "flat colours survive RGB → view → RGB (worst channel error " + worst + "/255)");

        float[] a = new float[3 * S * S]; java.util.Random r = new java.util.Random(2); for (int i = 0; i < a.length; i++) a[i] = r.nextFloat();
        float s = 0; for (float q : Colour.surprise(a, a, S)) s += q;
        check(s == 0, "no surprise between a view and itself");
        float[] b = a.clone(); for (int i = 0; i < S * S; i++) b[i] += 0.3f;
        float[] sp = Colour.surprise(a, b, S);
        check(Math.abs(sp[5] - 0.1f) < 1e-5, "surprise averages the absolute difference over the 3 planes");

        if (fails > 0) { System.out.println(fails + " check(s) failed"); System.exit(1); }
    }
}
