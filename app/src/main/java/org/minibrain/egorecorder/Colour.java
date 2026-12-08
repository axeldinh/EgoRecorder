package org.minibrain.egorecorder;

import java.nio.ByteBuffer;

/**
 * Colour vision, the way the eye sends it: one brightness channel at full detail and two colour-difference channels
 * (blue–yellow, red–green: Cb and Cr) at half detail, like the retina's opponent channels and like the camera's own
 * YUV 4:2:0 output, so no conversion is needed on the phone.
 *
 * Stored views (bytes): Y (S×S), then Cb and Cr ((S/2)×(S/2) each): 1.5 bytes per pixel.
 * Brain input (floats): K = 3 planes of S×S in [0,1] (colour planes enlarged by 2), channel-major.
 */
public final class Colour {
    private Colour() { }
    public static final int K = 3;

    public static int bytes(int S) { int h = S / 2; return S * S + 2 * h * h; }

    /** stored bytes → K×S×S floats in [0,1] */
    public static float[] toF(byte[] b, int S) { return toF(b, S, 1f, 0f); }
    /** with a brightness contrast/offset applied to the Y plane only (augmentation) */
    public static float[] toF(byte[] b, int S, float contrast, float bright) {
        int n = S * S, h = S / 2; float[] f = new float[K * n];
        for (int k = 0; k < n; k++) { float y = (b[k] & 0xFF) / 255f; f[k] = contrast == 1f && bright == 0f ? y : Math.max(0, Math.min(1, (y - 0.5f) * contrast + 0.5f + bright)); }
        for (int c = 0; c < 2; c++) {
            int src = n + c * h * h, dst = (c + 1) * n;
            for (int y = 0; y < S; y++) for (int x = 0; x < S; x++) f[dst + y * S + x] = (b[src + (y >> 1) * h + (x >> 1)] & 0xFF) / 255f;
        }
        return f;
    }
    /** just the brightness plane of a stored view, as floats */
    public static float[] luma(byte[] b, int S) { float[] f = new float[S * S]; for (int k = 0; k < f.length; k++) f[k] = (b[k] & 0xFF) / 255f; return f; }

    /** colour of pixel k of a K×S×S float view, as 0xAARRGGBB (BT.601 full range) */
    public static int argb(float[] v, int S, int k) {
        int n = S * S; float y = v[k], u = v.length >= 3 * n ? v[n + k] - 0.5f : 0, w = v.length >= 3 * n ? v[2 * n + k] - 0.5f : 0;
        int r = c255(y + 1.402f * w), g = c255(y - 0.344136f * u - 0.714136f * w), bl = c255(y + 1.772f * u);
        return 0xFF000000 | (r << 16) | (g << 8) | bl;
    }
    static int c255(float x) { return x <= 0 ? 0 : x >= 1 ? 255 : (int) (x * 255 + 0.5f); }
    public static int[] argb(float[] v, int S) { int[] c = new int[S * S]; for (int k = 0; k < c.length; k++) c[k] = argb(v, S, k); return c; }

    /** per-pixel surprise: mean absolute difference over the channels (S×S) */
    public static float[] surprise(float[] a, float[] b, int S) {
        int n = S * S, K = a.length / n; float[] s = new float[n];
        for (int c = 0; c < K; c++) for (int k = 0; k < n; k++) s[k] += Math.abs(a[c * n + k] - b[c * n + k]) / K;
        return s;
    }

    /** RGB (0..255) → Y, Cb, Cr (0..255) */
    public static int y(int r, int g, int b) { return Math.min(255, Math.round(0.299f * r + 0.587f * g + 0.114f * b)); }
    public static int cb(int r, int g, int b) { return Math.max(0, Math.min(255, Math.round(128 - 0.168736f * r - 0.331264f * g + 0.5f * b))); }
    public static int cr(int r, int g, int b) { return Math.max(0, Math.min(255, Math.round(128 + 0.5f * r - 0.418688f * g - 0.081312f * b))); }

    /**
     * Upright, centre-square S×S view from a camera YUV_420_888 frame (planes as buffers with their row/pixel strides).
     * Each brightness pixel averages a 3×3 grid of samples inside its cell; colour is sampled at the centre of each 2×2 cell.
     */
    public static byte[] fromYuv(ByteBuffer yb, int yRs, int yPs, ByteBuffer ub, int uRs, int uPs, ByteBuffer vb, int vRs, int vPs,
                                 int W, int H, int sensorOrientation, int S) {
        int side = Math.min(W, H), x0 = (W - side) / 2, y0 = (H - side) / 2, h = S / 2;
        byte[] f = new byte[bytes(S)];
        int[] p = new int[2];
        for (int oy = 0; oy < S; oy++) for (int ox = 0; ox < S; ox++) {
            int acc = 0;
            for (int jy = 0; jy < 3; jy++) for (int jx = 0; jx < 3; jx++) {
                src(((ox + (jx + 0.5f) / 3f) * side / S), ((oy + (jy + 0.5f) / 3f) * side / S), side, sensorOrientation, p);
                acc += yb.get((y0 + p[1]) * yRs + (x0 + p[0]) * yPs) & 0xFF;
            }
            f[oy * S + ox] = (byte) Math.round(acc / 9f);
        }
        for (int oy = 0; oy < h; oy++) for (int ox = 0; ox < h; ox++) {
            src((ox + 0.5f) * side / h, (oy + 0.5f) * side / h, side, sensorOrientation, p);
            int cx = (x0 + p[0]) / 2, cy = (y0 + p[1]) / 2;
            f[S * S + oy * h + ox] = ub.get(cy * uRs + cx * uPs);
            f[S * S + h * h + oy * h + ox] = vb.get(cy * vRs + cx * vPs);
        }
        return f;
    }
    /** upright coordinates (u,v) in [0,side) → sensor coordinates */
    static void src(float uf, float vf, int side, int so, int[] p) {
        int u = Math.min(side - 1, (int) uf), v = Math.min(side - 1, (int) vf);
        switch (so) {
            case 90: p[0] = v; p[1] = side - 1 - u; break;
            case 270: p[0] = side - 1 - v; p[1] = u; break;
            case 180: p[0] = side - 1 - u; p[1] = side - 1 - v; break;
            default: p[0] = u; p[1] = v;
        }
    }

    /** View from packed RGB pixels (0xRRGGBB, w×h, centre square): for the desktop webcam. */
    public static byte[] fromRgb(int[] rgb, int w, int h, int S) {
        int side = Math.min(w, h), x0 = (w - side) / 2, y0 = (h - side) / 2, hh = S / 2;
        byte[] f = new byte[bytes(S)];
        for (int oy = 0; oy < S; oy++) for (int ox = 0; ox < S; ox++) {
            int acc = 0;
            for (int jy = 0; jy < 3; jy++) for (int jx = 0; jx < 3; jx++) {
                int u = Math.min(side - 1, (int) ((ox + (jx + 0.5f) / 3f) * side / S)), v = Math.min(side - 1, (int) ((oy + (jy + 0.5f) / 3f) * side / S));
                int c = rgb[(y0 + v) * w + x0 + u]; acc += y((c >> 16) & 255, (c >> 8) & 255, c & 255);
            }
            f[oy * S + ox] = (byte) Math.round(acc / 9f);
        }
        for (int oy = 0; oy < hh; oy++) for (int ox = 0; ox < hh; ox++) {
            int r = 0, g = 0, b = 0, n = 0;
            for (int jy = 0; jy < 2; jy++) for (int jx = 0; jx < 2; jx++) {
                int u = Math.min(side - 1, (int) ((ox + (jx + 0.5f) / 2f) * side / hh)), v = Math.min(side - 1, (int) ((oy + (jy + 0.5f) / 2f) * side / hh));
                int c = rgb[(y0 + v) * w + x0 + u]; r += (c >> 16) & 255; g += (c >> 8) & 255; b += c & 255; n++;
            }
            r /= n; g /= n; b /= n;
            f[S * S + oy * hh + ox] = (byte) cb(r, g, b); f[S * S + hh * hh + oy * hh + ox] = (byte) cr(r, g, b);
        }
        return f;
    }
}
