package org.minibrain.egorecorder;

import org.openpnp.capture.CaptureDevice;
import org.openpnp.capture.CaptureFormat;
import org.openpnp.capture.CaptureStream;
import org.openpnp.capture.OpenPnpCapture;

import java.awt.Color;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.image.BufferedImage;
import java.awt.image.DataBufferByte;
import java.util.ArrayList;
import java.util.List;

/**
 * The computer's camera, mirrored like a mirror. Keeps the latest colour frame for display and converts frames
 * into the same upright centre-square grey views the phone brains learn from. If no camera can be opened it
 * falls back to a small synthetic scene so everything still runs.
 */
final class Webcam {
    interface Listener { void onFrame(Webcam cam, long tNanos); }

    private volatile BufferedImage latest; private volatile long latestT;
    private final List<Listener> listeners = new ArrayList<>();
    private volatile boolean running = true;
    volatile String status = "Starting camera…"; volatile boolean synthetic = false;
    private OpenPnpCapture capture; private CaptureStream stream;
    private final List<String> deviceNames = new ArrayList<>();
    private volatile int deviceIdx = 0;
    private Thread thread;

    Webcam(int device) { deviceIdx = device; start(); }

    synchronized void addListener(Listener l) { listeners.add(l); }
    synchronized void removeListener(Listener l) { listeners.remove(l); }
    List<String> devices() { return deviceNames; }
    int device() { return deviceIdx; }

    void switchTo(int idx) { stop(); deviceIdx = idx; running = true; start(); }

    private void start() {
        thread = new Thread(this::loop, "webcam"); thread.setDaemon(true); thread.start();
    }
    void stop() {
        running = false;
        if (thread != null) try { thread.join(3000); } catch (InterruptedException ignored) { }
    }

    private void loop() {
        try {
            if (capture == null) capture = new OpenPnpCapture();
            List<CaptureDevice> devs = capture.getDevices();
            if (devs == null) devs = new ArrayList<>();
            deviceNames.clear(); for (CaptureDevice d : devs) deviceNames.add(d.getName());
            if (devs.isEmpty()) throw new IllegalStateException("no camera found");
            CaptureDevice dev = devs.get(Math.min(deviceIdx, devs.size() - 1));
            CaptureFormat best = null; long bs = Long.MAX_VALUE;
            for (CaptureFormat f : dev.getFormats()) {
                int w = f.getFormatInfo().width, h = f.getFormatInfo().height, fps = f.getFormatInfo().fps;
                long sc = Math.abs((long) w * h - 640L * 480) / 1000 + Math.max(0, 30 - fps) * 200L;
                if (sc < bs) { bs = sc; best = f; }
            }
            if (best == null) throw new IllegalStateException("camera reports no formats");
            stream = dev.openStream(best);
            status = dev.getName() + " · " + best.getFormatInfo().width + "×" + best.getFormatInfo().height;
            long lastNew = System.nanoTime();
            while (running) {
                if (stream.hasNewFrame()) {
                    BufferedImage im = stream.capture();
                    lastNew = System.nanoTime();
                    publish(mirror(im), lastNew);
                } else {
                    if (System.nanoTime() - lastNew > 5_000_000_000L) { status = dev.getName() + " sends no pictures. On a Mac, allow camera access in System Settings → Privacy & Security → Camera."; lastNew = System.nanoTime(); }
                    Thread.sleep(3);
                }
            }
            stream.close(); stream = null;
        } catch (Throwable t) {
            status = "No camera (" + (t.getMessage() == null ? t.getClass().getSimpleName() : t.getMessage()) + "). Showing a practice scene instead.";
            synthetic = true;
            practiceScene();
        }
    }

    private void publish(BufferedImage im, long t) {
        latest = im; latestT = t;
        List<Listener> ls; synchronized (this) { ls = new ArrayList<>(listeners); }
        for (Listener l : ls) try { l.onFrame(this, t); } catch (Throwable ignored) { }
    }

    private static BufferedImage mirror(BufferedImage src) {
        int w = src.getWidth(), h = src.getHeight();
        BufferedImage o = new BufferedImage(w, h, BufferedImage.TYPE_3BYTE_BGR);
        Graphics2D g = o.createGraphics(); g.drawImage(src, w, 0, -w, h, null); g.dispose();
        return o;
    }

    /** A few shapes drifting and turning over a textured background: something to learn from without a camera. */
    private void practiceScene() {
        long t0 = System.nanoTime();
        while (running) {
            double t = (System.nanoTime() - t0) / 1e9;
            BufferedImage im = new BufferedImage(640, 480, BufferedImage.TYPE_3BYTE_BGR);
            Graphics2D g = im.createGraphics(); g.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
            for (int y = 0; y < 480; y += 40) for (int x = 0; x < 640; x += 40) { int v = 60 + ((x / 40 + y / 40) % 2) * 30; g.setColor(new Color(v, v, v + 10)); g.fillRect(x, y, 40, 40); }
            g.setColor(new Color(230, 200, 60)); g.fillOval((int) (320 + 180 * Math.cos(t * 0.7)) - 50, (int) (240 + 120 * Math.sin(t * 0.9)) - 50, 100, 100);
            g.setColor(new Color(60, 160, 230)); g.rotate(t * 0.8, 320 + 150 * Math.sin(t * 0.4), 240); g.fillRect((int) (320 + 150 * Math.sin(t * 0.4)) - 60, 210, 120, 60);
            g.dispose();
            publish(im, System.nanoTime());
            try { Thread.sleep(33); } catch (InterruptedException e) { return; }
        }
    }

    BufferedImage latest() { return latest; }
    long latestTime() { return latestT; }

    /** Centre square of an image as n×n grey bytes, each pixel the mean of a 3×3 grid of samples inside its cell. */
    static byte[] greySquare(BufferedImage im, int n) {
        if (im == null) return null;
        int W = im.getWidth(), H = im.getHeight(), side = Math.min(W, H), x0 = (W - side) / 2, y0 = (H - side) / 2;
        byte[] px = ((DataBufferByte) im.getRaster().getDataBuffer()).getData();   // BGR
        byte[] f = new byte[n * n];
        for (int oy = 0; oy < n; oy++) for (int ox = 0; ox < n; ox++) {
            int acc = 0;
            for (int jy = 0; jy < 3; jy++) for (int jx = 0; jx < 3; jx++) {
                int u = x0 + (int) ((ox + (jx + 0.5f) / 3f) * side / n), v = y0 + (int) ((oy + (jy + 0.5f) / 3f) * side / n);
                int q = (v * W + u) * 3;
                acc += (114 * (px[q] & 0xFF) + 587 * (px[q + 1] & 0xFF) + 299 * (px[q + 2] & 0xFF)) / 1000;
            }
            f[oy * n + ox] = (byte) Math.round(acc / 9f);
        }
        return f;
    }

    /** Centre square as a colour view (brightness n×n + half-size colour planes, see Colour). */
    static byte[] colourSquare(BufferedImage im, int n) {
        if (im == null) return null;
        int W = im.getWidth(), H = im.getHeight();
        byte[] px = ((DataBufferByte) im.getRaster().getDataBuffer()).getData();   // BGR
        int[] rgb = new int[W * H];
        for (int k = 0; k < rgb.length; k++) rgb[k] = ((px[3 * k + 2] & 0xFF) << 16) | ((px[3 * k + 1] & 0xFF) << 8) | (px[3 * k] & 0xFF);
        return Colour.fromRgb(rgb, W, H, n);
    }

    void close() { stop(); try { if (capture != null) capture.close(); } catch (Throwable ignored) { } }
}
