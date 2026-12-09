package org.minibrain.egorecorder;

import java.io.ByteArrayOutputStream;
import java.io.DataOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.io.PrintWriter;
import java.io.StringWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.text.SimpleDateFormat;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Date;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.zip.CRC32;
import java.util.zip.Deflater;
import java.util.zip.ZipEntry;
import java.util.zip.ZipOutputStream;

/**
 * A debug report: one .zip the user can save and send back, with everything needed to see what the app was doing.
 *   info.txt     app, device, settings, engine, learning state, brain health (per-layer weight sizes, NaN check)
 *   curves.csv   the learning curves shown on screen
 *   log.txt      the last lines of the app's own log (engine choices, blow-ups, errors), with times
 *   crash.txt    the last crash, if the app crashed since (written by {@link #installCrashHandler})
 *   files.txt    the brain folder: names and sizes
 *   view_*.png   the last view, what it imagined for it, and its surprise
 *   brain.bin    the brain itself (same format as on disk), when small enough, so it can be loaded and probed
 * Pure Java (no Android): the phone and the desktop both use it.
 */
public final class DebugReport {
    // ------------------------------------------------------------------ app log (ring buffer)
    private static final ArrayDeque<String> LOG = new ArrayDeque<>();
    private static final int LOG_MAX = 600;
    private static final SimpleDateFormat TS = new SimpleDateFormat("HH:mm:ss.SSS", Locale.US);

    /** Adds a line to the app's log (kept in memory, the last 600 lines). Safe from any thread. */
    public static void log(String msg) {
        String l; synchronized (TS) { l = TS.format(new Date()) + "  [" + Thread.currentThread().getName() + "] " + msg; }
        synchronized (LOG) { LOG.addLast(l); while (LOG.size() > LOG_MAX) LOG.removeFirst(); }
    }
    /** Logs an error with its stack trace. */
    public static void log(String msg, Throwable e) { log(msg + "\n" + stack(e)); }
    static String stack(Throwable e) { StringWriter w = new StringWriter(); e.printStackTrace(new PrintWriter(w)); return w.toString(); }
    static String logText() { synchronized (LOG) { return String.join("\n", LOG) + "\n"; } }

    /** Writes any crash (with the recent log) to dir/crash.txt before the app dies; the next report includes it. Call once at start-up. */
    public static synchronized void installCrashHandler(File dir) {
        final Thread.UncaughtExceptionHandler prev = Thread.getDefaultUncaughtExceptionHandler();
        if (prev instanceof Crash) return;
        Thread.setDefaultUncaughtExceptionHandler(new Crash(dir, prev));
    }
    private static final class Crash implements Thread.UncaughtExceptionHandler {
        final File dir; final Thread.UncaughtExceptionHandler prev;
        Crash(File dir, Thread.UncaughtExceptionHandler prev) { this.dir = dir; this.prev = prev; }
        @Override public void uncaughtException(Thread t, Throwable e) {
            try (OutputStream o = new FileOutputStream(new File(dir, "crash.txt"))) {
                String s = new Date() + "  crash in thread " + t.getName() + "\n" + stack(e) + "\n--- log before it ---\n" + logText();
                o.write(s.getBytes(StandardCharsets.UTF_8));
            } catch (Exception ignored) { }
            if (prev != null) prev.uncaughtException(t, e);
        }
    }

    // ------------------------------------------------------------------ building a report
    private final Map<String, String> info = new LinkedHashMap<>();
    private final Map<String, float[]> curves = new LinkedHashMap<>();
    private final Map<String, byte[]> files = new LinkedHashMap<>();
    private final StringBuilder brains = new StringBuilder();

    public DebugReport(String app) {
        put("app", app);
        put("made", new SimpleDateFormat("yyyy-MM-dd HH:mm:ss Z", Locale.US).format(new Date()));
        put("java", System.getProperty("java.vendor") + " " + System.getProperty("java.version"));
        put("os", System.getProperty("os.name") + " " + System.getProperty("os.version") + " " + System.getProperty("os.arch"));
        Runtime r = Runtime.getRuntime();
        put("processors", r.availableProcessors());
        put("memory", String.format(Locale.US, "%d MB used of %d MB max", (r.totalMemory() - r.freeMemory()) >> 20, r.maxMemory() >> 20));
        put("conv engine", NativeConv.STATUS);
    }
    /** A line of info.txt (later puts with the same key replace earlier ones). */
    public DebugReport put(String key, Object value) { info.put(key, String.valueOf(value)); return this; }
    /** A learning curve (one column of curves.csv). */
    public DebugReport curve(String name, float[] h) { if (h != null) curves.put(name, h.clone()); return this; }
    /** A colour view (Colour.K × S × S floats, as the brain sees it) saved as a PNG. */
    public DebugReport view(String name, float[] v, int S) {
        if (v == null || v.length < S * S) return this;
        int[] px = v.length >= Colour.K * S * S ? Colour.argb(v, S) : grey(v, S);
        files.put("view_" + name + ".png", png(px, S, S)); return this;
    }
    /**
     * The Objects shelf (objects.bin in dir): objects.txt lists each object and its number of views, and objects.png shows
     * up to 8 of its views in a row (48 px each, one row per object, at most 40 rows), to see what was taught or found.
     */
    public DebugReport objects(File dir) {
        File f = new File(dir, "objects.bin"); if (!f.exists()) return this;
        try (java.io.DataInputStream in = new java.io.DataInputStream(new java.io.BufferedInputStream(new java.io.FileInputStream(f)))) {
            java.util.List<ObjectViews.Saved> got = ObjectViews.read(in); if (got == null || got.isEmpty()) return this;
            StringBuilder sb = new StringBuilder(); int rows = Math.min(40, got.size()), C = 48, per = 8, W = per * C;
            int[] px = new int[W * rows * C]; java.util.Arrays.fill(px, 0xFF000000);
            for (int r = 0; r < got.size(); r++) {
                ObjectViews.Saved o = got.get(r); sb.append(r + 1).append(". ").append(o.name).append(" · ").append(o.views.size()).append(" views\n");
                if (r >= rows) continue;
                int nv = o.views.size(), show = Math.min(per, nv);
                for (int k = 0; k < show; k++) { byte[] v = o.views.get(nv == 1 ? 0 : k * (nv - 1) / Math.max(1, show - 1)); int vs = ObjectViews.side(v);
                    for (int y = 0; y < C; y++) for (int x = 0; x < C; x++) { int g = v[(y * vs / C) * vs + x * vs / C] & 0xFF;
                        px[(r * C + y) * W + k * C + x] = 0xFF000000 | (g << 16) | (g << 8) | g; } }
            }
            files.put("objects.txt", sb.toString().getBytes(StandardCharsets.UTF_8)); files.put("objects.png", png(px, W, rows * C));
        } catch (IOException | RuntimeException e) { files.put("objects.txt", ("could not read the shelf: " + e).getBytes(StandardCharsets.UTF_8)); }
        return this;
    }
    /** A brain's health in info.txt, and the brain itself as brain_<name>.bin when it is at most maxBytes. */
    public DebugReport brain(String name, Brain b, long maxBytes) {
        if (b == null) return this;
        StringBuilder s = brains;
        s.append("\n[brain ").append(name).append("] ").append(Brain.RES_NAMES[b.resIdx]).append(' ').append(Brain.WIDTH_NAMES[b.widthIdx])
         .append(", ").append(b.paramCount()).append(" parameters, ").append(b.steps()).append(" steps, learning rate ").append(b.lr)
         .append(", finite ").append(b.finite()).append(b.latent() ? ", latent learning on (latent loss " + b.latentLoss() + ")" : "").append('\n');
        s.append("  layer        weights rms   bias rms   Adam v rms\n");
        int i = 0;
        for (Brain.Conv c : b.convs()) {
            s.append(String.format(Locale.US, "  conv%-2d %3d→%-3d %10.4f %10.4f %12.3e%n", i++, c.ci, c.co,
                    rms(b.P, c.off, c.bOff), rms(b.P, c.bOff, c.bOff + c.co), rms(b.v, c.off, c.bOff + c.co)));
        }
        s.append(String.format(Locale.US, "  movement (FiLM)    %10.4f %10.4f%n", rms(b.P, b.offG, b.offGb), rms(b.P, b.offB, b.offBb)));
        long bytes = 20L + 12L * b.paramCount();
        if (bytes <= maxBytes) {
            try { ByteArrayOutputStream bo = new ByteArrayOutputStream(); b.save(new DataOutputStream(bo)); files.put("brain_" + name + ".bin", bo.toByteArray()); }
            catch (IOException e) { s.append("  (could not copy the brain: ").append(e).append(")\n"); }
        } else s.append("  (brain file left out: ").append(bytes >> 20).append(" MB)\n");
        return this;
    }
    /** Lists a folder (names, sizes, dates) and picks up crash.txt from it. */
    public DebugReport folder(File dir) {
        StringBuilder s = new StringBuilder(dir.getAbsolutePath()).append('\n');
        File[] fs = dir.listFiles();
        if (fs != null) {
            java.util.Arrays.sort(fs);
            SimpleDateFormat d = new SimpleDateFormat("yyyy-MM-dd HH:mm", Locale.US);
            for (File f : fs) s.append(String.format(Locale.US, "  %-40s %10d  %s%n", f.getName() + (f.isDirectory() ? "/" : ""), f.length(), d.format(new Date(f.lastModified()))));
        }
        files.put("files.txt", s.toString().getBytes(StandardCharsets.UTF_8));
        File crash = new File(dir, "crash.txt");
        if (crash.exists() && crash.length() < 1 << 20) try { files.put("crash.txt", Files.readAllBytes(crash.toPath())); } catch (IOException ignored) { }
        return this;
    }
    /** Any other text file. */
    public DebugReport text(String name, String body) { files.put(name, body.getBytes(StandardCharsets.UTF_8)); return this; }

    /** File name to save the report under, e.g. MiniBrain-debug-2026-12-08-1530.zip */
    public static String fileName(String app) { return app + "-debug-" + new SimpleDateFormat("yyyy-MM-dd-HHmmss", Locale.US).format(new Date()) + ".zip"; }

    /** Writes the .zip. */
    public void write(OutputStream out) throws IOException {
        ZipOutputStream z = new ZipOutputStream(out);
        StringBuilder s = new StringBuilder();
        for (Map.Entry<String, String> e : info.entrySet()) s.append(e.getKey()).append(": ").append(e.getValue()).append('\n');
        s.append(brains);
        entry(z, "info.txt", s.toString().getBytes(StandardCharsets.UTF_8));
        entry(z, "log.txt", logText().getBytes(StandardCharsets.UTF_8));
        if (!curves.isEmpty()) entry(z, "curves.csv", csv().getBytes(StandardCharsets.UTF_8));
        for (Map.Entry<String, byte[]> e : files.entrySet()) entry(z, e.getKey(), e.getValue());
        z.finish(); z.flush();
    }
    public byte[] toBytes() throws IOException { ByteArrayOutputStream b = new ByteArrayOutputStream(); write(b); return b.toByteArray(); }

    private String csv() {
        List<String> names = new ArrayList<>(curves.keySet()); int n = 0;
        for (float[] h : curves.values()) n = Math.max(n, h.length);
        StringBuilder s = new StringBuilder("point," + String.join(",", names) + "\n");
        for (int i = 0; i < n; i++) {
            s.append(i);
            for (String k : names) { float[] h = curves.get(k); s.append(','); if (i < h.length) s.append(h[i]); }
            s.append('\n');
        }
        return s.toString();
    }
    private static void entry(ZipOutputStream z, String name, byte[] b) throws IOException { z.putNextEntry(new ZipEntry(name)); z.write(b); z.closeEntry(); }
    static double rms(float[] a, int from, int to) { if (to <= from) return 0; double s = 0; for (int k = from; k < to; k++) s += (double) a[k] * a[k]; return Math.sqrt(s / (to - from)); }
    private static int[] grey(float[] v, int S) {
        int[] c = new int[S * S]; for (int k = 0; k < c.length; k++) { int g = Colour.c255(v[k]); c[k] = 0xFF000000 | g << 16 | g << 8 | g; } return c;
    }

    // ------------------------------------------------------------------ minimal PNG (no ImageIO on Android, no Bitmap on desktop)
    static byte[] png(int[] argb, int w, int h) {
        try {
            ByteArrayOutputStream raw = new ByteArrayOutputStream();
            for (int y = 0; y < h; y++) {
                raw.write(0);
                for (int x = 0; x < w; x++) { int c = argb[y * w + x]; raw.write(c >> 16 & 0xFF); raw.write(c >> 8 & 0xFF); raw.write(c & 0xFF); }
            }
            Deflater d = new Deflater(); d.setInput(raw.toByteArray()); d.finish();
            ByteArrayOutputStream zd = new ByteArrayOutputStream(); byte[] buf = new byte[8192];
            while (!d.finished()) zd.write(buf, 0, d.deflate(buf)); d.end();
            ByteArrayOutputStream o = new ByteArrayOutputStream(); DataOutputStream out = new DataOutputStream(o);
            out.write(new byte[]{(byte) 0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'});
            ByteArrayOutputStream ih = new ByteArrayOutputStream(); DataOutputStream ihd = new DataOutputStream(ih);
            ihd.writeInt(w); ihd.writeInt(h); ihd.write(new byte[]{8, 2, 0, 0, 0});   // 8-bit RGB
            chunk(out, "IHDR", ih.toByteArray()); chunk(out, "IDAT", zd.toByteArray()); chunk(out, "IEND", new byte[0]);
            return o.toByteArray();
        } catch (IOException e) { throw new RuntimeException(e); }
    }
    private static void chunk(DataOutputStream out, String type, byte[] data) throws IOException {
        byte[] t = type.getBytes(StandardCharsets.US_ASCII); CRC32 c = new CRC32(); c.update(t); c.update(data);
        out.writeInt(data.length); out.write(t); out.write(data); out.writeInt((int) c.getValue());
    }
}
