package org.minibrain.egorecorder;

import java.lang.reflect.Field;
import java.lang.reflect.Modifier;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/** Wraps a GpuApi and times every GPU call (waiting for the GPU before and after), to show where a learning step's time goes. */
final class ProfGpu implements GpuApi {
    final GpuApi g; private final Map<Integer, String> names = new HashMap<>(); final Map<String, long[]> t = new HashMap<>();
    ProfGpu(GpuApi g) { this.g = g; }

    private static String nameOf(String src) {
        for (Field f : GpuShaders.class.getDeclaredFields())
            if (Modifier.isStatic(f.getModifiers()) && f.getType() == String.class)
                try { f.setAccessible(true); if (src.equals(f.get(null))) return f.getName(); } catch (Exception ignored) { }
        return "?";
    }
    private void add(String k, long ns) { long[] a = t.computeIfAbsent(k, x -> new long[2]); a[0] += ns; a[1]++; }
    private long start() { g.finish(); return System.nanoTime(); }
    private void stop(String k, long t0) { g.finish(); add(k, System.nanoTime() - t0); }

    public int buffer(int n) { return g.buffer(n); }
    public void write(int b, float[] d, int n) { long t0 = start(); g.write(b, d, n); stop("upload", t0); }
    public void read(int b, float[] d, int n) { long t0 = start(); g.read(b, d, n); stop("download", t0); }
    public void copy(int s, int d, int n) { long t0 = start(); g.copy(s, d, n); stop("copy", t0); }
    public int program(String src) { int id = g.program(src); names.put(id, nameOf(src)); return id; }
    public void run(int p, int[] b, int[] u, float[] f, int gx) { long t0 = start(); g.run(p, b, u, f, gx); stop(names.get(p), t0); }
    public void runT(int p, int[] b, int[] tx, int[] u, float[] f, int gx) { long t0 = start(); g.runT(p, b, tx, u, f, gx); stop(names.get(p), t0); }
    public void finish() { g.finish(); }
    public void release() { g.release(); }
    public String renderer() { return g.renderer(); }

    void reset() { t.clear(); }

    /** "kernel  ms/step  share" lines, biggest first */
    String report(int steps, int top) {
        List<Map.Entry<String, long[]>> es = new ArrayList<>(t.entrySet());
        es.sort((a, b) -> Long.compare(b.getValue()[0], a.getValue()[0]));
        long tot = 0; for (Map.Entry<String, long[]> e : es) tot += e.getValue()[0];
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < Math.min(top, es.size()); i++) {
            long[] v = es.get(i).getValue();
            sb.append(String.format(Locale.US, "%-20s %7.1f ms %3.0f%%  x%d%n", es.get(i).getKey(), v[0] / 1e6 / steps, 100.0 * v[0] / tot, v[1] / steps));
        }
        sb.append(String.format(Locale.US, "%-20s %7.1f ms (calls: %d per step)%n", "total, timed one by one", tot / 1e6 / steps, count() / steps));
        return sb.toString();
    }
    private long count() { long c = 0; for (long[] v : t.values()) c += v[1]; return c; }
}
