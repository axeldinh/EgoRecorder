package org.minibrain.egorecorder;

import java.io.ByteArrayInputStream;
import java.io.DataInputStream;
import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.HashMap;
import java.util.Map;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;

/**
 * The debug report (DebugReport): the .zip holds info, log, curves, PNG views that decode, the brain (loads back the
 * same), the folder listing and a crash written by the crash handler.
 */
public final class DebugReportTest {
    static void fail(String m) { System.out.println("FAIL: " + m); System.exit(1); }

    public static void main(String[] args) throws Exception {
        File dir = Files.createTempDirectory("dbg").toFile();
        Brain b = new Brain(0, 0, 3, 1);
        int S = b.S; java.util.Random r = new java.util.Random(1);
        float[] x = new float[Colour.K * S * S]; for (int k = 0; k < x.length; k++) x[k] = r.nextFloat();
        b.train(new float[][]{x}, new float[][]{new float[Brain.A]}, new float[][]{x});
        // a crash on some thread, caught by the handler (called directly: a real one would end the test)
        DebugReport.log("before the crash");
        DebugReport.installCrashHandler(dir);
        Thread.getDefaultUncaughtExceptionHandler().uncaughtException(new Thread("worker"), new IllegalStateException("boom"));

        // a shelf with two objects (64 px views), to be shown in objects.png / objects.txt
        java.util.List<String> on = java.util.Arrays.asList("Thing 1", "mug"); java.util.List<java.util.List<byte[]>> ov = new java.util.ArrayList<>();
        for (int o = 0; o < 2; o++) { java.util.List<byte[]> l = new java.util.ArrayList<>(); for (int k = 0; k < 3 + 7 * o; k++) { byte[] v = new byte[64 * 64]; java.util.Arrays.fill(v, (byte) (40 * k)); l.add(v); } ov.add(l); }
        try (java.io.DataOutputStream o = new java.io.DataOutputStream(new java.io.FileOutputStream(new java.io.File(dir, "objects.bin")))) { ObjectViews.write(o, on, ov); }
        DebugReport rep = new DebugReport("Test").put("steps", b.steps())
                .curve("copy", new float[]{1, 2, 3}).curve("motion", new float[]{0.5f, 0.25f})
                .view("now", x, S).view("surprise", new float[S * S], S).brain("motion", b, 16L << 20).brain("big", b, 10).objects(dir).folder(dir);
        byte[] zip = rep.toBytes();
        Map<String, byte[]> e = new HashMap<>();
        try (ZipInputStream z = new ZipInputStream(new ByteArrayInputStream(zip))) { ZipEntry en; while ((en = z.getNextEntry()) != null) e.put(en.getName(), z.readAllBytes()); }
        System.out.println("entries: " + new java.util.TreeSet<>(e.keySet()) + ", " + zip.length / 1024 + " kB");
        for (String n : new String[]{"info.txt", "log.txt", "curves.csv", "view_now.png", "view_surprise.png", "brain_motion.bin", "files.txt", "crash.txt"})
            if (!e.containsKey(n)) fail("missing " + n);
        if (e.containsKey("brain_big.bin")) fail("brain over the size limit was included");
        String info = new String(e.get("info.txt"), StandardCharsets.UTF_8), crash = new String(e.get("crash.txt"), StandardCharsets.UTF_8);
        if (!info.contains("steps: 1") || !info.contains("[brain motion]") || !info.contains("finite true")) fail("info.txt incomplete:\n" + info);
        if (!crash.contains("boom") || !crash.contains("before the crash")) fail("crash.txt incomplete");
        if (!new String(e.get("curves.csv"), StandardCharsets.UTF_8).startsWith("point,copy,motion\n0,1.0,0.5\n")) fail("curves.csv wrong");
        java.awt.image.BufferedImage im = javax.imageio.ImageIO.read(new ByteArrayInputStream(e.get("view_now.png")));
        if (im == null || im.getWidth() != S || im.getRGB(3, 5) != Colour.argb(x, S, 5 * S + 3)) fail("PNG does not decode to the view");
        Brain back = new Brain(0, 0, 9, 1);
        if (!back.load(new DataInputStream(new ByteArrayInputStream(e.get("brain_motion.bin"))))) fail("brain does not load back");
        for (int k = 0; k < b.P.length; k++) if (back.P[k] != b.P[k]) fail("brain differs after loading");
        String objs = new String(e.getOrDefault("objects.txt", new byte[0]), StandardCharsets.UTF_8);
        java.awt.image.BufferedImage sheet = e.containsKey("objects.png") ? javax.imageio.ImageIO.read(new ByteArrayInputStream(e.get("objects.png"))) : null;
        if (!objs.contains("1. Thing 1 · 3 views") || !objs.contains("2. mug · 10 views")) fail("objects.txt wrong:\n" + objs);
        if (sheet == null || sheet.getWidth() != 8 * 48 || sheet.getHeight() != 2 * 48 || (sheet.getRGB(48 + 5, 5) & 0xFF) != 40) fail("objects.png wrong");
        System.out.print(info);
        b.shutdown(); back.shutdown();
        System.out.println("OK"); System.exit(0);
    }
}
