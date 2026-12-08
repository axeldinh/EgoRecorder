package org.minibrain.egorecorder;

import java.io.BufferedOutputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.text.SimpleDateFormat;
import java.util.Arrays;
import java.util.Date;
import java.util.Locale;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;
import java.util.zip.ZipOutputStream;

/**
 * Keeping brains safe. Pure Java (no Android).
 *  - {@link #atomic}: a file is written next to itself and then renamed over the old one, so an app killed mid-save
 *    leaves the previous brain intact instead of a cut-off file (which would load as nothing: a fresh brain).
 *  - {@link #zip} / {@link #restore}: every saved brain, memory, history and taught object (the .bin files of the app's
 *    folder) into one .zip and back, e.g. to survive reinstalling the app.
 */
public final class BrainBackup {
    private BrainBackup() { }
    public interface Body { void write(DataOutputStream o) throws IOException; }
    static final long MAX_FILE = 256L << 20;

    /** Writes f through a temporary file and a rename: f is either the old file or the complete new one. */
    public static void atomic(File f, Body body) throws IOException {
        File t = new File(f.getPath() + ".tmp");
        try (DataOutputStream o = new DataOutputStream(new BufferedOutputStream(new FileOutputStream(t)))) { body.write(o); }
        catch (IOException | RuntimeException e) { t.delete(); throw e; }
        if (!t.renameTo(f)) { f.delete(); if (!t.renameTo(f)) { t.delete(); throw new IOException("could not replace " + f.getName()); } }
    }

    /** a file worth backing up: a plain .bin name (no folders) */
    static boolean keep(String name) {
        return name.endsWith(".bin") && !name.startsWith(".") && name.indexOf('/') < 0 && name.indexOf('\\') < 0 && !name.contains("..") && name.length() < 120;
    }

    /** Zips every .bin file of dir (and a short list of what is inside) into out. Returns the number of files. */
    public static int zip(File dir, OutputStream out, String app) throws IOException {
        File[] fs = dir.listFiles(); int n = 0;
        if (fs != null) Arrays.sort(fs);
        ZipOutputStream z = new ZipOutputStream(out);
        StringBuilder list = new StringBuilder(app + " brains, backed up " + new SimpleDateFormat("yyyy-MM-dd HH:mm", Locale.US).format(new Date()) + "\n");
        byte[] buf = new byte[1 << 16];
        if (fs != null) for (File f : fs) {
            if (!f.isFile() || !keep(f.getName())) continue;
            z.putNextEntry(new ZipEntry(f.getName()));
            try (InputStream in = new FileInputStream(f)) { int k; while ((k = in.read(buf)) > 0) z.write(buf, 0, k); }
            z.closeEntry(); n++; list.append(String.format(Locale.US, "  %-36s %,12d bytes%n", f.getName(), f.length()));
        }
        z.putNextEntry(new ZipEntry("backup.txt")); z.write(list.toString().getBytes(StandardCharsets.UTF_8)); z.closeEntry();
        z.finish(); z.flush();
        return n;
    }

    /** Puts the .bin files of a backup zip into dir (each written safely, replacing files of the same name; others are
     *  left alone). Anything else in the zip is ignored. Returns the number restored; IOException if none was found. */
    public static int restore(InputStream in, File dir) throws IOException {
        int n = 0; ZipInputStream z = new ZipInputStream(in); ZipEntry e; byte[] buf = new byte[1 << 16];
        while ((e = z.getNextEntry()) != null) {
            String name = e.getName();
            if (e.isDirectory() || !keep(name)) continue;
            ByteArrayOutputStream b = new ByteArrayOutputStream(); int k; long total = 0;
            while ((k = z.read(buf)) > 0) { total += k; if (total > MAX_FILE) throw new IOException(name + " is too large"); b.write(buf, 0, k); }
            final byte[] data = b.toByteArray();
            atomic(new File(dir, name), o -> o.write(data));
            n++;
        }
        if (n == 0) throw new IOException("no brains in this file");
        return n;
    }

    /** File name for a backup, e.g. EgoRecorder-brains-2026-12-08-2130.zip */
    public static String fileName(String app) { return app + "-brains-" + new SimpleDateFormat("yyyy-MM-dd-HHmm", Locale.US).format(new Date()) + ".zip"; }
}
