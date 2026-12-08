package org.minibrain.egorecorder;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.util.zip.ZipEntry;
import java.util.zip.ZipOutputStream;

/**
 * Keeping brains safe (BrainBackup): a save that fails halfway leaves the old brain loadable; a backup of a folder
 * restores every brain into an empty one (as after reinstalling) bit for bit; a backup can't write outside the folder.
 */
public final class BrainBackupTest {
    static void fail(String m) { System.out.println("FAIL: " + m); System.exit(1); }

    public static void main(String[] args) throws Exception {
        File dir = Files.createTempDirectory("brains").toFile();
        Brain b = new Brain(0, 0, 3, 1); File f = new File(dir, "brain_motion_r0_w0.bin");
        BrainBackup.atomic(f, b::save);
        // 1. a save that dies halfway (the app killed while writing) leaves the previous brain as it was
        try { BrainBackup.atomic(f, o -> { o.writeInt(12345); throw new IOException("killed"); }); fail("the failing save didn't fail"); } catch (IOException expected) { }
        Brain back = new Brain(0, 0, 9, 1);
        try (DataInputStream in = new DataInputStream(new FileInputStream(f))) { if (!back.load(in)) fail("brain unreadable after a failed save"); }
        if (new File(dir, f.getName() + ".tmp").exists()) fail("temporary file left behind");
        // 2. backup → restore into an empty folder (a reinstalled app)
        Files.write(new File(dir, "objects.bin").toPath(), new byte[]{1, 2, 3});
        Files.write(new File(dir, "crash.txt").toPath(), new byte[]{9});
        ByteArrayOutputStream zip = new ByteArrayOutputStream();
        int n = BrainBackup.zip(dir, zip, "Test");
        if (n != 2) fail("backed up " + n + " files, expected 2 (.bin only)");
        File fresh = Files.createTempDirectory("reinstalled").toFile();
        int r = BrainBackup.restore(new ByteArrayInputStream(zip.toByteArray()), fresh);
        if (r != 2 || !new File(fresh, "objects.bin").exists() || new File(fresh, "crash.txt").exists()) fail("restore put back the wrong files");
        Brain again = new Brain(0, 0, 11, 1);
        try (DataInputStream in = new DataInputStream(new FileInputStream(new File(fresh, f.getName())))) { if (!again.load(in)) fail("restored brain unreadable"); }
        for (int k = 0; k < b.P.length; k++) if (again.P[k] != b.P[k]) fail("restored brain differs");
        // 3. a zip naming files outside the folder writes nothing there
        ByteArrayOutputStream evil = new ByteArrayOutputStream();
        try (ZipOutputStream z = new ZipOutputStream(evil)) {
            for (String name : new String[]{"../escape.bin", "sub/dir.bin", "/abs.bin"}) { z.putNextEntry(new ZipEntry(name)); z.write(1); z.closeEntry(); }
        }
        File target = Files.createTempDirectory("target").toFile();
        try { BrainBackup.restore(new ByteArrayInputStream(evil.toByteArray()), target); fail("accepted a zip with no usable brains"); } catch (IOException expected) { }
        if (new File(target.getParentFile(), "escape.bin").exists() || target.list().length != 0) fail("wrote outside the folder");
        // 4. not a zip at all
        try { BrainBackup.restore(new ByteArrayInputStream(new byte[]{1, 2, 3}), target); fail("accepted a non-zip"); } catch (IOException expected) { }
        System.out.printf("backup of %d files, %d kB; restored %d; unsafe names refused%n", n, zip.size() / 1024, r);
        b.shutdown(); back.shutdown(); again.shutdown();
        System.out.println("OK"); System.exit(0);
    }
}
