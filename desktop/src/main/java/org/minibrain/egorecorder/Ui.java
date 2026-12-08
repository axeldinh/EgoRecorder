package org.minibrain.egorecorder;

import javax.swing.BorderFactory;
import javax.swing.JButton;
import javax.swing.JComponent;
import javax.swing.JLabel;
import java.awt.Color;
import java.awt.Cursor;
import java.awt.Font;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.image.BufferedImage;
import java.io.File;
import java.util.prefs.Preferences;

/** Shared look and small helpers for the desktop app (same colours as the phone app). */
final class Ui {
    static final Color BG = new Color(0x0B110E), PANEL = new Color(0x16201B), PILL = new Color(0x22302A), ACCENT = new Color(0x3BE37F),
            ON_ACCENT = new Color(0x062014), TEXT = new Color(0xEAF4EE), MUTED = new Color(0x9FB1A6), SOFT = new Color(0xB9CDC0),
            WARM = new Color(0xFFC34D), PINK = new Color(0xFF4FA3), RED = new Color(0xE0245E), CHART = new Color(0x121B17);
    static final Preferences PREFS = Preferences.userRoot().node("org/minibrain/desktop");
    static final Font BASE = new Font(Font.SANS_SERIF, Font.PLAIN, 13);

    /** Where brains and taught objects are kept: ~/MiniBrain */
    static File dir() { File d = new File(System.getProperty("user.home"), "MiniBrain"); d.mkdirs(); return d; }

    static JButton pill(String text, boolean on) {
        JButton b = new JButton(text); b.setFont(BASE); b.setFocusPainted(false); b.setOpaque(true); b.setBorderPainted(false);
        b.setBorder(BorderFactory.createEmptyBorder(8, 16, 8, 16)); b.setCursor(Cursor.getPredefinedCursor(Cursor.HAND_CURSOR));
        style(b, on); return b;
    }
    static void style(JButton b, boolean on) { b.setBackground(on ? ACCENT : PILL); b.setForeground(on ? ON_ACCENT : Color.WHITE); }
    static JLabel label(String t, Color c, int size) { JLabel l = new JLabel(t); l.setForeground(c); l.setFont(BASE.deriveFont((float) size)); return l; }
    static void dark(JComponent c) { c.setBackground(BG); c.setForeground(TEXT); c.setFont(BASE); }

    static void smooth(Graphics2D g) {
        g.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
        g.setRenderingHint(RenderingHints.KEY_TEXT_ANTIALIASING, RenderingHints.VALUE_TEXT_ANTIALIAS_ON);
    }

    /** image from a view in [0,1] (grey, or colour planes); heat = black→red→yellow colouring for error maps */
    static BufferedImage img(float[] v, int s, boolean heat) {
        BufferedImage im = new BufferedImage(s, s, BufferedImage.TYPE_INT_RGB);
        for (int k = 0; k < s * s; k++) {
            float x = Math.max(0, Math.min(1, v[k])); int rgb;
            if (heat) { x = Math.min(1, x * 3); rgb = ((int) (255 * Math.min(1, x * 2)) << 16) | ((int) (255 * Math.max(0, x * 2 - 1)) << 8) | (int) (90 * (1 - x)); }
            else if (v.length >= Colour.K * s * s) rgb = Colour.argb(v, s, k) & 0xFFFFFF;   // a colour view
            else { int g = (int) (x * 255); rgb = (g << 16) | (g << 8) | g; }
            im.setRGB(k % s, k / s, rgb);
        }
        return im;
    }
    static BufferedImage img(byte[] b, int s) {
        BufferedImage im = new BufferedImage(s, s, BufferedImage.TYPE_INT_RGB);
        for (int k = 0; k < s * s; k++) { int g = b[k] & 0xFF; im.setRGB(k % s, k / s, (g << 16) | (g << 8) | g); }
        return im;
    }
    static float[] toF(byte[] b) { float[] f = new float[b.length]; for (int k = 0; k < b.length; k++) f[k] = (b[k] & 0xFF) / 255f; return f; }
    static int threads() { return Math.max(1, Math.min(12, Runtime.getRuntime().availableProcessors() - 1)); }
}
