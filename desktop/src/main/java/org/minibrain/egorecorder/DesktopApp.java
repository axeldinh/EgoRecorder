package org.minibrain.egorecorder;

import javax.swing.AbstractAction;
import javax.swing.JButton;
import javax.swing.JComboBox;
import javax.swing.JComponent;
import javax.swing.JFrame;
import javax.swing.JPanel;
import javax.swing.KeyStroke;
import javax.swing.SwingUtilities;
import javax.swing.UIManager;
import java.awt.BorderLayout;
import java.awt.CardLayout;
import java.awt.Dimension;
import java.awt.FlowLayout;
import java.awt.event.ActionEvent;
import java.awt.event.WindowAdapter;
import java.awt.event.WindowEvent;

/** MiniBrain for Windows and macOS: the phone app's brains, learning live from the computer's camera. */
public final class DesktopApp {
    public static void main(String[] args) {
        DebugReport.installCrashHandler(Ui.dir());
        DebugReport.log("MiniBrain starting: " + System.getProperty("os.name") + " " + System.getProperty("os.arch"));
        if (Ui.PREFS.getBoolean("gpu", true)) DesktopGpu.init();   // must run on the main thread, before the window toolkit
        System.setProperty("apple.awt.application.name", "MiniBrain");
        SwingUtilities.invokeLater(DesktopApp::build);
    }

    private static void build() {
        try { UIManager.setLookAndFeel(UIManager.getCrossPlatformLookAndFeelClassName()); } catch (Exception ignored) { }
        UIManager.put("OptionPane.messageFont", Ui.BASE.deriveFont(14f));
        Webcam cam = new Webcam(Ui.PREFS.getInt("camera", 0));
        LearnView learn = new LearnView(cam); ObjectsView objects = new ObjectsView(cam);

        JFrame f = new JFrame("MiniBrain");
        JPanel root = new JPanel(new BorderLayout()); root.setBackground(Ui.BG);
        JPanel tabs = new JPanel(new FlowLayout(FlowLayout.LEFT, 8, 10)); tabs.setBackground(Ui.BG);
        tabs.add(Ui.label("  MiniBrain   ", Ui.TEXT, 18));
        JButton tLearn = Ui.pill("◉  Learn", true), tObj = Ui.pill("◈  Objects", false);
        tabs.add(tLearn); tabs.add(tObj);
        JComboBox<String> camBox = new JComboBox<>(); camBox.setVisible(false);
        tabs.add(camBox);
        CardLayout cards = new CardLayout(); JPanel body = new JPanel(cards);
        body.add(learn, "learn"); body.add(objects, "objects");
        root.add(tabs, BorderLayout.NORTH); root.add(body, BorderLayout.CENTER);

        tLearn.addActionListener(e -> { objects.pause(); cards.show(body, "learn"); Ui.style(tLearn, true); Ui.style(tObj, false); learn.resume(); Ui.PREFS.put("tab", "learn"); });
        tObj.addActionListener(e -> { learn.pause(); cards.show(body, "objects"); Ui.style(tLearn, false); Ui.style(tObj, true); objects.resume(); Ui.PREFS.put("tab", "objects"); });

        // hold Space to teach on the Objects screen
        JComponent rc = f.getRootPane();
        rc.getInputMap(JComponent.WHEN_IN_FOCUSED_WINDOW).put(KeyStroke.getKeyStroke("pressed SPACE"), "teachOn");
        rc.getInputMap(JComponent.WHEN_IN_FOCUSED_WINDOW).put(KeyStroke.getKeyStroke("released SPACE"), "teachOff");
        rc.getActionMap().put("teachOn", new AbstractAction() { public void actionPerformed(ActionEvent e) { objects.startTeach(); } });
        rc.getActionMap().put("teachOff", new AbstractAction() { public void actionPerformed(ActionEvent e) { objects.endTeach(); } });

        // list cameras once they are known; switching restarts the stream
        new javax.swing.Timer(1500, e -> {
            if (camBox.isVisible() || cam.devices().size() < 2) return;
            for (String d : cam.devices()) camBox.addItem(d);
            camBox.setSelectedIndex(Math.min(cam.device(), cam.devices().size() - 1)); camBox.setVisible(true); tabs.revalidate();
            camBox.addActionListener(a -> { int i = camBox.getSelectedIndex(); if (i >= 0 && i != cam.device()) { Ui.PREFS.putInt("camera", i); cam.switchTo(i); } });
        }).start();

        f.setContentPane(root); f.setMinimumSize(new Dimension(1000, 680)); f.setSize(1280, 820); f.setLocationRelativeTo(null);
        f.setDefaultCloseOperation(JFrame.DO_NOTHING_ON_CLOSE);
        f.addWindowListener(new WindowAdapter() {
            @Override public void windowClosing(WindowEvent e) {
                f.setTitle("MiniBrain — saving…");
                new Thread(() -> { learn.pause(); objects.pause(); cam.close(); System.exit(0); }).start();
            }
        });
        f.setVisible(true);
        if ("objects".equals(Ui.PREFS.get("tab", "learn"))) tObj.doClick(); else learn.resume();
    }
}
