package org.minibrain.egorecorder;

import android.app.Activity;
import android.content.Intent;
import android.graphics.Color;
import android.graphics.drawable.GradientDrawable;
import android.view.Gravity;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.TextView;

/** The shared look: bottom tab bar between the four screens, pill buttons and a screen header. */
final class Nav {
    static final int BG = 0xFF0B110E, PANEL = 0xFF16201B, PILL = 0xFF22302A, ACCENT = 0xFF3BE37F, ON_ACCENT = 0xFF062014, MUTED = 0xFF9FB1A6;
    static final String[] TABS = {"Learn", "Objects", "Imagine", "Record"};
    static final String[] ICONS = {"◉", "◈", "☁", "●"};
    static final Class<?>[] SCREENS = {LearnActivity.class, ObjectsActivity.class, ImagineActivity.class, MainActivity.class};

    /** Bottom tab bar; tapping another tab brings that screen to the front without stacking copies. */
    static LinearLayout bar(Activity a, int current) {
        LinearLayout bar = new LinearLayout(a); bar.setBackgroundColor(PANEL); bar.setPadding(8, 6, 8, 10);
        for (int i = 0; i < TABS.length; i++) {
            final int k = i; boolean on = i == current;
            TextView t = new TextView(a); t.setGravity(Gravity.CENTER); t.setText(ICONS[i] + "\n" + TABS[i]);
            t.setTextSize(12); t.setTextColor(on ? ACCENT : MUTED); t.setPadding(0, 10, 0, 10);
            if (!on) t.setOnClickListener(v -> {
                Intent in = new Intent(a, SCREENS[k]); in.addFlags(Intent.FLAG_ACTIVITY_REORDER_TO_FRONT);
                a.startActivity(in); a.overridePendingTransition(0, 0);
            });
            bar.addView(t, new LinearLayout.LayoutParams(0, -2, 1));
        }
        return bar;
    }

    static Button pill(Activity a, String text, boolean on) {
        Button bt = new Button(a); bt.setText(text); bt.setAllCaps(false); bt.setTextSize(14);
        style(bt, on); return bt;
    }
    static void style(Button bt, boolean on) {
        GradientDrawable g = new GradientDrawable(); g.setCornerRadius(60); g.setColor(on ? ACCENT : PILL);
        bt.setBackground(g); bt.setTextColor(on ? ON_ACCENT : Color.WHITE);
    }

    /** Screen title with a one-line explanation under it. */
    static LinearLayout header(Activity a, String title, String sub) {
        LinearLayout h = new LinearLayout(a); h.setOrientation(LinearLayout.VERTICAL); h.setPadding(28, 18, 28, 6);
        TextView t = new TextView(a); t.setText(title); t.setTextColor(Color.WHITE); t.setTextSize(20); h.addView(t);
        TextView s = new TextView(a); s.setText(sub); s.setTextColor(MUTED); s.setTextSize(12); h.addView(s);
        return h;
    }
}
