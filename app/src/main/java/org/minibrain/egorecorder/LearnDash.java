package org.minibrain.egorecorder;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.Path;
import android.graphics.RectF;
import android.view.View;

import java.util.Locale;
import java.util.function.Supplier;

/** The Learn screen's dashboard under the big view: learning curves, stats and first-layer filters. */
final class LearnDash extends View {
    private final Supplier<LearnActivity.Snap> source;
    final Paint p = new Paint(Paint.ANTI_ALIAS_FLAG), px = new Paint();
    final float d = getResources().getDisplayMetrics().density;
    LearnDash(Context c, Supplier<LearnActivity.Snap> source) { super(c); this.source = source; px.setFilterBitmap(false); }

    void label(Canvas cv, String s, float x, float y, int col, float size, boolean bold) {
        p.setColor(col); p.setTextSize(size * d); p.setFakeBoldText(bold); p.setStyle(Paint.Style.FILL); cv.drawText(s, x, y, p);
    }

    @Override protected void onDraw(Canvas cv) {
        LearnActivity.Snap s = source.get();
        float W = getWidth(), H = getHeight(), m = 12 * d;
        cv.drawColor(0xFF0B110E);
        float y = 18 * d;
        // --- learning curves
        float ch = Math.max(90 * d, H - y - 150 * d);
        label(cv, "Prediction error (lower is better)", m, y, 0xFFEAF4EE, 13, true);
        y += 8 * d;
        RectF cr = new RectF(m, y, W - m, y + ch);
        p.setColor(0xFF121B17); cv.drawRect(cr, p);
        float[][] hs = {s.hCopy, s.hBlind, s.hMotion};
        int[] cols = {0xFFFFC34D, 0xFF9FB1A6, 0xFF3BE37F};
        float mx = 1e-6f, mn = 1e9f;
        for (float[] h : hs) for (float v : h) { mx = Math.max(mx, v); mn = Math.min(mn, v); }
        if (mn > mx) mn = 0;
        float lmx = (float) Math.log10(mx * 1.2), lmn = (float) Math.log10(Math.max(1e-5f, mn * 0.8));
        if (lmx - lmn < 0.3f) lmn = lmx - 0.3f;
        p.setStyle(Paint.Style.STROKE); p.setStrokeWidth(2.5f * d);
        for (int a = 0; a < 3; a++) {
            float[] h = hs[a]; if (h.length < 2) continue;
            Path path = new Path();
            for (int k = 0; k < h.length; k++) {
                float px1 = cr.left + k * cr.width() / (h.length - 1);
                float py1 = cr.bottom - (float) ((Math.log10(Math.max(1e-6, h[k])) - lmn) / (lmx - lmn)) * cr.height();
                if (k == 0) path.moveTo(px1, py1); else path.lineTo(px1, py1);
            }
            p.setColor(cols[a]); cv.drawPath(path, p);
        }
        p.setStyle(Paint.Style.FILL);
        if (s.msg != null) label(cv, s.msg.length() > 60 ? s.msg.substring(0, 58) + "…" : s.msg, cr.left + 8 * d, cr.top + 20 * d, 0xFFCFE3D6, 12, false);
        y = cr.bottom + 18 * d;
        String[] ln = {String.format(Locale.US, "copy last view %.4f", s.eCopy), String.format(Locale.US, "blind %.4f", s.eBlind), String.format(Locale.US, "knows its motion %.4f", s.eMotion)};
        float lx = m;
        for (int a = 0; a < 3; a++) { p.setColor(cols[a]); cv.drawRect(lx, y - 9 * d, lx + 10 * d, y + 1 * d, p); label(cv, ln[a], lx + 14 * d, y, 0xFFB9CDC0, 11, false); lx += (W - 2 * m) / 3f; }
        y += 22 * d;
        // --- headline + stats
        String head = !s.blindOn ? "Blind comparison off: learning at full speed"
                : s.eBlind > 0 && s.steps > 50
                ? String.format(Locale.US, "Knowing its own movement cuts its error by %.0f%%", 100 * (1 - s.eMotion / s.eBlind))
                  + (s.blindShare < 0.9 ? String.format(Locale.US, " (blind twin saw %.0f%% as many views)", 100 * s.blindShare) : "")
                : "Learning to predict the next view…";
        label(cv, head, m, y, 0xFFFFFFFF, 14, true);
        y += 20 * d;
        label(cv, String.format(Locale.US, "%s · %s brain · %,d steps · %.1f steps/s (%.0f views/s)", Brain.RES_NAMES[s.res], Brain.WIDTH_NAMES[s.width], s.steps, s.sps, s.sps * s.batch), m, y, 0xFF9FB1A6, 11, false);
        y += 14 * d;
        label(cv, "Engine: " + s.engine, m, y, 0xFF9FB1A6, 11, false);
        y += 14 * d;
        label(cv, s.eTurn > 0 && s.eCopy > 0
                ? String.format(Locale.US, "Turn correction%s: undoing the phone's turn alone cuts the copy error by %.0f%%", s.calSettled ? " ✓" : " (calibrating, keep turning)", 100 * (1 - s.eTurn / s.eCopy))
                : "Turn correction: waiting for movement", m, y, 0xFF9FB1A6, 11, false);
        y += 14 * d;
        // --- first-layer filters
        if (s.filters != null && y + 40 * d < H) {
            label(cv, "Its first visual filters (edge and contrast detectors)", m, y + 4 * d, 0xFF9FB1A6, 11, false);
            y += 10 * d;
            int nf = s.C1, per = Math.min(nf, 16); float fs = Math.min(36 * d, (W - 2 * m) / per - 4 * d);
            for (int f = 0; f < nf; f++) {
                if (y + (f / per + 1) * (fs + 4 * d) > H) break;
                float mxa = 1e-6f; for (int k = 0; k < 9; k++) mxa = Math.max(mxa, Math.abs(s.filters[f * 9 + k]));
                for (int k = 0; k < 9; k++) {
                    float v = s.filters[f * 9 + k] / mxa;
                    p.setColor(v > 0 ? Color.rgb((int) (59 + 196 * v), (int) (227 * v + 20), (int) (127 * v + 20)) : Color.rgb((int) (-255 * v), (int) (-79 * v), (int) (-163 * v)));
                    float fx = m + (f % per) * (fs + 4 * d) + (k % 3) * fs / 3, fy = y + (f / per) * (fs + 4 * d) + (k / 3) * fs / 3;
                    cv.drawRect(fx, fy, fx + fs / 3 + 0.5f, fy + fs / 3 + 0.5f, p);
                }
            }
        }
    }
}
