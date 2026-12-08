package org.minibrain.egorecorder;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.RectF;
import android.view.View;

import java.util.function.Supplier;

/**
 * The Learn screen's single big view, drawn over the live camera. One base picture (the camera itself, what the brain
 * sees, what it imagined 0.2 s earlier for this moment, or its surprise) with any of three overlays on top: outlines
 * of things (white), things moving by themselves (pink) and the surprise heat map (translucent). Everything lines up
 * because the brain's view is the camera's centre square, which is what the camera picture below is cropped to.
 */
final class LearnLens extends View {
    static final int CAMERA = 0, BRAIN = 1, IMAGINED = 2, SURPRISE = 3;
    static final String[] BASE_NAMES = {"Camera", "Brain sees", "Imagined", "Surprise"};

    private final Supplier<LearnActivity.Snap> source;
    final Paint p = new Paint(Paint.ANTI_ALIAS_FLAG), px = new Paint(), heatP = new Paint();
    final float d = getResources().getDisplayMetrics().density;
    volatile int base = CAMERA;
    volatile boolean things = true, moving = true, heat = false;

    LearnLens(Context c, Supplier<LearnActivity.Snap> source) {
        super(c); this.source = source;
        px.setFilterBitmap(false); heatP.setFilterBitmap(false); heatP.setAlpha(150);
    }

    static Bitmap img(float[] v, int s, boolean heat, boolean seeThrough) {
        int[] c = new int[s * s];
        for (int k = 0; k < s * s; k++) {
            float x = Math.max(0, Math.min(1, v[k]));
            if (heat) {
                x = Math.min(1, x * 3);
                int col = Color.rgb((int) (255 * Math.min(1, x * 2)), (int) (255 * Math.max(0, x * 2 - 1)), (int) (90 * (1 - x)));
                c[k] = seeThrough ? (col & 0x00FFFFFF) | ((int) (255 * Math.min(1, x * 1.5f)) << 24) : col;   // calm parts stay see-through
            } else c[k] = Colour.argb(v, s, k);
        }
        return Bitmap.createBitmap(c, s, s, Bitmap.Config.ARGB_8888);
    }

    @Override protected void onDraw(Canvas cv) {
        LearnActivity.Snap s = source.get();
        float W = getWidth(), H = getHeight();
        RectF r = new RectF(0, 0, W, H);
        int S = s.S, n = S * S;
        if (base != CAMERA) {
            cv.drawColor(0xFF000000);
            float[] v = base == BRAIN ? s.now : base == IMAGINED ? s.imagined : s.surprise;
            if (v != null && S > 0 && v.length >= n) cv.drawBitmap(img(v, S, base == SURPRISE, false), null, r, px);
        }
        if (S <= 0) return;
        float cs = W / S, line = Math.max(1.5f * d, cs * 0.22f);
        if (heat && base != SURPRISE && s.surprise != null && s.surprise.length >= n) cv.drawBitmap(img(s.surprise, S, true, true), null, r, heatP);
        if (things && s.regions != null && s.regions.length == n) {   // white lines where one thing ends and another starts
            p.setColor(0xCCFFFFFF);
            for (int y = 0; y < S; y++) for (int x = 0; x < S; x++) {
                int q = y * S + x;
                if (x < S - 1 && s.regions[q] != s.regions[q + 1]) cv.drawRect((x + 1) * cs - line / 2, y * cs, (x + 1) * cs + line / 2, (y + 1) * cs, p);
                if (y < S - 1 && s.regions[q] != s.regions[q + S]) cv.drawRect(x * cs, (y + 1) * cs - line / 2, (x + 1) * cs, (y + 1) * cs + line / 2, p);
            }
        }
        if (moving && s.moving != null && s.moving.length == n) {   // pink outline around what moves by itself
            p.setColor(0xFFFF4FA3);
            for (int y = 0; y < S; y++) for (int x = 0; x < S; x++) {
                int q = y * S + x; if (s.moving[q] == 0) continue;
                if (x == 0 || s.moving[q - 1] == 0) cv.drawRect(x * cs, y * cs, x * cs + line, (y + 1) * cs, p);
                if (x == S - 1 || s.moving[q + 1] == 0) cv.drawRect((x + 1) * cs - line, y * cs, (x + 1) * cs, (y + 1) * cs, p);
                if (y == 0 || s.moving[q - S] == 0) cv.drawRect(x * cs, y * cs, (x + 1) * cs, y * cs + line, p);
                if (y == S - 1 || s.moving[q + S] == 0) cv.drawRect(x * cs, (y + 1) * cs - line, (x + 1) * cs, (y + 1) * cs, p);
            }
        }
    }
}
