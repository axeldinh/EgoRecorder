package org.minibrain.egorecorder;

/**
 * Trains a {@link Brain} (the predictor) on the GPU. The whole learning step — forward pass for the batch,
 * backward pass, Adam — runs as compute shaders on data that stays on the GPU. Nothing is read back during
 * normal training except the loss every few steps, so the GPU can run ahead of the CPU; the parameters are
 * fetched only when needed (saving, filter display). The live "imagined" view is also computed on the GPU.
 * Mirrors Brain.Pass exactly.
 */
final class GpuBrain implements Trainer {
    static final int LOSS_EVERY = 8;
    final Brain br; final GpuApi gl; final int B;
    final int pConvF, pConvBD, pPart, pReduce, pRelu, pReluB, pAdd, pZero, pUp, pUpB, pFilm, pFilmDe, pFilmP, pLossG, pLossS, pAdam;
    final int bP, bG, bM, bV, bX, bY, bA, bOut, bDOut, bLoss, bF, bB1, bDB1, bDF, bQ;
    final int[] bEnc, bDec, bUps, bDEnc, bDDec, bDU;
    final float[] lossTmp; float lastLoss = 0; int sinceLoss = LOSS_EVERY;
    /** Convolution kernel sets: TILED = shared-memory tiles; SIMPLE = one pixel per thread, storage-buffer reads;
     *  TEXTURE = like SIMPLE but reads through buffer textures (the texture cache). Which is fastest depends on the GPU. */
    static final int TILED = 0, SIMPLE = 1, TEXTURE = 2;
    static final String[] KIND_NAMES = {"tiled", "simple", "texture"};
    final int kind; final boolean tiled, tex;

    GpuBrain(Brain br, GpuApi gl, int batch) { this(br, gl, batch, TILED); }
    GpuBrain(Brain br, GpuApi gl, int batch, boolean tiled) { this(br, gl, batch, tiled ? TILED : SIMPLE); }
    GpuBrain(Brain br, GpuApi gl, int batch, int kind) {
        this.br = br; this.gl = gl; this.B = batch; this.kind = kind; this.tiled = kind == TILED; this.tex = kind == TEXTURE;
        pConvF = gl.program(tiled ? GpuShaders.CONV_FWD_T : tex ? GpuShaders.CONV_FWD_X : GpuShaders.CONV_FWD4);
        pConvBD = gl.program(tiled ? GpuShaders.CONV_BWD_DATA_T : tex ? GpuShaders.CONV_BWD_DATA_X : GpuShaders.CONV_BWD_DATA4);
        pPart = gl.program(tiled ? GpuShaders.CONV_BWD_W_T : tex ? GpuShaders.CONV_BWD_W_PART_X : GpuShaders.CONV_BWD_W_PART);
        pReduce = gl.program(tiled ? GpuShaders.CONV_BWD_W_T_REDUCE : GpuShaders.CONV_BWD_W_REDUCE);
        pRelu = gl.program(GpuShaders.RELU); pReluB = gl.program(GpuShaders.RELU_BACK); pAdd = gl.program(GpuShaders.ADD); pZero = gl.program(GpuShaders.ZERO);
        pUp = gl.program(GpuShaders.UP); pUpB = gl.program(GpuShaders.UP_BACK); pFilm = gl.program(GpuShaders.FILM_FWD);
        pFilmDe = gl.program(GpuShaders.FILM_BWD_DE); pFilmP = gl.program(GpuShaders.FILM_BWD_P);
        pLossG = gl.program(GpuShaders.LOSS_GRAD); pLossS = gl.program(GpuShaders.LOSS_SUM); pAdam = gl.program(GpuShaders.ADAM);
        int n = br.P.length, S = br.S, L = br.L, C2 = br.C2;
        bP = gl.buffer(n); bG = gl.buffer(n); bM = gl.buffer(n); bV = gl.buffer(n);
        gl.write(bP, br.P, n); gl.write(bM, br.m, n); gl.write(bV, br.v, n);
        int nv = br.K * S * S;   // one view: K colour planes
        bX = gl.buffer(B * nv); bY = gl.buffer(B * nv); bA = gl.buffer(B * Brain.A);
        bOut = gl.buffer(B * nv); bDOut = gl.buffer(B * nv); bLoss = gl.buffer(B);
        bEnc = new int[L + 1]; bDec = new int[L + 1]; bUps = new int[L + 1]; bDEnc = new int[L + 1]; bDDec = new int[L + 1]; bDU = new int[L + 1];
        for (int k = 0; k <= L; k++) {
            int h = br.hs(k), c = k == 0 ? br.C1 : C2, sz = B * c * h * h;
            bEnc[k] = gl.buffer(sz); bDec[k] = gl.buffer(sz); bDEnc[k] = gl.buffer(sz); bDDec[k] = gl.buffer(sz);
            if (k >= 1) { int hu = br.hs(k - 1); bUps[k] = gl.buffer(B * C2 * hu * hu); bDU[k] = gl.buffer(B * C2 * hu * hu); }
        }
        int hc = br.hs(L), szc = B * C2 * hc * hc;
        bF = gl.buffer(szc); bB1 = gl.buffer(szc); bDB1 = gl.buffer(szc); bDF = gl.buffer(szc);
        // scratch for the two-stage weight-gradient reduction
        int q = 1;
        for (Brain.Conv c : br.convs()) { int H = inputSide(c); int Ho = H / c.st;
            q = Math.max(q, tiled ? blocks(c) * chunksT(c, B * (Ho / 8) * (Ho / 8)) * 320 : c.co * c.ci * chunks(c, B * Ho * Ho) * 10); }
        bQ = gl.buffer(q);
        lossTmp = new float[B];
    }

    /** side of the image a conv layer reads */
    private int inputSide(Brain.Conv c) {
        if (c == br.cin || c == br.cout) return br.S;
        for (int k = 1; k <= br.L; k++) { if (c == br.down[k] || c == br.up[k]) return br.hs(k - 1); }
        return br.hs(br.L);
    }
    /** split the positions so the weight-gradient pass keeps ≥512 workgroups busy and no workgroup walks more than
     *  ~4k positions (long-running workgroups starve the GPU and can trip the phone's GPU watchdog) */
    private static int chunks(Brain.Conv c, int N) {
        int want = Math.max((512 + c.co * c.ci - 1) / (c.co * c.ci), (N + 4095) / 4096);
        return Math.max(1, Math.min(want, (N + 255) / 256));
    }
    static int groups(int n) { return (n + 63) / 64; }
    /** tiled weight-gradient: channel blocks (8 out × 4 in), and how many runs of tiles to split the work into */
    private static int blocks(Brain.Conv c) { return ((c.co + 7) / 8) * ((c.ci + 3) / 4); }
    private static int chunksT(Brain.Conv c, int tiles) { return Math.max(1, Math.min(tiles, (512 + blocks(c) - 1) / blocks(c))); }

    static final float[] ON = {1f}, OFF = {0f};
    /** convolution; relu = apply ReLU as it writes (one pass instead of two) */
    private void conv(Brain.Conv c, int in, int H, int out, int Bc, boolean relu) {
        int Ho = H / c.st; float[] f = relu ? ON : OFF;
        if (tiled) { int nt = Ho / 8; gl.run(pConvF, new int[]{bP, in, out}, new int[]{Bc, c.ci, c.co, c.st, H, c.off, c.bOff, Ho}, f, Bc * ((c.co + 7) / 8) * nt * nt); return; }
        int n = Bc * ((c.co + 3) / 4) * Ho * Ho;
        int[] u = {Bc, c.ci, c.co, c.st, H, c.off, c.bOff, Ho};
        if (tex) gl.runT(pConvF, new int[]{out}, new int[]{bP, in}, u, f, groups(n));
        else gl.run(pConvF, new int[]{bP, in, out}, u, f, groups(n));
    }
    /** weight grads into G (two stages); data grads into din (skipped if din < 0), masked by the ReLU of the layer below
     *  when mask ≥ 0 (that layer's activations): one pass instead of two */
    private void convBack(Brain.Conv c, int in, int H, int dout, int din, int mask) {
        float[] f = mask >= 0 ? ON : OFF; int m = mask >= 0 ? mask : bP;   // something valid is bound even when unused
        int Ho = H / c.st;
        if (tiled) {
            int nt = Ho / 8, ch = chunksT(c, B * nt * nt);
            gl.run(pPart, new int[]{dout, in, bQ}, new int[]{B, c.ci, c.co, c.st, H, ch, 0, Ho}, null, blocks(c) * ch);
            gl.run(pReduce, new int[]{bQ, bG}, new int[]{c.co, c.ci, ch, c.off, c.bOff, 0, 0, 0}, null, groups(c.co * c.ci * 10));
            if (din >= 0) { int ni = H / 8; gl.run(pConvBD, new int[]{bP, dout, din, m}, new int[]{B, c.ci, c.co, c.st, H, c.off, Ho, 0}, f, B * ((c.ci + 7) / 8) * ni * ni); }
            return;
        }
        int N = B * Ho * Ho, ch = chunks(c, N), per = (N + ch - 1) / ch;
        int[] up = {B, c.ci, c.co, c.st, H, ch, per, Ho}, ud = {B, c.ci, c.co, c.st, H, c.off, Ho, 0};
        if (tex) gl.runT(pPart, new int[]{bQ}, new int[]{dout, in}, up, null, c.co * c.ci * ch);
        else gl.run(pPart, new int[]{dout, in, bQ}, up, null, c.co * c.ci * ch);
        gl.run(pReduce, new int[]{bQ, bG}, new int[]{c.co, c.ci, ch, c.off, c.bOff, 0, 0, 0}, null, groups(c.co * c.ci * 10));
        if (din >= 0) {
            if (tex) gl.runT(pConvBD, new int[]{din, m}, new int[]{bP, dout}, ud, f, groups(B * ((c.ci + 3) / 4) * H * H));
            else gl.run(pConvBD, new int[]{bP, dout, din, m}, ud, f, groups(B * ((c.ci + 3) / 4) * H * H));
        }
    }
    private void relu(int a, int n) { gl.run(pRelu, new int[]{a}, new int[]{n, 0, 0, 0, 0, 0, 0, 0}, null, groups(n)); }
    private void reluBack(int d, int act, int n) { gl.run(pReluB, new int[]{d, act}, new int[]{n, 0, 0, 0, 0, 0, 0, 0}, null, groups(n)); }
    private void add(int a, int b, int n) { gl.run(pAdd, new int[]{a, b}, new int[]{n, 0, 0, 0, 0, 0, 0, 0}, null, groups(n)); }
    private int size(int level, int Bc) { int h = br.hs(level); return Bc * (level == 0 ? br.C1 : br.C2) * h * h; }

    /** forward pass for the first Bc samples already in bX / bA; result in bOut */
    private void forward(int Bc) {
        final int S = br.S, L = br.L, C2 = br.C2;
        conv(br.cin, bX, S, bEnc[0], Bc, true);
        for (int k = 1; k <= L; k++) conv(br.down[k], bEnc[k - 1], br.hs(k - 1), bEnc[k], Bc, true);
        int hc = br.hs(L), nc = hc * hc, szc = Bc * C2 * nc;
        gl.run(pFilm, new int[]{bP, bEnc[L], bF, bA}, new int[]{Bc, C2, nc, br.offG, br.offGb, br.offB, br.offBb, 0}, null, groups(szc));
        conv(br.cb1, bF, hc, bB1, Bc, true);
        conv(br.cb2, bB1, hc, bDec[L], Bc, true);
        for (int k = L; k >= 1; k--) {
            int h = br.hs(k);
            gl.run(pUp, new int[]{bDec[k], bUps[k]}, new int[]{Bc * C2, h, 0, 0, 0, 0, 0, 0}, null, groups(Bc * C2 * 4 * h * h));
            conv(br.up[k], bUps[k], br.hs(k - 1), bDec[k - 1], Bc, false);
            add(bDec[k - 1], bEnc[k - 1], size(k - 1, Bc)); relu(bDec[k - 1], size(k - 1, Bc));
        }
        conv(br.cout, bDec[0], S, bOut, Bc, false); add(bOut, bX, Bc * br.K * S * S);
    }

    /** One learning step on the GPU (same maths as Brain.train). Returns the most recent measured loss (refreshed every few steps). */
    public float train(float[][] xs, float[][] as, float[][] ys) {
        boolean measure = ++sinceLoss >= LOSS_EVERY;
        gradPass(xs, as, ys, measure);
        adam(B);
        if (measure) { sinceLoss = 0; gl.read(bLoss, lossTmp, B); float s = 0; for (float v : lossTmp) s += v; lastLoss = s / B; }
        return lastLoss;
    }

    private int bG2 = -1; private float[] gCpu;
    /**
     * One learning step shared with the processor: the GPU works out the gradient of its B views while the processor
     * (cpuShare, run on this thread meanwhile) works out the gradient of more views; the two are added on the GPU and
     * Adam steps once for all of them. The parameters then come back to the CPU brain, which needs them for its next share.
     * cpuShare fills the gradient sum into its array and returns its summed loss and view count {loss, views}.
     * Returns the mean loss over all views.
     */
    public float trainShared(float[][] xs, float[][] as, float[][] ys, java.util.function.Function<float[], float[]> cpuShare) {
        int np = br.P.length;
        if (bG2 < 0) { bG2 = gl.buffer(np); gCpu = new float[np]; }
        gradPass(xs, as, ys, true);                       // queued on the GPU; runs while the processor works below
        gl.flush();
        float[] lv = cpuShare.apply(gCpu);
        gl.write(bG2, gCpu, np);
        add(bG, bG2, np);
        int views = B + (int) lv[1];
        adam(views);
        gl.read(bLoss, lossTmp, B); float s = 0; for (float v : lossTmp) s += v;
        syncParams();
        lastLoss = (s + lv[0]) / views; sinceLoss = 0;
        return lastLoss;
    }

    /** Adam step from the summed gradient in bG, averaged over `views` */
    private void adam(int views) {
        int np = br.P.length;
        br.t++;
        float c1b = 1 - (float) Math.pow(0.9, br.t), c2b = 1 - (float) Math.pow(0.999, br.t);
        gl.run(pAdam, new int[]{bP, bG, bM, bV}, new int[]{np, 0, 0, 0, 0, 0, 0, 0}, new float[]{br.lr, c1b, c2b, 1f / views}, groups(np));
    }

    /** forward + backward for the batch: summed gradient into bG (and per-view losses into bLoss if measure) */
    private void gradPass(float[][] xs, float[][] as, float[][] ys, boolean measure) {
        final int S = br.S, L = br.L, C2 = br.C2, n = br.K * S * S;
        float[] x = new float[B * n], y = new float[B * n], a = new float[B * Brain.A];
        for (int b = 0; b < B; b++) { System.arraycopy(xs[b], 0, x, b * n, n); System.arraycopy(ys[b], 0, y, b * n, n); System.arraycopy(as[b], 0, a, b * Brain.A, Brain.A); }
        gl.write(bX, x, x.length); gl.write(bY, y, y.length); gl.write(bA, a, a.length);
        forward(B);
        if (measure) gl.run(pLossS, new int[]{bOut, bY, bLoss}, new int[]{B, n, 0, 0, 0, 0, 0, 0}, null, B);
        gl.run(pLossG, new int[]{bOut, bY, bDOut}, new int[]{B * n, n, 0, 0, 0, 0, 0, 0}, null, groups(B * n));
        // ---------------- backward
        int np = br.P.length, hc = br.hs(L), szc = B * C2 * hc * hc;
        gl.run(pZero, new int[]{bG}, new int[]{np, 0, 0, 0, 0, 0, 0, 0}, null, groups(np));
        convBack(br.cout, bDec[0], S, bDOut, bDDec[0], bDec[0]);
        gl.copy(bDDec[0], bDEnc[0], size(0, B));
        for (int k = 1; k <= L; k++) {
            convBack(br.up[k], bUps[k], br.hs(k - 1), bDDec[k - 1], bDU[k], -1);
            int h = br.hs(k);
            gl.run(pUpB, new int[]{bDU[k], bDDec[k], bDec[k]}, new int[]{B * C2, h, 0, 0, 0, 0, 0, 0}, ON, groups(B * C2 * h * h));
            if (k < L) gl.copy(bDDec[k], bDEnc[k], size(k, B));
        }
        convBack(br.cb2, bB1, hc, bDDec[L], bDB1, bB1);
        convBack(br.cb1, bF, hc, bDB1, bDF, -1);
        int[] fu = {B, C2, hc * hc, br.offG, br.offGb, br.offB, br.offBb, 0};
        gl.run(pFilmDe, new int[]{bP, bDF, bDEnc[L], bA}, fu, null, groups(szc));
        gl.run(pFilmP, new int[]{bEnc[L], bDF, bA, bG}, fu, null, C2);
        for (int k = L; k >= 1; k--) {
            reluBack(bDEnc[k], bEnc[k], size(k, B));
            convBack(br.down[k], bEnc[k - 1], br.hs(k - 1), bDEnc[k], bDU[k], -1);
            add(bDEnc[k - 1], bDU[k], size(k - 1, B));
        }
        reluBack(bDEnc[0], bEnc[0], size(0, B));
        convBack(br.cin, bX, S, bDEnc[0], -1, -1);
    }

    /** the brain's prediction for one view + movement, computed on the GPU with the current parameters */
    public float[] predict(float[] x, float[] a) {
        int n = br.K * br.S * br.S;
        gl.write(bX, x, n); gl.write(bA, a, Brain.A);
        forward(1);
        float[] out = new float[n]; gl.read(bOut, out, n); return out;
    }

    /** first-layer filters (the first C1·9 parameters), read from the GPU */
    public float[] firstFilters() { float[] f = new float[br.C1 * br.K * 9]; gl.read(bP, f, f.length); return Brain.brightnessFilters(f, 0, br.C1, br.K); }

    /** gradient of the summed batch loss (for verification), without changing the brain */
    public float[] gradients(float[][] xs, float[][] as, float[][] ys) {
        syncAll();
        float[] P0 = br.P.clone(), m0 = br.m.clone(), v0 = br.v.clone(); int t0 = br.t; float lr0 = br.lr;
        br.lr = 0; train(xs, as, ys);
        float[] g = new float[br.P.length]; gl.read(bG, g, g.length);
        br.lr = lr0; br.t = t0; System.arraycopy(P0, 0, br.P, 0, P0.length);
        gl.write(bP, P0, P0.length); gl.write(bM, m0, m0.length); gl.write(bV, v0, v0.length);
        return g;
    }

    /** bring parameters (and Adam moments) back to the CPU brain — before saving */
    public void syncAll() { int n = br.P.length; gl.read(bP, br.P, n); gl.read(bM, br.m, n); gl.read(bV, br.v, n); }
    public void uploadAll() { int n = br.P.length; gl.write(bP, br.P, n); gl.write(bM, br.m, n); gl.write(bV, br.v, n); }
    public void syncParams() { gl.read(bP, br.P, br.P.length); }
}
