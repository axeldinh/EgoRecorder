// Native 3×3 convolution kernels for the phone brains (forward and backward).
// Same maths as Brain.Conv in Java; inner loops are written as straight, branch-free passes over rows so the
// compiler turns them into vector (NEON on the phone, AVX on a PC) instructions.
#include <jni.h>
#if defined(_MSC_VER) && !defined(__clang__)
#define restrict __restrict   /* MSVC spells it differently */
#endif
#include <stdlib.h>
#include <string.h>

/* zero-padded copy: c planes of H×H -> c planes of (H+2)×(H+2) */
static float *pad_planes(const float *in, int c, int H) {
    int Hp = H + 2;
    float *p = (float *) calloc((size_t) c * Hp * Hp, sizeof(float));
    for (int i = 0; i < c; i++)
        for (int y = 0; y < H; y++)
            memcpy(p + ((size_t) i * Hp + y + 1) * Hp + 1, in + ((size_t) i * H + y) * H, (size_t) H * sizeof(float));
    return p;
}

/* split each padded row into its even and odd columns (Hp/2 each), so stride-2 loops read contiguous memory */
static void deinterleave(const float *pin, int c, int Hp, float **E, float **O) {
    int h2 = Hp / 2; size_t n = (size_t) c * Hp * h2;
    float *e = (float *) malloc(n * sizeof(float)), *o = (float *) malloc(n * sizeof(float));
    for (size_t r = 0; r < (size_t) c * Hp; r++) { const float *src = pin + r * Hp; float *de = e + r * h2, *dodd = o + r * h2;
        for (int m = 0; m < h2; m++) { de[m] = src[2 * m]; dodd[m] = src[2 * m + 1]; } }
    *E = e; *O = o;
}

static void conv_fwd(const float *restrict P, int off, int bOff, int ci, int co, int st,
                     const float *restrict in, int H, float *restrict out) {
    int Ho = H / st, Hp = H + 2, h2 = Hp / 2;
    float *pin = pad_planes(in, ci, H), *E = NULL, *O = NULL;
    if (st == 2) deinterleave(pin, ci, Hp, &E, &O);
    for (int o = 0; o < co; o++) {
        float *ob = out + (size_t) o * Ho * Ho; float bias = P[bOff + o];
        for (int k = 0; k < Ho * Ho; k++) ob[k] = bias;
        for (int i = 0; i < ci; i++) {
            const float *w = P + off + (size_t) (o * ci + i) * 9;
            const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3], w4 = w[4], w5 = w[5], w6 = w[6], w7 = w[7], w8 = w[8];
            for (int y = 0; y < Ho; y++) {
                float *orow = ob + (size_t) y * Ho;
                if (st == 1) {
                    const float *r0 = pin + (size_t) i * Hp * Hp + (size_t) y * Hp, *r1 = r0 + Hp, *r2 = r1 + Hp;
                    for (int x = 0; x < Ho; x++)
                        orow[x] += w0 * r0[x] + w1 * r0[x + 1] + w2 * r0[x + 2]
                                 + w3 * r1[x] + w4 * r1[x + 1] + w5 * r1[x + 2]
                                 + w6 * r2[x] + w7 * r2[x + 1] + w8 * r2[x + 2];
                } else {
                    // padded column 2x = even[x], 2x+1 = odd[x], 2x+2 = even[x+1]
                    size_t rb = ((size_t) i * Hp + 2 * y) * h2;
                    const float *e0 = E + rb, *e1 = e0 + h2, *e2 = e1 + h2, *o0 = O + rb, *o1 = o0 + h2, *o2 = o1 + h2;
                    for (int x = 0; x < Ho; x++)
                        orow[x] += w0 * e0[x] + w1 * o0[x] + w2 * e0[x + 1]
                                 + w3 * e1[x] + w4 * o1[x] + w5 * e1[x + 1]
                                 + w6 * e2[x] + w7 * o2[x] + w8 * e2[x + 1];
                }
            }
        }
    }
    free(E); free(O);
    free(pin);
}

static void conv_bwd(const float *restrict P, float *restrict g, int off, int bOff, int ci, int co, int st,
                     const float *restrict in, int H, const float *restrict dout, float *restrict din) {
    int Ho = H / st, Hp = H + 2, h2 = Hp / 2;
    float *pin = pad_planes(in, ci, H), *E = NULL, *O = NULL;
    if (st == 2) deinterleave(pin, ci, Hp, &E, &O);
    // ---- weight and bias gradients: one pass over each (output, input) plane pair, nine running sums at once
    for (int o = 0; o < co; o++) {
        const float *ob = dout + (size_t) o * Ho * Ho;
        float sb = 0; for (int k = 0; k < Ho * Ho; k++) sb += ob[k];
        g[bOff + o] += sb;
        for (int i = 0; i < ci; i++) {
            float *gw = g + off + (size_t) (o * ci + i) * 9;
            const float *ib = pin + (size_t) i * Hp * Hp;
            float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0, a8 = 0;
            for (int y = 0; y < Ho; y++) {
                const float *d = ob + (size_t) y * Ho;
                const float *r0 = ib + (size_t) (y * st) * Hp, *r1 = r0 + Hp, *r2 = r1 + Hp;
                if (st == 1) {
                    for (int x = 0; x < Ho; x++) { float v = d[x];
                        a0 += v * r0[x]; a1 += v * r0[x + 1]; a2 += v * r0[x + 2];
                        a3 += v * r1[x]; a4 += v * r1[x + 1]; a5 += v * r1[x + 2];
                        a6 += v * r2[x]; a7 += v * r2[x + 1]; a8 += v * r2[x + 2]; }
                } else {
                    size_t rb = ((size_t) i * Hp + 2 * y) * h2;
                    const float *e0 = E + rb, *e1 = e0 + h2, *e2 = e1 + h2, *o0 = O + rb, *o1 = o0 + h2, *o2 = o1 + h2;
                    for (int x = 0; x < Ho; x++) { float v = d[x];
                        a0 += v * e0[x]; a1 += v * o0[x]; a2 += v * e0[x + 1];
                        a3 += v * e1[x]; a4 += v * o1[x]; a5 += v * e1[x + 1];
                        a6 += v * e2[x]; a7 += v * o2[x]; a8 += v * e2[x + 1]; }
                }
            }
            gw[0] += a0; gw[1] += a1; gw[2] += a2; gw[3] += a3; gw[4] += a4; gw[5] += a5; gw[6] += a6; gw[7] += a7; gw[8] += a8;
        }
    }
    free(E); free(O);
    free(pin);
    if (din == NULL) return;   // first layer: nobody needs the gradient of the camera image
    // ---- input gradient
    if (st == 1) {
        // a 3×3 correlation of the padded output gradient with the flipped weights, written once per row (like the forward pass)
        float *pd = pad_planes(dout, co, Ho);
        for (int i = 0; i < ci; i++) {
            float *db = din + (size_t) i * H * H;
            memset(db, 0, (size_t) H * H * sizeof(float));
            for (int o = 0; o < co; o++) {
                const float *w = P + off + (size_t) (o * ci + i) * 9;
                const float w0 = w[8], w1 = w[7], w2 = w[6], w3 = w[5], w4 = w[4], w5 = w[3], w6 = w[2], w7 = w[1], w8 = w[0];
                const float *pb = pd + (size_t) o * Hp * Hp;
                for (int y = 0; y < H; y++) {
                    const float *r0 = pb + (size_t) y * Hp, *r1 = r0 + Hp, *r2 = r1 + Hp; float *drow = db + (size_t) y * H;
                    for (int x = 0; x < H; x++)
                        drow[x] += w0 * r0[x] + w1 * r0[x + 1] + w2 * r0[x + 2]
                                 + w3 * r1[x] + w4 * r1[x + 1] + w5 * r1[x + 2]
                                 + w6 * r2[x] + w7 * r2[x + 1] + w8 * r2[x + 2];
                }
            }
        }
        free(pd);
    } else {
        // stride 2 (transposed): padded row R gets taps ky with R = 2y + ky; padded column 2m gets kx=0 from x=m and kx=2 from
        // x=m−1, column 2m+1 gets kx=1 from x=m. Sum into even/odd column buffers (contiguous), then interleave once.
        float *ev = (float *) malloc((size_t) Hp * h2 * sizeof(float)), *od = (float *) malloc((size_t) Hp * h2 * sizeof(float));
        for (int i = 0; i < ci; i++) {
            memset(ev, 0, (size_t) Hp * h2 * sizeof(float)); memset(od, 0, (size_t) Hp * h2 * sizeof(float));
            for (int o = 0; o < co; o++) {
                const float *w = P + off + (size_t) (o * ci + i) * 9, *ob = dout + (size_t) o * Ho * Ho;
                for (int y = 0; y < Ho; y++) {
                    const float *d = ob + (size_t) y * Ho;
                    for (int ky = 0; ky < 3; ky++) {
                        const float wa = w[ky * 3], wb = w[ky * 3 + 1], wc = w[ky * 3 + 2];
                        float *re = ev + (size_t) (2 * y + ky) * h2, *ro = od + (size_t) (2 * y + ky) * h2;
                        for (int m = 0; m < Ho; m++) { re[m] += wa * d[m]; ro[m] += wb * d[m]; }
                        for (int m = 1; m <= Ho; m++) re[m] += wc * d[m - 1];
                    }
                }
            }
            // unpad: din(Y, X) = padded(Y+1, X+1); padded column X+1 is even when X is odd
            float *db = din + (size_t) i * H * H;
            for (int Y = 0; Y < H; Y++) { const float *re = ev + (size_t) (Y + 1) * h2, *ro = od + (size_t) (Y + 1) * h2; float *dr = db + (size_t) Y * H;
                for (int m = 0; m < H / 2; m++) { dr[2 * m] = ro[m]; dr[2 * m + 1] = re[m + 1]; } }
        }
        free(ev); free(od);
    }
}

JNIEXPORT void JNICALL Java_org_minibrain_egorecorder_NativeConv_fwd(JNIEnv *env, jclass cls,
        jfloatArray jP, jint off, jint bOff, jint ci, jint co, jint st, jfloatArray jin, jint H, jfloatArray jout) {
    float *P = (*env)->GetPrimitiveArrayCritical(env, jP, NULL);
    float *in = (*env)->GetPrimitiveArrayCritical(env, jin, NULL);
    float *out = (*env)->GetPrimitiveArrayCritical(env, jout, NULL);
    conv_fwd(P, off, bOff, ci, co, st, in, H, out);
    (*env)->ReleasePrimitiveArrayCritical(env, jout, out, 0);
    (*env)->ReleasePrimitiveArrayCritical(env, jin, in, JNI_ABORT);
    (*env)->ReleasePrimitiveArrayCritical(env, jP, P, JNI_ABORT);
}

JNIEXPORT void JNICALL Java_org_minibrain_egorecorder_NativeConv_bwd(JNIEnv *env, jclass cls,
        jfloatArray jP, jfloatArray jg, jint off, jint bOff, jint ci, jint co, jint st, jfloatArray jin, jint H,
        jfloatArray jdout, jfloatArray jdin) {
    float *P = (*env)->GetPrimitiveArrayCritical(env, jP, NULL);
    float *g = (*env)->GetPrimitiveArrayCritical(env, jg, NULL);
    float *in = (*env)->GetPrimitiveArrayCritical(env, jin, NULL);
    float *dout = (*env)->GetPrimitiveArrayCritical(env, jdout, NULL);
    float *din = jdin == NULL ? NULL : (*env)->GetPrimitiveArrayCritical(env, jdin, NULL);
    conv_bwd(P, g, off, bOff, ci, co, st, in, H, dout, din);
    if (din != NULL) (*env)->ReleasePrimitiveArrayCritical(env, jdin, din, 0);
    (*env)->ReleasePrimitiveArrayCritical(env, jdout, dout, JNI_ABORT);
    (*env)->ReleasePrimitiveArrayCritical(env, jin, in, JNI_ABORT);
    (*env)->ReleasePrimitiveArrayCritical(env, jg, g, 0);
    (*env)->ReleasePrimitiveArrayCritical(env, jP, P, JNI_ABORT);
}
