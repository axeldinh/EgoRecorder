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

static void conv_fwd(const float *restrict P, int off, int bOff, int ci, int co, int st,
                     const float *restrict in, int H, float *restrict out) {
    int Ho = H / st, Hp = H + 2;
    float *pin = pad_planes(in, ci, H);
    float *row = NULL;
    if (st == 2) row = (float *) malloc((size_t) 3 * (Ho + 1) * 3 * sizeof(float));
    for (int o = 0; o < co; o++) {
        float *ob = out + (size_t) o * Ho * Ho; float bias = P[bOff + o];
        for (int k = 0; k < Ho * Ho; k++) ob[k] = bias;
        for (int i = 0; i < ci; i++) {
            const float *w = P + off + (size_t) (o * ci + i) * 9;
            const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3], w4 = w[4], w5 = w[5], w6 = w[6], w7 = w[7], w8 = w[8];
            const float *ib = pin + (size_t) i * Hp * Hp;
            for (int y = 0; y < Ho; y++) {
                const float *r0 = ib + (size_t) (y * st) * Hp, *r1 = r0 + Hp, *r2 = r1 + Hp;
                float *orow = ob + (size_t) y * Ho;
                if (st == 1) {
                    for (int x = 0; x < Ho; x++)
                        orow[x] += w0 * r0[x] + w1 * r0[x + 1] + w2 * r0[x + 2]
                                 + w3 * r1[x] + w4 * r1[x + 1] + w5 * r1[x + 2]
                                 + w6 * r2[x] + w7 * r2[x + 1] + w8 * r2[x + 2];
                } else {
                    // de-interleave the three taps of each input row so the stride-2 loop becomes contiguous
                    float *t = row;
                    const float *rr[3] = {r0, r1, r2};
                    for (int ky = 0; ky < 3; ky++) for (int kx = 0; kx < 3; kx++) {
                        float *dst = t + (size_t) (ky * 3 + kx) * Ho; const float *src = rr[ky] + kx;
                        for (int x = 0; x < Ho; x++) dst[x] = src[2 * x];
                    }
                    const float *a0 = t, *a1 = t + Ho, *a2 = t + 2 * Ho, *b0 = t + 3 * Ho, *b1 = t + 4 * Ho, *b2 = t + 5 * Ho,
                                *c0 = t + 6 * Ho, *c1 = t + 7 * Ho, *c2 = t + 8 * Ho;
                    for (int x = 0; x < Ho; x++)
                        orow[x] += w0 * a0[x] + w1 * a1[x] + w2 * a2[x] + w3 * b0[x] + w4 * b1[x] + w5 * b2[x]
                                 + w6 * c0[x] + w7 * c1[x] + w8 * c2[x];
                }
            }
        }
    }
    free(row);
    free(pin);
}

static void conv_bwd(const float *restrict P, float *restrict g, int off, int bOff, int ci, int co, int st,
                     const float *restrict in, int H, const float *restrict dout, float *restrict din) {
    int Ho = H / st, Hp = H + 2;
    float *pin = pad_planes(in, ci, H);
    float *dpin = (float *) calloc((size_t) ci * Hp * Hp, sizeof(float));
    for (int o = 0; o < co; o++) {
        const float *ob = dout + (size_t) o * Ho * Ho;
        float sb = 0; for (int k = 0; k < Ho * Ho; k++) sb += ob[k];
        g[bOff + o] += sb;
        for (int i = 0; i < ci; i++) {
            const float *w = P + off + (size_t) (o * ci + i) * 9;
            float *gw = g + off + (size_t) (o * ci + i) * 9;
            const float *ib = pin + (size_t) i * Hp * Hp;
            float *db = dpin + (size_t) i * Hp * Hp;
            for (int ky = 0; ky < 3; ky++) for (int kx = 0; kx < 3; kx++) {
                const float wk = w[ky * 3 + kx]; float acc = 0;
                for (int y = 0; y < Ho; y++) {
                    const float *d = ob + (size_t) y * Ho;
                    const float *src = ib + (size_t) (y * st + ky) * Hp + kx;
                    float *dst = db + (size_t) (y * st + ky) * Hp + kx;
                    if (st == 1) {
                        for (int x = 0; x < Ho; x++) { acc += d[x] * src[x]; dst[x] += wk * d[x]; }
                    } else {
                        for (int x = 0; x < Ho; x++) { acc += d[x] * src[2 * x]; dst[2 * x] += wk * d[x]; }
                    }
                }
                gw[ky * 3 + kx] += acc;
            }
        }
    }
    for (int i = 0; i < ci; i++)
        for (int y = 0; y < H; y++)
            memcpy(din + ((size_t) i * H + y) * H, dpin + ((size_t) i * Hp + y + 1) * Hp + 1, (size_t) H * sizeof(float));
    free(dpin);
    free(pin);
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
    float *din = (*env)->GetPrimitiveArrayCritical(env, jdin, NULL);
    conv_bwd(P, g, off, bOff, ci, co, st, in, H, dout, din);
    (*env)->ReleasePrimitiveArrayCritical(env, jdin, din, 0);
    (*env)->ReleasePrimitiveArrayCritical(env, jdout, dout, JNI_ABORT);
    (*env)->ReleasePrimitiveArrayCritical(env, jin, in, JNI_ABORT);
    (*env)->ReleasePrimitiveArrayCritical(env, jg, g, 0);
    (*env)->ReleasePrimitiveArrayCritical(env, jP, P, JNI_ABORT);
}
