// The Learn brain on a Mac's graphics chip, with Apple's Metal Performance Shaders Graph (MPSGraph).
// The same network as Brain.java (3×3 convolutions, ReLU, movement modulation, U-shaped skips, residual output,
// mean squared error, Adam), built once as a graph; MPSGraph works out the gradients and runs everything on the GPU.
// Parameters and Adam moments stay on the GPU (two sets, swapped each step); Java copies them back only to save.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#include <jni.h>
#include <string.h>

typedef struct { int off, bOff, ci, co, st; } ConvD;

@interface MBrain : NSObject
@property (strong) id<MTLDevice> dev; @property (strong) id<MTLCommandQueue> q;
@property (strong) MPSGraph *g, *gp;                     // training graph (batch B), prediction graph (batch 1)
@property (strong) MPSGraphTensor *P, *M, *V, *X, *Y, *A, *LR, *C1, *C2;   // training placeholders
@property (strong) MPSGraphTensor *P2, *M2, *V2, *loss, *dP;
@property (strong) MPSGraphTensor *pP, *pX, *pA, *pOut;                     // prediction placeholders / output
@property (strong) id<MTLBuffer> bP0, bM0, bV0, bP1, bM1, bV1, bX, bY, bA, bLoss, bpX, bpA, bpOut;
@end
@implementation MBrain @end

static int S, K, A_, B_, L_, nP, nConv; static ConvD *convs = NULL; static int fOffG, fOffGb, fOffB, fOffBb, fC2;
// (one brain at a time: the app trains one Learn brain; create() replaces the layout)

// every parameter slice taken while building the training graph (offset, length, tensor): gradients are asked for each
// slice and joined back in order (asking MPSGraph for the gradient of the whole flat vector only kept the last slices')
#define MAXSL 64
static int slOff[MAXSL], slLen[MAXSL], nSl = 0; static MPSGraphTensor *slT[MAXSL]; static BOOL recording = NO;
static MPSGraphTensor *slice(MPSGraph *g, MPSGraphTensor *P, int off, int len, NSArray<NSNumber *> *shape) {
    MPSGraphTensor *t = [g sliceTensor:P dimension:0 start:off length:len name:nil];
    t = [g reshapeTensor:t withShape:shape name:nil];
    if (recording && nSl < MAXSL) { slOff[nSl] = off; slLen[nSl] = len; slT[nSl] = t; nSl++; }
    return t;
}
static MPSGraphTensor *conv(MPSGraph *g, MPSGraphTensor *P, MPSGraphTensor *x, ConvD c) {
    MPSGraphConvolution2DOpDescriptor *d = [MPSGraphConvolution2DOpDescriptor descriptorWithStrideInX:c.st strideInY:c.st
        dilationRateInX:1 dilationRateInY:1 groups:1 paddingLeft:1 paddingRight:1 paddingTop:1 paddingBottom:1
        paddingStyle:MPSGraphPaddingStyleExplicit dataLayout:MPSGraphTensorNamedDataLayoutNCHW weightsLayout:MPSGraphTensorNamedDataLayoutOIHW];
    MPSGraphTensor *w = slice(g, P, c.off, c.co * c.ci * 9, @[@(c.co), @(c.ci), @3, @3]);
    MPSGraphTensor *b = slice(g, P, c.bOff, c.co, @[@1, @(c.co), @1, @1]);
    return [g additionWithPrimaryTensor:[g convolution2DWithSourceTensor:x weightsTensor:w descriptor:d name:nil] secondaryTensor:b name:nil];
}
static MPSGraphTensor *relu(MPSGraph *g, MPSGraphTensor *x) { return [g reLUWithTensor:x name:nil]; }
/** nearest ×2 enlargement (exactly Brain.upS), as a multiplication by ones that broadcasts: unlike broadcastTensor,
 *  multiplication has a gradient in MPSGraph (summing the four copies back, like Brain.upBack) */
static MPSGraphTensor *up2(MPSGraph *g, MPSGraphTensor *x, int Bc, int C, int H) {
    MPSGraphTensor *r = [g reshapeTensor:x withShape:@[@(Bc), @(C), @(H), @1, @(H), @1] name:nil];
    r = [g multiplicationWithPrimaryTensor:r secondaryTensor:[g constantWithScalar:1.0 shape:@[@1, @1, @1, @2, @1, @2] dataType:MPSDataTypeFloat32] name:nil];
    return [g reshapeTensor:r withShape:@[@(Bc), @(C), @(2 * H), @(2 * H)] name:nil];
}
/** Brain.Pass.forward for a batch */
static MPSGraphTensor *forward(MPSGraph *g, MPSGraphTensor *P, MPSGraphTensor *x, MPSGraphTensor *a, int Bc) {
    // conv order (Brain.convs): cin, down 1..L, cb1, cb2, up L..1, cout
    int ci = 0;
    MPSGraphTensor *enc[16];
    enc[0] = relu(g, conv(g, P, x, convs[ci++]));
    for (int k = 1; k <= L_; k++) enc[k] = relu(g, conv(g, P, enc[k - 1], convs[ci++]));
    int C2 = fC2;
    // FiLM: gamma = 1 + Gb + a·Gᵀ, beta = Bb + a·Bᵀ   (G, B: C2×A)
    MPSGraphTensor *G = slice(g, P, fOffG, C2 * A_, @[@(C2), @(A_)]), *Bm = slice(g, P, fOffB, C2 * A_, @[@(C2), @(A_)]);
    MPSGraphTensor *Gb = slice(g, P, fOffGb, C2, @[@1, @(C2)]), *Bb = slice(g, P, fOffBb, C2, @[@1, @(C2)]);
    MPSGraphTensor *gam = [g matrixMultiplicationWithPrimaryTensor:a secondaryTensor:[g transposeTensor:G dimension:0 withDimension:1 name:nil] name:nil];
    gam = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:gam secondaryTensor:Gb name:nil] secondaryTensor:[g constantWithScalar:1.0 dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *bet = [g additionWithPrimaryTensor:[g matrixMultiplicationWithPrimaryTensor:a secondaryTensor:[g transposeTensor:Bm dimension:0 withDimension:1 name:nil] name:nil] secondaryTensor:Bb name:nil];
    gam = [g reshapeTensor:gam withShape:@[@(Bc), @(C2), @1, @1] name:nil]; bet = [g reshapeTensor:bet withShape:@[@(Bc), @(C2), @1, @1] name:nil];
    MPSGraphTensor *f = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:enc[L_] secondaryTensor:gam name:nil] secondaryTensor:bet name:nil];
    MPSGraphTensor *b1 = relu(g, conv(g, P, f, convs[ci++]));
    MPSGraphTensor *dec = relu(g, conv(g, P, b1, convs[ci++]));
    for (int k = L_; k >= 1; k--) {
        int h = S >> k;
        MPSGraphTensor *u = up2(g, dec, Bc, C2, h);
        dec = relu(g, [g additionWithPrimaryTensor:conv(g, P, u, convs[ci++]) secondaryTensor:enc[k - 1] name:nil]);
    }
    MPSGraphTensor *out = conv(g, P, dec, convs[ci++]);
    return [g additionWithPrimaryTensor:out secondaryTensor:x name:nil];
}

static MBrain *build(id<MTLDevice> dev) {
    MBrain *m = [MBrain new]; m.dev = dev; m.q = [dev newCommandQueue];
    MPSDataType f32 = MPSDataTypeFloat32;
    // ---- training graph
    MPSGraph *g = [MPSGraph new]; m.g = g;
    m.P = [g placeholderWithShape:@[@(nP)] dataType:f32 name:@"P"]; m.M = [g placeholderWithShape:@[@(nP)] dataType:f32 name:@"M"]; m.V = [g placeholderWithShape:@[@(nP)] dataType:f32 name:@"V"];
    m.X = [g placeholderWithShape:@[@(B_), @(K), @(S), @(S)] dataType:f32 name:@"X"]; m.Y = [g placeholderWithShape:@[@(B_), @(K), @(S), @(S)] dataType:f32 name:@"Y"];
    m.A = [g placeholderWithShape:@[@(B_), @(A_)] dataType:f32 name:@"A"];
    m.LR = [g placeholderWithShape:@[@1] dataType:f32 name:@"lr"]; m.C1 = [g placeholderWithShape:@[@1] dataType:f32 name:@"c1"]; m.C2 = [g placeholderWithShape:@[@1] dataType:f32 name:@"c2"];
    nSl = 0; recording = YES;
    MPSGraphTensor *out = forward(g, m.P, m.X, m.A, B_);
    recording = NO;
    MPSGraphTensor *e = [g subtractionWithPrimaryTensor:out secondaryTensor:m.Y name:nil];
    // mean over everything = mean over the batch of each view's mean squared error (Brain.train)
    m.loss = [g reshapeTensor:[g meanOfTensor:[g squareWithTensor:e name:nil] axes:@[@0, @1, @2, @3] name:nil] withShape:@[@1] name:nil];
    {
        NSMutableArray<MPSGraphTensor *> *ts = [NSMutableArray array]; for (int i = 0; i < nSl; i++) [ts addObject:slT[i]];
        NSDictionary<MPSGraphTensor *, MPSGraphTensor *> *gr = [g gradientForPrimaryTensor:m.loss withTensors:ts name:nil];
        // join the slices' gradients in parameter order (they tile 0..nP exactly)
        int order[MAXSL]; for (int i = 0; i < nSl; i++) order[i] = i;
        for (int i = 1; i < nSl; i++) for (int j = i; j > 0 && slOff[order[j]] < slOff[order[j - 1]]; j--) { int t = order[j]; order[j] = order[j - 1]; order[j - 1] = t; }
        NSMutableArray<MPSGraphTensor *> *parts = [NSMutableArray array]; int at = 0;
        for (int i = 0; i < nSl; i++) {
            int q = order[i];
            if (slOff[q] != at) return nil;   // layout not tiled as expected
            MPSGraphTensor *gq = gr[slT[q]];
            if (gq == nil) gq = [g constantWithScalar:0.0 shape:@[@(slLen[q])] dataType:f32];
            [parts addObject:[g reshapeTensor:gq withShape:@[@(slLen[q])] name:nil]];
            at += slLen[q];
        }
        if (at != nP) return nil;
        m.dP = [g concatTensors:parts dimension:0 name:nil];
    }
    MPSGraphTensor *b1 = [g constantWithScalar:0.9 dataType:f32], *b2 = [g constantWithScalar:0.999 dataType:f32];
    MPSGraphTensor *one = [g constantWithScalar:1.0 dataType:f32], *eps = [g constantWithScalar:1e-8 dataType:f32];
    m.M2 = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:m.M secondaryTensor:b1 name:nil]
                        secondaryTensor:[g multiplicationWithPrimaryTensor:m.dP secondaryTensor:[g subtractionWithPrimaryTensor:one secondaryTensor:b1 name:nil] name:nil] name:nil];
    m.V2 = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:m.V secondaryTensor:b2 name:nil]
                        secondaryTensor:[g multiplicationWithPrimaryTensor:[g squareWithTensor:m.dP name:nil] secondaryTensor:[g subtractionWithPrimaryTensor:one secondaryTensor:b2 name:nil] name:nil] name:nil];
    MPSGraphTensor *mh = [g divisionWithPrimaryTensor:m.M2 secondaryTensor:m.C1 name:nil], *vh = [g divisionWithPrimaryTensor:m.V2 secondaryTensor:m.C2 name:nil];
    MPSGraphTensor *step = [g divisionWithPrimaryTensor:mh secondaryTensor:[g additionWithPrimaryTensor:[g squareRootWithTensor:vh name:nil] secondaryTensor:eps name:nil] name:nil];
    m.P2 = [g subtractionWithPrimaryTensor:m.P secondaryTensor:[g multiplicationWithPrimaryTensor:step secondaryTensor:m.LR name:nil] name:nil];
    // ---- prediction graph (one view)
    MPSGraph *gp = [MPSGraph new]; m.gp = gp;
    m.pP = [gp placeholderWithShape:@[@(nP)] dataType:f32 name:@"P"];
    m.pX = [gp placeholderWithShape:@[@1, @(K), @(S), @(S)] dataType:f32 name:@"X"]; m.pA = [gp placeholderWithShape:@[@1, @(A_)] dataType:f32 name:@"A"];
    m.pOut = forward(gp, m.pP, m.pX, m.pA, 1);
    // ---- buffers (shared memory: Java copies straight in and out)
    MTLResourceOptions o = MTLResourceStorageModeShared; NSUInteger fp = sizeof(float) * (NSUInteger) nP, fv = sizeof(float) * (NSUInteger) B_ * K * S * S;
    m.bP0 = [dev newBufferWithLength:fp options:o]; m.bM0 = [dev newBufferWithLength:fp options:o]; m.bV0 = [dev newBufferWithLength:fp options:o];
    m.bP1 = [dev newBufferWithLength:fp options:o]; m.bM1 = [dev newBufferWithLength:fp options:o]; m.bV1 = [dev newBufferWithLength:fp options:o];
    m.bX = [dev newBufferWithLength:fv options:o]; m.bY = [dev newBufferWithLength:fv options:o]; m.bA = [dev newBufferWithLength:sizeof(float) * B_ * A_ options:o];
    m.bLoss = [dev newBufferWithLength:sizeof(float) * 4 options:o];
    m.bpX = [dev newBufferWithLength:sizeof(float) * K * S * S options:o]; m.bpA = [dev newBufferWithLength:sizeof(float) * A_ options:o]; m.bpOut = [dev newBufferWithLength:sizeof(float) * K * S * S options:o];
    return m;
}
static MPSGraphTensorData *td(id<MTLBuffer> b, NSArray<NSNumber *> *shape) {
    return [[MPSGraphTensorData alloc] initWithMTLBuffer:b shape:shape dataType:MPSDataTypeFloat32];
}
static MPSGraphTensorData *scalar(MBrain *m, float v) {
    id<MTLBuffer> b = [m.dev newBufferWithBytes:&v length:sizeof(float) options:MTLResourceStorageModeShared];
    return td(b, @[@1]);
}
static void put(JNIEnv *env, jfloatArray arr, id<MTLBuffer> b, int n) { (*env)->GetFloatArrayRegion(env, arr, 0, n, (jfloat *) b.contents); }
static void get(JNIEnv *env, jfloatArray arr, id<MTLBuffer> b, int n) { (*env)->SetFloatArrayRegion(env, arr, 0, n, (const jfloat *) b.contents); }

JNIEXPORT jstring JNICALL Java_org_minibrain_egorecorder_MetalBrain_device(JNIEnv *env, jclass c) {
    @autoreleasepool {
        id<MTLDevice> d = MTLCreateSystemDefaultDevice();
        return d == nil ? NULL : (*env)->NewStringUTF(env, d.name.UTF8String);
    }
}

JNIEXPORT jlong JNICALL Java_org_minibrain_egorecorder_MetalBrain_create(JNIEnv *env, jclass c, jint s, jint k, jint a, jint b, jint l, jint np,
        jintArray jconv, jintArray jfilm) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice(); if (dev == nil) return 0;
        S = s; K = k; A_ = a; B_ = b; L_ = l; nP = np;
        nConv = (*env)->GetArrayLength(env, jconv) / 5; free(convs); convs = (ConvD *) malloc(sizeof(ConvD) * nConv);
        jint *cv = (*env)->GetIntArrayElements(env, jconv, NULL);
        for (int i = 0; i < nConv; i++) { convs[i].off = cv[5 * i]; convs[i].bOff = cv[5 * i + 1]; convs[i].ci = cv[5 * i + 2]; convs[i].co = cv[5 * i + 3]; convs[i].st = cv[5 * i + 4]; }
        (*env)->ReleaseIntArrayElements(env, jconv, cv, JNI_ABORT);
        jint *fm = (*env)->GetIntArrayElements(env, jfilm, NULL);
        fOffG = fm[0]; fOffGb = fm[1]; fOffB = fm[2]; fOffBb = fm[3]; fC2 = fm[4];
        (*env)->ReleaseIntArrayElements(env, jfilm, fm, JNI_ABORT);
        MBrain *m = build(dev); if (m == nil) return 0;
        return (jlong) (intptr_t) CFBridgingRetain(m);
    }
}

JNIEXPORT void JNICALL Java_org_minibrain_egorecorder_MetalBrain_release(JNIEnv *env, jclass c, jlong h) {
    if (h) CFBridgingRelease((void *) (intptr_t) h);
}

/** which = 0: set 0 holds the live state */
JNIEXPORT void JNICALL Java_org_minibrain_egorecorder_MetalBrain_setState(JNIEnv *env, jclass c, jlong h, jint which, jfloatArray P, jfloatArray M, jfloatArray V) {
    MBrain *m = (__bridge MBrain *) (void *) (intptr_t) h;
    put(env, P, which ? m.bP1 : m.bP0, nP); put(env, M, which ? m.bM1 : m.bM0, nP); put(env, V, which ? m.bV1 : m.bV0, nP);
}
JNIEXPORT void JNICALL Java_org_minibrain_egorecorder_MetalBrain_getState(JNIEnv *env, jclass c, jlong h, jint which, jfloatArray P, jfloatArray M, jfloatArray V) {
    MBrain *m = (__bridge MBrain *) (void *) (intptr_t) h;
    if (P) get(env, P, which ? m.bP1 : m.bP0, nP); if (M) get(env, M, which ? m.bM1 : m.bM0, nP); if (V) get(env, V, which ? m.bV1 : m.bV0, nP);
}

/** one Adam step from state set `which` into the other set; returns the batch loss (before the step) */
JNIEXPORT jfloat JNICALL Java_org_minibrain_egorecorder_MetalBrain_train(JNIEnv *env, jclass c, jlong h, jint which,
        jfloatArray x, jfloatArray y, jfloatArray a, jfloat lr, jfloat c1, jfloat c2) {
    @autoreleasepool {
        MBrain *m = (__bridge MBrain *) (void *) (intptr_t) h;
        int nv = B_ * K * S * S; put(env, x, m.bX, nv); put(env, y, m.bY, nv); put(env, a, m.bA, B_ * A_);
        NSArray *sp = @[@(nP)], *sv = @[@(B_), @(K), @(S), @(S)];
        id<MTLBuffer> iP = which ? m.bP1 : m.bP0, iM = which ? m.bM1 : m.bM0, iV = which ? m.bV1 : m.bV0;
        id<MTLBuffer> oP = which ? m.bP0 : m.bP1, oM = which ? m.bM0 : m.bM1, oV = which ? m.bV0 : m.bV1;
        NSDictionary *feeds = @{ m.P: td(iP, sp), m.M: td(iM, sp), m.V: td(iV, sp), m.X: td(m.bX, sv), m.Y: td(m.bY, sv), m.A: td(m.bA, @[@(B_), @(A_)]),
                                 m.LR: scalar(m, lr), m.C1: scalar(m, c1), m.C2: scalar(m, c2) };
        NSDictionary *res = @{ m.P2: td(oP, sp), m.M2: td(oM, sp), m.V2: td(oV, sp), m.loss: td(m.bLoss, @[@1]) };
        [m.g runWithMTLCommandQueue:m.q feeds:feeds targetOperations:nil resultsDictionary:res];
        return ((float *) m.bLoss.contents)[0];
    }
}

/** gradient of the summed batch loss (for the start-up check against the processor), from state set `which` */
JNIEXPORT void JNICALL Java_org_minibrain_egorecorder_MetalBrain_gradients(JNIEnv *env, jclass c, jlong h, jint which,
        jfloatArray x, jfloatArray y, jfloatArray a, jfloatArray out) {
    @autoreleasepool {
        MBrain *m = (__bridge MBrain *) (void *) (intptr_t) h;
        int nv = B_ * K * S * S; put(env, x, m.bX, nv); put(env, y, m.bY, nv); put(env, a, m.bA, B_ * A_);
        NSArray *sp = @[@(nP)], *sv = @[@(B_), @(K), @(S), @(S)];
        id<MTLBuffer> iP = which ? m.bP1 : m.bP0;
        id<MTLBuffer> gb = [m.dev newBufferWithLength:sizeof(float) * nP options:MTLResourceStorageModeShared];
        NSDictionary *feeds = @{ m.P: td(iP, sp), m.X: td(m.bX, sv), m.Y: td(m.bY, sv), m.A: td(m.bA, @[@(B_), @(A_)]) };
        [m.g runWithMTLCommandQueue:m.q feeds:feeds targetOperations:nil resultsDictionary:@{ m.dP: td(gb, sp) }];
        float *g = (float *) gb.contents; for (int i = 0; i < nP; i++) g[i] *= B_;   // mean over the batch → sum
        get(env, out, gb, nP);
    }
}

JNIEXPORT void JNICALL Java_org_minibrain_egorecorder_MetalBrain_predict(JNIEnv *env, jclass c, jlong h, jint which, jfloatArray x, jfloatArray a, jfloatArray out) {
    @autoreleasepool {
        MBrain *m = (__bridge MBrain *) (void *) (intptr_t) h;
        int nv = K * S * S; put(env, x, m.bpX, nv); put(env, a, m.bpA, A_);
        NSDictionary *feeds = @{ m.pP: td(which ? m.bP1 : m.bP0, @[@(nP)]), m.pX: td(m.bpX, @[@1, @(K), @(S), @(S)]), m.pA: td(m.bpA, @[@1, @(A_)]) };
        [m.gp runWithMTLCommandQueue:m.q feeds:feeds targetOperations:nil resultsDictionary:@{ m.pOut: td(m.bpOut, @[@1, @(K), @(S), @(S)]) }];
        get(env, out, m.bpOut, nv);
    }
}
