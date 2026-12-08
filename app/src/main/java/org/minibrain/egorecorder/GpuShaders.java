package org.minibrain.egorecorder;

/**
 * OpenGL ES 3.1 compute shaders for training the predictor brain on the GPU.
 * Layout: activations are batch-major, [b][channel][y][x]. Every shader uses at most 4 storage buffers
 * (the minimum any GLES 3.1 GPU guarantees). Integer parameters arrive in u[0..7], floats in f[0..3].
 * Fused steps (fewer passes over memory): f[0] = 1 makes a convolution apply ReLU as it writes, and makes a data-gradient
 * or enlargement-gradient pass apply the ReLU mask of the layer below (its activations in Am).
 */
final class GpuShaders {
    static final String HEAD = "#version 310 es\nprecision highp float;\nprecision highp int;\nuniform int u[8];\nuniform float f[4];\n";
    static final String GID = "int(gl_GlobalInvocationID.y*gl_NumWorkGroups.x*64u+gl_GlobalInvocationID.x)";
    static final String WID = "int(gl_WorkGroupID.y*gl_NumWorkGroups.x+gl_WorkGroupID.x)";

    /** out[b,o,y,x] = bias + Σ_i Σ_k W·in   u: B ci co st H off bOff Ho ; 0 P, 1 in, 2 out */
    static final String CONV_FWD = HEAD + "layout(local_size_x=64) in;\n" +
        "layout(std430,binding=0) readonly buffer BP{float P[];};\n" +
        "layout(std430,binding=1) readonly buffer BI{float X[];};\n" +
        "layout(std430,binding=2) writeonly buffer BO{float Y[];};\n" +
        "void main(){ int B=u[0],ci=u[1],co=u[2],st=u[3],H=u[4],off=u[5],bOff=u[6],Ho=u[7];\n" +
        " int id=int(gl_GlobalInvocationID.y*gl_NumWorkGroups.x*64u+gl_GlobalInvocationID.x); if(id>=B*co*Ho*Ho) return;\n" +
        " int x=id%Ho, y=(id/Ho)%Ho, o=(id/(Ho*Ho))%co, b=id/(Ho*Ho*co);\n" +
        " float s=P[bOff+o];\n" +
        " for(int i=0;i<ci;i++){ int ib=(b*ci+i)*H*H, wb=off+(o*ci+i)*9;\n" +
        "  for(int ky=0;ky<3;ky++){ int iy=y*st+ky-1; if(iy<0||iy>=H) continue;\n" +
        "   for(int kx=0;kx<3;kx++){ int ix=x*st+kx-1; if(ix<0||ix>=H) continue; s+=P[wb+ky*3+kx]*X[ib+iy*H+ix]; } } }\n" +
        " Y[id]=f[0]>0.5?max(s,0.0):s; }\n";

    /** din[b,i,y,x] = Σ_o Σ_k W·dout   u: B ci co st H off Ho ; 0 P, 1 dout, 2 din */
    static final String CONV_BWD_DATA = HEAD + "layout(local_size_x=64) in;\n" +
        "layout(std430,binding=0) readonly buffer BP{float P[];};\n" +
        "layout(std430,binding=1) readonly buffer BD{float D[];};\n" +
        "layout(std430,binding=2) writeonly buffer BO{float O[];};\n" +
        "layout(std430,binding=3) readonly buffer BM{float Am[];};\n" +
        "void main(){ int B=u[0],ci=u[1],co=u[2],st=u[3],H=u[4],off=u[5],Ho=u[6];\n" +
        " int id=int(gl_GlobalInvocationID.y*gl_NumWorkGroups.x*64u+gl_GlobalInvocationID.x); if(id>=B*ci*H*H) return;\n" +
        " int x=id%H, y=(id/H)%H, i=(id/(H*H))%ci, b=id/(H*H*ci);\n" +
        " float s=0.0;\n" +
        " for(int ky=0;ky<3;ky++){ int ty=y+1-ky; if(ty<0) continue; if(st==2){ if((ty&1)!=0) continue; ty>>=1; } if(ty>=Ho) continue;\n" +
        "  for(int kx=0;kx<3;kx++){ int tx=x+1-kx; if(tx<0) continue; if(st==2){ if((tx&1)!=0) continue; tx>>=1; } if(tx>=Ho) continue;\n" +
        "   for(int o=0;o<co;o++) s+=P[off+(o*ci+i)*9+ky*3+kx]*D[((b*co+o)*Ho+ty)*Ho+tx]; } }\n" +
        " O[id]=(f[0]>0.5&&Am[id]<=0.0)?0.0:s; }\n";

    /** one workgroup per (o,i): weight grads (and bias grad when i==0), summed over batch and positions.
     *  u: B ci co st H off bOff Ho ; 0 dout, 1 in, 2 G */
    static final String CONV_BWD_W = HEAD + "layout(local_size_x=64) in;\n" +
        "layout(std430,binding=0) readonly buffer BD{float D[];};\n" +
        "layout(std430,binding=1) readonly buffer BI{float X[];};\n" +
        "layout(std430,binding=2) buffer BG{float G[];};\n" +
        "shared float acc[64*10];\n" +
        "void main(){ int B=u[0],ci=u[1],co=u[2],st=u[3],H=u[4],off=u[5],bOff=u[6],Ho=u[7];\n" +
        " int grp=int(gl_WorkGroupID.y*gl_NumWorkGroups.x+gl_WorkGroupID.x); if(grp>=co*ci) return; int o=grp/ci, i=grp%ci, t=int(gl_LocalInvocationID.x);\n" +
        " float s[10]; for(int k=0;k<10;k++) s[k]=0.0;\n" +
        " int N=B*Ho*Ho;\n" +
        " for(int p=t;p<N;p+=64){ int x=p%Ho, y=(p/Ho)%Ho, b=p/(Ho*Ho); float d=D[((b*co+o)*Ho+y)*Ho+x]; s[9]+=d;\n" +
        "  int ib=(b*ci+i)*H*H;\n" +
        "  for(int ky=0;ky<3;ky++){ int iy=y*st+ky-1; if(iy<0||iy>=H) continue;\n" +
        "   for(int kx=0;kx<3;kx++){ int ix=x*st+kx-1; if(ix<0||ix>=H) continue; s[ky*3+kx]+=d*X[ib+iy*H+ix]; } } }\n" +
        " for(int k=0;k<10;k++) acc[t*10+k]=s[k];\n" +
        " barrier();\n" +
        " for(int w=32;w>0;w>>=1){ if(t<w) for(int k=0;k<10;k++) acc[t*10+k]+=acc[(t+w)*10+k]; barrier(); }\n" +
        " if(t==0){ for(int k=0;k<9;k++) G[off+(o*ci+i)*9+k]+=acc[k]; if(i==0) G[bOff+o]+=acc[9]; } }\n";

    /** 4 output channels per thread (each input value loaded once, used 4×). id over B·ceil(co/4)·Ho·Ho.
     *  u: B ci co st H off bOff Ho ; 0 P, 1 in, 2 out */
    static final String CONV_FWD4 = HEAD + "layout(local_size_x=64) in;\n" +
        "layout(std430,binding=0) readonly buffer BP{float P[];};\n" +
        "layout(std430,binding=1) readonly buffer BI{float X[];};\n" +
        "layout(std430,binding=2) writeonly buffer BO{float Y[];};\n" +
        "void main(){ int B=u[0],ci=u[1],co=u[2],st=u[3],H=u[4],off=u[5],bOff=u[6],Ho=u[7]; int cq=(co+3)/4;\n" +
        " int id=" + GID + "; if(id>=B*cq*Ho*Ho) return;\n" +
        " int x=id%Ho, y=(id/Ho)%Ho, q=(id/(Ho*Ho))%cq, b=id/(Ho*Ho*cq); int o0=q*4;\n" +
        " int n=min(4,co-o0); vec4 s=vec4(0.0);\n" +
        " for(int j=0;j<4;j++) if(j<n) s[j]=P[bOff+o0+j];\n" +
        " for(int i=0;i<ci;i++){ int ib=(b*ci+i)*H*H;\n" +
        "  for(int ky=0;ky<3;ky++){ int iy=y*st+ky-1; if(iy<0||iy>=H) continue;\n" +
        "   for(int kx=0;kx<3;kx++){ int ix=x*st+kx-1; if(ix<0||ix>=H) continue; float v=X[ib+iy*H+ix]; int t=i*9+ky*3+kx;\n" +
        "    for(int j=0;j<4;j++) if(j<n) s[j]+=P[off+(o0+j)*ci*9+t]*v; } } }\n" +
        " for(int j=0;j<4;j++) if(j<n) Y[((b*co+o0+j)*Ho+y)*Ho+x]=f[0]>0.5?max(s[j],0.0):s[j]; }\n";

    /** 4 input channels per thread (each output gradient loaded once, used 4×). id over B·ceil(ci/4)·H·H.
     *  u: B ci co st H off Ho ; 0 P, 1 dout, 2 din */
    static final String CONV_BWD_DATA4 = HEAD + "layout(local_size_x=64) in;\n" +
        "layout(std430,binding=0) readonly buffer BP{float P[];};\n" +
        "layout(std430,binding=1) readonly buffer BD{float D[];};\n" +
        "layout(std430,binding=2) writeonly buffer BO{float O[];};\n" +
        "layout(std430,binding=3) readonly buffer BM{float Am[];};\n" +
        "void main(){ int B=u[0],ci=u[1],co=u[2],st=u[3],H=u[4],off=u[5],Ho=u[6]; int cq=(ci+3)/4;\n" +
        " int id=" + GID + "; if(id>=B*cq*H*H) return;\n" +
        " int x=id%H, y=(id/H)%H, q=(id/(H*H))%cq, b=id/(H*H*cq); int i0=q*4; int n=min(4,ci-i0); vec4 s=vec4(0.0);\n" +
        " for(int ky=0;ky<3;ky++){ int ty=y+1-ky; if(ty<0) continue; if(st==2){ if((ty&1)!=0) continue; ty>>=1; } if(ty>=Ho) continue;\n" +
        "  for(int kx=0;kx<3;kx++){ int tx=x+1-kx; if(tx<0) continue; if(st==2){ if((tx&1)!=0) continue; tx>>=1; } if(tx>=Ho) continue;\n" +
        "   int t=ky*3+kx;\n" +
        "   for(int o=0;o<co;o++){ float d=D[((b*co+o)*Ho+ty)*Ho+tx]; int wb=off+o*ci*9+t;\n" +
        "    for(int j=0;j<4;j++) if(j<n) s[j]+=P[wb+(i0+j)*9]*d; } } }\n" +
        " for(int j=0;j<4;j++) if(j<n){ int oi=((b*ci+i0+j)*H+y)*H+x; O[oi]=(f[0]>0.5&&Am[oi]<=0.0)?0.0:s[j]; } }\n";

    /** Weight grads, stage 1: one workgroup per (o, i, chunk of positions) writes 10 partial sums (9 taps + bias).
     *  u: B ci co st H chunks per Ho ; 0 dout, 1 in, 2 partial */
    static final String CONV_BWD_W_PART = HEAD + "layout(local_size_x=64) in;\n" +
        "layout(std430,binding=0) readonly buffer BD{float D[];};\n" +
        "layout(std430,binding=1) readonly buffer BI{float X[];};\n" +
        "layout(std430,binding=2) writeonly buffer BQ{float Q[];};\n" +
        "shared float acc[64*10];\n" +
        "void main(){ int B=u[0],ci=u[1],co=u[2],st=u[3],H=u[4],chunks=u[5],per=u[6],Ho=u[7];\n" +
        " int grp=" + WID + "; if(grp>=co*ci*chunks) return; int ch=grp%chunks, oi=grp/chunks, o=oi/ci, i=oi%ci, t=int(gl_LocalInvocationID.x);\n" +
        " float s[10]; for(int k=0;k<10;k++) s[k]=0.0;\n" +
        " int N=B*Ho*Ho, p0=ch*per, p1=min(N,p0+per);\n" +
        " for(int p=p0+t;p<p1;p+=64){ int x=p%Ho, y=(p/Ho)%Ho, b=p/(Ho*Ho); float d=D[((b*co+o)*Ho+y)*Ho+x]; s[9]+=d;\n" +
        "  int ib=(b*ci+i)*H*H;\n" +
        "  for(int ky=0;ky<3;ky++){ int iy=y*st+ky-1; if(iy<0||iy>=H) continue;\n" +
        "   for(int kx=0;kx<3;kx++){ int ix=x*st+kx-1; if(ix<0||ix>=H) continue; s[ky*3+kx]+=d*X[ib+iy*H+ix]; } } }\n" +
        " for(int k=0;k<10;k++) acc[t*10+k]=s[k];\n" +
        " barrier();\n" +
        " for(int w=32;w>0;w>>=1){ if(t<w) for(int k=0;k<10;k++) acc[t*10+k]+=acc[(t+w)*10+k]; barrier(); }\n" +
        " if(t==0) for(int k=0;k<10;k++) Q[grp*10+k]=acc[k]; }\n";

    /** Weight grads, stage 2: add the partial sums of all chunks into G.   u: co ci chunks off bOff ; 0 partial, 1 G */
    static final String CONV_BWD_W_REDUCE = HEAD + "layout(local_size_x=64) in;\n" +
        "layout(std430,binding=0) readonly buffer BQ{float Q[];};\n" +
        "layout(std430,binding=1) buffer BG{float G[];};\n" +
        "void main(){ int co=u[0],ci=u[1],chunks=u[2],off=u[3],bOff=u[4]; int id=" + GID + "; if(id>=co*ci*10) return;\n" +
        " int k=id%10, oi=id/10, o=oi/ci, i=oi%ci; if(k==9 && i!=0) return;\n" +
        " float s=0.0; for(int c=0;c<chunks;c++) s+=Q[(oi*chunks+c)*10+k];\n" +
        " if(k==9) G[bOff+o]+=s; else G[off+oi*9+k]+=s; }\n";

    /** u: n ; 0 a */
    static final String RELU = HEAD + "layout(local_size_x=64) in;\nlayout(std430,binding=0) buffer BA{float A[];};\n" +
        "void main(){ int id=int(gl_GlobalInvocationID.y*gl_NumWorkGroups.x*64u+gl_GlobalInvocationID.x); if(id>=u[0]) return; A[id]=max(A[id],0.0); }\n";
    /** d *= act>0   u: n ; 0 d, 1 act */
    static final String RELU_BACK = HEAD + "layout(local_size_x=64) in;\nlayout(std430,binding=0) buffer BD{float D[];};\nlayout(std430,binding=1) readonly buffer BA{float A[];};\n" +
        "void main(){ int id=int(gl_GlobalInvocationID.y*gl_NumWorkGroups.x*64u+gl_GlobalInvocationID.x); if(id>=u[0]) return; if(A[id]<=0.0) D[id]=0.0; }\n";
    /** a += b   u: n ; 0 a, 1 b */
    static final String ADD = HEAD + "layout(local_size_x=64) in;\nlayout(std430,binding=0) buffer BA{float A[];};\nlayout(std430,binding=1) readonly buffer BB{float Bv[];};\n" +
        "void main(){ int id=int(gl_GlobalInvocationID.y*gl_NumWorkGroups.x*64u+gl_GlobalInvocationID.x); if(id>=u[0]) return; A[id]+=Bv[id]; }\n";
    /** a = 0   u: n ; 0 a */
    static final String ZERO = HEAD + "layout(local_size_x=64) in;\nlayout(std430,binding=0) writeonly buffer BA{float A[];};\n" +
        "void main(){ int id=int(gl_GlobalInvocationID.y*gl_NumWorkGroups.x*64u+gl_GlobalInvocationID.x); if(id>=u[0]) return; A[id]=0.0; }\n";
    /** nearest ×2   u: planes H ; 0 src(H), 1 dst(2H) */
    static final String UP = HEAD + "layout(local_size_x=64) in;\nlayout(std430,binding=0) readonly buffer BS{float S[];};\nlayout(std430,binding=1) writeonly buffer BT{float T[];};\n" +
        "void main(){ int planes=u[0],H=u[1],H2=2*H; int id=int(gl_GlobalInvocationID.y*gl_NumWorkGroups.x*64u+gl_GlobalInvocationID.x); if(id>=planes*H2*H2) return;\n" +
        " int x=id%H2, y=(id/H2)%H2, c=id/(H2*H2); T[id]=S[(c*H+y/2)*H+x/2]; }\n";
    /** sum of 4 children   u: planes H ; 0 d(2H), 1 out(H) */
    static final String UP_BACK = HEAD + "layout(local_size_x=64) in;\nlayout(std430,binding=0) readonly buffer BD{float D[];};\nlayout(std430,binding=1) writeonly buffer BO{float O[];};\nlayout(std430,binding=2) readonly buffer BM{float Am[];};\n" +
        "void main(){ int planes=u[0],H=u[1],H2=2*H; int id=int(gl_GlobalInvocationID.y*gl_NumWorkGroups.x*64u+gl_GlobalInvocationID.x); if(id>=planes*H*H) return;\n" +
        " int x=id%H, y=(id/H)%H, c=id/(H*H); int b0=(c*H2+2*y)*H2+2*x; float v=D[b0]+D[b0+1]+D[b0+H2]+D[b0+H2+1]; O[id]=(f[0]>0.5&&Am[id]<=0.0)?0.0:v; }\n";
    /** f = e·(1+gb+G·a) + (bb+B·a)   u: B C n offG offGb offB offBb ; 0 P, 1 e, 2 f, 3 act(B×6) */
    static final String FILM_FWD = HEAD + "layout(local_size_x=64) in;\n" +
        "layout(std430,binding=0) readonly buffer BP{float P[];};\nlayout(std430,binding=1) readonly buffer BE{float E[];};\n" +
        "layout(std430,binding=2) writeonly buffer BF{float F[];};\nlayout(std430,binding=3) readonly buffer BA{float Ac[];};\n" +
        "void main(){ int B=u[0],C=u[1],n=u[2],oG=u[3],oGb=u[4],oB=u[5],oBb=u[6]; int id=int(gl_GlobalInvocationID.y*gl_NumWorkGroups.x*64u+gl_GlobalInvocationID.x); if(id>=B*C*n) return;\n" +
        " int c=(id/n)%C, b=id/(n*C); float g=1.0+P[oGb+c], be=P[oBb+c];\n" +
        " for(int k=0;k<6;k++){ float a=Ac[b*6+k]; g+=P[oG+c*6+k]*a; be+=P[oB+c*6+k]*a; } F[id]=E[id]*g+be; }\n";
    /** de = df·gamma   u: B C n offG offGb ; 0 P, 1 df, 2 de, 3 act */
    static final String FILM_BWD_DE = HEAD + "layout(local_size_x=64) in;\n" +
        "layout(std430,binding=0) readonly buffer BP{float P[];};\nlayout(std430,binding=1) readonly buffer BD{float Df[];};\n" +
        "layout(std430,binding=2) writeonly buffer BE{float De[];};\nlayout(std430,binding=3) readonly buffer BA{float Ac[];};\n" +
        "void main(){ int B=u[0],C=u[1],n=u[2],oG=u[3],oGb=u[4]; int id=int(gl_GlobalInvocationID.y*gl_NumWorkGroups.x*64u+gl_GlobalInvocationID.x); if(id>=B*C*n) return;\n" +
        " int c=(id/n)%C, b=id/(n*C); float g=1.0+P[oGb+c]; for(int k=0;k<6;k++) g+=P[oG+c*6+k]*Ac[b*6+k]; De[id]=Df[id]*g; }\n";
    /** one workgroup per channel c: FiLM parameter grads   u: B C n offG offGb offB offBb ; 0 e, 1 df, 2 act, 3 G */
    static final String FILM_BWD_P = HEAD + "layout(local_size_x=64) in;\n" +
        "layout(std430,binding=0) readonly buffer BE{float E[];};\nlayout(std430,binding=1) readonly buffer BD{float Df[];};\n" +
        "layout(std430,binding=2) readonly buffer BA{float Ac[];};\nlayout(std430,binding=3) buffer BG{float G[];};\n" +
        "shared float sg[64]; shared float sb[64];\n" +
        "void main(){ int B=u[0],C=u[1],n=u[2],oG=u[3],oGb=u[4],oB=u[5],oBb=u[6]; int c=int(gl_WorkGroupID.y*gl_NumWorkGroups.x+gl_WorkGroupID.x); if(c>=C) return; int t=int(gl_LocalInvocationID.x);\n" +
        " float tg[6]; float tb[6]; for(int k=0;k<6;k++){tg[k]=0.0;tb[k]=0.0;} float tg0=0.0, tb0=0.0;\n" +
        " for(int b=0;b<B;b++){ float dg=0.0, db=0.0; int base=(b*C+c)*n; for(int p=t;p<n;p+=64){ float d=Df[base+p]; dg+=d*E[base+p]; db+=d; }\n" +
        "  sg[t]=dg; sb[t]=db; barrier(); for(int w=32;w>0;w>>=1){ if(t<w){ sg[t]+=sg[t+w]; sb[t]+=sb[t+w]; } barrier(); }\n" +
        "  if(t==0){ float G0=sg[0], B0=sb[0]; tg0+=G0; tb0+=B0; for(int k=0;k<6;k++){ float a=Ac[b*6+k]; tg[k]+=G0*a; tb[k]+=B0*a; } }\n" +
        "  barrier(); }\n" +
        " if(t==0){ G[oGb+c]+=tg0; G[oBb+c]+=tb0; for(int k=0;k<6;k++){ G[oG+c*6+k]+=tg[k]; G[oB+c*6+k]+=tb[k]; } } }\n";
    /** d = 2(out−y)/n   u: total n ; 0 out, 1 y, 2 d */
    static final String LOSS_GRAD = HEAD + "layout(local_size_x=64) in;\n" +
        "layout(std430,binding=0) readonly buffer BO{float O[];};\nlayout(std430,binding=1) readonly buffer BY{float Y[];};\nlayout(std430,binding=2) writeonly buffer BD{float D[];};\n" +
        "void main(){ int id=int(gl_GlobalInvocationID.y*gl_NumWorkGroups.x*64u+gl_GlobalInvocationID.x); if(id>=u[0]) return; D[id]=2.0*(O[id]-Y[id])/float(u[1]); }\n";
    /** one workgroup per sample: mean squared error   u: B n ; 0 out, 1 y, 2 loss(B) */
    static final String LOSS_SUM = HEAD + "layout(local_size_x=64) in;\n" +
        "layout(std430,binding=0) readonly buffer BO{float O[];};\nlayout(std430,binding=1) readonly buffer BY{float Y[];};\nlayout(std430,binding=2) writeonly buffer BL{float L[];};\n" +
        "shared float s[64];\n" +
        "void main(){ int n=u[1]; int b=int(gl_WorkGroupID.y*gl_NumWorkGroups.x+gl_WorkGroupID.x); if(b>=u[0]) return; int t=int(gl_LocalInvocationID.x); float a=0.0;\n" +
        " for(int p=t;p<n;p+=64){ float e=O[b*n+p]-Y[b*n+p]; a+=e*e; } s[t]=a; barrier();\n" +
        " for(int w=32;w>0;w>>=1){ if(t<w) s[t]+=s[t+w]; barrier(); } if(t==0) L[b]=s[0]/float(n); }\n";
    /** Adam   u: n ; f: lr, 1−β1^t, 1−β2^t, 1/B ; 0 P, 1 G, 2 M, 3 V */
    static final String ADAM = HEAD + "layout(local_size_x=64) in;\n" +
        "layout(std430,binding=0) buffer BP{float P[];};\nlayout(std430,binding=1) readonly buffer BG{float G[];};\n" +
        "layout(std430,binding=2) buffer BM{float M[];};\nlayout(std430,binding=3) buffer BV{float V[];};\n" +
        "void main(){ int id=int(gl_GlobalInvocationID.y*gl_NumWorkGroups.x*64u+gl_GlobalInvocationID.x); if(id>=u[0]) return; float g=G[id]*f[3];\n" +
        " float m=0.9*M[id]+0.1*g, v=0.999*V[id]+0.001*g*g; M[id]=m; V[id]=v;\n" +
        " P[id]-=f[0]*(m/f[1])/(sqrt(v/f[2])+1e-8); }\n";

    // ------------------------------------------------------------------ tiled kernels (shared memory)
    // Each workgroup handles an 8×8 tile of pixels. The input patch and the weights it needs are loaded
    // once into fast on-chip shared memory and reused by all 64 threads, instead of every thread re-reading
    // them from main memory. No early returns before barrier(): idle groups just skip their loads and stores.

    /** Forward: an 8×8 output tile × 8 output channels per workgroup (thread = pixel, 8 channels each).
     *  groups: B·ceil(co/8)·(Ho/8)².  u: B ci co st H off bOff Ho ; 0 P, 1 in, 2 out */
    static final String CONV_FWD_T = HEAD + "layout(local_size_x=64) in;\n" +
        "layout(std430,binding=0) readonly buffer BP{float P[];};\n" +
        "layout(std430,binding=1) readonly buffer BI{float X[];};\n" +
        "layout(std430,binding=2) writeonly buffer BO{float Y[];};\n" +
        "shared float sx[1296]; shared float sw[288];\n" +
        "void main(){ int B=u[0],ci=u[1],co=u[2],st=u[3],H=u[4],off=u[5],bOff=u[6],Ho=u[7];\n" +
        " int nt=Ho/8, cq=(co+7)/8; int g=" + WID + "; bool live=g<B*cq*nt*nt; int gg=live?g:0;\n" +
        " int tx=gg%nt, ty=(gg/nt)%nt, q=(gg/(nt*nt))%cq, b=gg/(nt*nt*cq); int o0=q*8, n=min(8,co-o0);\n" +
        " int t=int(gl_LocalInvocationID.x), lx=t%8, ly=t/8; int E=8*st+2, EE=E*E, iy0=ty*8*st-1, ix0=tx*8*st-1;\n" +
        " float s[8]; for(int j=0;j<8;j++) s[j]=(live&&j<n)?P[bOff+o0+j]:0.0;\n" +
        " for(int i0=0;i0<ci;i0+=4){ int ni=min(4,ci-i0);\n" +
        "  for(int k=t;k<4*EE;k+=64){ int c=k/EE, r=k%EE, iy=iy0+r/E, ix=ix0+r%E; float v=0.0;\n" +
        "   if(live&&c<ni&&iy>=0&&iy<H&&ix>=0&&ix<H) v=X[((b*ci+i0+c)*H+iy)*H+ix]; sx[k]=v; }\n" +
        "  for(int k=t;k<288;k+=64){ int j=k/36, r=k%36, c=r/9; float w=0.0; if(live&&j<n&&c<ni) w=P[off+((o0+j)*ci+i0+c)*9+r%9]; sw[k]=w; }\n" +
        "  barrier();\n" +
        "  for(int c=0;c<ni;c++){ int a=c*EE+(ly*st)*E+lx*st;\n" +
        "   float v0=sx[a],v1=sx[a+1],v2=sx[a+2],v3=sx[a+E],v4=sx[a+E+1],v5=sx[a+E+2],v6=sx[a+2*E],v7=sx[a+2*E+1],v8=sx[a+2*E+2];\n" +
        "   for(int j=0;j<8;j++){ int w=(j*4+c)*9; s[j]+=sw[w]*v0+sw[w+1]*v1+sw[w+2]*v2+sw[w+3]*v3+sw[w+4]*v4+sw[w+5]*v5+sw[w+6]*v6+sw[w+7]*v7+sw[w+8]*v8; } }\n" +
        "  barrier(); }\n" +
        " if(live){ int y=ty*8+ly, x=tx*8+lx; for(int j=0;j<8;j++) if(j<n) Y[((b*co+o0+j)*Ho+y)*Ho+x]=f[0]>0.5?max(s[j],0.0):s[j]; } }\n";

    /** Data gradient: an 8×8 tile of din × 8 input channels per workgroup.
     *  groups: B·ceil(ci/8)·(H/8)².  u: B ci co st H off Ho ; 0 P, 1 dout, 2 din */
    static final String CONV_BWD_DATA_T = HEAD + "layout(local_size_x=64) in;\n" +
        "layout(std430,binding=0) readonly buffer BP{float P[];};\n" +
        "layout(std430,binding=1) readonly buffer BD{float D[];};\n" +
        "layout(std430,binding=2) writeonly buffer BO{float O[];};\n" +
        "layout(std430,binding=3) readonly buffer BM{float Am[];};\n" +
        "shared float sd[400]; shared float sw[288];\n" +
        "void main(){ int B=u[0],ci=u[1],co=u[2],st=u[3],H=u[4],off=u[5],Ho=u[6];\n" +
        " int nt=H/8, iq=(ci+7)/8; int g=" + WID + "; bool live=g<B*iq*nt*nt; int gg=live?g:0;\n" +
        " int tx=gg%nt, ty=(gg/nt)%nt, q=(gg/(nt*nt))%iq, b=gg/(nt*nt*iq); int i0=q*8, ni=min(8,ci-i0);\n" +
        " int t=int(gl_LocalInvocationID.x), lx=t%8, ly=t/8; int E=st==1?10:6, EE=E*E, ry0=st==1?ty*8-1:ty*4-1, rx0=st==1?tx*8-1:tx*4-1;\n" +
        " float s[8]; for(int j=0;j<8;j++) s[j]=0.0;\n" +
        " for(int o0=0;o0<co;o0+=4){ int no=min(4,co-o0);\n" +
        "  for(int k=t;k<4*EE;k+=64){ int c=k/EE, r=k%EE, dy=ry0+r/E, dx=rx0+r%E; float v=0.0;\n" +
        "   if(live&&c<no&&dy>=0&&dy<Ho&&dx>=0&&dx<Ho) v=D[((b*co+o0+c)*Ho+dy)*Ho+dx]; sd[k]=v; }\n" +
        "  for(int k=t;k<288;k+=64){ int j=k/36, r=k%36, c=r/9; float w=0.0; if(live&&j<ni&&c<no) w=P[off+((o0+c)*ci+i0+j)*9+r%9]; sw[k]=w; }\n" +
        "  barrier();\n" +
        "  for(int c=0;c<no;c++) for(int ky=0;ky<3;ky++) for(int kx=0;kx<3;kx++){ float dv;\n" +
        "   if(st==1) dv=sd[c*EE+(ly+2-ky)*E+(lx+2-kx)];\n" +
        "   else { int ay=ly+1-ky, ax=lx+1-kx; if(ay<0||ax<0||(ay&1)!=0||(ax&1)!=0) continue; dv=sd[c*EE+(ay/2+1)*E+(ax/2+1)]; }\n" +
        "   int w=c*9+ky*3+kx; for(int j=0;j<8;j++) s[j]+=sw[j*36+w]*dv; }\n" +
        "  barrier(); }\n" +
        " if(live){ int y=ty*8+ly, x=tx*8+lx; for(int j=0;j<8;j++) if(j<ni){ int oi=((b*ci+i0+j)*H+y)*H+x; O[oi]=(f[0]>0.5&&Am[oi]<=0.0)?0.0:s[j]; } } }\n";

    /** Weight gradient, stage 1: a workgroup owns 8 output × 4 input channels and a run of (sample, 8×8 tile) pairs;
     *  thread = (o, i, half of the tile's pixels) and sums all 9 taps (+ bias). Writes 32×10 partial sums.
     *  groups: ceil(co/8)·ceil(ci/4)·chunks.  u: B ci co st H chunks - Ho ; 0 dout, 1 in, 2 partial */
    static final String CONV_BWD_W_T = HEAD + "layout(local_size_x=64) in;\n" +
        "layout(std430,binding=0) readonly buffer BD{float D[];};\n" +
        "layout(std430,binding=1) readonly buffer BI{float X[];};\n" +
        "layout(std430,binding=2) writeonly buffer BQ{float Q[];};\n" +
        "shared float sd[512]; shared float sx[1296]; shared float red[320];\n" +
        "void main(){ int B=u[0],ci=u[1],co=u[2],st=u[3],H=u[4],chunks=u[5],Ho=u[7];\n" +
        " int nt=Ho/8, T=B*nt*nt, oq=(co+7)/8, iq=(ci+3)/4, per=(T+chunks-1)/chunks;\n" +
        " int g=" + WID + "; bool live=g<oq*iq*chunks; int gg=live?g:0;\n" +
        " int ch=gg%chunks, rr=gg/chunks, o0=(rr/iq)*8, i0=(rr%iq)*4, no=min(8,co-o0), ni=min(4,ci-i0);\n" +
        " int t=int(gl_LocalInvocationID.x), cb=t%32, j=cb/4, c=cb%4, half_=t/32; int E=8*st+2, EE=E*E;\n" +
        " float s[10]; for(int k=0;k<10;k++) s[k]=0.0;\n" +
        " int p0=ch*per, p1=min(T,p0+per);\n" +
        " for(int tt=p0;tt<p1;tt++){ int tx=tt%nt, ty=(tt/nt)%nt, b=tt/(nt*nt), iy0=ty*8*st-1, ix0=tx*8*st-1;\n" +
        "  for(int k=t;k<512;k+=64){ int jj=k/64, pp=k%64; float v=0.0; if(live&&jj<no) v=D[((b*co+o0+jj)*Ho+ty*8+pp/8)*Ho+tx*8+pp%8]; sd[k]=v; }\n" +
        "  for(int k=t;k<4*EE;k+=64){ int cc=k/EE, r=k%EE, iy=iy0+r/E, ix=ix0+r%E; float v=0.0;\n" +
        "   if(live&&cc<ni&&iy>=0&&iy<H&&ix>=0&&ix<H) v=X[((b*ci+i0+cc)*H+iy)*H+ix]; sx[k]=v; }\n" +
        "  barrier();\n" +
        "  for(int q=half_*32;q<half_*32+32;q++){ float d=sd[j*64+q]; int a=c*EE+((q/8)*st)*E+(q%8)*st;\n" +
        "   s[0]+=d*sx[a]; s[1]+=d*sx[a+1]; s[2]+=d*sx[a+2]; s[3]+=d*sx[a+E]; s[4]+=d*sx[a+E+1]; s[5]+=d*sx[a+E+2];\n" +
        "   s[6]+=d*sx[a+2*E]; s[7]+=d*sx[a+2*E+1]; s[8]+=d*sx[a+2*E+2]; s[9]+=d; }\n" +
        "  barrier(); }\n" +
        " if(half_==1) for(int k=0;k<10;k++) red[cb*10+k]=s[k];\n" +
        " barrier();\n" +
        " if(half_==0&&live) for(int k=0;k<10;k++) Q[(g*32+cb)*10+k]=s[k]+red[cb*10+k]; }\n";

    /** Weight gradient, stage 2 for CONV_BWD_W_T.   u: co ci chunks off bOff ; 0 partial, 1 G */
    static final String CONV_BWD_W_T_REDUCE = HEAD + "layout(local_size_x=64) in;\n" +
        "layout(std430,binding=0) readonly buffer BQ{float Q[];};\n" +
        "layout(std430,binding=1) buffer BG{float G[];};\n" +
        "void main(){ int co=u[0],ci=u[1],chunks=u[2],off=u[3],bOff=u[4]; int id=" + GID + "; if(id>=co*ci*10) return;\n" +
        " int k=id%10, oi=id/10, o=oi/ci, i=oi%ci; if(k==9 && i!=0) return;\n" +
        " int iq=(ci+3)/4, rr=(o/8)*iq+i/4, cb=(o%8)*4+i%4;\n" +
        " float s=0.0; for(int c=0;c<chunks;c++) s+=Q[((rr*chunks+c)*32+cb)*10+k];\n" +
        " if(k==9) G[bOff+o]+=s; else G[off+oi*9+k]+=s; }\n";

    // ------------------------------------------------------------------ texture-read kernels
    // Same maths as the simple kernels, but every read-only input is fetched through a buffer texture
    // (texelFetch). Phone GPUs (Adreno, Mali) serve texture reads from a dedicated cache, while plain
    // storage-buffer reads often skip it. Needs OpenGL ES 3.2 (or desktop GL with ES 3.2 compatibility).
    static final String HEADT = "#version 320 es\nprecision highp float;\nprecision highp int;\nprecision highp samplerBuffer;\nuniform int u[8];\nuniform float f[4];\n";

    /** textures 0 P, 1 in ; storage 0 out.   u: B ci co st H off bOff Ho */
    static final String CONV_FWD_X = HEADT + "layout(local_size_x=64) in;\n" +
        "layout(binding=0) uniform highp samplerBuffer TP;\nlayout(binding=1) uniform highp samplerBuffer TX;\n" +
        "layout(std430,binding=0) writeonly buffer BO{float Y[];};\n" +
        "void main(){ int B=u[0],ci=u[1],co=u[2],st=u[3],H=u[4],off=u[5],bOff=u[6],Ho=u[7]; int cq=(co+3)/4;\n" +
        " int id=" + GID + "; if(id>=B*cq*Ho*Ho) return;\n" +
        " int x=id%Ho, y=(id/Ho)%Ho, q=(id/(Ho*Ho))%cq, b=id/(Ho*Ho*cq); int o0=q*4;\n" +
        " int n=min(4,co-o0); vec4 s=vec4(0.0);\n" +
        " for(int j=0;j<4;j++) if(j<n) s[j]=texelFetch(TP,bOff+o0+j).x;\n" +
        " int ws=ci*9;\n" +
        " for(int i=0;i<ci;i++){ int ib=(b*ci+i)*H*H;\n" +
        "  for(int ky=0;ky<3;ky++){ int iy=y*st+ky-1; if(iy<0||iy>=H) continue;\n" +
        "   for(int kx=0;kx<3;kx++){ int ix=x*st+kx-1; if(ix<0||ix>=H) continue; float v=texelFetch(TX,ib+iy*H+ix).x; int t=off+o0*ws+i*9+ky*3+kx;\n" +
        "    s+=v*vec4(texelFetch(TP,t).x, n>1?texelFetch(TP,t+ws).x:0.0, n>2?texelFetch(TP,t+2*ws).x:0.0, n>3?texelFetch(TP,t+3*ws).x:0.0); } } }\n" +
        " for(int j=0;j<4;j++) if(j<n) Y[((b*co+o0+j)*Ho+y)*Ho+x]=f[0]>0.5?max(s[j],0.0):s[j]; }\n";

    /** textures 0 P, 1 dout ; storage 0 din.   u: B ci co st H off Ho */
    static final String CONV_BWD_DATA_X = HEADT + "layout(local_size_x=64) in;\n" +
        "layout(binding=0) uniform highp samplerBuffer TP;\nlayout(binding=1) uniform highp samplerBuffer TD;\n" +
        "layout(std430,binding=0) writeonly buffer BO{float O[];};\n" +
        "layout(std430,binding=1) readonly buffer BM{float Am[];};\n" +
        "void main(){ int B=u[0],ci=u[1],co=u[2],st=u[3],H=u[4],off=u[5],Ho=u[6]; int cq=(ci+3)/4;\n" +
        " int id=" + GID + "; if(id>=B*cq*H*H) return;\n" +
        " int x=id%H, y=(id/H)%H, q=(id/(H*H))%cq, b=id/(H*H*cq); int i0=q*4; int n=min(4,ci-i0); vec4 s=vec4(0.0);\n" +
        " for(int ky=0;ky<3;ky++){ int ty=y+1-ky; if(ty<0) continue; if(st==2){ if((ty&1)!=0) continue; ty>>=1; } if(ty>=Ho) continue;\n" +
        "  for(int kx=0;kx<3;kx++){ int tx=x+1-kx; if(tx<0) continue; if(st==2){ if((tx&1)!=0) continue; tx>>=1; } if(tx>=Ho) continue;\n" +
        "   int t=ky*3+kx;\n" +
        "   for(int o=0;o<co;o++){ float d=texelFetch(TD,((b*co+o)*Ho+ty)*Ho+tx).x; int wb=off+(o*ci+i0)*9+t;\n" +
        "    s+=d*vec4(texelFetch(TP,wb).x, n>1?texelFetch(TP,wb+9).x:0.0, n>2?texelFetch(TP,wb+18).x:0.0, n>3?texelFetch(TP,wb+27).x:0.0); } } }\n" +
        " for(int j=0;j<4;j++) if(j<n){ int oi=((b*ci+i0+j)*H+y)*H+x; O[oi]=(f[0]>0.5&&Am[oi]<=0.0)?0.0:s[j]; } }\n";

    /** Weight grads stage 1, texture reads.  textures 0 dout, 1 in ; storage 0 partial.  u: B ci co st H chunks per Ho */
    static final String CONV_BWD_W_PART_X = HEADT + "layout(local_size_x=64) in;\n" +
        "layout(binding=0) uniform highp samplerBuffer TD;\nlayout(binding=1) uniform highp samplerBuffer TX;\n" +
        "layout(std430,binding=0) writeonly buffer BQ{float Q[];};\n" +
        "shared float acc[64*10];\n" +
        "void main(){ int B=u[0],ci=u[1],co=u[2],st=u[3],H=u[4],chunks=u[5],per=u[6],Ho=u[7];\n" +
        " int grp=" + WID + "; bool live=grp<co*ci*chunks; int gg=live?grp:0; int ch=gg%chunks, oi=gg/chunks, o=oi/ci, i=oi%ci, t=int(gl_LocalInvocationID.x);\n" +
        " float s[10]; for(int k=0;k<10;k++) s[k]=0.0;\n" +
        " int N=B*Ho*Ho, p0=ch*per, p1=live?min(N,p0+per):p0;\n" +
        " for(int p=p0+t;p<p1;p+=64){ int x=p%Ho, y=(p/Ho)%Ho, b=p/(Ho*Ho); float d=texelFetch(TD,((b*co+o)*Ho+y)*Ho+x).x; s[9]+=d;\n" +
        "  int ib=(b*ci+i)*H*H;\n" +
        "  for(int ky=0;ky<3;ky++){ int iy=y*st+ky-1; if(iy<0||iy>=H) continue;\n" +
        "   for(int kx=0;kx<3;kx++){ int ix=x*st+kx-1; if(ix<0||ix>=H) continue; s[ky*3+kx]+=d*texelFetch(TX,ib+iy*H+ix).x; } } }\n" +
        " for(int k=0;k<10;k++) acc[t*10+k]=s[k];\n" +
        " barrier();\n" +
        " for(int w=32;w>0;w>>=1){ if(t<w) for(int k=0;k<10;k++) acc[t*10+k]+=acc[(t+w)*10+k]; barrier(); }\n" +
        " if(t==0&&live) for(int k=0;k<10;k++) Q[grp*10+k]=acc[k]; }\n";
}
