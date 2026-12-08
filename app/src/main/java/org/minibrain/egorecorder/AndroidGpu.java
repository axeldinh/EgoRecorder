package org.minibrain.egorecorder;

import android.opengl.EGL14;
import android.opengl.EGLConfig;
import android.opengl.EGLContext;
import android.opengl.EGLDisplay;
import android.opengl.EGLExt;
import android.opengl.EGLSurface;
import android.opengl.GLES30;
import android.opengl.GLES31;
import android.opengl.GLES32;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.util.ArrayList;
import java.util.List;

/** GpuApi on the phone's GPU through OpenGL ES 3.1 compute shaders. Create, use and release it on one thread. */
final class AndroidGpu implements GpuApi {
    private final EGLDisplay dpy; private final EGLContext ctx; private final EGLSurface surf;
    private final List<int[]> uLocs = new ArrayList<>(), fLocs = new ArrayList<>(); private final List<Integer> progs = new ArrayList<>();
    private final List<Integer> bufs = new ArrayList<>(), sizes = new ArrayList<>();
    private FloatBuffer staging = ByteBuffer.allocateDirect(4 << 20).order(ByteOrder.nativeOrder()).asFloatBuffer();
    private final String renderer;

    AndroidGpu() {
        dpy = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY);
        int[] ver = new int[2];
        if (!EGL14.eglInitialize(dpy, ver, 0, ver, 1)) throw new IllegalStateException("EGL init failed");
        int[] attr = {EGL14.EGL_RENDERABLE_TYPE, EGLExt.EGL_OPENGL_ES3_BIT_KHR, EGL14.EGL_SURFACE_TYPE, EGL14.EGL_PBUFFER_BIT, EGL14.EGL_NONE};
        EGLConfig[] cfg = new EGLConfig[1]; int[] num = new int[1];
        if (!EGL14.eglChooseConfig(dpy, attr, 0, cfg, 0, 1, num, 0) || num[0] == 0) throw new IllegalStateException("no ES3 config");
        ctx = EGL14.eglCreateContext(dpy, cfg[0], EGL14.EGL_NO_CONTEXT, new int[]{EGL14.EGL_CONTEXT_CLIENT_VERSION, 3, EGL14.EGL_NONE}, 0);
        if (ctx == null || ctx == EGL14.EGL_NO_CONTEXT) throw new IllegalStateException("no ES3 context");
        surf = EGL14.eglCreatePbufferSurface(dpy, cfg[0], new int[]{EGL14.EGL_WIDTH, 1, EGL14.EGL_HEIGHT, 1, EGL14.EGL_NONE}, 0);
        if (!EGL14.eglMakeCurrent(dpy, surf, surf, ctx)) throw new IllegalStateException("eglMakeCurrent failed");
        String v = GLES31.glGetString(GLES31.GL_VERSION);
        if (v == null || !(v.contains("ES 3.1") || v.contains("ES 3.2"))) { release(); throw new IllegalStateException("needs OpenGL ES 3.1, got " + v); }
        renderer = GLES31.glGetString(GLES31.GL_RENDERER);
    }

    public String renderer() { return renderer; }

    public int buffer(int floats) {
        int[] id = new int[1]; GLES31.glGenBuffers(1, id, 0);
        GLES31.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, id[0]);
        GLES31.glBufferData(GLES31.GL_SHADER_STORAGE_BUFFER, Math.max(4, floats * 4), null, GLES31.GL_DYNAMIC_COPY);
        // zero-initialise
        ensure(floats); staging.clear(); for (int k = 0; k < floats; k++) staging.put(0f); staging.flip();
        if (floats > 0) GLES31.glBufferSubData(GLES31.GL_SHADER_STORAGE_BUFFER, 0, floats * 4, staging);
        bufs.add(id[0]); sizes.add(floats); return bufs.size() - 1;
    }
    private void ensure(int floats) { if (staging.capacity() < floats) staging = ByteBuffer.allocateDirect(floats * 4).order(ByteOrder.nativeOrder()).asFloatBuffer(); }

    public void write(int b, float[] d, int n) {
        ensure(n); staging.clear(); staging.put(d, 0, n); staging.flip();
        GLES31.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, bufs.get(b));
        GLES31.glBufferSubData(GLES31.GL_SHADER_STORAGE_BUFFER, 0, n * 4, staging);
    }

    public void read(int b, float[] d, int n) {
        GLES31.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, bufs.get(b));
        ByteBuffer m = (ByteBuffer) GLES31.glMapBufferRange(GLES31.GL_SHADER_STORAGE_BUFFER, 0, n * 4, GLES31.GL_MAP_READ_BIT);
        if (m == null) throw new IllegalStateException("map failed: " + GLES31.glGetError());
        m.order(ByteOrder.nativeOrder()).asFloatBuffer().get(d, 0, n);
        GLES31.glUnmapBuffer(GLES31.GL_SHADER_STORAGE_BUFFER);
    }

    public void copy(int s, int d, int n) {
        GLES31.glBindBuffer(GLES31.GL_COPY_READ_BUFFER, bufs.get(s)); GLES31.glBindBuffer(GLES31.GL_COPY_WRITE_BUFFER, bufs.get(d));
        GLES31.glCopyBufferSubData(GLES31.GL_COPY_READ_BUFFER, GLES31.GL_COPY_WRITE_BUFFER, 0, 0, n * 4);
        GLES31.glMemoryBarrier(GLES31.GL_ALL_BARRIER_BITS);
    }

    public int program(String src) {
        int sh = GLES31.glCreateShader(GLES31.GL_COMPUTE_SHADER);
        GLES31.glShaderSource(sh, src); GLES31.glCompileShader(sh);
        int[] ok = new int[1]; GLES31.glGetShaderiv(sh, GLES31.GL_COMPILE_STATUS, ok, 0);
        if (ok[0] == 0) { String log = GLES31.glGetShaderInfoLog(sh); GLES31.glDeleteShader(sh); throw new IllegalStateException("shader: " + log); }
        int p = GLES31.glCreateProgram(); GLES31.glAttachShader(p, sh); GLES31.glLinkProgram(p);
        GLES31.glGetProgramiv(p, GLES31.GL_LINK_STATUS, ok, 0);
        if (ok[0] == 0) throw new IllegalStateException("link: " + GLES31.glGetProgramInfoLog(p));
        GLES31.glDeleteShader(sh);
        int[] ul = new int[8], fl = new int[4];
        for (int k = 0; k < 8; k++) ul[k] = GLES31.glGetUniformLocation(p, "u[" + k + "]");   // -1 for elements the driver dropped
        for (int k = 0; k < 4; k++) fl[k] = GLES31.glGetUniformLocation(p, "f[" + k + "]");
        progs.add(p); uLocs.add(ul); fLocs.add(fl); return progs.size() - 1;
    }

    public void run(int prog, int[] b, int[] u, float[] f, int groups) {
        GLES31.glUseProgram(progs.get(prog));
        int[] ul = uLocs.get(prog), fl = fLocs.get(prog);
        for (int k = 0; k < 8; k++) if (ul[k] >= 0) GLES31.glUniform1i(ul[k], k < u.length ? u[k] : 0);
        for (int k = 0; k < 4; k++) if (fl[k] >= 0) GLES31.glUniform1f(fl[k], f != null && k < f.length ? f[k] : 0f);
        for (int k = 0; k < b.length; k++) GLES31.glBindBufferBase(GLES31.GL_SHADER_STORAGE_BUFFER, k, bufs.get(b[k]));
        int gx = Math.min(groups, MAX_GROUPS), gy = (groups + MAX_GROUPS - 1) / MAX_GROUPS;
        GLES31.glDispatchCompute(gx, Math.max(1, gy), 1);
        GLES31.glMemoryBarrier(GLES31.GL_ALL_BARRIER_BITS);
    }

    private final java.util.Map<Integer, Integer> texOf = new java.util.HashMap<>();
    /** buffer texture (R32F) viewing storage buffer b, created on first use */
    private int tex(int b) {
        Integer t = texOf.get(b); if (t != null) return t;
        int[] id = new int[1]; GLES31.glGenTextures(1, id, 0);
        GLES31.glBindTexture(GLES32.GL_TEXTURE_BUFFER, id[0]);
        GLES32.glTexBuffer(GLES32.GL_TEXTURE_BUFFER, GLES30.GL_R32F, bufs.get(b));
        texOf.put(b, id[0]); return id[0];
    }

    public void runT(int prog, int[] b, int[] t, int[] u, float[] f, int groups) {
        int[] ids = new int[t.length]; for (int k = 0; k < t.length; k++) ids[k] = tex(t[k]);   // create first: creating binds to the active unit
        for (int k = 0; k < t.length; k++) { GLES31.glActiveTexture(GLES31.GL_TEXTURE0 + k); GLES31.glBindTexture(GLES32.GL_TEXTURE_BUFFER, ids[k]); }
        run(prog, b, u, f, groups);
    }

    public void finish() { GLES31.glFinish(); }
    @Override public void flush() { GLES31.glFlush(); }

    public void release() {
        try {
            for (int p : progs) GLES31.glDeleteProgram(p);
            int[] ids = new int[bufs.size()]; for (int k = 0; k < ids.length; k++) ids[k] = bufs.get(k);
            if (ids.length > 0) GLES31.glDeleteBuffers(ids.length, ids, 0);
            for (int t : texOf.values()) GLES31.glDeleteTextures(1, new int[]{t}, 0);
        } catch (Throwable ignored) { }
        EGL14.eglMakeCurrent(dpy, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT);
        if (surf != null) EGL14.eglDestroySurface(dpy, surf);
        if (ctx != null) EGL14.eglDestroyContext(dpy, ctx);
        EGL14.eglTerminate(dpy);
    }
}
