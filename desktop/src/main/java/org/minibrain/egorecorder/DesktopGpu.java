package org.minibrain.egorecorder;

import org.lwjgl.glfw.GLFW;
import org.lwjgl.opengl.GL;
import org.lwjgl.opengl.GL43C;
import org.lwjgl.system.MemoryUtil;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.util.ArrayList;
import java.util.List;

/**
 * GpuApi on a PC graphics card through desktop OpenGL 4.3+ compute shaders (LWJGL). Runs the very same
 * shaders as the phone ("#version 310 es" is accepted by desktop drivers with ES 3.1 compatibility).
 * A hidden 1×1 window, created once on the main thread, provides the context; the trainer thread makes it current.
 * Not available on macOS (Apple stopped OpenGL at 4.1, which has no compute shaders).
 */
final class DesktopGpu implements GpuApi {
    private static long window = 0; private static String initError = null;

    /** Call once from main() before the window toolkit starts. Never throws. */
    static void init() {
        if (System.getProperty("os.name", "").toLowerCase().contains("mac")) { initError = "macOS has no OpenGL compute shaders"; return; }
        try {
            if (!GLFW.glfwInit()) { initError = "GLFW init failed"; return; }
            GLFW.glfwDefaultWindowHints();
            GLFW.glfwWindowHint(GLFW.GLFW_VISIBLE, GLFW.GLFW_FALSE);
            GLFW.glfwWindowHint(GLFW.GLFW_CONTEXT_VERSION_MAJOR, 4);
            GLFW.glfwWindowHint(GLFW.GLFW_CONTEXT_VERSION_MINOR, 3);
            GLFW.glfwWindowHint(GLFW.GLFW_OPENGL_PROFILE, GLFW.GLFW_OPENGL_CORE_PROFILE);
            window = GLFW.glfwCreateWindow(1, 1, "minibrain-gpu", MemoryUtil.NULL, MemoryUtil.NULL);
            if (window == 0) initError = "no OpenGL 4.3 context";
        } catch (Throwable t) { initError = t.getClass().getSimpleName() + ": " + t.getMessage(); window = 0; }
    }
    static boolean available() { return window != 0; }
    static String why() { return initError; }

    private final List<int[]> uLocs = new ArrayList<>(), fLocs = new ArrayList<>(); private final List<Integer> progs = new ArrayList<>();
    private final List<Integer> bufs = new ArrayList<>();
    private FloatBuffer staging = ByteBuffer.allocateDirect(4 << 20).order(ByteOrder.nativeOrder()).asFloatBuffer();
    private final String renderer;

    DesktopGpu() {
        if (window == 0) throw new IllegalStateException(initError == null ? "GPU not initialised" : initError);
        GLFW.glfwMakeContextCurrent(window);
        GL.createCapabilities();
        String v = GL43C.glGetString(GL43C.GL_VERSION);
        renderer = GL43C.glGetString(GL43C.GL_RENDERER);
        int major = GL43C.glGetInteger(GL43C.GL_MAJOR_VERSION), minor = GL43C.glGetInteger(GL43C.GL_MINOR_VERSION);
        if (major < 4 || (major == 4 && minor < 3)) { GLFW.glfwMakeContextCurrent(MemoryUtil.NULL); throw new IllegalStateException("needs OpenGL 4.3, got " + v); }
    }

    public String renderer() { return renderer; }

    private void ensure(int floats) { if (staging.capacity() < floats) staging = ByteBuffer.allocateDirect(floats * 4).order(ByteOrder.nativeOrder()).asFloatBuffer(); }

    public int buffer(int floats) {
        int id = GL43C.glGenBuffers();
        GL43C.glBindBuffer(GL43C.GL_SHADER_STORAGE_BUFFER, id);
        GL43C.glBufferData(GL43C.GL_SHADER_STORAGE_BUFFER, (long) Math.max(4, floats * 4), GL43C.GL_DYNAMIC_COPY);
        ensure(floats); staging.clear(); for (int k = 0; k < floats; k++) staging.put(0f); staging.flip();
        if (floats > 0) GL43C.glBufferSubData(GL43C.GL_SHADER_STORAGE_BUFFER, 0, staging);
        bufs.add(id); return bufs.size() - 1;
    }

    public void write(int b, float[] d, int n) {
        ensure(n); staging.clear(); staging.put(d, 0, n); staging.flip();
        GL43C.glBindBuffer(GL43C.GL_SHADER_STORAGE_BUFFER, bufs.get(b));
        GL43C.glBufferSubData(GL43C.GL_SHADER_STORAGE_BUFFER, 0, staging);
    }

    public void read(int b, float[] d, int n) {
        ensure(n); staging.clear(); staging.limit(n);
        GL43C.glBindBuffer(GL43C.GL_SHADER_STORAGE_BUFFER, bufs.get(b));
        GL43C.glGetBufferSubData(GL43C.GL_SHADER_STORAGE_BUFFER, 0, staging);
        staging.get(d, 0, n);
    }

    public void copy(int s, int d, int n) {
        GL43C.glBindBuffer(GL43C.GL_COPY_READ_BUFFER, bufs.get(s)); GL43C.glBindBuffer(GL43C.GL_COPY_WRITE_BUFFER, bufs.get(d));
        GL43C.glCopyBufferSubData(GL43C.GL_COPY_READ_BUFFER, GL43C.GL_COPY_WRITE_BUFFER, 0, 0, (long) n * 4);
        GL43C.glMemoryBarrier(GL43C.GL_ALL_BARRIER_BITS);
    }

    public int program(String src) {
        int sh = GL43C.glCreateShader(GL43C.GL_COMPUTE_SHADER);
        GL43C.glShaderSource(sh, src); GL43C.glCompileShader(sh);
        if (GL43C.glGetShaderi(sh, GL43C.GL_COMPILE_STATUS) == 0) { String log = GL43C.glGetShaderInfoLog(sh); GL43C.glDeleteShader(sh); throw new IllegalStateException("shader: " + log); }
        int p = GL43C.glCreateProgram(); GL43C.glAttachShader(p, sh); GL43C.glLinkProgram(p);
        if (GL43C.glGetProgrami(p, GL43C.GL_LINK_STATUS) == 0) throw new IllegalStateException("link: " + GL43C.glGetProgramInfoLog(p));
        GL43C.glDeleteShader(sh);
        int[] ul = new int[8], fl = new int[4];
        for (int k = 0; k < 8; k++) ul[k] = GL43C.glGetUniformLocation(p, "u[" + k + "]");
        for (int k = 0; k < 4; k++) fl[k] = GL43C.glGetUniformLocation(p, "f[" + k + "]");
        progs.add(p); uLocs.add(ul); fLocs.add(fl); return progs.size() - 1;
    }

    public void run(int prog, int[] b, int[] u, float[] f, int groups) {
        GL43C.glUseProgram(progs.get(prog));
        int[] ul = uLocs.get(prog), fl = fLocs.get(prog);
        for (int k = 0; k < 8; k++) if (ul[k] >= 0) GL43C.glUniform1i(ul[k], k < u.length ? u[k] : 0);
        for (int k = 0; k < 4; k++) if (fl[k] >= 0) GL43C.glUniform1f(fl[k], f != null && k < f.length ? f[k] : 0f);
        for (int k = 0; k < b.length; k++) GL43C.glBindBufferBase(GL43C.GL_SHADER_STORAGE_BUFFER, k, bufs.get(b[k]));
        int gx = Math.min(groups, MAX_GROUPS), gy = (groups + MAX_GROUPS - 1) / MAX_GROUPS;
        GL43C.glDispatchCompute(gx, Math.max(1, gy), 1);
        GL43C.glMemoryBarrier(GL43C.GL_ALL_BARRIER_BITS);
    }

    private final java.util.Map<Integer, Integer> texOf = new java.util.HashMap<>();
    private int tex(int b) {
        Integer t = texOf.get(b); if (t != null) return t;
        int id = GL43C.glGenTextures(); GL43C.glBindTexture(GL43C.GL_TEXTURE_BUFFER, id);
        GL43C.glTexBuffer(GL43C.GL_TEXTURE_BUFFER, GL43C.GL_R32F, bufs.get(b));
        texOf.put(b, id); return id;
    }
    public void runT(int prog, int[] b, int[] t, int[] u, float[] f, int groups) {
        int[] ids = new int[t.length]; for (int k = 0; k < t.length; k++) ids[k] = tex(t[k]);   // create first: creating binds to the active unit
        for (int k = 0; k < t.length; k++) { GL43C.glActiveTexture(GL43C.GL_TEXTURE0 + k); GL43C.glBindTexture(GL43C.GL_TEXTURE_BUFFER, ids[k]); }
        run(prog, b, u, f, groups);
    }

    public void finish() { GL43C.glFinish(); }
    @Override public void flush() { GL43C.glFlush(); }

    public void release() {
        try {
            for (int p : progs) GL43C.glDeleteProgram(p);
            for (int id : bufs) GL43C.glDeleteBuffers(id);
            for (int t : texOf.values()) GL43C.glDeleteTextures(t);
            texOf.clear();
            GL43C.glFinish();
        } catch (Throwable ignored) { }
        progs.clear(); bufs.clear();
        GLFW.glfwMakeContextCurrent(MemoryUtil.NULL);
    }
}
