package org.minibrain.egorecorder;

/** Minimal GPU compute interface: storage buffers of floats and compute programs. One thread owns it. */
interface GpuApi {
    int buffer(int floats);
    void write(int buf, float[] data, int count);
    void read(int buf, float[] dst, int count);
    void copy(int src, int dst, int count);
    int program(String source);
    /** Largest workgroup count per dimension that every GLES 3.1 GPU accepts; bigger element-wise dispatches are split over y. */
    int MAX_GROUPS = 65535;
    /** binds buffers to bindings 0.., sets uniforms u[8] and f[4], dispatches groupsX workgroups (split over y if needed), then a barrier */
    void run(int prog, int[] buffers, int[] u, float[] f, int groupsX);
    /** like run, but the buffers in tex are bound as buffer textures (units 0..) for texelFetch, the others as storage buffers 0.. */
    void runT(int prog, int[] storage, int[] tex, int[] u, float[] f, int groupsX);
    void finish();
    /** send queued work to the GPU now without waiting for it (so it runs while the processor does something else) */
    default void flush() { }
    void release();
    String renderer();
}
