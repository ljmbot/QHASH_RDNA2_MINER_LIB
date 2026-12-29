#!/usr/bin/env python3
"""Kernel-only throughput for the PATCHED qhash_rdna2_v2.cl
(full 256-bit uint8 target filter, out cap 1023). Pure OpenCL,
no pool / CPU verify: launch back-to-back, time N nonces.
Usage: python3 kernel_bench.py [kernel.cl] [--batch N] [--seconds S] [--compact]
"""
import argparse, ctypes, math, struct, sys, time
import numpy as np

cl = ctypes.CDLL("libOpenCL.so.1")
cl_int = ctypes.c_int32; cl_uint = ctypes.c_uint32; cl_ulong = ctypes.c_uint64
cl_size_t = ctypes.c_size_t; cl_platform_id = ctypes.c_void_p; cl_device_id = ctypes.c_void_p
cl_context = ctypes.c_void_p; cl_command_queue = ctypes.c_void_p
cl_program = ctypes.c_void_p; cl_kernel = ctypes.c_void_p; cl_mem = ctypes.c_void_p
CL_SUCCESS = 0; CL_MEM_READ_ONLY = 0x2; CL_MEM_READ_WRITE = 0x1
CL_PROGRAM_BUILD_LOG = 0x13; CL_TRUE = 1

def check(err, what):
    if err != CL_SUCCESS:
        raise RuntimeError(f"{what}: error {err}")

IV = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19]
SHA256_K = [0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1,
            0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
            0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
            0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
            0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
            0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
            0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
            0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
            0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
            0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
            0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2]
def _primes(n):
    p, c = [], 2
    while len(p) < n:
        if all(c % q for q in p): p.append(c)
        c += 1
    return p
def _icbrt_frac(p):
    x = p << 96; lo, hi = 0, 1 << 48
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if mid ** 3 <= x: lo = mid
        else: hi = mid - 1
    return lo & 0xFFFFFFFF
K = [_icbrt_frac(p) for p in _primes(64)]
def midstate(block):
    r = lambda x, n: ((x >> n) | (x << (32 - n))) & 0xFFFFFFFF
    w = list(struct.unpack(">16I", block))
    for i in range(16, 64):
        w.append((w[i - 16] + (r(w[i - 15], 7) ^ r(w[i - 15], 18) ^ (w[i - 15] >> 3)) + w[i - 7]
                  + (r(w[i - 2], 17) ^ r(w[i - 2], 19) ^ (w[i - 2] >> 10))) & 0xFFFFFFFF)
    a, b, c, d, e, f, g, h = IV
    for i in range(64):
        t1 = (h + (r(e, 6) ^ r(e, 11) ^ r(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + w[i]) & 0xFFFFFFFF
        t2 = ((r(a, 2) ^ r(a, 13) ^ r(a, 22)) + ((r(a, 2) ^ 0) + ((a & b) ^ (~a & c))) + 0) & 0xFFFFFFFF
        t2 = ((r(a, 2) ^ r(a, 13) ^ r(a, 22)) + ((a & b) ^ (~a & c))) & 0xFFFFFFFF
        a, b, c, d, e, f, g, h = (t1 + t2) & 0xFFFFFFFF, a, b, c, (d + t1) & 0xFFFFFFFF, e, f, g
    return [(x + y) & 0xFFFFFFFF for x, y in zip(IV, [a, b, c, d, e, f, g, h])]

def tables(d):
    A = [(2 * n + d) * math.pi / 16 for n in range(16)]
    pair = np.zeros((256, 4), np.float32)
    for a in range(16):
        for b in range(16):
            pair[a * 16 + b, :3] = (math.cos(A[a]), math.sin(A[a]) * math.cos(A[b]),
                                    math.sin(A[a]) * math.sin(A[b]))
    single = np.array([(math.cos(t), math.sin(t)) for t in A], np.float32)
    return pair, single

def setup(kernel_path, compact):
    cl.clGetPlatformIDs.argtypes = [cl_uint, ctypes.POINTER(cl_platform_id), ctypes.POINTER(cl_uint)]
    cl.clGetPlatformIDs.restype = cl_int
    nplat = cl_uint(0)
    check(cl.clGetPlatformIDs(0, None, ctypes.byref(nplat)), "platforms")
    plats = (cl_platform_id * nplat.value)()
    check(cl.clGetPlatformIDs(nplat, plats, None), "platforms")
    cl.clGetDeviceIDs.argtypes = [cl_platform_id, cl_uint, cl_uint, ctypes.POINTER(cl_device_id), ctypes.POINTER(cl_uint)]
    cl.clGetDeviceIDs.restype = cl_int
    ndev = cl_uint(0)
    check(cl.clGetDeviceIDs(plats[0], 0xFFFFFFFF, 0, None, ctypes.byref(ndev)), "devices")
    devs = (cl_device_id * ndev.value)()
    check(cl.clGetDeviceIDs(plats[0], 0xFFFFFFFF, ndev, devs, None), "devices")
    cl.clCreateContext.argtypes = [ctypes.c_void_p, cl_uint, ctypes.POINTER(cl_device_id), ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(cl_int)]
    cl.clCreateContext.restype = cl_context
    ctx = cl.clCreateContext(None, 1, devs, None, None, None)
    cl.clCreateCommandQueueWithProperties.argtypes = [cl_context, cl_device_id, ctypes.c_void_p, ctypes.POINTER(cl_int)]
    cl.clCreateCommandQueueWithProperties.restype = cl_command_queue
    q = cl.clCreateCommandQueueWithProperties(ctx, devs[0], None, None)
    src = open(kernel_path, "rb").read()
    cl.clCreateProgramWithSource.argtypes = [cl_context, cl_uint, ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(cl_size_t), ctypes.POINTER(cl_int)]
    cl.clCreateProgramWithSource.restype = cl_program
    sp = ctypes.c_char_p(src)
    prog = cl.clCreateProgramWithSource(ctx, 1, ctypes.byref(sp), ctypes.byref(cl_size_t(len(src))), None)
    opts = "-cl-std=CL1.2 -cl-finite-math-only" + (" -DCOMPACT" if compact else "")
    cl.clBuildProgram.argtypes = [cl_program, cl_uint, ctypes.POINTER(cl_device_id), ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p]
    cl.clBuildProgram.restype = cl_int
    err = cl.clBuildProgram(prog, 1, devs, opts.encode(), None, None)
    if err != CL_SUCCESS:
        loglen = cl_size_t(0)
        cl.clGetProgramBuildInfo.argtypes = [cl_program, cl_device_id, cl_uint, cl_size_t, ctypes.c_void_p, ctypes.POINTER(cl_size_t)]
        cl.clGetProgramBuildInfo(prog, devs[0], CL_PROGRAM_BUILD_LOG, 0, None, ctypes.byref(loglen))
        buf = ctypes.create_string_buffer(loglen.value)
        cl.clGetProgramBuildInfo(prog, devs[0], CL_PROGRAM_BUILD_LOG, loglen, buf, None)
        raise RuntimeError(f"Build failed:\n{buf.raw.decode(errors='replace')}")
    cl.clCreateKernel.argtypes = [cl_program, ctypes.c_char_p, ctypes.POINTER(cl_int)]
    cl.clCreateKernel.restype = cl_kernel
    kerr = cl_int(0)
    kern = cl.clCreateKernel(prog, b"qhash_search", ctypes.byref(kerr))
    check(kerr.value, "clCreateKernel")
    return ctx, q, kern

def set_arg(kern, i, val):
    cl.clSetKernelArg.argtypes = [cl_kernel, cl_uint, cl_size_t, ctypes.c_void_p]
    cl.clSetKernelArg.restype = cl_int
    if isinstance(val, np.ndarray):
        check(cl.clSetKernelArg(kern, i, val.nbytes, val.ctypes.data_as(ctypes.c_void_p)), f"set_arg {i}")
    elif isinstance(val, np.integer):
        v = ctypes.c_uint32(int(val))
        check(cl.clSetKernelArg(kern, i, ctypes.sizeof(v), ctypes.byref(v)), f"set_arg {i}")
    elif isinstance(val, int):
        # Raw cl_mem handle (restype=c_void_p returns a plain int here):
        # pass a pointer to a c_void_p holding the address.
        h = ctypes.c_void_p(val)
        check(cl.clSetKernelArg(kern, i, ctypes.sizeof(ctypes.c_void_p),
                                ctypes.byref(h)), f"set_arg {i}")
    else:
        check(cl.clSetKernelArg(kern, i, ctypes.sizeof(val), ctypes.byref(val)), f"set_arg {i}")

def make_job(ctx, q, kern, header, diff=48):
    d = 1 if struct.unpack_from("<I", header, 68)[0] >= 1758762000 else 0
    pair, single = tables(d)
    def create_buf(flags, size):
        cl.clCreateBuffer.argtypes = [cl_context, cl_uint, cl_size_t, ctypes.c_void_p, ctypes.POINTER(cl_int)]
        cl.clCreateBuffer.restype = cl_mem
        return cl.clCreateBuffer(ctx, flags, size, None, None)
    def write_buf(buf, arr):
        cl.clEnqueueWriteBuffer.argtypes = [cl_command_queue, cl_mem, cl_uint, cl_size_t, cl_size_t, ctypes.c_void_p, cl_uint, ctypes.c_void_p, ctypes.c_void_p]
        cl.clEnqueueWriteBuffer.restype = cl_int
        check(cl.clEnqueueWriteBuffer(q, buf, CL_TRUE, 0, arr.nbytes, arr.ctypes.data_as(ctypes.c_void_p), 0, None, None), "write_buffer")
    pair_buf = create_buf(CL_MEM_READ_ONLY, pair.nbytes); write_buf(pair_buf, pair)
    single_buf = create_buf(CL_MEM_READ_ONLY, single.nbytes); write_buf(single_buf, single)
    mid = np.array([tuple(midstate(header[:64]))], np.uint32)[0].view(np.uint8)
    set_arg(kern, 0, mid)
    tail = list(struct.unpack(">3I", header[64:76]))
    # state3/pre come from sha256_prefix (rounds 0-2 + round 3 sans W3,
    # plus the nonce-free parts of W16..W19).
    M32 = 0xFFFFFFFF
    def rotr(x, n): return ((x >> n) | (x << (32 - n))) & M32
    v = [int(x) for x in np.array([tuple(midstate(header[:64]))], np.uint32)[0]]
    for i in range(4):
        a, b, c = v[(64 - i) & 7], v[(65 - i) & 7], v[(66 - i) & 7]
        e, f, g = v[(68 - i) & 7], v[(69 - i) & 7], v[(70 - i) & 7]
        t1 = (v[(71 - i) & 7] + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25))
              + ((e & f) ^ ((~e & M32) & g)) + SHA256_K[i] + (tail[i] if i < 3 else 0)) & M32
        v[(67 - i) & 7] = (v[(67 - i) & 7] + t1) & M32
        v[(71 - i) & 7] = (t1 + (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22))
                           + ((a & b) ^ (a & c) ^ (b & c))) & M32
    def S0(x): return rotr(x, 7) ^ rotr(x, 18) ^ (x >> 3)
    def S1(x): return rotr(x, 17) ^ rotr(x, 19) ^ (x >> 10)
    w16 = (tail[0] + S0(tail[1])) & M32
    w17 = (tail[1] + S0(tail[2]) + S1(640)) & M32
    pre = np.array([w16, w17, (tail[2] + S1(w16)) & M32,
                    (S0(0x80000000) + S1(w17)) & M32], np.uint32)
    st3 = np.array(v, np.uint32)
    set_arg(kern, 1, st3)
    set_arg(kern, 2, pre)
    for i, val in enumerate(tail):
        set_arg(kern, 3 + i, np.uint32(val))
    set_arg(kern, 6, pair_buf); set_arg(kern, 7, single_buf)
    cl.clSetKernelArg(kern, 8, cl_size_t(256 * 16).value, None)
    cl.clSetKernelArg(kern, 9, cl_size_t(16 * 8).value, None)
    tgt = (1 << 224) // diff
    thi = int.from_bytes(tgt.to_bytes(32, "big")[:4], "big")
    set_arg(kern, 10, np.uint32(thi))
    out = create_buf(CL_MEM_READ_WRITE, 1024 * 4)
    write_buf(out, np.zeros(1024, np.uint32))
    set_arg(kern, 11, out)
    return out

def launch(q, kern, off, gs, ls=256):
    cl.clEnqueueNDRangeKernel.argtypes = [cl_command_queue, cl_kernel, cl_uint, ctypes.POINTER(cl_size_t), ctypes.POINTER(cl_size_t), ctypes.POINTER(cl_size_t), cl_uint, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    cl.clEnqueueNDRangeKernel.restype = cl_int
    o = (cl_size_t * 1)(off); g = (cl_size_t * 1)(gs); l = (cl_size_t * 1)(ls)
    check(cl.clEnqueueNDRangeKernel(q, kern, 1, o, g, l, 0, None, None), "launch")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kernel", nargs="?", default="/home/lmeek/qhash-idle/qhash_rdna2_v2.cl")
    ap.add_argument("--compact", action="store_true")
    ap.add_argument("--batch", type=int, default=1 << 23)
    ap.add_argument("--seconds", type=float, default=10)
    ap.add_argument("--diff", type=int, default=48)
    a = ap.parse_args()
    header = bytes.fromhex("04000020a946bf9d85362d5626d29010dd1848c646eb990e9e68823b00000c64000000002409ed0c7e4adc7a56221673bebdef4fae7c07cee25350eb9ba19d159a8e1fbb6a76316b1a0f88b900000000")
    ctx, q, kern = setup(a.kernel, a.compact)
    make_job(ctx, q, kern, header, a.diff)
    launch(q, kern, 0, a.batch)  # warm-up
    cl.clFinish(q)
    base, done, t0 = 0, 0, time.perf_counter()
    while time.perf_counter() - t0 < a.seconds:
        launch(q, kern, base, a.batch)
        base = (base + a.batch) % (2 ** 32 - a.batch)
        base -= base % 256
        done += a.batch
    cl.clFinish(q)
    dt = time.perf_counter() - t0
    print(f"batch={a.batch} compact={a.compact} -> {done/dt/1e6:.1f} MH/s ({done} nonces in {dt:.1f}s)")

if __name__ == "__main__":
    main()
