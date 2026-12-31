/* Standalone GPU test for qhash_poseidon.cl.
 * Picks a header/nonce_high, runs one 65,536-candidate batch on the AMD
 * OpenCL device, then brute-forces the same counters on the CPU and
 * requires the candidate sets to match exactly. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#include <CL/cl.h>

#include "qtc_poseidon.c"

static int find_device(cl_device_id *dev_out) {
    cl_uint nplat = 0;
    if (clGetPlatformIDs(0, NULL, &nplat) != CL_SUCCESS || nplat == 0) return -1;
    cl_platform_id plats[8];
    clGetPlatformIDs(nplat > 8 ? 8 : nplat, plats, NULL);
    for (cl_uint pi = 0; pi < nplat && pi < 8; pi++) {
        cl_uint ndev = 0;
        if (clGetDeviceIDs(plats[pi], 0xFFFFFFFFu, 0, NULL, &ndev) != CL_SUCCESS || ndev == 0)
            continue;
        cl_device_id devs[4];
        if (clGetDeviceIDs(plats[pi], 0xFFFFFFFFu, ndev > 4 ? 4 : ndev, devs, NULL) != CL_SUCCESS)
            continue;
        for (cl_uint di = 0; di < ndev && di < 4; di++) {
            char vendor[128] = {0};
            clGetDeviceInfo(devs[di], CL_DEVICE_VENDOR, sizeof vendor, vendor, NULL);
            if (strstr(vendor, "Advanced Micro Devices") || strstr(vendor, "AMD")) {
                *dev_out = devs[di];
                return 0;
            }
        }
    }
    return -1;
}

static int hexval_c(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return c - 'A' + 10;
}
static void unhex(const char *s, uint8_t *out) {
    while (*s && s[1]) {
        *out++ = (uint8_t)((hexval_c(s[0]) << 4) | hexval_c(s[1]));
        s += 2;
    }
}

int main(void) {
    uint8_t header[32], nonce_ref[64];
    unhex("000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f", header);
    unhex("00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000001234567890abcdef", nonce_ref);
    uint8_t nonce_high[32];
    memcpy(nonce_high, nonce_ref, 32); /* high half fixed; low half searched */
    uint8_t target[64];
    qtc_poseidon_target_from_difficulty(65536, target);
    uint32_t target_hi = ((uint32_t)target[0] << 24) | ((uint32_t)target[1] << 16) |
                         ((uint32_t)target[2] << 8) | (uint32_t)target[3];
    uint8_t target_b4 = target[4];
    printf("target_hi=%08x target_b4=%02x\n", target_hi, target_b4);

    cl_device_id dev;
    if (find_device(&dev) != 0) { printf("no AMD OpenCL device\n"); return 1; }
    cl_context ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, NULL);
    if (!ctx) { printf("clCreateContext failed\n"); return 1; }
    const cl_queue_properties qp[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0};
    cl_command_queue q = clCreateCommandQueueWithProperties(ctx, dev, qp, NULL);
    FILE *f = fopen("qhash_poseidon.cl", "rb");
    if (!f) { printf("qhash_poseidon.cl not found (run from qhash-idle)\n"); return 1; }
    fseek(f, 0, SEEK_END); size_t n = (size_t)ftell(f); rewind(f);
    char *src = malloc(n + 1);
    if (fread(src, 1, n, f) != n) { printf("read kernel failed\n"); return 1; }
    src[n] = 0; fclose(f);
    cl_program prog = clCreateProgramWithSource(ctx, 1, (const char **)&src, &n, NULL);
    cl_int err = clBuildProgram(prog, 1, &dev, "-cl-std=CL1.2", NULL, NULL);
    if (err != CL_SUCCESS) {
        size_t ll = 0;
        clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 0, NULL, &ll);
        char *log = malloc(ll + 1);
        clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, ll, log, NULL);
        log[ll] = 0;
        printf("kernel build failed:\n%s\n", log);
        return 1;
    }
    cl_kernel k = clCreateKernel(prog, "qtc_poseidon_search", &err);
    if (err != CL_SUCCESS) { printf("clCreateKernel failed: %d\n", err); return 1; }

    uint8_t prefix64[64];
    memcpy(prefix64, header, 32);
    memcpy(prefix64 + 32, nonce_high, 32);
    uint64_t state_in[12];
    qtc_poseidon_absorb_prefix(prefix64, state_in);

    cl_mem m_state = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof state_in, state_in, NULL);
    cl_mem m_high = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof nonce_high, nonce_high, NULL);
    const size_t out_bytes = 4 + 63 * 64;
    cl_mem m_out = clCreateBuffer(ctx, CL_MEM_READ_WRITE, out_bytes, NULL, NULL);
    clSetKernelArg(k, 0, sizeof m_state, &m_state);
    clSetKernelArg(k, 1, sizeof m_high, &m_high);
    ulong base = 0;
    clSetKernelArg(k, 2, sizeof base, &base);
    clSetKernelArg(k, 3, sizeof target_hi, &target_hi);
    clSetKernelArg(k, 4, sizeof target_b4, &target_b4);
    clSetKernelArg(k, 5, sizeof m_out, &m_out);
    const size_t batch = 65536;
    err = clEnqueueNDRangeKernel(q, k, 1, NULL, &batch, NULL, 0, NULL, NULL);
    if (err != CL_SUCCESS) { printf("enqueue failed: %d\n", err); return 1; }
    clFinish(q);
    uint8_t *out = calloc(1, out_bytes);
    clEnqueueReadBuffer(q, m_out, CL_TRUE, 0, out_bytes, out, 0, NULL, NULL);
    uint32_t ngpu = *(uint32_t *)out;
    printf("GPU reported %u candidates\n", ngpu);

    /* CPU ground truth over the same counters. */
    int ncpu = 0;
    uint64_t cpu_counters[1024];
    for (uint32_t c = 0; c < batch; c++) {
        uint8_t nonce[64];
        memcpy(nonce, nonce_high, 32);
        memset(nonce + 32, 0, 32);
        for (int i = 0; i < 8; i++) nonce[56 + i] = (uint8_t)((uint64_t)c >> (8 * i));
        uint8_t hash[64];
        qtc_poseidon_hash(header, nonce, hash);
        if (qtc_poseidon_meets_target(hash, target)) {
            if (ncpu < 1024) cpu_counters[ncpu] = c;
            ncpu++;
        }
    }
    printf("CPU found %d shares\n", ncpu);
    int fails = 0;
    if (ngpu > 63) { printf("FAIL: GPU count %u > cap 63\n", ngpu); fails++; }
    /* Every GPU candidate must be a true share, and every true share must
     * have been reported (filter is a superset, cap 63 not hit here). */
    for (uint32_t i = 0; i < ngpu && i < 63; i++) {
        uint8_t *nonce = out + 4 + i * 64;
        if (memcmp(nonce, nonce_high, 32) != 0) { printf("FAIL: candidate %u wrong nonce_high\n", i); fails++; }
        uint64_t counter = 0;
        for (int b = 0; b < 8; b++) counter |= (uint64_t)nonce[56 + b] << (8 * b);
        uint8_t hash[64];
        qtc_poseidon_hash(header, nonce, hash);
        if (!qtc_poseidon_meets_target(hash, target)) {
            printf("FAIL: candidate %u (counter %llu) does not meet target\n", i, (unsigned long long)counter);
            fails++;
        }
        int found = 0;
        for (int j = 0; j < ncpu && j < 1024; j++) if (cpu_counters[j] == counter) found = 1;
        if (!found) { printf("FAIL: candidate %u counter %llu not in CPU set\n", i, (unsigned long long)counter); fails++; }
    }
    if (ngpu != ncpu) { printf("FAIL: GPU %u != CPU %d candidates\n", ngpu, ncpu); fails++; }
    printf(fails ? "%d FAILURES\n" : "kernel test PASS\n", fails);
    return fails != 0;
}
