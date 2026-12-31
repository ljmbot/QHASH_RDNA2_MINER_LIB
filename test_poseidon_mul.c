/* gl_mul GPU vs CPU test. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#include <CL/cl.h>

static uint64_t gl_mul_cpu(uint64_t a, uint64_t b) {
    return (uint64_t)(((unsigned __int128)a * b) % 0xFFFFFFFF00000001ULL);
}

int main(void) {
    cl_uint nplat = 0;
    if (clGetPlatformIDs(0, NULL, &nplat) != CL_SUCCESS || nplat == 0) { printf("no platforms\n"); return 1; }
    cl_platform_id plats[8];
    clGetPlatformIDs(nplat > 8 ? 8 : nplat, plats, NULL);
    cl_device_id dev = NULL;
    for (cl_uint pi = 0; pi < nplat && pi < 8 && !dev; pi++) {
        cl_uint ndev = 0;
        if (clGetDeviceIDs(plats[pi], 0xFFFFFFFFu, 0, NULL, &ndev) != CL_SUCCESS || !ndev) continue;
        cl_device_id devs[4];
        clGetDeviceIDs(plats[pi], 0xFFFFFFFFu, ndev > 4 ? 4 : ndev, devs, NULL);
        for (cl_uint di = 0; di < ndev && di < 4; di++) {
            char vendor[128] = {0};
            clGetDeviceInfo(devs[di], CL_DEVICE_VENDOR, sizeof vendor, vendor, NULL);
            if (strstr(vendor, "Advanced Micro Devices") || strstr(vendor, "AMD")) { dev = devs[di]; break; }
        }
    }
    if (!dev) { printf("no AMD device\n"); return 1; }
    cl_context ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, NULL);
    const cl_queue_properties qp[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0};
    cl_command_queue q = clCreateCommandQueueWithProperties(ctx, dev, qp, NULL);
    FILE *f = fopen("qhash_poseidon.cl", "rb");
    fseek(f, 0, SEEK_END); size_t n = (size_t)ftell(f); rewind(f);
    char *src = malloc(n + 1);
    if (fread(src, 1, n, f) != n) return 1;
    src[n] = 0; fclose(f);
    cl_program prog = clCreateProgramWithSource(ctx, 1, (const char **)&src, &n, NULL);
    cl_int err = clBuildProgram(prog, 1, &dev, "-cl-std=CL1.2", NULL, NULL);
    if (err != CL_SUCCESS) {
        size_t ll = 0;
        clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 0, NULL, &ll);
        char *log = malloc(ll + 1);
        clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, ll, log, NULL);
        log[ll] = 0; printf("build failed:\n%s\n", log); return 1;
    }
    cl_kernel k = clCreateKernel(prog, "qtc_poseidon_mul_test", &err);
    if (err != CL_SUCCESS) { printf("kernel failed: %d\n", err); return 1; }

    /* Deterministic pseudo-random pairs in [0, P), plus edge cases. */
    uint64_t in[2 * 4096], want[4096], got[4096];
    uint64_t x = 0x9E3779B97F4A7C15ULL;
    for (int i = 0; i < 4096; i++) {
        uint64_t a, b;
        if (i == 0) { a = 0; b = 0xFFFFFFFF00000000ULL; }
        else if (i == 1) { a = 0xFFFFFFFF00000000ULL; b = 0xFFFFFFFF00000000ULL; }
        else if (i == 2) { a = 1; b = 0xFFFFFFFF00000000ULL; }
        else if (i == 3) { a = 0xFFFFFFFEFFFFFFFFULL; b = 0xFFFFFFFEFFFFFFFFULL; }
        else {
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            a = x % 0xFFFFFFFF00000001ULL;
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            b = x % 0xFFFFFFFF00000001ULL;
        }
        in[2 * i] = a; in[2 * i + 1] = b; want[i] = gl_mul_cpu(a, b);
    }
    cl_mem mi = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof in, in, NULL);
    cl_mem mo = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, sizeof want, NULL, NULL);
    clSetKernelArg(k, 0, sizeof mi, &mi);
    clSetKernelArg(k, 1, sizeof mo, &mo);
    err = clEnqueueNDRangeKernel(q, k, 1, NULL, (size_t[]){4096}, NULL, 0, NULL, NULL);
    clFinish(q);
    clEnqueueReadBuffer(q, mo, CL_TRUE, 0, sizeof got, got, 0, NULL, NULL);
    int fails = 0;
    for (int i = 0; i < 4096; i++) {
        if (got[i] != want[i]) {
            if (fails < 10) printf("FAIL %d: a=%016llx b=%016llx gpu=%016llx want=%016llx\n", i,
                (unsigned long long)in[2 * i], (unsigned long long)in[2 * i + 1],
                (unsigned long long)got[i], (unsigned long long)want[i]);
            fails++;
        }
    }
    printf(fails ? "%d/%d mul FAILURES\n" : "mul test PASS (4096 pairs)\n", fails, 4096);
    return fails != 0;
}
