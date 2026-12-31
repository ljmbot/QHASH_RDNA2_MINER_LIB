/* Permute-only GPU vs CPU test for qhash_poseidon.cl.
 * Expected values from qp-poseidon-core poseidon2.rs tests
 * (P3_ZERO_RESULT / P3_SEQ_RESULT). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#include <CL/cl.h>

#include "qtc_poseidon.c"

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
    cl_kernel k = clCreateKernel(prog, "qtc_poseidon_permute_test", &err);
    if (err != CL_SUCCESS) { printf("kernel failed: %d\n", err); return 1; }

    static const uint64_t ZERO_WANT[12] = {
        0xc9bc9432e1686884ULL, 0x03ecbab0dcdd2189ULL, 0x5e7ac885b3dc1215ULL,
        0x6ac07513801d191fULL, 0xca5c593fb184dcfcULL, 0x414dec5f3e455287ULL,
        0x1a17df170127ae41ULL, 0xe7e592bd0af9b0a5ULL, 0xc71a9b27edc66a4cULL,
        0x2728671759ac43c2ULL, 0xb9969c20f7f672f9ULL, 0xc5140b586823b92fULL};
    int fails = 0;
    for (int t = 0; t < 2; t++) {
        uint64_t in[12], cpu[12], gpu[12];
        for (int i = 0; i < 12; i++) { in[i] = (t == 0) ? 0 : (uint64_t)i; cpu[i] = in[i]; }
        qtc_poseidon_permute(cpu);
        cl_mem m = clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, sizeof in, in, NULL);
        clSetKernelArg(k, 0, sizeof m, &m);
        err = clEnqueueNDRangeKernel(q, k, 1, NULL, (size_t[]){1}, NULL, 0, NULL, NULL);
        clFinish(q);
        clEnqueueReadBuffer(q, m, CL_TRUE, 0, sizeof gpu, gpu, 0, NULL, NULL);
        printf("case %d: CPU first=%016llx GPU first=%016llx\n", t,
               (unsigned long long)cpu[0], (unsigned long long)gpu[0]);
        if (t == 0 && memcmp(gpu, ZERO_WANT, sizeof cpu) != 0) {
            printf("FAIL zero case: GPU != crate P3_ZERO_RESULT\n");
            for (int i = 0; i < 12; i++) printf("  [%d] gpu=%016llx cpu=%016llx want=%016llx\n", i,
                (unsigned long long)gpu[i], (unsigned long long)cpu[i], (unsigned long long)ZERO_WANT[i]);
            fails++;
        }
        if (memcmp(gpu, cpu, sizeof cpu) != 0) {
            printf("FAIL case %d: GPU != CPU permute\n", t);
            for (int i = 0; i < 12; i++)
                if (gpu[i] != cpu[i]) printf("  [%d] gpu=%016llx cpu=%016llx\n", i,
                    (unsigned long long)gpu[i], (unsigned long long)cpu[i]);
            fails++;
        }
        clReleaseMemObject(m);
    }
    printf(fails ? "%d FAILURES\n" : "permute test PASS\n", fails);
    return fails != 0;
}
