#include <hip/hip_runtime.h>
#include <cstdio>
int main() {
    int n = 0;
    if (hipGetDeviceCount(&n) != hipSuccess) { printf("getDeviceCount failed\n"); return 1; }
    printf("devices: %d\n", n);
    for (int d = 0; d < n; d++) {
        int vmm = -1;
        (void)hipDeviceGetAttribute(&vmm, hipDeviceAttributeVirtualMemoryManagementSupported, d);
        printf("dev %d: VirtualMemoryManagementSupported=%d\n", d, vmm);
        hipDeviceProp_t p{};
        (void)hipGetDeviceProperties(&p, d);
        printf("  name=%s\n", p.name);
        hipMemAllocationProp prop{};
        prop.type = hipMemAllocationTypePinned;
        prop.location.type = hipMemLocationTypeDevice;
        prop.location.id = d;
        size_t g = 0;
        auto r = hipMemGetAllocationGranularity(&g, &prop, hipMemAllocationGranularityMinimum);
        printf("  granularity: rc=%d g=%zu\n", (int)r, g);
    }
    return 0;
}
