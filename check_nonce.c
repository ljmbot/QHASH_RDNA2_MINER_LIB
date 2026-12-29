/* Verify one nonce against a header/target. Usage:
 *   check_nonce <header_hex_160> <target_hex_64> <nonce_hex>
 * Prints "accepted=1" (or 0) and the final hash. */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

int qhash_cpu_verify(const unsigned char header[80], uint32_t nonce,
                     const unsigned char target_be[32], unsigned char final_hash_out[32]);

static int hexval(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}
static int hex_decode(const char *hex, unsigned char *out, size_t max_out) {
    size_t len = strlen(hex);
    if ((len & 1) || len / 2 > max_out) return -1;
    for (size_t i = 0; i < len / 2; i++) {
        int hi = hexval(hex[2 * i]), lo = hexval(hex[2 * i + 1]);
        if (hi < 0 || lo < 0) return -1;
        out[i] = (unsigned char)((hi << 4) | lo);
    }
    return (int)(len / 2);
}

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s <header_hex> <target_hex> <nonce_hex>\n", argv[0]);
        return 2;
    }
    unsigned char header[80], target[32], got[32];
    if (hex_decode(argv[1], header, 80) != 80 || hex_decode(argv[2], target, 32) != 32) {
        fprintf(stderr, "bad hex\n");
        return 2;
    }
    uint32_t nonce = (uint32_t)strtoul(argv[3], NULL, 16);
    int acc = qhash_cpu_verify(header, nonce, target, got);
    printf("accepted=%d hash=", acc);
    for (int i = 0; i < 32; i++) printf("%02x", got[i]);
    printf("\n");
    return 0;
}
