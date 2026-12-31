/* Golden-vector test for qtc_poseidon.c.
 * Vectors: DoriMiner crates/qtc-pow NONCE_HASH_KVS (qp-poseidon-core). */
#include <stdio.h>
#include <string.h>
#include <stdint.h>

#include "qtc_poseidon.c"

static int hexval(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}
static void unhex(const char *s, uint8_t *out) {
    while (*s && s[1]) {
        *out++ = (uint8_t)((hexval(s[0]) << 4) | hexval(s[1]));
        s += 2;
    }
}
static void hexout(const uint8_t *p, size_t n, char *out) {
    static const char h[] = "0123456789abcdef";
    for (size_t i = 0; i < n; i++) { out[2 * i] = h[p[i] >> 4]; out[2 * i + 1] = h[p[i] & 15]; }
    out[2 * n] = 0;
}

struct kv {
    const char *header;
    const char *nonce;
    const char *hash;
};
static const struct kv KVS[] = {
    {"0000000000000000000000000000000000000000000000000000000000000000",
     "00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
     "8e64e3d8e0f38f882e8501f9e525df0a95d2e91e9cfc32c9248d756fb07780e2f8fdca2c5a54441e6fcd8d774a5f6aae72f36d1c76bc19f691a0d4f6c607e8cc"},
    {"0101010101010101010101010101010101010101010101010101010101010101",
     "00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000001",
     "e4ef79db80b642a093d7e38e6a6daac7ec1cca7293ddbe3710b4e6781be4add0b93f7e3440626df5bb23b757436787ba8d3fd0a2652e387f8af5bd8a5cc2ce2f"},
    {"000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f",
     "00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000001234567890abcdef",
     "7f6c410ce62e7fc54811ad3b8b92664ac0f8b1d2cd6eb163129251146e7ee34d27794aaae1b31eaaeb98ab835bae6a2b9ac4ad6f08c95903e1423f0b865816ff"},
    {"ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
     "0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000ffffffffffffffff",
     "822f70999ee517f610b51bbb79ba88bfbb19cb77b316df25d8aeb4c2682673555e9fc6a588ee96dcce4ff0d2b8d97f4aa89d0f46c97f9027b386d42b14be5100"},
    {"0707070707070707070707070707070707070707070707070707070707070707",
     "00000000000000000000000000000000000000000deadbeefcafe000000000000000000000000000000000000000000000000000000000001234567890abcdef",
     "eab81cdb33db293aef7e1f10f85cb08d17bc197c284d46a25d9dc57cdb7ba878adf3f5c354318121876795aab08c0941afda21d835383faa2f139c26be31a30a"},
};
int main(void) {
    int fails = 0;
    for (size_t i = 0; i < sizeof KVS / sizeof KVS[0]; i++) {
        uint8_t header[32], nonce[64], want[64], got[64];
        unhex(KVS[i].header, header);
        unhex(KVS[i].nonce, nonce);
        unhex(KVS[i].hash, want);
        qtc_poseidon_hash(header, nonce, got);
        int ok = memcmp(got, want, 64) == 0;
        printf("kv %zu: %s\n", i, ok ? "PASS" : "FAIL");
        if (!ok) {
            char gb[129]; hexout(got, 64, gb);
            printf("  got  %s\n  want %s\n", gb, KVS[i].hash);
            fails++;
        }
    }
    /* Target for the live pool difficulty: must start 000000003c3c... */
    uint8_t target[64]; char tb[129];
    qtc_poseidon_target_from_difficulty(18253611008ULL, target);
    hexout(target, 64, tb);
    printf("target(18253611008) = %s\n", tb);
    if (strncmp(tb, "000000003c3c3c3c3c3c3c3c", 24) != 0) { printf("target prefix FAIL\n"); fails++; }
    /* difficulty 1 -> all ones */
    qtc_poseidon_target_from_difficulty(1, target);
    hexout(target, 64, tb);
    for (int i = 0; i < 128; i++) if (tb[i] != 'f') { printf("target(1) FAIL\n"); fails++; break; }
    /* meets_target strictness */
    uint8_t h[64], t[64];
    memset(h, 0, 64); memset(t, 0, 64); t[63] = 1;
    if (!qtc_poseidon_meets_target(h, t)) { printf("meets_target zero FAIL\n"); fails++; }
    h[63] = 1; if (qtc_poseidon_meets_target(h, t)) { printf("meets_target equal FAIL\n"); fails++; }
    /* prefix absorb: state after header+nonce_high must equal full-hash
     * state after 2 blocks (checked indirectly: absorb then continue is
     * exercised by the kernel test; here just ensure determinism). */
    uint8_t input64[64]; memset(input64, 0x5a, sizeof input64);
    uint64_t s1[12], s2[12];
    qtc_poseidon_absorb_prefix(input64, s1);
    qtc_poseidon_absorb_prefix(input64, s2);
    if (memcmp(s1, s2, sizeof s1) != 0) { printf("absorb_prefix nondeterministic FAIL\n"); fails++; }
    printf(fails ? "%d FAILURES\n" : "all poseidon tests pass\n", fails);
    return fails != 0;
}
