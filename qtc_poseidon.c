/* qtc_poseidon.c — CPU Poseidon2 reference for the Unmineable Quantus
 * login-protocol PoW (DoriMiner qtc_pow / qp-poseidon-core 3.1.0).
 *
 * PoW: hash_squeeze_twice(mining_hash[32] || nonce[64]) -> 64 bytes,
 * interpreted big-endian as a 512-bit integer; a share is valid when
 * hash < U512::MAX / difficulty. Nonce = nonce_high[32] (pool
 * extranonce || miner salt, zero-padded) || nonce_low[32] searched.
 *
 * This is the CPU verifier for GPU candidates and the precompute for
 * the OpenCL kernel (absorb the fixed first 64 bytes once per job).
 * Field arithmetic uses __int128 and reduces mod P after every op —
 * slow, but only candidates and one job precompute go through here.
 * Round constants: qtc_poseidon_const.h (generated from the crate).
 */
#include <stdint.h>
#include <string.h>

#include "qtc_poseidon_const.h"

#define QTC_P (0xFFFFFFFF00000001ULL)

static uint64_t gl_add(uint64_t a, uint64_t b) {
    unsigned __int128 s = (unsigned __int128)a + b;
    return (uint64_t)(s % QTC_P);
}
static uint64_t gl_mul(uint64_t a, uint64_t b) {
    return (uint64_t)(((unsigned __int128)a * b) % QTC_P);
}
static uint64_t gl_exp7(uint64_t x) {
    uint64_t x2 = gl_mul(x, x);
    uint64_t x3 = gl_mul(x2, x);
    uint64_t x4 = gl_mul(x2, x2);
    return gl_mul(x3, x4);
}

static void ext_linear(uint64_t s[12]) {
    /* M4 on each 4-chunk, then add the 4 circulant sums. */
    for (int c = 0; c < 3; c++) {
        uint64_t x0 = s[4 * c], x1 = s[4 * c + 1], x2 = s[4 * c + 2], x3 = s[4 * c + 3];
        uint64_t t01 = gl_add(x0, x1), t23 = gl_add(x2, x3);
        uint64_t t0123 = gl_add(t01, t23);
        uint64_t t01123 = gl_add(t0123, x1);
        uint64_t t01233 = gl_add(t0123, x3);
        s[4 * c + 3] = gl_add(t01233, gl_add(x0, x0));              /* 3*x0 + x1 + x2 + 2*x3 */
        s[4 * c + 1] = gl_add(t01123, gl_add(x2, x2));              /* x0 + 2*x1 + 3*x2 + x3 */
        s[4 * c + 0] = gl_add(t01123, t01);                         /* 2*x0 + 3*x1 + x2 + x3 */
        s[4 * c + 2] = gl_add(t01233, t23);                         /* x0 + x1 + 2*x2 + 3*x3 */
    }
    uint64_t sums[4];
    for (int k = 0; k < 4; k++) {
        unsigned __int128 acc = 0;
        for (int j = 0; j < 12; j += 4) acc += s[j + k];
        sums[k] = (uint64_t)(acc % QTC_P);
    }
    for (int i = 0; i < 12; i++) s[i] = gl_add(s[i], sums[i % 4]);
}

static void ext_round(uint64_t s[12], const uint64_t rc[12]) {
    for (int i = 0; i < 12; i++) s[i] = gl_exp7(gl_add(s[i], rc[i]));
    ext_linear(s);
}
static void int_round(uint64_t s[12], uint64_t rc) {
    s[0] = gl_exp7(gl_add(s[0], rc));
    unsigned __int128 acc = 0;
    for (int i = 0; i < 12; i++) acc += s[i];
    uint64_t sum = (uint64_t)(acc % QTC_P);
    for (int i = 0; i < 12; i++) s[i] = gl_add(sum, gl_mul(s[i], QTC_POSEIDON_MATRIX_DIAG[i]));
}

void qtc_poseidon_permute(uint64_t s[12]) {
    ext_linear(s);
    for (int r = 0; r < 4; r++) ext_round(s, QTC_POSEIDON_INIT_RC[r]);
    for (int r = 0; r < 22; r++) int_round(s, QTC_POSEIDON_INTERNAL_RC[r]);
    for (int r = 0; r < 4; r++) ext_round(s, QTC_POSEIDON_TERM_RC[r]);
}

/* Encode bytes as felts: 4 bytes/felt little-endian, final partial
 * chunk terminated by a 0x01 byte (qp_poseidon_core bytes_to_felts).
 * 96-byte PoW inputs always yield 25 felts (24 data + terminator). */
static int bytes_to_felts(const uint8_t *in, size_t len, uint64_t *felts) {
    size_t pos = 0, n = 0;
    while (pos + 4 <= len) {
        felts[n++] = (uint64_t)in[pos] | ((uint64_t)in[pos + 1] << 8) |
                     ((uint64_t)in[pos + 2] << 16) | ((uint64_t)in[pos + 3] << 24);
        pos += 4;
    }
    uint8_t last[4] = {0, 0, 0, 0};
    size_t rem = len - pos;
    memcpy(last, in + pos, rem);
    last[rem] = 1;
    felts[n++] = (uint64_t)last[0] | ((uint64_t)last[1] << 8) |
                 ((uint64_t)last[2] << 16) | ((uint64_t)last[3] << 24);
    return (int)n;
}

typedef struct {
    uint64_t state[12];
    uint64_t buf[8];
    int buf_len;
} Sponge;

static void sponge_absorb_block(Sponge *sp) {
    for (int i = 0; i < 8; i++) sp->state[i] = gl_add(sp->state[i], sp->buf[i]);
    qtc_poseidon_permute(sp->state);
    memset(sp->buf, 0, sizeof sp->buf);
    sp->buf_len = 0;
}
static void sponge_push(Sponge *sp, uint64_t felt) {
    sp->buf[sp->buf_len++] = felt;
    if (sp->buf_len == 8) sponge_absorb_block(sp);
}
static void sponge_finalize(Sponge *sp) {
    sponge_push(sp, 1);
    while (sp->buf_len != 0) sponge_push(sp, 0);
}
static void sponge_digest(const Sponge *sp, uint8_t out[32]) {
    for (int i = 0; i < 4; i++) {
        uint64_t v = sp->state[i] % QTC_P; /* canonical */
        for (int b = 0; b < 8; b++) out[8 * i + b] = (uint8_t)(v >> (8 * b));
    }
}

/* Absorb exactly 64 bytes (16 felts = 2 blocks) and return the state.
 * Used by the GPU kernel precompute: header[32] || nonce_high[32]. */
void qtc_poseidon_absorb_prefix(const uint8_t in64[64], uint64_t state_out[12]) {
    uint64_t felts[16];
    bytes_to_felts(in64, 64, felts); /* 17th terminator felt unused here */
    Sponge sp;
    memset(&sp, 0, sizeof sp);
    for (int i = 0; i < 16; i++) sponge_push(&sp, felts[i]);
    memcpy(state_out, sp.state, sizeof sp.state);
}

/* Full PoW hash: header[32] || nonce[64] -> 64-byte big-endian hash
 * (the byte string the pool compares as U512 and expects in submit). */
void qtc_poseidon_hash(const uint8_t header[32], const uint8_t nonce[64], uint8_t out[64]) {
    uint8_t input[96];
    memcpy(input, header, 32);
    memcpy(input + 32, nonce, 64);
    uint64_t felts[25];
    int nf = bytes_to_felts(input, sizeof input, felts);
    Sponge sp;
    memset(&sp, 0, sizeof sp);
    for (int i = 0; i < nf; i++) sponge_push(&sp, felts[i]);
    sponge_finalize(&sp);
    sponge_digest(&sp, out);
    qtc_poseidon_permute(sp.state);
    sponge_digest(&sp, out + 32);
}

/* target = (2^512 - 1) / difficulty, big-endian. */
void qtc_poseidon_target_from_difficulty(uint64_t difficulty, uint8_t target_be[64]) {
    if (difficulty == 0) difficulty = 1;
    /* Divide 512-bit all-ones by difficulty, limb by limb (big-endian). */
    uint64_t q[8] = {0}; /* q[0] most significant */
    unsigned __int128 rem = 0;
    for (int i = 0; i < 8; i++) {
        unsigned __int128 cur = (rem << 64) | 0xFFFFFFFFFFFFFFFFULL;
        q[i] = (uint64_t)(cur / difficulty);
        rem = cur % difficulty;
    }
    for (int i = 0; i < 8; i++)
        for (int b = 0; b < 8; b++) target_be[8 * i + b] = (uint8_t)(q[i] >> (56 - 8 * b));
}

/* hash < target, both 64-byte big-endian. */
int qtc_poseidon_meets_target(const uint8_t hash[64], const uint8_t target_be[64]) {
    int c = memcmp(hash, target_be, 64);
    return c < 0;
}

/* Parse a job difficulty given as JSON number or decimal string.
 * Returns 0 on success (value fits u64), -1 otherwise. */
int qtc_poseidon_parse_difficulty(const char *s, uint64_t *out) {
    if (!s || !*s) return -1;
    unsigned __int128 v = 0;
    for (const char *p = s; *p; p++) {
        if (*p < '0' || *p > '9') return -1;
        v = v * 10 + (unsigned)(*p - '0');
        if (v > 0xFFFFFFFFFFFFFFFFULL) return -1;
    }
    if (v == 0) return -1;
    *out = (uint64_t)v;
    return 0;
}
