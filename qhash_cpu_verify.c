/* qhash_cpu_verify.c — FP64 CPU re-verification for qhash_rdna2_v2.cl.
 *
 * Mirrors the brute-force simulator in "QHash maths checker (Python).py"
 * (65,536 complex128 amplitudes, RY then RZ per qubit, interleaved, then
 * the CNOT ladder; angles (2*nib + d) * pi/16 with d = 1 if nTime >=
 * 1758762000 else 0). Expectations are converted to Q1.15 int16 with
 * round-half-away-from-zero, the zero-byte rejection rule is applied, and
 * the final SHA-256 is compared against the full 256-bit target as a
 * little-endian u256.
 *
 * This is the verifier the kernel contract requires: the GPU filter uses
 * FP32 and only target_hi, so ~0.7% of nonces differ from FP64. A
 * candidate is a share only if this function accepts it.
 *
 * Build: gcc -O2 -c qhash_cpu_verify.c -o qhash_cpu_verify.o
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define QCV_NUM_QUBITS 16
#define QCV_NUM_LAYERS 2
#define QCV_STATE_SIZE (1 << QCV_NUM_QUBITS) /* 65536 */

typedef struct { double re, im; } qcv_complex;

static const uint32_t QCV_SHA256_IV[8] = {
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
};
static const uint32_t QCV_SHA256_K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u,
    0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u,
    0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
    0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
    0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au,
    0x5b9cca4fu, 0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2
};

static inline uint32_t qcv_rotr(uint32_t x, unsigned n) {
    return (x >> n) | (x << (32 - n));
}

/* One-shot SHA-256 over `len` bytes (len <= 1024). */
static void qcv_sha256(const unsigned char *data, size_t len, unsigned char out[32]) {
    unsigned char padded[1024];
    if (len + 9 > sizeof padded) { memset(out, 0, 32); return; }
    size_t total = ((len + 9 + 63) / 64) * 64;
    memcpy(padded, data, len);
    padded[len] = 0x80;
    memset(padded + len + 1, 0, total - len - 1);
    uint64_t bits = (uint64_t)len * 8;
    for (int i = 0; i < 8; i++) padded[total - 1 - i] = (unsigned char)(bits >> (i * 8));
    uint32_t h[8], w[64];
    memcpy(h, QCV_SHA256_IV, sizeof h);
    for (size_t off = 0; off < total; off += 64) {
        for (int i = 0; i < 16; i++)
            w[i] = ((uint32_t)padded[off + i * 4] << 24) | ((uint32_t)padded[off + i * 4 + 1] << 16) |
                   ((uint32_t)padded[off + i * 4 + 2] << 8) | (uint32_t)padded[off + i * 4 + 3];
        for (int i = 16; i < 64; i++)
            w[i] = w[i - 16] + (qcv_rotr(w[i - 15], 7) ^ qcv_rotr(w[i - 15], 18) ^ (w[i - 15] >> 3)) +
                   w[i - 7] + (qcv_rotr(w[i - 2], 17) ^ qcv_rotr(w[i - 2], 19) ^ (w[i - 2] >> 10));
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; i++) {
            uint32_t t1 = hh + (qcv_rotr(e, 6) ^ qcv_rotr(e, 11) ^ qcv_rotr(e, 25)) +
                          ((e & f) ^ (~e & g)) + QCV_SHA256_K[i] + w[i];
            uint32_t t2 = (qcv_rotr(a, 2) ^ qcv_rotr(a, 13) ^ qcv_rotr(a, 22)) +
                          ((a & b) ^ (a & c) ^ (b & c));
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    for (int i = 0; i < 8; i++) {
        out[i * 4] = (unsigned char)(h[i] >> 24);
        out[i * 4 + 1] = (unsigned char)(h[i] >> 16);
        out[i * 4 + 2] = (unsigned char)(h[i] >> 8);
        out[i * 4 + 3] = (unsigned char)h[i];
    }
}

static void qcv_apply_ry(qcv_complex *psi, int q, double theta) {
    double c = cos(theta * 0.5), s = sin(theta * 0.5);
    int stride = 1 << q;
    for (int i = 0; i < QCV_STATE_SIZE; i += (stride << 1))
        for (int j = i; j < i + stride; j++) {
            qcv_complex a0 = psi[j], a1 = psi[j + stride];
            psi[j].re = c * a0.re - s * a1.re;
            psi[j].im = c * a0.im - s * a1.im;
            psi[j + stride].re = s * a0.re + c * a1.re;
            psi[j + stride].im = s * a0.im + c * a1.im;
        }
}

static void qcv_apply_rz(qcv_complex *psi, int q, double theta) {
    double c = cos(theta * 0.5), s = sin(theta * 0.5);
    int stride = 1 << q;
    for (int i = 0; i < QCV_STATE_SIZE; i += (stride << 1))
        for (int j = i; j < i + stride; j++) {
            qcv_complex a0 = psi[j], a1 = psi[j + stride];
            /* bit=0: exp(-i*theta/2) = c - i*s ; bit=1: exp(+i*theta/2) */
            psi[j].re = c * a0.re + s * a0.im;
            psi[j].im = c * a0.im - s * a0.re;
            psi[j + stride].re = c * a1.re - s * a1.im;
            psi[j + stride].im = c * a1.im + s * a1.re;
        }
}

static void qcv_apply_cnot(qcv_complex *psi, int ctrl, int tgt) {
    int s_ctrl = 1 << ctrl, s_tgt = 1 << tgt;
    for (int i = 0; i < QCV_STATE_SIZE; i++) {
        if ((i & s_ctrl) && !(i & s_tgt)) {
            int j = i | s_tgt;
            qcv_complex tmp = psi[i];
            psi[i] = psi[j];
            psi[j] = tmp;
        }
    }
}

static double qcv_expectation(const qcv_complex *psi, int q) {
    int stride = 1 << q;
    double sum = 0.0;
    for (int i = 0; i < QCV_STATE_SIZE; i += (stride << 1))
        for (int j = i; j < i + stride; j++) {
            double p0 = psi[j].re * psi[j].re + psi[j].im * psi[j].im;
            double p1 = psi[j + stride].re * psi[j + stride].re +
                        psi[j + stride].im * psi[j + stride].im;
            sum += p0 - p1;
        }
    return sum;
}

/* Q1.15, round half away from zero, wrapping like int16. */
static int16_t qcv_q15(double z) {
    double v = z * 32768.0 + (z >= 0.0 ? 0.5 : -0.5);
    int64_t r = (int64_t)trunc(v);
    return (int16_t)((uint16_t)((uint32_t)r & 0xFFFFu));
}

/* The hash is a LITTLE-ENDIAN 256-bit number (hash[31] is most
 * significant). target[] is the same size number written MSB first. */
static int qcv_le_le_meets(const unsigned char hash[32], const unsigned char target[32]) {
    for (int i = 0; i < 32; i++) {
        if (hash[31 - i] < target[i]) return 1;
        if (hash[31 - i] > target[i]) return 0;
    }
    return 1;
}

/* Recompute the full QHash for (header, nonce) in FP64 and test it
 * against the full target. Returns 1 if the candidate is a valid share.
 * `header` is the 80-byte template (nonce field at bytes 76..79 is
 * overwritten). `target_be` is the 32-byte big-endian share target. */
int qhash_cpu_verify(const unsigned char header[80], uint32_t nonce,
                     const unsigned char target_be[32], unsigned char final_hash_out[32]) {
    unsigned char hdr[80];
    memcpy(hdr, header, 80);
    hdr[76] = (unsigned char)(nonce & 0xFF);
    hdr[77] = (unsigned char)((nonce >> 8) & 0xFF);
    hdr[78] = (unsigned char)((nonce >> 16) & 0xFF);
    hdr[79] = (unsigned char)((nonce >> 24) & 0xFF);

    uint32_t ntime = (uint32_t)hdr[68] | ((uint32_t)hdr[69] << 8) |
                     ((uint32_t)hdr[70] << 16) | ((uint32_t)hdr[71] << 24);
    int d = (ntime >= 1758762000u) ? 1 : 0;

    unsigned char initial[32];
    qcv_sha256(hdr, 80, initial);

    int nibbles[64];
    for (int i = 0; i < 32; i++) {
        nibbles[2 * i] = initial[i] >> 4;
        nibbles[2 * i + 1] = initial[i] & 0xF;
    }

    /* 1 MB per call. This must not be static: several threads verify at once. */
    qcv_complex *psi = calloc(QCV_STATE_SIZE, sizeof *psi);
    if (!psi) return 0;
    psi[0].re = 1.0;

    for (int l = 0; l < QCV_NUM_LAYERS; l++) {
        for (int i = 0; i < QCV_NUM_QUBITS; i++) {
            /* Interleaved RY then RZ per qubit, as in the node. */
            qcv_apply_ry(psi, i, (2.0 * nibbles[(2 * l * QCV_NUM_QUBITS + i) % 64] + d) * M_PI / 16.0);
            qcv_apply_rz(psi, i, (2.0 * nibbles[((2 * l + 1) * QCV_NUM_QUBITS + i) % 64] + d) * M_PI / 16.0);
        }
        for (int i = 0; i < QCV_NUM_QUBITS - 1; i++)
            qcv_apply_cnot(psi, i, i + 1);
    }

    unsigned char buf[64];
    memcpy(buf, initial, 32);
    int zeroes = 0;
    for (int i = 0; i < QCV_NUM_QUBITS; i++) {
        int16_t fixed = qcv_q15(qcv_expectation(psi, i));
        unsigned char lo = (unsigned char)(fixed & 0xFF);
        unsigned char hi = (unsigned char)((fixed >> 8) & 0xFF);
        if (lo == 0) zeroes++;
        if (hi == 0) zeroes++;
        buf[32 + i * 2] = lo;
        buf[32 + i * 2 + 1] = hi;
    }

    free(psi);

    /* Zero-byte rejection rule (node, TimeGated). */
    if ((zeroes == 32 && ntime >= 1753105444u) ||
        (zeroes >= 24 && ntime >= 1753305380u) ||
        (zeroes >= 8 && ntime >= 1754220531u)) {
        if (final_hash_out) memset(final_hash_out, 0xFF, 32);
        return 0;
    }

    unsigned char final_hash[32];
    qcv_sha256(buf, 64, final_hash);
    if (final_hash_out) memcpy(final_hash_out, final_hash, 32);
    return qcv_le_le_meets(final_hash, target_be);
}
