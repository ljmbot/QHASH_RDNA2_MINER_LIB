constant ulong INTERNAL_RC[22] = {
    0x97f7798a784ad863, 0xd1d2bf082f60d4f0, 0x69a377a79f9ad206, 0xa9d06906a3858e24, 0x295275001eede5b5, 0x5874e441117bd746, 0x8a084bbba8ed86cc, 0x3defd7645cde6425, 0x3998cfe6871cc137, 0x3e52ef8bca48314a, 0x964a209f85dc9ecc, 0x3fcc9ee82cc4577e, 0x8e79b4a5d0096d6d, 0x8492362ad2392556, 0xee72f470262574d6, 0x1e0e18496da2444a, 0x0f3a74bf215eaac6, 0x1b061b76a1c0ded3, 0x192c42d86803d7a6, 0xf6d49ff997ae0260, 0x3ec372e7a0fa3786, 0x5538cdf4f23445d3
};
constant ulong DIAG[12] = {
    0xc3b6c08e23ba9300, 0xd84b5de94a324fb6, 0x0d0c371c5b35b84f, 0x7964f570e7188037, 0x5daf18bbd996604b, 0x6743bc47b9595257, 0x5528b9362c59bb70, 0xac45e25b7127b68b, 0xa2077d7dfbb606b5, 0xf3faac6faee378ae, 0x0c6388b51545e883, 0xd27dbb6944917b60
};
constant ulong INIT_RC[4][12] = {
    {0xc002e770975b1607, 0xbca51a8dfe14593a, 0x72938dfbe774f7f9, 0xe4f2fe29e03234ac, 0xd5e0ba2f541b6449, 0xec33b868f3cc46c1, 0x486dcb55419d475a, 0x6c1cb2a358cc24f1, 0xe3f30d509a1436bb, 0xd9a64f068dca7c29, 0xe59b3f57aabba1ae, 0x2a3dd4505b478fdc},
    {0xada1f8dc7676ed25, 0x2711aa8b5509d516, 0x4ae6acd0c9c92897, 0x56eb3d6b5256d67a, 0x1f7a9d55923bf51e, 0x3600427d397a7f68, 0xe5076df75b72c3d0, 0xfcd59aa12c6090ad, 0xcd895e8c68b57a9e, 0x41df7ef9d730ae3e, 0xee3e2b889abe977d, 0xd29bb7edbeb9c405},
    {0x7d5c08eef608e382, 0x89ae889caaf0802c, 0xb35a8e976d2af617, 0xdb14234eafaf5173, 0x78f04462d48b1c98, 0x265293b0e47ce88a, 0x999a649b69b9d32f, 0x64b0a186698e01d3, 0xee0b22d0dfae8bb8, 0x4fd53e50ca04a7ee, 0x5762bfe181f25047, 0xf51593e2beb5e3bd},
    {0x1e5e2b5760e32477, 0x622462a1f9aaaeed, 0xaa284b3ecdb222ae, 0x63c8e72f542bf3fc, 0x3ba588cacb43b5e0, 0x23eda6f3c99150dd, 0xaad3bea4baac9a5a, 0xe9da8d699b94184a, 0xcdb13f4cd93e024c, 0x902cbd0956f655e3, 0x5b4e40ffc759532f, 0xde795c20a2357af7},
};
constant ulong TERM_RC[4][12] = {
    {0x7b72c539e0ea4c6e, 0x144573dae2ce9976, 0x802028b68f35fc88, 0x6d36c5022c4fe7c2, 0xa205d0ffa9b9def3, 0xf6e7e38b1ea6ba2f, 0x34f7909ae5258d64, 0xb0464d9d77b97fca, 0x64ddb9d5de7e00a6, 0x0ed0d75c27975d97, 0x1cbb36f11127338b, 0x6673e505cfd0b6ba},
    {0x605f902830872e01, 0x3fd5eb927e95fe4f, 0xe81025b5a24c69cd, 0xf7d0ce75de23f74e, 0xf39942b6a8585089, 0x6d808a08f7b71df6, 0xf8806b6588f49a8b, 0x57df2d8c2a32107a, 0x16e7c2074d654a2d, 0x213de241fcf33835, 0xb0f2b8905a0976f6, 0xd8e3cf2bbd355417},
    {0xe498691679d9330f, 0x763b45d2a3821b28, 0x0908bf65eb0a1f0d, 0x7691eb2d194b24f4, 0x0e43551233ae13b2, 0x93c393dbfc2fe76f, 0x98f607485d48cdea, 0xe3d95f30309819c0, 0x1ef581a93eaf6acf, 0x0b24c1b7a030fca4, 0x624370be5670b327, 0x5f1e28615a11e486},
    {0xfe04051f909e042b, 0x7257e5b147fd3803, 0xe6ae134bb82f2e78, 0x5711fd5cf4784511, 0xf83a42660c08c0bc, 0x2cd8c96d9a3ce855, 0x7d2ffb1bb0e17271, 0x85ae1528caea3811, 0x52a345d5c7adb0b8, 0x504c4c51f3faee94, 0xbce34a649cfccaf9, 0xe0a3389266fb6dc9},
};

/* qhash_poseidon.cl — Poseidon2 (Goldilocks, width 12) search kernel
 * for the Unmineable Quantus login protocol.
 *
 * Host precomputes the sponge state after absorbing header[32] ||
 * nonce_high[32] (2 blocks, qtc_poseidon_absorb_prefix). Each work-item
 * absorbs the searched nonce_low[32] (counter in its last 8 bytes),
 * finalizes, squeezes twice, and reports candidates whose first bytes
 * are <= the target prefix; the CPU verifier checks the full 512-bit
 * hash. Output: out[0..3] = candidate count (u32 LE), then up to 63
 * 64-byte nonces (nonce_high || nonce_low). */
#define P_GOLD 0xFFFFFFFF00000001UL

static inline ulong gl_add(ulong a, ulong b) {
    return (a >= P_GOLD - b) ? (a - (P_GOLD - b)) : (a + b);
}
/* a*b mod P via a (hi, lo) 128-bit accumulator; 2^64 == 2^32 - 1,
 * 2^96 == -1 (mod P). */
typedef struct { ulong lo, hi; } u128;
static inline u128 acc_add(u128 a, u128 b) {
    ulong nl = a.lo + b.lo;
    if (nl < a.lo) a.hi++;
    a.hi += b.hi;
    a.lo = nl;
    return a;
}
static inline u128 acc_shl32(u128 a) {
    return (u128){ a.lo << 32, a.hi * 0x100000000UL + (a.lo >> 32) };
}
static inline u128 acc_sub(u128 a, u128 b) {
    ulong nl = a.lo - b.lo;
    if (nl > a.lo) a.hi--;
    a.hi -= b.hi;
    a.lo = nl;
    return a;
}
static inline ulong gl_mul(ulong a, ulong b) {
    ulong a0 = (uint)a, a1 = a >> 32, b0 = (uint)b, b1 = b >> 32;
    u128 acc = (u128){ a0 * b0, 0 };
    acc = acc_add(acc, acc_shl32((u128){ a0 * b1, 0 }));
    acc = acc_add(acc, acc_shl32((u128){ a1 * b0, 0 }));
    acc = acc_add(acc, (u128){ 0, a1 * b1 });
    /* Fold hi once: acc == lo + hi*(2^32 - 1) (mod P), hi2 < 2^32. */
    u128 fold = acc_sub(acc_shl32((u128){ acc.hi, 0 }), (u128){ acc.hi, 0 });
    u128 v = acc_add((u128){ acc.lo, 0 }, fold);
    ulong r = v.lo + v.hi * 0xFFFFFFFFUL;
    if (r < v.lo) r += 0xFFFFFFFFUL; /* second 2^64 fold */
    if (r >= P_GOLD) r -= P_GOLD;
    return r;
}
static inline ulong gl_exp7(ulong x) {
    ulong x2 = gl_mul(x, x);
    ulong x3 = gl_mul(x2, x);
    ulong x4 = gl_mul(x2, x2);
    return gl_mul(x3, x4);
}
static inline void ext_linear(ulong s[12]) {
    for (int c = 0; c < 3; c++) {
        ulong x0 = s[4*c], x1 = s[4*c+1], x2 = s[4*c+2], x3 = s[4*c+3];
        ulong t01 = gl_add(x0, x1), t23 = gl_add(x2, x3);
        ulong t0123 = gl_add(t01, t23);
        ulong t01123 = gl_add(t0123, x1);
        ulong t01233 = gl_add(t0123, x3);
        s[4*c+3] = gl_add(t01233, gl_add(x0, x0));
        s[4*c+1] = gl_add(t01123, gl_add(x2, x2));
        s[4*c+0] = gl_add(t01123, t01);
        s[4*c+2] = gl_add(t01233, t23);
    }
    ulong sums[4];
    for (int k = 0; k < 4; k++)
        sums[k] = gl_add(gl_add(s[k], s[k+4]), s[k+8]);
    for (int i = 0; i < 12; i++) s[i] = gl_add(s[i], sums[i % 4]);
}
static inline void ext_round(ulong s[12], constant ulong rc[12]) {
    for (int i = 0; i < 12; i++) s[i] = gl_exp7(gl_add(s[i], rc[i]));
    ext_linear(s);
}
static inline void int_round(ulong s[12], ulong rc) {
    s[0] = gl_exp7(gl_add(s[0], rc));
    ulong sum = s[0];
    for (int i = 1; i < 12; i++) sum = gl_add(sum, s[i]);
    for (int i = 0; i < 12; i++) s[i] = gl_add(sum, gl_mul(s[i], DIAG[i]));
}
static inline void permute(ulong s[12]) {
    ext_linear(s);
    for (int r = 0; r < 4; r++) ext_round(s, INIT_RC[r]);
    for (int r = 0; r < 22; r++) int_round(s, INTERNAL_RC[r]);
    for (int r = 0; r < 4; r++) ext_round(s, TERM_RC[r]);
}

__kernel void qtc_poseidon_search(__constant ulong state_in[12],
                                  __constant uchar nonce_high[32],
                                  ulong batch_base,
                                  uint target_hi,
                                  uchar target_b4,
                                  __global uchar *out) {
    ulong counter = batch_base + get_global_id(0);
    ulong s[12];
    for (int i = 0; i < 12; i++) s[i] = state_in[i];
    uchar low[32];
    for (int i = 0; i < 32; i++) low[i] = 0;
    for (int i = 0; i < 8; i++) low[24 + i] = (uchar)(counter >> (8 * i));
    for (int i = 0; i < 8; i++) {
        ulong felt = (ulong)low[4*i] | ((ulong)low[4*i+1] << 8) |
                     ((ulong)low[4*i+2] << 16) | ((ulong)low[4*i+3] << 24);
        s[i] = gl_add(s[i], felt);
    }
    permute(s);
    s[0] = gl_add(s[0], 1UL); /* terminator felt */
    s[1] = gl_add(s[1], 1UL); /* finalize marker */
    permute(s);
    ulong d0 = s[0];
    uint first4 = ((d0 & 0xFFUL) << 24) | ((d0 >> 8 & 0xFFUL) << 16) |
                  ((d0 >> 16 & 0xFFUL) << 8) | ((d0 >> 24) & 0xFFUL);
    if (first4 > target_hi) return;
    if (first4 == target_hi && (uchar)(d0 >> 32) > target_b4) return;
    uint idx = atomic_add((__global uint *)out, 1);
    if (idx >= 63) return;
    for (int i = 0; i < 32; i++) out[4 + idx * 64 + i] = nonce_high[i];
    for (int i = 0; i < 32; i++) out[4 + idx * 64 + 32 + i] = low[i];
}

__kernel void qtc_poseidon_permute_test(__global ulong *inout) {
    ulong s[12];
    for (int i = 0; i < 12; i++) s[i] = inout[i];
    permute(s);
    for (int i = 0; i < 12; i++) inout[i] = s[i];
}

__kernel void qtc_poseidon_mul_test(__global const ulong *in, __global ulong *out) {
    uint id = get_global_id(0);
    out[id] = gl_mul(in[2 * id], in[2 * id + 1]);
}
