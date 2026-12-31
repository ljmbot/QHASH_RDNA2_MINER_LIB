/* qhash_poseidon_v4.cl - Poseidon2 (Goldilocks, width 12) search kernel.
 * Same kernel names, arguments and output layout as qhash_poseidon.cl.
 *
 *  - Field values are kept "loose": any u64 congruent mod P. Only the final
 *    compare and the test kernels canonicalise.
 *  - Multiplies are written as (ulong)u32 * u32 + addend, so the AMD compiler
 *    emits one v_mad_u64_u32 instead of v_mul_lo_u32 + v_mul_hi_u32.
 *  - The reduction uses only 32-bit add/subtract with carry (no multiply).
 *  - Linear layers add into a 96-bit accumulator and reduce once per element.
 *  - Round constants are added inside the previous layer's reduction.
 *  - One copy of the permutation, run twice, with rounds left as loops.
 *
 * Build options:
 *   -DFAST_REDUCE     ignore carries and borrows that almost never happen. A
 *                     hash is then wrong a few times in a million; the
 *                     CPU verifier must stay on. Edge-value tests fail by
 *                     design in this mode.
 *   -DNO_ADDC         do not use __builtin_addc / __builtin_subc.
 *   -DNO_BARRIER      leave out the empty inline asm in add().
 */

/* S-box constants of the first half. Row 4 is the first internal round's. */
constant ulong RC_FIRST[5][12] = {
  {
    0xc002e770975b1607, 0xbca51a8dfe14593a, 0x72938dfbe774f7f9, 0xe4f2fe29e03234ac,
    0xd5e0ba2f541b6449, 0xec33b868f3cc46c1, 0x486dcb55419d475a, 0x6c1cb2a358cc24f1,
    0xe3f30d509a1436bb, 0xd9a64f068dca7c29, 0xe59b3f57aabba1ae, 0x2a3dd4505b478fdc
  },
  {
    0xada1f8dc7676ed25, 0x2711aa8b5509d516, 0x4ae6acd0c9c92897, 0x56eb3d6b5256d67a,
    0x1f7a9d55923bf51e, 0x3600427d397a7f68, 0xe5076df75b72c3d0, 0xfcd59aa12c6090ad,
    0xcd895e8c68b57a9e, 0x41df7ef9d730ae3e, 0xee3e2b889abe977d, 0xd29bb7edbeb9c405
  },
  {
    0x7d5c08eef608e382, 0x89ae889caaf0802c, 0xb35a8e976d2af617, 0xdb14234eafaf5173,
    0x78f04462d48b1c98, 0x265293b0e47ce88a, 0x999a649b69b9d32f, 0x64b0a186698e01d3,
    0xee0b22d0dfae8bb8, 0x4fd53e50ca04a7ee, 0x5762bfe181f25047, 0xf51593e2beb5e3bd
  },
  {
    0x1e5e2b5760e32477, 0x622462a1f9aaaeed, 0xaa284b3ecdb222ae, 0x63c8e72f542bf3fc,
    0x3ba588cacb43b5e0, 0x23eda6f3c99150dd, 0xaad3bea4baac9a5a, 0xe9da8d699b94184a,
    0xcdb13f4cd93e024c, 0x902cbd0956f655e3, 0x5b4e40ffc759532f, 0xde795c20a2357af7
  },
  {
    0x97f7798a784ad863, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000,
    0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000,
    0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000
  }
};
/* TERM_RC[0], added after the last internal round. */
constant ulong RC_TERM0[12] = {
    0x7b72c539e0ea4c6e, 0x144573dae2ce9976, 0x802028b68f35fc88, 0x6d36c5022c4fe7c2,
    0xa205d0ffa9b9def3, 0xf6e7e38b1ea6ba2f, 0x34f7909ae5258d64, 0xb0464d9d77b97fca,
    0x64ddb9d5de7e00a6, 0x0ed0d75c27975d97, 0x1cbb36f11127338b, 0x6673e505cfd0b6ba
};
/* TERM_RC[1..3], then zeros for the final linear layer. */
constant ulong RC_SECOND[4][12] = {
  {
    0x605f902830872e01, 0x3fd5eb927e95fe4f, 0xe81025b5a24c69cd, 0xf7d0ce75de23f74e,
    0xf39942b6a8585089, 0x6d808a08f7b71df6, 0xf8806b6588f49a8b, 0x57df2d8c2a32107a,
    0x16e7c2074d654a2d, 0x213de241fcf33835, 0xb0f2b8905a0976f6, 0xd8e3cf2bbd355417
  },
  {
    0xe498691679d9330f, 0x763b45d2a3821b28, 0x0908bf65eb0a1f0d, 0x7691eb2d194b24f4,
    0x0e43551233ae13b2, 0x93c393dbfc2fe76f, 0x98f607485d48cdea, 0xe3d95f30309819c0,
    0x1ef581a93eaf6acf, 0x0b24c1b7a030fca4, 0x624370be5670b327, 0x5f1e28615a11e486
  },
  {
    0xfe04051f909e042b, 0x7257e5b147fd3803, 0xe6ae134bb82f2e78, 0x5711fd5cf4784511,
    0xf83a42660c08c0bc, 0x2cd8c96d9a3ce855, 0x7d2ffb1bb0e17271, 0x85ae1528caea3811,
    0x52a345d5c7adb0b8, 0x504c4c51f3faee94, 0xbce34a649cfccaf9, 0xe0a3389266fb6dc9
  },
  {
    0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000,
    0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000,
    0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000
  }
};
constant ulong INTERNAL_RC[22] = {
    0x97f7798a784ad863, 0xd1d2bf082f60d4f0, 0x69a377a79f9ad206, 0xa9d06906a3858e24,
    0x295275001eede5b5, 0x5874e441117bd746, 0x8a084bbba8ed86cc, 0x3defd7645cde6425,
    0x3998cfe6871cc137, 0x3e52ef8bca48314a, 0x964a209f85dc9ecc, 0x3fcc9ee82cc4577e,
    0x8e79b4a5d0096d6d, 0x8492362ad2392556, 0xee72f470262574d6, 0x1e0e18496da2444a,
    0x0f3a74bf215eaac6, 0x1b061b76a1c0ded3, 0x192c42d86803d7a6, 0xf6d49ff997ae0260,
    0x3ec372e7a0fa3786, 0x5538cdf4f23445d3
};
constant ulong DIAG[12] = {
    0xc3b6c08e23ba9300, 0xd84b5de94a324fb6, 0x0d0c371c5b35b84f, 0x7964f570e7188037,
    0x5daf18bbd996604b, 0x6743bc47b9595257, 0x5528b9362c59bb70, 0xac45e25b7127b68b,
    0xa2077d7dfbb606b5, 0xf3faac6faee378ae, 0x0c6388b51545e883, 0xd27dbb6944917b60
};

#define P_GOLD 0xFFFFFFFF00000001UL
/* Without this the AMD compiler makes real function calls in the hot loop. */
#define INL      static inline __attribute__((always_inline))
#define NOUNROLL __attribute__((opencl_unroll_hint(1)))

#define LO32(x) ((uint)(x))
#define HI32(x) ((uint)((x) >> 32))
#define JOIN(hi, lo) (((ulong)(hi) << 32) | (ulong)(lo))

#if !defined(NO_ADDC) && defined(__has_builtin)
#if __has_builtin(__builtin_addc) && __has_builtin(__builtin_subc)
#define HAVE_ADDC 1
#endif
#endif

/* ---- reduction: lo + 2^64*hi (mod P), result loose ----
 * 2^64 == 2^32 - 1 and 2^96 == -1, so with hi = hh:hl the value is
 * lo - hh + hl*2^32 - hl. */
#if defined(HAVE_ADDC) && defined(FAST_REDUCE)
/* r = lo + hl*2^32 - (hh + hl) + c*(2^32-1), c being the carry of the first
 * add. Six instructions: hh + hl + c is one three-input add. A final wrap
 * needs a near-zero high word (about 2^-31 per call) and is ignored. */
INL ulong red128(ulong lo, ulong hi) {
    uint hl = LO32(hi), hh = HI32(hi);
    uint c, k, b, d;
    uint u = __builtin_addc(HI32(lo), hl, 0u, &c);
    uint t = __builtin_addc(hh, hl, c, &k);
    uint r0 = __builtin_subc(LO32(lo), t, 0u, &b);
    uint r1 = __builtin_addc(u, 0u, c, &d);
    r1 = __builtin_subc(r1, 0u, b, &d);
    r1 = __builtin_subc(r1, 0u, k, &d);
    return JOIN(r1, r0);
}
#elif defined(HAVE_ADDC)
INL ulong red128(ulong lo, ulong hi) {
    uint hl = LO32(hi), hh = HI32(hi);
    uint b0, b1, b3, c0, c1, c2;
    uint r0 = __builtin_subc(LO32(lo), hh, 0u, &b0);
    uint r1 = __builtin_subc(HI32(lo), 0u, b0, &b1);
#ifndef FAST_REDUCE
    {   /* borrowed 2^64: subtract 2^32-1 to compensate (cannot borrow again) */
        uint b2;
        r0 = __builtin_subc(r0, 0u - b1, 0u, &b2);
        r1 -= b2;
    }
#endif
    uint t0 = __builtin_subc(0u, hl, 0u, &b3);      /* t = hl * (2^32-1) */
    uint t1 = hl - b3;
    r0 = __builtin_addc(r0, t0, 0u, &c0);
    r1 = __builtin_addc(r1, t1, c0, &c1);
    r0 = __builtin_addc(r0, 0u - c1, 0u, &c2);      /* carried: add 2^32-1 */
    r1 += c2;
    return JOIN(r1, r0);
}
#else
INL ulong red128(ulong lo, ulong hi) {
    uint hl = LO32(hi), hh = HI32(hi);
    ulong r = lo - hh;
#ifndef FAST_REDUCE
    r -= (ulong)(0u - (uint)(lo < hh));
#endif
    ulong t = ((ulong)hl << 32) - hl;
    ulong s = r + t;
    return s + (ulong)(0u - (uint)(s < t));
}
#endif

/* a*b + (c2:c1:c0), reduced. c1 and c2 enter as the addend of the a1*b0
 * multiply-add. Requires c2 <= 64 and, when c2 != 0, LO32(b) <= 0xFFFFFF00
 * (true for every DIAG entry). */
INL ulong gl_muladd(ulong a, ulong b, uint c0, uint c1, uint c2) {
    uint a0 = LO32(a), a1 = HI32(a), b0 = LO32(b), b1 = HI32(b);
    ulong t0 = (ulong)a0 * b0 + c0;
    ulong t1 = (ulong)a0 * b1 + HI32(t0);
    ulong t2 = (ulong)a1 * b0 + JOIN(c2, c1);
    t2 += LO32(t1);
    ulong t3 = (ulong)a1 * b1 + ((ulong)HI32(t1) + HI32(t2));
    return red128(JOIN(LO32(t2), LO32(t0)), t3);
}

INL ulong gl_mul(ulong a, ulong b) {
    return gl_muladd(a, b, 0u, 0u, 0u);
}

/* Three multiplies: the cross product is added twice with explicit carries,
 * which stops the compiler folding it back into two multiply-adds. */
#ifdef HAVE_ADDC
INL ulong gl_sqr(ulong a) {
    uint a0 = LO32(a), a1 = HI32(a);
    ulong p00 = (ulong)a0 * a0;
    ulong p01 = (ulong)a0 * a1;
    ulong p11 = (ulong)a1 * a1;
    uint c1, c2, c3, c4, d;
    uint r1 = __builtin_addc(HI32(p00), LO32(p01), 0u, &c1);
    r1 = __builtin_addc(r1, LO32(p01), 0u, &c2);
    uint r2 = __builtin_addc(LO32(p11), HI32(p01), c1, &c3);
    r2 = __builtin_addc(r2, HI32(p01), c2, &c4);
    uint r3 = __builtin_addc(HI32(p11), 0u, c3, &d);
    r3 = __builtin_addc(r3, 0u, c4, &d);
    return red128(JOIN(r1, LO32(p00)), JOIN(r3, r2));
}
#else
INL ulong gl_sqr(ulong a) {
    uint a0 = LO32(a), a1 = HI32(a);
    ulong t0 = (ulong)a0 * a0;
    ulong m  = (ulong)a0 * a1;
    ulong t1 = m + HI32(t0);
    ulong t2 = m + LO32(t1);
    ulong t3 = (ulong)a1 * a1 + HI32(t1);
    t3 += HI32(t2);
    return red128(JOIN(LO32(t2), LO32(t0)), t3);
}
#endif

INL ulong gl_exp7(ulong x) {
    ulong x2 = gl_sqr(x);
    ulong x3 = gl_mul(x2, x);
    ulong x4 = gl_sqr(x2);
    return gl_mul(x3, x4);
}

/* ---- 96-bit accumulator ---- */
typedef struct { uint w0, w1, w2; } acc;

INL acc acc_of(ulong x) {
    acc r = { LO32(x), HI32(x), 0u };
    return r;
}
/* Emits no instructions. It stops LLVM re-associating the carry adds into
 * longer sequences; compiled out for non-AMD targets. */
#if defined(__AMDGCN__) && !defined(NO_BARRIER)
#define KEEP(r) __asm__("" : "+v"((r).w0), "+v"((r).w1), "+v"((r).w2))
#else
#define KEEP(r) do {} while (0)
#endif

#ifdef HAVE_ADDC
INL acc add(acc a, acc b) {
    acc r;
    uint c0, c1, c2;
    r.w0 = __builtin_addc(a.w0, b.w0, 0u, &c0);
    r.w1 = __builtin_addc(a.w1, b.w1, c0, &c1);
    r.w2 = __builtin_addc(a.w2, b.w2, c1, &c2);
    KEEP(r);
    return r;
}
#else
INL acc add(acc a, acc b) {
    ulong x = JOIN(a.w1, a.w0), s = x + JOIN(b.w1, b.w0);
    acc r = { LO32(s), HI32(s), a.w2 + b.w2 + (uint)(s < x) };
    return r;
}
#endif

/* w2 <= 64 everywhere, so the carry can only happen once. */
#if defined(HAVE_ADDC) && defined(FAST_REDUCE)
INL ulong red96(acc a) {
    uint b, d;
    uint r0 = __builtin_subc(a.w0, a.w2, 0u, &b);
    uint r1 = __builtin_subc(a.w1 + a.w2, 0u, b, &d);
    return JOIN(r1, r0);
}
#else
INL ulong red96(acc a) {
    ulong t = ((ulong)a.w2 << 32) - a.w2;
    ulong s = JOIN(a.w1, a.w0) + t;
#ifndef FAST_REDUCE
    s += (ulong)(0u - (uint)(s < t));
#endif
    return s;
}
#endif

INL ulong gl_add_loose(ulong a, ulong b) {
    return red96(add(acc_of(a), acc_of(b)));
}

/* M4 on each 4-chunk, then add the column sums. y[] <= 7 * 2^64. */
#define M4(c) do {                                                   \
    acc x0 = acc_of(s[4*(c)+0]), x1 = acc_of(s[4*(c)+1]);            \
    acc x2 = acc_of(s[4*(c)+2]), x3 = acc_of(s[4*(c)+3]);            \
    acc t01 = add(x0, x1), t23 = add(x2, x3), all = add(t01, t23);   \
    acc a = add(all, x1), b = add(all, x3);                          \
    y[4*(c)+0] = add(a, t01);                                        \
    y[4*(c)+1] = add(a, add(x2, x2));                                \
    y[4*(c)+2] = add(b, t23);                                        \
    y[4*(c)+3] = add(b, add(x0, x0));                                \
} while (0)

#define COLSUM(k) add(add(y[k], y[(k)+4]), y[(k)+8])

/* s = M_ext * s + rc */
INL void ext_linear(ulong s[12], constant ulong *rc) {
    acc y[12];
    M4(0); M4(1); M4(2);
    acc c0 = COLSUM(0), c1 = COLSUM(1), c2 = COLSUM(2), c3 = COLSUM(3);
#define OUT(i, col) s[i] = red96(add(add(y[i], col), acc_of(rc[i])))
    OUT(0, c0); OUT(1, c1); OUT(2,  c2); OUT(3,  c3);
    OUT(4, c0); OUT(5, c1); OUT(6,  c2); OUT(7,  c3);
    OUT(8, c0); OUT(9, c1); OUT(10, c2); OUT(11, c3);
#undef OUT
}

#define SBOX_ALL do {                                              \
    s[0] = gl_exp7(s[0]); s[1]  = gl_exp7(s[1]);                   \
    s[2] = gl_exp7(s[2]); s[3]  = gl_exp7(s[3]);                   \
    s[4] = gl_exp7(s[4]); s[5]  = gl_exp7(s[5]);                   \
    s[6] = gl_exp7(s[6]); s[7]  = gl_exp7(s[7]);                   \
    s[8] = gl_exp7(s[8]); s[9]  = gl_exp7(s[9]);                   \
    s[10] = gl_exp7(s[10]); s[11] = gl_exp7(s[11]);                \
} while (0)

/* Internal round. s[0] already holds its round constant; rc_next is added
 * to s[0] for the following round. */
INL void int_round(ulong s[12], ulong rc_next) {
    ulong x = gl_exp7(s[0]);
    acc sum = acc_of(x);
#define S(i) sum = add(sum, acc_of(s[i]))
    S(1); S(2); S(3); S(4); S(5); S(6); S(7); S(8); S(9); S(10); S(11);
#undef S
    acc sum0 = add(sum, acc_of(rc_next));
    s[0] = gl_muladd(x, DIAG[0], sum0.w0, sum0.w1, sum0.w2);
#define D(i) s[i] = gl_muladd(s[i], DIAG[i], sum.w0, sum.w1, sum.w2)
    D(1); D(2); D(3); D(4); D(5); D(6); D(7); D(8); D(9); D(10); D(11);
#undef D
}

INL void permute(ulong s[12]) {
    /* The initial linear layer has no constant of its own: add the first
     * round's constants to its output. */
    ext_linear(s, RC_FIRST[0]);
    NOUNROLL for (int r = 0; r < 4; r++) {
        SBOX_ALL;
        ext_linear(s, RC_FIRST[r + 1]);
    }
    NOUNROLL for (int r = 0; r < 22; r++)
        int_round(s, r < 21 ? INTERNAL_RC[r + 1] : 0UL);
#define T(i) s[i] = gl_add_loose(s[i], RC_TERM0[i])
    T(0); T(1); T(2); T(3); T(4); T(5); T(6); T(7); T(8); T(9); T(10); T(11);
#undef T
    NOUNROLL for (int r = 0; r < 4; r++) {
        SBOX_ALL;
        ext_linear(s, RC_SECOND[r]);
    }
}

INL ulong canon(ulong x) { return x >= P_GOLD ? x - P_GOLD : x; }

__kernel void qtc_poseidon_search(__constant ulong state_in[12],
                                  __constant uchar nonce_high[32],
                                  ulong batch_base,
                                  uint target_hi,
                                  uchar target_b4,
                                  __global uchar *out) {
    ulong counter = batch_base + get_global_id(0);
    ulong s[12];
#define L(i) s[i] = state_in[i]
    L(0); L(1); L(2); L(3); L(4); L(5); L(6); L(7); L(8); L(9); L(10); L(11);
#undef L
    /* nonce_low is zero apart from the counter, which is felts 6 and 7. */
    s[6] = gl_add_loose(s[6], (ulong)LO32(counter));
    s[7] = gl_add_loose(s[7], (ulong)HI32(counter));

    NOUNROLL for (int p = 0; p < 2; p++) {
        permute(s);
        uint one = (uint)(p == 0);
        s[0] = gl_add_loose(s[0], (ulong)one);   /* terminator felt */
        s[1] = gl_add_loose(s[1], (ulong)one);   /* finalize marker */
    }
    ulong d0 = canon(s[0]);

    uint first4 = as_uint(as_uchar4(LO32(d0)).s3210);
    if (first4 > target_hi) return;
    if (first4 == target_hi && (uchar)(d0 >> 32) > target_b4) return;
    uint idx = atomic_add((volatile __global uint *)out, 1);
    if (idx >= 63) return;
    __global uchar *dst = out + 4 + idx * 64;
    for (int i = 0; i < 32; i++) dst[i] = nonce_high[i];
    for (int i = 0; i < 24; i++) dst[32 + i] = 0;
    for (int i = 0; i < 8; i++) dst[56 + i] = (uchar)(counter >> (8 * i));
}

__kernel void qtc_poseidon_permute_test(__global ulong *inout) {
    __global ulong *io = inout + 12 * get_global_id(0);
    ulong s[12];
    for (int i = 0; i < 12; i++) s[i] = io[i];
    permute(s);
    for (int i = 0; i < 12; i++) io[i] = canon(s[i]);
}

__kernel void qtc_poseidon_mul_test(__global const ulong *in, __global ulong *out) {
    uint id = get_global_id(0);
    out[id] = canon(gl_mul(in[2 * id], in[2 * id + 1]));
}
