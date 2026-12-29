// QHash search kernel prototype v2 for RDNA2 (gfx1030). One work-item per nonce.
// Build with -cl-finite-math-only (gives one-instruction rounding).
// Add -DCOMPACT if the driver compiler emits more than about 32 KB of code.
// State-vector simulation is replaced by the exact 4-variable recurrence for the
// fixed 2-layer, 16-qubit circuit. No global memory traffic except the (rare) result.
// Not yet run on a physical GPU: see the accompanying report.
//
// Host contract
//   midstate[0..7]  SHA-256 state after header bytes 0..63
//   state3, pre     nonce-independent start of the next block (sha256_prefix in qtc_idle.c)
//   tail0..2        header bytes 64..75 as big-endian words
//   nonce           = get_global_id(0); header bytes 76..79 hold it little-endian
//   gpair[256]      index (a<<4)|b : (cos A, sin A cos B, sin A sin B, 0)   A,B = (2n+d)*pi/16
//   gsingle[16]     (cos G, sin G)                                          d = 1 if nTime >= 1758762000
//   target_hi       top 32 bits of the little-endian 256-bit share target
//   out[0] = candidate count, out[1..] = nonces. Host zeroes out[0] and MUST re-verify
//   every candidate on the CPU (with an FP64 verifier: FP32 rounding, full target, zero-byte rule).

#define AI __attribute__((always_inline)) static inline
#ifndef WGSIZE
#define WGSIZE 256
#endif

__constant uint K[64] = {
0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};

#define ROR(x,n) rotate((uint)(x), (uint)(32-(n)))          // -> v_alignbit_b32
#define BS0(x) (ROR(x,2)^ROR(x,13)^ROR(x,22))
#define BS1(x) (ROR(x,6)^ROR(x,11)^ROR(x,25))
#define SS0(x) (ROR(x,7)^ROR(x,18)^((x)>>3))
#define SS1(x) (ROR(x,17)^ROR(x,19)^((x)>>10))
#define CH(e,f,g)  bitselect((g),(f),(e))                   // -> v_bfi_b32
#define MAJ(a,b,c) bitselect((a),(b),(a)^(c))               // -> v_xor + v_bfi

// Run `rounds` SHA-256 rounds. w is the 16-word circular schedule.
AI void sha_rounds(uint v[8], uint w[16], const int rounds)
{
    #pragma unroll
    for (int i = 0; i < rounds; i++) {
        if (i >= 16)
            w[i&15] += SS0(w[(i+1)&15]) + w[(i+9)&15] + SS1(w[(i+14)&15]);
        uint a=v[(64-i)&7], b=v[(65-i)&7], c=v[(66-i)&7];
        uint e=v[(68-i)&7], f=v[(69-i)&7], g=v[(70-i)&7];
        uint t1 = v[(71-i)&7] + BS1(e) + CH(e,f,g) + (K[i] + w[i&15]);
        v[(67-i)&7] += t1;
        v[(71-i)&7]  = t1 + BS0(a) + MAJ(a,b,c);
    }
}


#define ROUND(i, kw) { \
    uint a=v[(64-(i))&7], b=v[(65-(i))&7], c=v[(66-(i))&7]; \
    uint e=v[(68-(i))&7], f=v[(69-(i))&7], g=v[(70-(i))&7]; \
    uint t1 = v[(71-(i))&7] + BS1(e) + CH(e,f,g) + (kw); \
    v[(67-(i))&7] += t1; \
    v[(71-(i))&7]  = t1 + BS0(a) + MAJ(a,b,c); }

#ifdef COMPACT
// Smaller code: rounds 16+ run as a loop of 16 (K read by the scalar unit), and the
// padding block uses precomputed K+W with no message schedule.
__constant uint KW_PAD[64] = {
0xc28a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf374,
0x649b69c1,0xf0fe4786,0x0fe1edc6,0x240cf254,0x4fe9346f,0x6cc984be,0x61b9411e,0x16f988fa,
0xf2c65152,0xa88e5a6d,0xb019fc65,0xb9d99ec7,0x9a1231c3,0xe70eeaa0,0xfdb1232b,0xc7353eb0,
0x3069bad5,0xcb976d5f,0x5a0f118f,0xdc1eeefd,0x0a35b689,0xde0b7a04,0x58f4ca9d,0xe15d5b16,
0x007f3e86,0x37088980,0xa507ea32,0x6fab9537,0x17406110,0x0d8cd6f1,0xcdaa3b6d,0xc0bbbe37,
0x83613bda,0xdb48a363,0x0b02e931,0x6fd15ca7,0x521afaca,0x31338431,0x6ed41a95,0x6d437890,
0xc39c91f2,0x9eccabbd,0xb5c9a0e6,0x532fb63c,0xd2c741c6,0x07237ea3,0xa4954b68,0x4c191d76};

AI void sha_loop64(uint v[8], uint w[16])
{
    #pragma unroll
    for (int j = 0; j < 16; j++) ROUND(j, K[j] + w[j]);
    #pragma unroll 1
    for (int base = 16; base < 64; base += 16) {
        #pragma unroll
        for (int j = 0; j < 16; j++) {
            w[j] += SS0(w[(j+1)&15]) + w[(j+9)&15] + SS1(w[(j+14)&15]);
            ROUND(j, K[base+j] + w[j]);
        }
    }
}

AI void sha_loop_pad61(uint v[8])
{
    #pragma unroll 1
    for (int base = 0; base < 56; base += 8) {
        #pragma unroll
        for (int j = 0; j < 8; j++) ROUND(j, KW_PAD[base+j]);
    }
    #pragma unroll
    for (int j = 0; j < 5; j++) ROUND(j, KW_PAD[56+j]);
}
#define SHA64(v,w)  sha_loop64(v,w)
#else
#define SHA64(v,w)  sha_rounds(v,w,64)
#endif

// First block of the header pass (second SHA-256 chunk). The host has already
// done rounds 0..2 and all of round 3 except adding W3, plus the nonce-free
// parts of W16..W19 (see sha256_prefix in qtc_idle.c).
//   pre = (W16, W17, W2 + s1(W16), s0(0x80000000) + s1(W17))
#define SCHED(i) w[(i)&15] += SS0(w[((i)+1)&15]) + w[((i)+9)&15] + SS1(w[((i)+14)&15])
AI void sha_first(uint v[8], uint w[16], const uint4 pre)
{
    v[0] += w[3]; v[4] += w[3];                     // rest of round 3
    #pragma unroll
    for (int i = 4; i < 16; i++) ROUND(i, K[i] + w[i]);
    w[0] = pre.s0;               ROUND(16, K[16] + w[0]);
    w[1] = pre.s1;               ROUND(17, K[17] + w[1]);
    w[2] = pre.s2 + SS0(w[3]);   ROUND(18, K[18] + w[2]);
    w[3] += pre.s3;              ROUND(19, K[19] + w[3]);
#ifdef COMPACT
    #pragma unroll
    for (int i = 20; i < 32; i++) { SCHED(i); ROUND(i, K[i] + w[i&15]); }
    #pragma unroll 1
    for (int base = 32; base < 64; base += 16) {
        #pragma unroll
        for (int j = 0; j < 16; j++) { SCHED(j); ROUND(j, K[base+j] + w[j]); }
    }
#else
    #pragma unroll
    for (int i = 20; i < 64; i++) { SCHED(i); ROUND(i, K[i] + w[i&15]); }
#endif
}

#define BSWAP(x) bitselect(rotate((x),8u), rotate((x),24u), 0xFF00FF00u)
#define NIB(word,k) (((word) >> (28 - 4*(k))) & 15u)

// <Z_q> * 32768, rounded half away from zero, as int16
AI uint q15(float z) { return (uint)(int)(z + copysign(0x1.fffffep-2f, z)) & 0xFFFFu; }

// Circuit: hash words -> 8 big-endian message words of fixed-point expectations.
// v2: one-instruction rounding, paired-nibble indexing, first qubit folded by hand,
// byte-shuffle packing.
AI int q15r(float z) { return (int)floor(z + 0.5f); }           // -> v_cvt_rpi_i32_f32
AI uint pack_be(int lo, int hi)                                 // -> v_perm_b32
{
    uchar4 a = as_uchar4(lo), b = as_uchar4(hi);
    return as_uint((uchar4)(b.s1, b.s0, a.s1, a.s0));
}

AI void circuit(const uint h[8], __local const float4 *lp, __local const float2 *ls, uint E[8])
{
    // m[2*w + odd]: each byte is (alpha<<4)|beta for one qubit
    uint m[4];
    m[0] = bitselect(h[0],      h[2] >> 4, 0x0F0F0F0Fu);
    m[1] = bitselect(h[0] << 4, h[2],      0x0F0F0F0Fu);
    m[2] = bitselect(h[1],      h[3] >> 4, 0x0F0F0F0Fu);
    m[3] = bitselect(h[1] << 4, h[3],      0x0F0F0F0Fu);
#define PAIR(q) ((m[(((q)>>3)<<1) | ((q)&1)] >> (24 - 8*(((q)&7)>>1))) & 255u)

    // qubit 0 with T = D = 32768, U = V = 0
    float4 p = lp[PAIR(0)];
    float2 g = ls[NIB(h[4], 0)];
    float kc = g.s0 * 32768.0f, ks = g.s1 * -32768.0f;
    float T = kc * p.s0, D = kc, U = ks * p.s1, V = ks * p.s2;
    int prev = 0;
    #pragma unroll
    for (int q = 1; q <= 16; q++) {
        float4 pn = (float4)(0.0f, 1.0f, 0.0f, 0.0f);       // x_16 = 1
        if (q < 16) pn = lp[PAIR(q)];
        int z = q15r(q < 16 ? fma(U, pn.s1, T) : T + U);    // <Z_{q-1}>
        if ((q - 1) & 1) E[(q-1)>>1] = pack_be(prev, z);
        else prev = z;
        if (q < 16) {
            g = ls[NIB(h[4 + (q>>3)], q&7)];
            float ca = pn.s0, x = pn.s1, y = pn.s2, c = g.s0, s = g.s1;
            float T2 = c * fma(-V, y, D * ca);
            float D2 = c * fma(U, x, T);
            float U2 = -s * fma(T, x, U);
            float V2 = -s * fma(D, y, V * ca);
            T = T2; D = D2; U = U2; V = V2;
        }
    }
#undef PAIR
}

__kernel __attribute__((reqd_work_group_size(WGSIZE,1,1)))
void qhash_search(const uint8 midstate, const uint8 state3, const uint4 pre, const uint tail0, const uint tail1, const uint tail2,
                  __constant const float4 *gpair, __constant const float2 *gsingle,
                  __local float4 *lp, __local float2 *ls,
                  const uint target_hi, __global volatile uint *out
#ifdef DEBUG_DUMP
                  , __global uint *dump
#endif
                  )
{
    // small trig tables -> LDS once per work-group
    for (uint k = get_local_id(0); k < 256; k += WGSIZE) lp[k] = gpair[k];
    for (uint k = get_local_id(0); k < 16;  k += WGSIZE) ls[k] = gsingle[k];
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint nonce = (uint)get_global_id(0);
    const uint IV[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,
                        0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};

    // 1) SHA-256 of the 80-byte header, second block only
    uint mid[8]; vstore8(midstate, 0, mid);
    uint v[8], w[16];
    vstore8(state3, 0, v);
    w[0]=tail0; w[1]=tail1; w[2]=tail2; w[3]=BSWAP(nonce); w[4]=0x80000000u;
    #pragma unroll
    for (int i = 5; i < 15; i++) w[i] = 0;
    w[15] = 640;
    sha_first(v, w, pre);
    uint h[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) h[i] = mid[i] + v[i];

    // 2) quantum circuit
    uint E[8];
    circuit(h, lp, ls, E);

    // 3) SHA-256(h || E): first block
    #pragma unroll
    for (int i = 0; i < 8; i++) { v[i] = IV[i]; w[i] = h[i]; w[8+i] = E[i]; }
    SHA64(v, w);
    uint cv[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) { cv[i] = IV[i] + v[i]; v[i] = cv[i]; }

    // 4) padding block: constant schedule (folded at compile time)
    w[0] = 0x80000000u;
    #pragma unroll
    for (int i = 1; i < 15; i++) w[i] = 0;
    w[15] = 512;
#ifdef DEBUG_DUMP
    sha_rounds(v, w, 64);
    #pragma unroll
    for (int i = 0; i < 8; i++) dump[(size_t)(nonce - (uint)get_global_offset(0))*8 + i] = cv[i] + v[i];
#else
    // only H7 is needed for the target test: it is fixed after round 60
#ifdef COMPACT
    sha_loop_pad61(v);
#else
    sha_rounds(v, w, 61);
#endif
    uint H7 = cv[7] + v[(67-60)&7];
    if (BSWAP(H7) <= target_hi) {
        uint i = atomic_inc(&out[0]);
        if (i < 63) out[1+i] = nonce;
    }
#endif
}
