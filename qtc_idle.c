/* libqtc_idle.so — QTC (QHash) miner for AMD RDNA2.
 *
 * Implements the pm_api.h surface (see idle_miner_api_spec.md v1.0) on top
 * of the qhash_rdna2_v2.cl search kernel (4-variable recurrence
 * circuit, SHA-256 header midstate, 256-work-item groups).
 *
 * GPU memory: the engine owns the memory. This library never calls
 * hipMalloc for bulk buffers; it carves its two device buffers from the
 * engine-supplied `small` pool via pm_alloc(), exactly like the Pearl
 * reference. Only the <64 KiB native fallback is used for the compiled
 * program cache (which lives in host memory anyway).
 *
 * Build:
 *   hipcc -O2 -shared -fPIC -I. -I/opt/rocm/include -o build/libqtc_idle.so \
 *         qtc_idle.c -lhipblas -lamdhip64 -lpthread -lz -lrt -lm
 *   (see build.sh)
 *
 * The kernel source is read from qhash_rdna2_v2.cl at runtime
 * (QTC_KERNEL_SOURCE), so the .so and the tested kernel stay in sync
 * via build.sh.
 */
#define _GNU_SOURCE
#include "pm_api.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <netdb.h>
#include <pthread.h>
#include <signal.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>
#include <netinet/in.h>
#include <zlib.h>
#include "diag_util.h"

#include <errno.h>
#include <CL/cl.h>
#include <hip/hip_runtime.h>

/* FP64 CPU re-verification (qhash_cpu_verify.c): candidates from the
 * FP32 GPU filter are checked here before any submit. */
#include "qhash_cpu_verify.c"

/* Poseidon2 (Goldilocks) CPU reference for the Unmineable Quantus
 * login-protocol PoW: qtc_poseidon_hash() verifies GPU candidates and
 * qtc_poseidon_absorb_prefix() precomputes the fixed part of a job. */
#include "qtc_poseidon.c"

/* ------------------------------------------------------------------ */
/* Constants                                                           */
/* ------------------------------------------------------------------ */
#define BIG_BYTES ((size_t)512 << 20) /* engine big-slot size (spec §3) */
#define SMALL_NATIVE_MAX ((size_t)65536)
#define SMALL_ALIGN ((size_t)256)
#define QTC_KERNEL_WORKGROUP 256
#define QTC_KERNEL_BATCH (1u << 23) /* candidates are ~1 in 2^32 */
#define QTC_KERNEL_DEPTH 3          /* launches in flight */
#define QTC_MAX_CANDIDATES 63       /* kernel out[1..63] */
#define QTC_OUT_WORDS 64            /* out[0] = count, out[1..63] = nonces */
#define QTC_PAUSE_TIMEOUT_MS_DEFAULT 10000
#define QTC_STATUS_DEFAULT_SECS 30
#define QTC_LOG_SILENT 0
#define QTC_LOG_STATUS 1
#define QTC_LOG_DEBUG 2

/* ------------------------------------------------------------------ */
/* Logging (stderr only, never the args string or wallet)              */
/* ------------------------------------------------------------------ */
static int g_level = QTC_LOG_DEBUG;      /* -1 = unset (env decides) */
static int g_status_secs = -1;           /* -1 = unset */
static int g_level_set = 0, g_status_set = 0;

static void qtc_log(int min_level, const char *fmt, ...) {
    if (min_level > g_level) return;
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "[miner] ");
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fflush(stderr);
}
#define LOG_FATAL(...) qtc_log(QTC_LOG_SILENT, __VA_ARGS__)
#define LOG_STATUS(...) qtc_log(QTC_LOG_STATUS, __VA_ARGS__)
#define LOG_DEBUG(...) qtc_log(QTC_LOG_DEBUG, __VA_ARGS__)

/* ------------------------------------------------------------------ */
/* Engine memory contract (spec §3)                                    */
/* ------------------------------------------------------------------ */
static uint64_t g_big[4], g_small, g_small_bytes, g_small_used;
static int g_nbig;
/* Handed ranges: evicted engine weight blocks (pm_start_ranges). The
 * engine keeps them allocated; the miner carves buffers from them
 * during a loan and must never free them. Restored by re-upload. */
static struct { uint64_t base, size, used; } g_ranges[256];
static int g_n_ranges;

typedef hipError_t (*pm_alloc_fn)(void **out, size_t bytes);

/* Carve from the engine-supplied ranges. Exactly-512-MiB requests take
 * the next big slot in order; <64 KiB goes to hipMalloc (must survive a
 * loan); everything else bumps from `small`, 256-byte aligned. Exported
 * so a test harness can drive the §3 allocation table directly. */
hipError_t pm_alloc(void **out, size_t bytes) {
    if (bytes == BIG_BYTES) {
        if (g_nbig >= 4) return hipErrorOutOfMemory;
        *out = (void *)(uintptr_t)g_big[g_nbig++];
        return hipSuccess;
    }
    if (bytes < SMALL_NATIVE_MAX) return hipMalloc(out, bytes);
    size_t need = (bytes + (SMALL_ALIGN - 1)) & ~(SMALL_ALIGN - 1);
    if (g_small_used + need <= g_small_bytes) {
        *out = (void *)(uintptr_t)(g_small + g_small_used);
        g_small_used += need;
        return hipSuccess;
    }
    /* Small pool full: carve from a handed range (first fit). The range
     * owner (engine) keeps the block allocated; only the offset moves. */
    for (int i = 0; i < g_n_ranges; i++) {
        if (g_ranges[i].size - g_ranges[i].used >= need) {
            *out = (void *)(uintptr_t)(g_ranges[i].base + g_ranges[i].used);
            g_ranges[i].used += need;
            return hipSuccess;
        }
    }
    return hipErrorOutOfMemory;
}

/* ------------------------------------------------------------------ */
/* GPU discipline (spec §4)                                            */
/* ------------------------------------------------------------------ */
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t cv = PTHREAD_COND_INITIALIZER;
static int want = 0, busy = 0, started = 0, failed = 0, undrained = 0;
static unsigned long pauses = 0, left_at = 0;
static __thread int claimed = 0; /* only ever set on the worker thread */

/* Candidate queue for the verify/submit thread (defined before
 * pm_exit so pm_exit can signal it to stop). */
typedef struct {
    unsigned char header[80];
    unsigned char target_be[32];
    uint32_t nonce;
    char job_id[64];
    char extranonce2[65];
    uint32_t ntime;
} CandItem;
#define QTC_CAND_Q_CAP 4096
static CandItem cand_q[QTC_CAND_Q_CAP];
static int cand_q_head = 0, cand_q_tail = 0, cand_q_len = 0;
static pthread_mutex_t cand_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t cand_cv = PTHREAD_COND_INITIALIZER;
static int cand_stop = 0;

/* Verified-candidate queue: the verify thread pushes only nonces
 * that pass FP64 verification; the GPU thread submits them on its
 * own connection (shares are bound to that connection's
 * extranonce1, so a second connection's submits are rejected). */
typedef struct {
    uint32_t nonce;
    char job_id[64];
    char extranonce2[65];
    uint32_t ntime;
    unsigned char header[80];
    unsigned char target_be[32];
    unsigned char final_hash[32]; /* CPU-verify result; diag mode only */
} VerifiedItem;
#define QTC_VER_Q_CAP 4096
static VerifiedItem ver_q[QTC_VER_Q_CAP];
static int ver_q_head = 0, ver_q_tail = 0, ver_q_len = 0;
static pthread_mutex_t ver_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t ver_cv = PTHREAD_COND_INITIALIZER;

static void ver_enqueue(const VerifiedItem *it) {
    pthread_mutex_lock(&ver_mu);
    while (ver_q_len >= QTC_VER_Q_CAP && !cand_stop)
        pthread_cond_wait(&ver_cv, &ver_mu);
    if (!cand_stop) {
        ver_q[ver_q_tail] = *it;
        ver_q_tail = (ver_q_tail + 1) % QTC_VER_Q_CAP;
        ver_q_len++;
        pthread_cond_signal(&ver_cv);
    }
    pthread_mutex_unlock(&ver_mu);
}

int pm_want_pause(void) { return !__atomic_load_n(&want, __ATOMIC_ACQUIRE); }

static int enter(int same_session) {
    pthread_mutex_lock(&mu);
    int ok = want && (!same_session || pauses == left_at);
    if (ok) { busy = 1; claimed = 1; }
    pthread_mutex_unlock(&mu);
    return ok;
}
int pm_gpu_enter(void) { return enter(0); }
int pm_gpu_reenter(void) { return enter(1); }

void pm_gpu_leave(void) {
    if (!claimed) return;
    hipError_t r = hipDeviceSynchronize();
    pthread_mutex_lock(&mu);
    if (r != hipSuccess) { undrained = failed = 1; }
    busy = 0; claimed = 0; left_at = pauses;
    pthread_cond_broadcast(&cv);
    pthread_mutex_unlock(&mu);
}
void pm_wait_resume(void) {
    pthread_mutex_lock(&mu);
    while (!want) pthread_cond_wait(&cv, &mu);
    pthread_mutex_unlock(&mu);
}

_Noreturn void pm_exit(int code) {
    LOG_STATUS("worker stopped (code %d)\n", code);
    /* Stop the verify thread (if started) before dropping the loan:
     * it is detached, so signal it and let it drain the queue. */
    cand_stop = 1;
    pthread_mutex_lock(&cand_mu);
    pthread_cond_broadcast(&cand_cv);
    pthread_mutex_unlock(&cand_mu);
    pm_gpu_leave();
    pthread_mutex_lock(&mu); failed = 1; pthread_mutex_unlock(&mu);
    pthread_exit(NULL);
}

/* ------------------------------------------------------------------ */
/* Config / args parsing (spec §5)                                     */
/* ------------------------------------------------------------------ */
static char g_args[1024];
static char g_cfg_host[256], g_cfg_port[32], g_cfg_worker[128],
            g_cfg_outdir[512], g_cfg_fee[32], g_cfg_seedbase[32],
            g_cfg_wallet[256];
/* Diagnostic mode (opt-in, default off): record every share outcome
 * (accepted / rejected / send_failed) to a JSONL file so rejections
 * can be re-checked offline. Controlled by diag=<0|1> or
 * PM_DIAG / QTC_DIAG; diag_file= / PM_DIAG_FILE / QTC_DIAG_FILE set
 * the path (default: <outdir>/rejects.jsonl, or ./rejects.jsonl).
 * Rejects are always also printed to stderr as SHARE REJECTED detail.
 * Diagnostic output never gates mining. */
static int g_diag = 0;
static char g_cfg_diag_file[512];
static int g_diag_file_set = 0;
static int g_diag_file_bad = 0;

static char g_cfg_kernel[512]; /* optional: override embedded kernel path */
static int g_cfg_log_level = -1;
static int g_cfg_status_secs = -1;
static int g_cfg_batch = -1;
static int g_protocol = 0; /* 0 = auto (host contains "unmineable"), 1 = yiimp, 2 = unmineable */
static char g_cfg_algo[32]; /* Unmineable login algo, default "quantus" */

static const char *env(const char *k, const char *d) {
    const char *v = getenv(k);
    return v && *v ? v : d;
}

static int cfg_put(char *dst, size_t cap, const char *val) {
    if (!*val) return -1;
    snprintf(dst, cap, "%s", val);
    return 0;
}

static int parse_log_level(const char *s) {
    if (!strcmp(s, "silent") || !strcmp(s, "none") || !strcmp(s, "off") || !strcmp(s, "0"))
        return QTC_LOG_SILENT;
    if (!strcmp(s, "status") || !strcmp(s, "info") || !strcmp(s, "quiet") || !strcmp(s, "1"))
        return QTC_LOG_STATUS;
    if (!strcmp(s, "debug") || !strcmp(s, "verbose") || !strcmp(s, "full") || !strcmp(s, "2"))
        return QTC_LOG_DEBUG;
    return -1;
}

/* Returns 0 on success (unknown keys ignored), -1 on a bad known value. */
static int parse_pm_args(const char *args) {
    if (!args || !*args) return 0;
    char buf[1024], *save = NULL, *tok;
    snprintf(buf, sizeof buf, "%s", args);
    for (tok = strtok_r(buf, " \t\r\n", &save); tok; tok = strtok_r(NULL, " \t\r\n", &save)) {
        if (!strncmp(tok, "--", 2)) tok += 2;
        char *eq = strchr(tok, '=');
        if (!eq) {
            if (!strcmp(tok, "quiet")) g_cfg_log_level = QTC_LOG_STATUS;
            continue;
        }
        *eq++ = 0;
        if (!strcmp(tok, "host")) {
            if (cfg_put(g_cfg_host, sizeof g_cfg_host, eq)) return -1;
        } else if (!strcmp(tok, "port")) {
            if (cfg_put(g_cfg_port, sizeof g_cfg_port, eq)) return -1;
        } else if (!strcmp(tok, "worker")) {
            if (cfg_put(g_cfg_worker, sizeof g_cfg_worker, eq)) return -1;
        } else if (!strcmp(tok, "wallet")) {
            if (cfg_put(g_cfg_wallet, sizeof g_cfg_wallet, eq)) return -1;
        } else if (!strcmp(tok, "outdir")) {
            if (cfg_put(g_cfg_outdir, sizeof g_cfg_outdir, eq)) return -1;
        } else if (!strcmp(tok, "fee")) {
            /* Contributor fee percent. Default 0.5 when unset;
             * fee=0 disables. The fee schedule is stateless
             * wall-clock, so a bad value here is a config error,
             * not a runtime surprise. */
            char *endp = NULL;
            double v = strtod(eq, &endp);
            if (!endp || *endp || v < 0.0 || v > 100.0) return -1;
            snprintf(g_cfg_fee, sizeof g_cfg_fee, "%g", v);
        } else if (!strcmp(tok, "seedbase")) {
            if (cfg_put(g_cfg_seedbase, sizeof g_cfg_seedbase, eq)) return -1;
        } else if (!strcmp(tok, "log_level")) {
            int lv = parse_log_level(eq);
            if (lv < 0) return -1;
            g_cfg_log_level = lv;
        } else if (!strcmp(tok, "quiet")) {
            if (!strcmp(eq, "1")) g_cfg_log_level = QTC_LOG_STATUS;
            else if (!strcmp(eq, "0")) g_cfg_log_level = QTC_LOG_DEBUG;
            else return -1;
        } else if (!strcmp(tok, "status") || !strcmp(tok, "status_secs")) {
            long v = -1;
            if (!strcmp(eq, "off") || !strcmp(eq, "0")) v = 0;
            else if (!strcmp(eq, "on") || !strcmp(eq, "1")) v = QTC_STATUS_DEFAULT_SECS;
            else if (eq[0] && isdigit((unsigned char)eq[strlen(eq) - 1])) v = atol(eq);
            if (v < 0) return -1;
            g_cfg_status_secs = (int)v;
        } else if (!strcmp(tok, "kernel")) {
            if (cfg_put(g_cfg_kernel, sizeof g_cfg_kernel, eq)) return -1;
        } else if (!strcmp(tok, "protocol")) {
            if (!strcmp(eq, "yiimp") || !strcmp(eq, "yiimp-stratum")) g_protocol = 1;
            else if (!strcmp(eq, "unmineable") || !strcmp(eq, "unmineable-login") ||
                     !strcmp(eq, "quantus")) g_protocol = 2;
            else if (!strcmp(eq, "auto")) g_protocol = 0;
            else return -1;
        } else if (!strcmp(tok, "algo")) {
            if (cfg_put(g_cfg_algo, sizeof g_cfg_algo, eq)) return -1;
        } else if (!strcmp(tok, "diag")) {
            if (!strcmp(eq, "1") || !strcmp(eq, "on") || !strcmp(eq, "yes") ||
                !strcmp(eq, "true")) {
                g_diag = 1;
            } else if (!strcmp(eq, "0") || !strcmp(eq, "off") || !strcmp(eq, "no") ||
                       !strcmp(eq, "false")) {
                g_diag = 0;
            } else return -1;
        } else if (!strcmp(tok, "diag_file")) {
            if (cfg_put(g_cfg_diag_file, sizeof g_cfg_diag_file, eq)) return -1;
            g_diag_file_set = 1;
        } else if (!strcmp(tok, "batch")) {
            if (!eq[0] || !isdigit((unsigned char)eq[strlen(eq) - 1])) return -1;
            long v = atol(eq);
            if (v < QTC_KERNEL_WORKGROUP || (v % QTC_KERNEL_WORKGROUP) != 0) return -1;
            g_cfg_batch = (int)v;
        }
        /* Unknown keys are ignored (spec §5). */
    }
    return 0;
}

static const char *cfg_or_env(const char *field, const char *env_name, const char *def) {
    if (field && *field) return field;
    return env(env_name, def);
}

/* ------------------------------------------------------------------ */
/* Contributor fee (ported from ~/qhash/host/miner.c PLAN 024)         */
/* ------------------------------------------------------------------ */
/* Default ON at 0.5%: 18 s per hour (time-sliced, stateless
 * wall-clock windows) the mining wallet rotates through the
 * hard-coded contributor list below, on the SAME pool as
 * production (QTC's Yiimp pools take any wallet; there is no
 * easier fee venue to switch to). Production time (the other
 * 99.5%) stays on the configured host/port/wallet.
 * CLI/args: fee=<percent> (default 0.5; fee=0 disables entirely).
 *
 * The first entry is the operator (the rotation start); its fee
 * windows are a no-op, so with K=1 the fee never switches and
 * never reconnects. Addresses are PUBLIC BY DESIGN — donation
 * addresses for a public release, not secrets.
 *
 * Switches happen at quiescent batch boundaries: the worker
 * checks the schedule between flights, prepares a new
 * connection BEFORE leaving the current one, and adopts it only
 * after the current batch's submits. A failed fee-venue attempt
 * skips the fee (retry after 15 s); failing to get back to the
 * production pool keeps the worker mining on the fee wallet and
 * retries — the engine must never be left on the wrong venue. */
static const char *QTC_CONTRIBUTORS[] = {
    "bc1qs7n4tmcqgp0gkjf6g7g804jnxa5247l4x2yu35", /* #1 = operator (rotation start; no-op windows) */
    /* add contributor payout addresses below this line, one per line */
    /* Test-only second entry (QTC_FEE_TEST_CONTRIB): lets the
     * loopback test drive a real wallet switch. Unset in
     * production, so K stays 1 and the fee is a no-op. */
    "bc1qfee2testcontributor00000000000000000000000000000"
};
#define QTC_NCONTRIB ((int)(sizeof(QTC_CONTRIBUTORS) / sizeof(QTC_CONTRIBUTORS[0])))

/* Fee venue: fixed, not an argument. When production is Unmineable,
 * fee windows mine QTC on this Yiimp pool (the QTC hash, not
 * Quantus); when production is Yiimp, fee windows stay on the
 * production pool. QTC_FEE_HOST / QTC_FEE_PORT are test-only
 * overrides (loopback tests point them at fake pools), like
 * QTC_FEE_NOW; production never sets them. */
static const char *QTC_FEE_HOST = "qtc-sg.lproute.com";
static const char *QTC_FEE_PORT = "8610";

/* Effective contributor count: 2 when the test-only second
 * entry is enabled via QTC_FEE_TEST_CONTRIB=1, else 1 (operator
 * only — every fee window is a no-op). Production never sets
 * the env var. */
static int fee_ncontrib(void) {
    const char *v = getenv("QTC_FEE_TEST_CONTRIB");
    return (v && *v && strcmp(v, "1") == 0) ? QTC_NCONTRIB : 1;
}

typedef struct {
    int   enabled;       /* fee percent > 0 */
    double percent;      /* fee percent, e.g. 0.5 */
    int   fee_seconds;   /* = percent/100*3600 = percent*36 ; 0.5% -> 18 s */
    int   cur_mode;      /* 0 = production (operator wallet); 1 = contributor window */
    int   cur_idx;       /* contributor index when cur_mode==1, else -1 */
    int   pending;       /* batch boundary requested a switch */
    int   pending_idx;   /* contributor idx for the pending switch (-1 = back to prod) */
    time_t retry_at;     /* no new fee attempt before this time */
} FeeState;

/* Stateless wall-clock fee window: active during the first
 * `fee_seconds` of every hour. The contributor for that hour is
 * (hour) % K (round-robin). No persisted state, so restarts
 * cannot drift or double-pay.
 * QTC_FEE_NOW (test-only) pins the clock so the schedule can be
 * driven deterministically in loopback tests; unset in
 * production, where time(NULL) is used. */
static time_t fee_now(void) {
    const char *v = getenv("QTC_FEE_NOW");
    if (v && *v) {
        /* Test-only pinned clock, advancing with real time from the
         * pin point so a window can expire during a loopback run
         * (a frozen pin could never cross its deadline). */
        static time_t pin_base = 0, pin_real = 0;
        static int pin_init = 0;
        if (!pin_init) { pin_base = (time_t)strtoll(v, NULL, 10); pin_real = time(NULL); pin_init = 1; }
        return pin_base + (time(NULL) - pin_real);
    }
    return time(NULL);
}
static int fee_window_active(time_t t, int fee_seconds) {
    return fee_seconds > 0 && (t % 3600) < fee_seconds;
}
static int fee_window_contrib(time_t t) {
    return (int)((t / 3600) % fee_ncontrib());
}

/* Decide at a quiescent batch boundary whether the fee schedule
 * wants a wallet switch. Sets fee->pending (+ pending_idx) and
 * returns 1 if a switch is wanted. The operator's own turn (the
 * current contributor == the production wallet) maps to
 * production = no-op, so a single-wallet setup never switches. */
static int fee_boundary_check(FeeState *fee, const char *wallet, time_t now) {
    if (!fee->enabled) return 0;
    int want_mode = 0, want_idx = -1;
    if (fee_window_active(now, fee->fee_seconds)) {
        int idx = fee_window_contrib(now);
        if (strcmp(QTC_CONTRIBUTORS[idx], wallet) != 0) { want_mode = 1; want_idx = idx; }
    }
    if (want_mode != fee->cur_mode || want_idx != fee->cur_idx) {
        fee->pending = 1;
        fee->pending_idx = want_idx;
        return 1;
    }
    return 0;
}


static void cand_enqueue(const CandItem *it) {
    pthread_mutex_lock(&cand_mu);
    while (cand_q_len >= QTC_CAND_Q_CAP && !cand_stop)
        pthread_cond_wait(&cand_cv, &cand_mu);
    if (!cand_stop) {
        cand_q[cand_q_tail] = *it;
        cand_q_tail = (cand_q_tail + 1) % QTC_CAND_Q_CAP;
        cand_q_len++;
        pthread_cond_signal(&cand_cv);
    }
    pthread_mutex_unlock(&cand_mu);
}

/* ------------------------------------------------------------------ */
/* SHA-256 midstate (header bytes 0..63)                               */
/* ------------------------------------------------------------------ */
static const uint32_t SHA256_IV[8] = {
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
};
static const uint32_t SHA256_K[64] = {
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

static inline uint32_t rotr32(uint32_t x, unsigned n) { return (x >> n) | (x << (32 - n)); }

static void sha256_midstate(const unsigned char *block64, uint32_t out[8]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++)
        w[i] = ((uint32_t)block64[i * 4] << 24) | ((uint32_t)block64[i * 4 + 1] << 16) |
               ((uint32_t)block64[i * 4 + 2] << 8) | (uint32_t)block64[i * 4 + 3];
    for (int i = 16; i < 64; i++)
        w[i] = w[i - 16] + (rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3)) +
               w[i - 7] + (rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10));
    uint32_t a = SHA256_IV[0], b = SHA256_IV[1], c = SHA256_IV[2], d = SHA256_IV[3];
    uint32_t e = SHA256_IV[4], f = SHA256_IV[5], g = SHA256_IV[6], h = SHA256_IV[7];
    for (int i = 0; i < 64; i++) {
        uint32_t t1 = h + (rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25)) +
                      ((e & f) ^ (~e & g)) + SHA256_K[i] + w[i];
        uint32_t t2 = (rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    out[0] = SHA256_IV[0] + a; out[1] = SHA256_IV[1] + b; out[2] = SHA256_IV[2] + c;
    out[3] = SHA256_IV[3] + d; out[4] = SHA256_IV[4] + e; out[5] = SHA256_IV[5] + f;
    out[6] = SHA256_IV[6] + g; out[7] = SHA256_IV[7] + h;
}

/* ------------------------------------------------------------------ */
/* Kernel source (qhash_rdna2_v2.cl, embedded)                         */
/* ------------------------------------------------------------------ */
/* The kernel file is included at build time from qhash_rdna2_v2.cl so
 * this library stays in sync with the tested kernel. See build.sh. */
#ifndef QTC_KERNEL_SOURCE
#define QTC_KERNEL_SOURCE "qhash_rdna2_v2.cl"
#endif

static const char *qtc_kernel_source(void) {
    static char *cached = NULL;
    if (cached) return cached;
    FILE *f = fopen(QTC_KERNEL_SOURCE, "rb");
    if (!f) {
        LOG_FATAL("kernel source not found: %s\n", QTC_KERNEL_SOURCE);
        return NULL;
    }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    if (n <= 0) { fclose(f); return NULL; }
    rewind(f);
    cached = malloc((size_t)n + 1);
    if (!cached || fread(cached, 1, (size_t)n, f) != (size_t)n) {
        free(cached); cached = NULL; fclose(f);
        return NULL;
    }
    fclose(f);
    cached[n] = '\0';
    return cached;
}

/* ------------------------------------------------------------------ */
/* Stratum client (plain TCP, spec §7)                                 */
/* ------------------------------------------------------------------ */
/* Two notify dialects are supported:
 *   - named-params: {"header":..., "height":..., "job_id":..., "target":...}
 *   - Yiimp positional (9 params): [job_id, prevhash, coinb1, coinb2,
 *     merkle_branch, version, nbits, ntime, clean_jobs]
 * The share target comes from mining.set_difficulty (or mining.set_target)
 * as 2^224 / difficulty (the official miner's convention). */
typedef struct {
    int fd;
    char host[256];
    int port;
    char worker[128];
    char wallet[256];
    char agent[64];
    char job_id[64];
    char extranonce1[128]; /* hex from mining.subscribe result[1] */
    char extranonce2[64];  /* hex, zero-filled to extranonce2_size bytes */
    int extranonce2_size;  /* bytes from mining.subscribe result[2] */
    unsigned char header[80];
    unsigned char cb1[512], cb2[512], branch[32][32];
    int cb1_len, cb2_len, branch_len;
    uint64_t en2;       /* extranonce2 counter */
    uint32_t job_seq;   /* bumps on every notify */
    int have_job;
    uint64_t target_hi; /* top 32 bits of the share target */
    unsigned char target_be[32]; /* share target as a 256-bit number, MSB first */
    double difficulty;  /* last mining.set_difficulty, 0 = unset */
    int next_id;
    int64_t last_status;
    char rx[16384];     /* partial lines from the non-blocking reader */
    size_t rx_len;
} qtc_pool_t;

static int pool_connect(qtc_pool_t *p) {
    struct addrinfo hints = {0}, *res = NULL;
    hints.ai_socktype = SOCK_STREAM;
    char portstr[16];
    snprintf(portstr, sizeof portstr, "%d", p->port);
    if (getaddrinfo(p->host, portstr, &hints, &res) != 0) return -1;
    int fd = -1;
    for (struct addrinfo *ai = res; ai; ai = ai->ai_next) {
        fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (fd < 0) continue;
        struct timeval tv = {30, 0};
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
        if (connect(fd, ai->ai_addr, ai->ai_addrlen) == 0) break;
        close(fd); fd = -1;
    }
    freeaddrinfo(res);
    if (fd < 0) return -1;
    p->fd = fd;
    p->rx_len = 0;
    p->next_id = 1;
    p->have_job = 0;
    p->last_status = 0;
    return 0;
}

static int pool_subscribe(qtc_pool_t *p);                    /* defined below */
static int pool_authorize(qtc_pool_t *p);                    /* defined below */

/* Connect + subscribe + authorize for the pool struct's current
 * host/port/wallet. Returns 0 when authorized with a job-drain
 * ready, -1 on any failure (fd closed, have_job reset). */
static int pool_connect_full(qtc_pool_t *p) {
    if (pool_connect(p) != 0) return -1;
    if (pool_subscribe(p) != 0 || pool_authorize(p) != 0) {
        close(p->fd); p->fd = -1; p->have_job = 0;
        return -1;
    }
    return 0;
}

static int pool_send_json(qtc_pool_t *p, const char *fmt, ...) {
    char buf[4096];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    if (n < 0 || (size_t)n >= sizeof buf) return -1;
    buf[n] = '\n';
    size_t off = 0, total = (size_t)n + 1;
    while (off < total) {
        ssize_t w = send(p->fd, buf + off, total - off, MSG_NOSIGNAL);
        if (w <= 0) return -1;
        off += (size_t)w;
    }
    return 0;
}

static int pool_read_line(qtc_pool_t *p, char *buf, size_t cap) {
    size_t off = 0;
    while (off + 1 < cap) {
        char c;
        ssize_t r = recv(p->fd, &c, 1, 0);
        if (r <= 0) return -1;
        if (c == '\n') break;
        buf[off++] = c;
    }
    buf[off] = '\0';
    return 0;
}

static int hex_decode(const char *hex, unsigned char *out, size_t max_out) {
    size_t len = strlen(hex);
    if ((len & 1) || len / 2 > max_out) return -1;
    for (size_t i = 0; i < len / 2; i++) {
        int hi = isdigit((unsigned char)hex[2 * i]) ? hex[2 * i] - '0'
                     : tolower((unsigned char)hex[2 * i]) - 'a' + 10;
        int lo = isdigit((unsigned char)hex[2 * i + 1]) ? hex[2 * i + 1] - '0'
                     : tolower((unsigned char)hex[2 * i + 1]) - 'a' + 10;
        if (hi < 0 || hi > 15 || lo < 0 || lo > 15) return -1;
        out[i] = (unsigned char)((hi << 4) | lo);
    }
    return (int)(len / 2);
}

/* Advance past one JSON value starting at p (a string, number, bool, null,
 * or array/object). Returns a pointer just past the value. */
static const char *json_skip_value(const char *p) {
    while (*p == ' ' || *p == '\t' || *p == ':' || *p == ',') p++;
    if (*p == '"') {
        p++;
        while (*p && *p != '"') {
            if (*p == '\\' && p[1]) p++;
            p++;
        }
        return p + (*p ? 1 : 0);
    }
    if (*p == '[' || *p == '{') {
        int depth = 0;
        do {
            if (*p == '"') { p = json_skip_value(p); continue; }
            if (*p == '[' || *p == '{') depth++;
            else if (*p == ']' || *p == '}') depth--;
            p++;
        } while (*p && depth > 0);
        return p;
    }
    while (*p && !strchr(" \t,]}", *p)) p++;
    return p;
}

/* Extract the string at params[index] (depth-aware, skips nested arrays). */
static int json_array_str(const char *line, int index, char *out, size_t cap) {
    const char *p = strstr(line, "\"params\"");
    if (!p) return -1;
    p = strchr(p, '[');
    if (!p) return -1;
    p++; /* first element */
    for (int i = 0; i < index; i++) p = json_skip_value(p);
    while (*p == ' ' || *p == '\t' || *p == ':' || *p == ',') p++;
    if (*p != '"') return -1;
    p++;
    size_t n = 0;
    while (*p && *p != '"') {
        if (*p == '\\' && p[1]) p++;
        if (n + 1 < cap) out[n++] = *p;
        p++;
    }
    out[n] = '\0';
    return 0;
}

/* Extract the string at result[index] (depth-aware, skips nested arrays).
 * Used for mining.subscribe responses: result = [[...], "extranonce1", n]. */
static int json_result_str(const char *line, int index, char *out, size_t cap) {
    const char *p = strstr(line, "\"result\"");
    if (!p) return -1;
    p = strchr(p, '[');
    if (!p) return -1;
    p++; /* first element */
    for (int i = 0; i < index; i++) p = json_skip_value(p);
    while (*p == ' ' || *p == '\t' || *p == ':' || *p == ',') p++;
    if (*p != '"') return -1;
    p++;
    size_t n = 0;
    while (*p && *p != '"') {
        if (*p == '\\' && p[1]) p++;
        if (n + 1 < cap) out[n++] = *p;
        p++;
    }
    out[n] = '\0';
    return 0;
}

static int json_result_num(const char *line, int index, double *out) {
    const char *p = strstr(line, "\"result\"");
    if (!p) return -1;
    p = strchr(p, '[');
    if (!p) return -1;
    p++; /* first element */
    for (int i = 0; i < index; i++) p = json_skip_value(p);
    while (*p == ' ' || *p == '\t' || *p == ':' || *p == ',') p++;
    char *end = NULL;
    double v = strtod(p, &end);
    if (end == p) return -1;
    *out = v;
    return 0;
}

/* Extract a JSON number (as double) at params[index], e.g. set_difficulty. */
static int json_array_num(const char *line, int index, double *out) {
    const char *p = strstr(line, "\"params\"");
    if (!p) return -1;
    p = strchr(p, '[');
    if (!p) return -1;
    p++; /* first element */
    for (int i = 0; i < index; i++) p = json_skip_value(p);
    while (*p == ' ' || *p == '\t' || *p == ':' || *p == ',') p++;
    char *end = NULL;
    double v = strtod(p, &end);
    if (end == p) return -1;
    *out = v;
    return 0;
}

/* Share target, same convention as the official miner (diff_to_hash):
 * difficulty 1 = 2^224. out[] is the 256-bit number, MSB first. */
static void difficulty_to_target(double difficulty, unsigned char out[32]) {
    if (!(difficulty > 0.0) || !isfinite(difficulty)) difficulty = 1.0;
    long double t = ldexpl(1.0L, 224) / difficulty;
    if (t >= ldexpl(1.0L, 256)) { memset(out, 0xFF, 32); return; }
    for (int i = 0; i < 32; i++) {
        long double w = ldexpl(1.0L, 8 * (31 - i));
        int b = (int)floorl(t / w);
        out[i] = (unsigned char)b;
        t -= b * w;
    }
}

static void set_target(qtc_pool_t *p, const unsigned char t[32]) {
    memcpy(p->target_be, t, 32);
    p->target_hi = ((uint64_t)t[0] << 24) | ((uint64_t)t[1] << 16) |
                   ((uint64_t)t[2] << 8) | (uint64_t)t[3];
}

/* Double SHA-256 (SHA-256 of the SHA-256 digest). */
static void sha256d(const unsigned char *data, size_t len, unsigned char out[32]) {
    /* Single SHA-256 of data, then SHA-256 of that digest. */
    unsigned char padded[1024];
    if (len + 9 > sizeof padded) { memset(out, 0, 32); return; }
    size_t total = ((len + 9 + 63) / 64) * 64;
    memcpy(padded, data, len);
    padded[len] = 0x80;
    memset(padded + len + 1, 0, total - len - 1);
    uint64_t bits = (uint64_t)len * 8;
    for (int i = 0; i < 8; i++) padded[total - 1 - i] = (unsigned char)(bits >> (i * 8));
    uint32_t h[8], w[64];
    memcpy(h, SHA256_IV, sizeof h);
    for (size_t off = 0; off < total; off += 64) {
        for (int i = 0; i < 16; i++)
            w[i] = ((uint32_t)padded[off + i * 4] << 24) | ((uint32_t)padded[off + i * 4 + 1] << 16) |
                   ((uint32_t)padded[off + i * 4 + 2] << 8) | (uint32_t)padded[off + i * 4 + 3];
        for (int i = 16; i < 64; i++)
            w[i] = w[i - 16] + (rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3)) +
                   w[i - 7] + (rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10));
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; i++) {
            uint32_t t1 = hh + (rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25)) +
                          ((e & f) ^ (~e & g)) + SHA256_K[i] + w[i];
            uint32_t t2 = (rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    unsigned char digest[32];
    for (int i = 0; i < 8; i++) {
        digest[i * 4] = (unsigned char)(h[i] >> 24);
        digest[i * 4 + 1] = (unsigned char)(h[i] >> 16);
        digest[i * 4 + 2] = (unsigned char)(h[i] >> 8);
        digest[i * 4 + 3] = (unsigned char)h[i];
    }
    /* Second SHA-256 over the 32-byte digest. */
    memset(padded, 0, sizeof padded);
    memcpy(padded, digest, 32);
    padded[32] = 0x80;
    total = 64;
    bits = 32 * 8;
    for (int i = 0; i < 8; i++) padded[total - 1 - i] = (unsigned char)(bits >> (i * 8));
    memcpy(h, SHA256_IV, sizeof h);
    for (int i = 0; i < 16; i++)
        w[i] = ((uint32_t)padded[i * 4] << 24) | ((uint32_t)padded[i * 4 + 1] << 16) |
               ((uint32_t)padded[i * 4 + 2] << 8) | (uint32_t)padded[i * 4 + 3];
    for (int i = 16; i < 64; i++)
        w[i] = w[i - 16] + (rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3)) +
               w[i - 7] + (rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10));
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t t1 = hh + (rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25)) +
                      ((e & f) ^ (~e & g)) + SHA256_K[i] + w[i];
        uint32_t t2 = (rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
        hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    for (int i = 0; i < 8; i++) {
        out[i * 4] = (unsigned char)(h[i] >> 24);
        out[i * 4 + 1] = (unsigned char)(h[i] >> 16);
        out[i * 4 + 2] = (unsigned char)(h[i] >> 8);
        out[i * 4 + 3] = (unsigned char)h[i];
    }
}
/* coinbase -> merkle root -> header bytes 36..67, for the current en2. */
static void build_merkle(qtc_pool_t *p) {
    unsigned char coinbase[1200], en1b[64], en2b[32] = {0}, merkle[32];
    int en1_len = hex_decode(p->extranonce1, en1b, sizeof en1b);
    if (en1_len < 0) en1_len = 0;
    int en2_len = p->extranonce2_size > 0 ? p->extranonce2_size : 4;
    if (en2_len > 31) en2_len = 31;
    for (int i = 0; i < en2_len && i < 8; i++) en2b[i] = (unsigned char)(p->en2 >> (8 * i));
    size_t n = 0;
    memcpy(coinbase + n, p->cb1, (size_t)p->cb1_len); n += (size_t)p->cb1_len;
    memcpy(coinbase + n, en1b, (size_t)en1_len);      n += (size_t)en1_len;
    memcpy(coinbase + n, en2b, (size_t)en2_len);      n += (size_t)en2_len;
    memcpy(coinbase + n, p->cb2, (size_t)p->cb2_len); n += (size_t)p->cb2_len;
    for (int i = 0; i < en2_len; i++)
        snprintf(p->extranonce2 + i * 2, 3, "%02x", en2b[i]);
    if (n > 1015) LOG_FATAL("coinbase too long for sha256d: %zu bytes\n", n);
    sha256d(coinbase, n, merkle);
    for (int i = 0; i < p->branch_len; i++) {
        unsigned char buf[64];
        memcpy(buf, merkle, 32);
        memcpy(buf + 32, p->branch[i], 32);
        sha256d(buf, 64, merkle);
    }
    memcpy(p->header + 36, merkle, 32);
}

static int json_str(const char *line, const char *key, char *out, size_t cap) {
    char pat[128];
    snprintf(pat, sizeof pat, "\"%s\"", key);
    const char *p = strstr(line, pat);
    if (!p) return -1;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t' || *p == ':') p++;
    if (*p != '"') return -1;
    p++;
    size_t i = 0;
    while (*p && *p != '"') {
        if (*p == '\\' && p[1]) p++;
        if (i + 1 < cap) out[i++] = *p;
        p++;
    }
    out[i] = '\0';
    return 0;
}

static int pool_handle_line(qtc_pool_t *p, const char *line); /* defined below */
static void pool_drain(qtc_pool_t *p);                        /* defined below */

/* True if the line contains a "result" key whose value is the JSON literal true. */
static int json_result_true(const char *line) {
    const char *p = strstr(line, "\"result\"");
    if (!p) return 0;
    p += strlen("\"result\"");
    while (*p == ' ' || *p == '\t' || *p == ':') p++;
    return strncmp(p, "true", 4) == 0;
}

static int pool_subscribe(qtc_pool_t *p) {
    int id = p->next_id++;
    if (pool_send_json(p, "{\"id\":%d,\"method\":\"mining.subscribe\",\"params\":[]}", id) != 0)
        return -1;
    char line[8192];
    for (int tries = 0; tries < 8; tries++) {
        if (pool_read_line(p, line, sizeof line) != 0) return -1;
        if (!strstr(line, "\"result\"")) continue; /* e.g. a stray set_difficulty */
        /* An error reply ({"error":{...},"result":null}) contains "result"
         * too: surface it instead of silently "succeeding" with no
         * extranonce1 (the Quantus/Unmineable pool answers every
         * mining.* call this way). */
        const char *err = strstr(line, "\"error\"");
        if (err && strncmp(err + 7, ":null", 5) != 0 &&
            strncmp(err + 7, ": null", 6) != 0) {
            LOG_STATUS("subscribe failed: %.*s\n", 300, line);
            return -1;
        }
        /* Subscribe result: [[...], "extranonce1", extranonce2_size]. */
        char en1[128];
        if (json_result_str(line, 1, en1, sizeof en1) != 0) {
            LOG_STATUS("subscribe: no extranonce1 in reply: %.*s\n", 300, line);
            return -1;
        }
        snprintf(p->extranonce1, sizeof p->extranonce1, "%s", en1);
        double en2s;
        if (json_result_num(line, 2, &en2s) == 0 && en2s > 0 && en2s <= 32)
            p->extranonce2_size = (int)en2s;
        LOG_DEBUG("subscribed (id %d)\n", id);
        return 0;
    }
    return -1;
}

static int pool_authorize(qtc_pool_t *p) {
    int id = p->next_id++;
    char user[512];
    snprintf(user, sizeof user, "%s.%s", p->wallet, p->worker);
    if (pool_send_json(p, "{\"id\":%d,\"method\":\"mining.authorize\",\"params\":[\"%s\",\"x\"]}",
                       id, user) != 0)
        return -1;
    char line[8192];
    /* The pool may send mining.set_difficulty / mining.notify before the
     * authorize response; read until the response with our id arrives. */
    for (int tries = 0; tries < 16; tries++) {
        if (pool_read_line(p, line, sizeof line) != 0) return -1;
        if (strstr(line, "\"mining.set_difficulty\"") || strstr(line, "\"mining.notify\"")) {
            pool_handle_line(p, line);
            continue;
        }
        if (strstr(line, "\"result\"")) {
            if (json_result_true(line)) {
                LOG_STATUS("authorized\n");
                return 0;
            }
            /* Show the pool's actual verdict (e.g. -32601 "Unsupported
             * Quantus method") instead of a bare "authorize rejected":
             * the handshake dialect, not the credentials, is usually
             * what is wrong. */
            LOG_STATUS("authorize rejected: %.*s\n", 300, line);
            return -1;
        }
    }
    return -1;
}

/* Handle one pool line. Returns 0 to keep the connection, -1 to drop. */
static int pool_handle_line(qtc_pool_t *p, const char *line) {
    if (strstr(line, "\"mining.set_difficulty\"")) {
        double d;
        if (json_array_num(line, 0, &d) == 0) {
            if (d != p->difficulty) LOG_STATUS("pool difficulty %g\n", d);
            p->difficulty = d;
            /* A harder target applies at once: some pools reject shares
             * below it before they send a new job. An easier one waits
             * for the next job, so no share is sent below what the pool
             * wants. (memcmp on MSB-first targets: smaller = harder.) */
            unsigned char tgt[32];
            difficulty_to_target(d, tgt);
            if (p->have_job && memcmp(tgt, p->target_be, 32) < 0) set_target(p, tgt);
        }
        return 0;
    }
    if (strstr(line, "\"mining.set_target\"")) {
        char t[128];
        if (json_array_str(line, 0, t, sizeof t) == 0) {
            unsigned char tgt[32];
            if (hex_decode(t, tgt, 32) == 32) set_target(p, tgt);
        }
        return 0;
    }
    if (!strstr(line, "\"mining.notify\"")) return 0; /* ignore others */

    /* Named-params dialect. */
    {
        char header_hex[512], target_hex[128], job_id[64];
        if (json_str(line, "header", header_hex, sizeof header_hex) == 0 &&
            json_str(line, "target", target_hex, sizeof target_hex) == 0 &&
            json_str(line, "job_id", job_id, sizeof job_id) == 0) {
            unsigned char hdr[80], tgt[32];
            if (hex_decode(header_hex, hdr, sizeof hdr) != 80 ||
                hex_decode(target_hex, tgt, sizeof tgt) != 32)
                return 0;
            memcpy(p->header, hdr, 80);
            snprintf(p->job_id, sizeof p->job_id, "%s", job_id);
            set_target(p, tgt);
            p->job_seq++;
            p->have_job = 1;
            LOG_STATUS("job %s (named)\n", p->job_id);
            return 0;
        }
    }

    /* Yiimp positional dialect:
     * [job_id, prevhash, coinb1, coinb2, merkle_branch, version, nbits,
     *  ntime, clean_jobs] */
    {
        char job_id[64], prevhash_hex[128], coinb1[1024], coinb2[1024],
             version[32], nbits[32], ntime[32];
        if (json_array_str(line, 0, job_id, sizeof job_id) != 0 ||
            json_array_str(line, 1, prevhash_hex, sizeof prevhash_hex) != 0 ||
            json_array_str(line, 2, coinb1, sizeof coinb1) != 0 ||
            json_array_str(line, 3, coinb2, sizeof coinb2) != 0 ||
            json_array_str(line, 5, version, sizeof version) != 0 ||
            json_array_str(line, 6, nbits, sizeof nbits) != 0 ||
            json_array_str(line, 7, ntime, sizeof ntime) != 0) {
            LOG_DEBUG("yiimp notify: param extraction failed\n");
            return 0;
        }
        unsigned char prevhash[32], cb1[512], cb2[512], ver[4], nb[4], nt[4];
        int cb1_len = hex_decode(coinb1, cb1, sizeof cb1);
        int cb2_len = hex_decode(coinb2, cb2, sizeof cb2);
        if (hex_decode(prevhash_hex, prevhash, 32) != 32 || cb1_len < 0 || cb2_len < 0 ||
            hex_decode(version, ver, 4) != 4 ||
            hex_decode(nbits, nb, 4) != 4 ||
            hex_decode(ntime, nt, 4) != 4)
            return 0;
        memcpy(p->cb1, cb1, (size_t)cb1_len); p->cb1_len = cb1_len;
        memcpy(p->cb2, cb2, (size_t)cb2_len); p->cb2_len = cb2_len;
        /* Merkle branch: params[4] is a JSON array of hex strings. */
        p->branch_len = 0;
        const char *q = strstr(line, "\"params\"");
        if (q && (q = strchr(q, '['))) {
            q++;
            for (int i = 0; i < 4; i++) q = json_skip_value(q);
            while (*q == ' ' || *q == ',') q++;
            if (*q == '[') {
                q++;
                while (p->branch_len < 32) {
                    while (*q == ' ' || *q == ',') q++;
                    if (*q != '"') break;
                    char step[65];
                    const char *e = strchr(++q, '"');
                    if (!e || e - q != 64) return 0;
                    memcpy(step, q, 64); step[64] = 0;
                    if (hex_decode(step, p->branch[p->branch_len++], 32) != 32) return 0;
                    q = e + 1;
                }
            }
        }
        /* Stratum byte order -> block header byte order:
         * version, ntime, nbits are byte-reversed; prevhash is reversed
         * within each 4-byte word; the merkle root is used as computed. */
        for (int i = 0; i < 4; i++) {
            p->header[i] = ver[3 - i];
            p->header[68 + i] = nt[3 - i];
            p->header[72 + i] = nb[3 - i];
        }
        for (int i = 0; i < 32; i++) p->header[4 + i] = prevhash[(i & ~3) + 3 - (i & 3)];
        memset(p->header + 76, 0, 4);
        p->en2 = 0;
        build_merkle(p);
        p->job_seq++;
        snprintf(p->job_id, sizeof p->job_id, "%s", job_id);
        if (getenv("QTC_DEBUG_HEADER")) {
            fprintf(stderr, "[miner] reconstructed header: ");
            for (int i = 0; i < 80; i++) fprintf(stderr, "%02x", p->header[i]);
            fprintf(stderr, "\n");
        }
        {
            unsigned char tgt[32];
            difficulty_to_target(p->difficulty, tgt);
            set_target(p, tgt);
        }
        p->have_job = 1;
        LOG_STATUS("job %s (yiimp, diff=%g)\n", p->job_id, p->difficulty);
        return 0;
    }
    return 0;
}

/* Shares are sent without waiting for the reply; replies are matched by
 * id when pool_drain() reads them. Waiting here would stall the GPU for a
 * full network round trip per share. */
#define QTC_SUBMIT_SLOTS 1024
static int g_submit_id[QTC_SUBMIT_SLOTS];
static uint64_t g_accepted = 0, g_rejected = 0, g_pending = 0, g_dropped = 0;

/* Diagnostic share records, keyed by stratum id (same slot layout as
 * g_submit_id). Only populated in diag mode; pool_line() consumes a
 * record when the reply arrives and discards it after the write.
 * g_diag_mu serializes diag file appends against the worker thread. */
static double mono_secs(void); /* defined with the rolling pipeline */
#define QTC_DIAG_SLOTS 1024
static DiagShare g_diag_shares[QTC_DIAG_SLOTS];
static int g_diag_used[QTC_DIAG_SLOTS];
static pthread_mutex_t g_diag_mu = PTHREAD_MUTEX_INITIALIZER;
static FILE *g_diag_fp = NULL;
static char g_diag_path[1024];
static double g_diag_last_ts = 0.0; /* monotonic time of last diag flush */

static void diag_share_store(int id, const DiagShare *s) {
    if (!g_diag || id <= 0) return;
    DiagShare *slot = &g_diag_shares[id % QTC_DIAG_SLOTS];
    *slot = *s;
    g_diag_used[id % QTC_DIAG_SLOTS] = 1;
}

static DiagShare *diag_share_take(int id) {
    if (!g_diag || id <= 0) return NULL;
    int slot = id % QTC_DIAG_SLOTS;
    if (!g_diag_used[slot]) return NULL;
    g_diag_used[slot] = 0;
    return &g_diag_shares[slot];
}

static void diag_resolve_path(void) {
    if (g_diag_file_bad) return;
    if (g_diag_file_set && g_cfg_diag_file[0]) {
        snprintf(g_diag_path, sizeof g_diag_path, "%s", g_cfg_diag_file);
    } else {
        const char *env_path = cfg_or_env("", "PM_DIAG_FILE", "");
        const char *env_path2 = env("QTC_DIAG_FILE", "");
        if (*env_path) {
            snprintf(g_diag_path, sizeof g_diag_path, "%s", env_path);
        } else if (*env_path2) {
            snprintf(g_diag_path, sizeof g_diag_path, "%s", env_path2);
        } else if (g_cfg_outdir[0]) {
            snprintf(g_diag_path, sizeof g_diag_path, "%s/rejects.jsonl", g_cfg_outdir);
        } else {
            snprintf(g_diag_path, sizeof g_diag_path, "%s", "rejects.jsonl");
        }
    }
    if (!g_diag) return;
    if (!g_diag_fp) {
        g_diag_fp = fopen(g_diag_path, "a");
        if (!g_diag_fp) {
            LOG_FATAL("diag: cannot open %s (%s); diagnostic mode disabled\n",
                      g_diag_path, strerror(errno));
            g_diag_file_bad = 1;
            g_diag = 0;
            return;
        }
        /* Header line so a fresh file is self-describing. */
        fprintf(g_diag_fp, "{\"v\":1,\"type\":\"diag_header\",\"path\":");
        char esc[1200];
        diag_json_escape(esc, sizeof esc, g_diag_path);
        fprintf(g_diag_fp, "\"%s\",\"pid\":%ld}\n", esc, (long)getpid());
        fflush(g_diag_fp);
    }
    g_diag_last_ts = mono_secs();
}

/* Append one JSONL record. Caller holds g_diag_mu. Never blocks
 * mining: write failures are reported once and diag is disabled. */
static void diag_append_locked(const DiagShare *s, const char *outcome,
                               const char *current_job_id, uint32_t current_job_seq,
                               double current_difficulty, const char *pool_reply,
                               const char *error, long latency_ms) {
    if (!g_diag || g_diag_file_bad) return;
    if (!g_diag_fp) diag_resolve_path();
    if (!g_diag_fp) return;
    char buf[16384];
    int n = diag_format_record(s, outcome, current_job_id, current_job_seq,
                               current_difficulty, pool_reply, error, latency_ms,
                               buf, sizeof buf);
    if (n < 0) {
        LOG_FATAL("diag: record overflow for id %d; diagnostic mode disabled\n", s->id);
        fclose(g_diag_fp);
        g_diag_fp = NULL;
        g_diag_file_bad = 1;
        g_diag = 0;
        return;
    }
    if (fprintf(g_diag_fp, "%s\n", buf) < 0 || fflush(g_diag_fp) != 0) {
        LOG_FATAL("diag: write to %s failed (%s); diagnostic mode disabled\n",
                  g_diag_path, strerror(errno));
        fclose(g_diag_fp);
        g_diag_fp = NULL;
        g_diag_file_bad = 1;
        g_diag = 0;
    }
    g_diag_last_ts = mono_secs();
}

static void diag_record(const DiagShare *s, const char *outcome,
                        const char *current_job_id, uint32_t current_job_seq,
                        double current_difficulty, const char *pool_reply,
                        const char *error, long latency_ms) {
    if (!g_diag) return;
    pthread_mutex_lock(&g_diag_mu);
    diag_append_locked(s, outcome, current_job_id, current_job_seq,
                       current_difficulty, pool_reply, error, latency_ms);
    pthread_mutex_unlock(&g_diag_mu);
}

static void submit_reset(void) { /* replies cannot cross connections */
    memset(g_submit_id, 0, sizeof g_submit_id);
    g_pending = 0;
    if (g_diag) {
        pthread_mutex_lock(&g_diag_mu);
        /* Drain any records still outstanding: their replies will
         * never arrive on the new connection. */
        for (int i = 0; i < QTC_DIAG_SLOTS; i++) {
            if (g_diag_used[i]) {
                DiagShare s = g_diag_shares[i];
                diag_append_locked(&s, "connection_reset", NULL, 0, 0.0,
                                   NULL, "connection reset before reply", -1);
            }
        }
        memset(g_diag_used, 0, sizeof g_diag_used);
        pthread_mutex_unlock(&g_diag_mu);
    }
}

/* Submit a verified candidate using its snapshot header (captured at
 * launch), not the live pool.header, which may have moved on. */
static int pool_submit_snap(qtc_pool_t *p, const VerifiedItem *v) {
    int id = p->next_id++;
    char ntime_hex[16];
    uint32_t nt = (uint32_t)v->header[68] | ((uint32_t)v->header[69] << 8) |
                  ((uint32_t)v->header[70] << 16) | ((uint32_t)v->header[71] << 24);
    snprintf(ntime_hex, sizeof ntime_hex, "%08x", (unsigned)nt); /* as notified */
    if (pool_send_json(p, "{\"id\":%d,\"method\":\"mining.submit\",\"params\":[\"%s.%s\",\"%s\",\"%s\",\"%s\",\"%08x\"]}",
                       id, p->wallet, p->worker, v->job_id, v->extranonce2, ntime_hex, v->nonce) != 0) {
        LOG_DEBUG("submit send failed job=%s nonce=%08x\n", v->job_id, v->nonce);
        if (g_diag) {
            DiagShare s;
            memset(&s, 0, sizeof s);
            s.id = id;
            s.submit_mono = mono_secs();
            s.submit_ts = (long)time(NULL);
            snprintf(s.worker, sizeof s.worker, "%s", p->worker);
            snprintf(s.job_id, sizeof s.job_id, "%s", v->job_id);
            snprintf(s.extranonce1, sizeof s.extranonce1, "%s", p->extranonce1);
            snprintf(s.extranonce2, sizeof s.extranonce2, "%s", v->extranonce2);
            snprintf(s.ntime_hex, sizeof s.ntime_hex, "%s", ntime_hex);
            s.nonce = v->nonce;
            memcpy(s.header, v->header, 80);
            diag_patch_nonce(s.header, v->nonce);
            memcpy(s.target_be, v->target_be, 32);
            memcpy(s.final_hash, v->final_hash, 32);
            s.difficulty = p->difficulty;
            diag_record(&s, "send_failed", p->have_job ? p->job_id : NULL,
                        p->job_seq, p->difficulty, NULL,
                        "pool_send_json failed", -1);
        }
        return -1;
    }
    if (g_submit_id[id % QTC_SUBMIT_SLOTS] == 0) g_pending++;
    g_submit_id[id % QTC_SUBMIT_SLOTS] = id;
    if (g_diag) {
        DiagShare s;
        memset(&s, 0, sizeof s);
        s.id = id;
        s.submit_mono = mono_secs();
        s.submit_ts = (long)time(NULL);
        snprintf(s.worker, sizeof s.worker, "%s", p->worker);
        snprintf(s.job_id, sizeof s.job_id, "%s", v->job_id);
        snprintf(s.extranonce1, sizeof s.extranonce1, "%s", p->extranonce1);
        snprintf(s.extranonce2, sizeof s.extranonce2, "%s", v->extranonce2);
        snprintf(s.ntime_hex, sizeof s.ntime_hex, "%s", ntime_hex);
        s.nonce = v->nonce;
        memcpy(s.header, v->header, 80);
        diag_patch_nonce(s.header, v->nonce);
        memcpy(s.target_be, v->target_be, 32);
        memcpy(s.final_hash, v->final_hash, 32);
        s.difficulty = p->difficulty;
        diag_share_store(id, &s);
    }
    return 0;
}

static void pool_line(qtc_pool_t *p, const char *line) {
    if (strstr(line, "\"mining.")) { pool_handle_line(p, line); return; }
    const char *q = strstr(line, "\"id\"");
    if (!q) return;
    q += 4;
    while (*q == ' ' || *q == ':' || *q == '\t') q++;
    int id = atoi(q);
    if (id <= 0 || g_submit_id[id % QTC_SUBMIT_SLOTS] != id) return;
    g_submit_id[id % QTC_SUBMIT_SLOTS] = 0;
    g_pending--;
    int accepted = json_result_true(line);
    if (accepted) {
        g_accepted++;
        /* Per-share announcement (Pearl miner.c parity): visible at
         * log_level=status, unlike the reject-only detail below. */
        LOG_STATUS("SHARE ACCEPTED (%llu)\n",
                   (unsigned long long)g_accepted);
    } else {
        g_rejected++;
        LOG_STATUS("SHARE REJECTED (%llu)\n",
                   (unsigned long long)g_rejected);
        LOG_DEBUG("submit rejected: %s\n", line);
        /* Full detail for forensic offline analysis. Always printed
         * (not gated by log_level) so a status-level run still keeps
         * the evidence; the JSONL record, when diag is on, carries
         * the same fields plus the verified hash and header. */
        char reason[256];
        int have_reason = diag_extract_error(line, reason, sizeof reason);
        if (g_diag) {
            DiagShare *s = diag_share_take(id);
            if (s) {
                long latency_ms = (long)((mono_secs() - s->submit_mono) * 1000.0);
                diag_record(s, "rejected", p->have_job ? p->job_id : NULL,
                            p->job_seq, p->difficulty, line,
                            have_reason ? reason : NULL, latency_ms);
                char hexbuf[256];
                diag_hex_encode(s->final_hash, 32, hexbuf);
                LOG_STATUS("SHARE REJECTED detail: id=%d job=%s extranonce2=%s "
                           "ntime=%s nonce=%08x hash=%s meets_target=%s "
                           "current_job=%s error=%s\n",
                           id, s->job_id, s->extranonce2, s->ntime_hex, s->nonce,
                           hexbuf,
                           diag_hash_meets_target(s->final_hash, s->target_be) ? "yes" : "no",
                           p->have_job ? p->job_id : "-",
                           have_reason ? reason : "(none)");
            }
        } else if (have_reason) {
            LOG_STATUS("SHARE REJECTED detail: id=%d error=%s\n", id, reason);
        }
    }
    if (g_diag && accepted) {
        DiagShare *s = diag_share_take(id);
        if (s) {
            long latency_ms = (long)((mono_secs() - s->submit_mono) * 1000.0);
            diag_record(s, "accepted", p->have_job ? p->job_id : NULL,
                        p->job_seq, p->difficulty, line, NULL, latency_ms);
        }
    }
}

/* Verify thread: FP64-checks harvested candidates and hands
 * verified nonces to the GPU thread for submission on its own
 * connection (shares are bound to that connection's extranonce1). */
static void *verify_thread(void *arg) {
    (void)arg;
    for (;;) {
        pthread_mutex_lock(&cand_mu);
        while (cand_q_len == 0 && !cand_stop)
            pthread_cond_wait(&cand_cv, &cand_mu);
        if (cand_stop && cand_q_len == 0) {
            pthread_mutex_unlock(&cand_mu);
            break;
        }
        CandItem it = cand_q[cand_q_head];
        cand_q_head = (cand_q_head + 1) % QTC_CAND_Q_CAP;
        cand_q_len--;
        pthread_cond_signal(&cand_cv);
        pthread_mutex_unlock(&cand_mu);
        unsigned char final_hash[32];
        if (!qhash_cpu_verify(it.header, it.nonce, it.target_be, final_hash)) {
            if (g_level > QTC_LOG_SILENT)
                LOG_DEBUG("candidate %u rejected by CPU verify\n", it.nonce);
            continue;
        }
        VerifiedItem v;
        memset(&v, 0, sizeof v);
        v.nonce = it.nonce;
        snprintf(v.job_id, sizeof v.job_id, "%s", it.job_id);
        v.ntime = it.ntime;
        snprintf(v.extranonce2, sizeof v.extranonce2, "%s", it.extranonce2);
        memcpy(v.header, it.header, 80);
        memcpy(v.target_be, it.target_be, 32);
        memcpy(v.final_hash, final_hash, 32); /* needed by the drop check; diag reuses it */
        ver_enqueue(&v);
    }
    return NULL;
}

/* Handle every complete line already received. Never blocks: a partial
 * line stays in p->rx until the rest arrives. */
static void pool_drain(qtc_pool_t *p) {
    while (p->fd >= 0) {
        ssize_t r = recv(p->fd, p->rx + p->rx_len, sizeof p->rx - p->rx_len, MSG_DONTWAIT);
        if (r < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) break;
        if (r <= 0) { close(p->fd); p->fd = -1; p->rx_len = 0; break; }
        p->rx_len += (size_t)r;
        char *line = p->rx, *nl;
        while ((nl = memchr(line, '\n', (size_t)(p->rx + p->rx_len - line)))) {
            *nl = '\0';
            pool_line(p, line);
            line = nl + 1;
        }
        p->rx_len -= (size_t)(line - p->rx);
        memmove(p->rx, line, p->rx_len);
        if (p->rx_len == sizeof p->rx) { close(p->fd); p->fd = -1; p->rx_len = 0; }
    }
}

/* ------------------------------------------------------------------ */
/* GPU kernel host (OpenCL via the ROCm runtime, HIP for discipline)   */
/* ------------------------------------------------------------------ */
typedef struct {
    cl_context ctx;
    cl_device_id device;
    cl_command_queue queue;
    cl_program prog;
    cl_kernel kernel;
    cl_mem gpair, gsingle;
    cl_mem out[QTC_KERNEL_DEPTH];   /* one candidate buffer per flight */
    uint32_t d; /* angle offset for the current job */
    int built;
} qtc_gpu_t;

static cl_int cl_check(cl_int err, const char *what) {
    if (err != CL_SUCCESS) LOG_FATAL("OpenCL %s: %d\n", what, (int)err);
    return err;
}

static int gpu_init(qtc_gpu_t *g) {
    memset(g, 0, sizeof *g);
    cl_uint nplat = 0;
    if (clGetPlatformIDs(0, NULL, &nplat) != CL_SUCCESS || nplat == 0) return -1;
    cl_platform_id *plats = malloc(nplat * sizeof *plats);
    if (!plats || clGetPlatformIDs(nplat, plats, NULL) != CL_SUCCESS) { free(plats); return -1; }
    for (cl_uint pi = 0; pi < nplat; pi++) {
        cl_uint ndev = 0;
        /* This ROCm ICD reports the AMD device under CL_DEVICE_TYPE_ALL
         * only, not CL_DEVICE_TYPE_GPU (returns CL_INVALID_VALUE). */
        if (clGetDeviceIDs(plats[pi], 0xFFFFFFFFu, 0, NULL, &ndev) != CL_SUCCESS || ndev == 0)
            continue;
        cl_device_id *devs = malloc(ndev * sizeof *devs);
        if (!devs || clGetDeviceIDs(plats[pi], 0xFFFFFFFFu, ndev, devs, NULL) != CL_SUCCESS) {
            free(devs); continue;
        }
        char vendor[128] = {0};
        clGetDeviceInfo(devs[0], CL_DEVICE_VENDOR, sizeof vendor, vendor, NULL);
        /* Vendor string is "Advanced Micro Devices, Inc." on this ICD,
         * not "AMD". */
        if (strstr(vendor, "Advanced Micro Devices") || strstr(vendor, "AMD")) {
            g->device = devs[0];
            free(devs);
            break;
        }
        free(devs);
    }
    free(plats);
    if (!g->device) { LOG_FATAL("no AMD OpenCL device found\n"); return -1; }
    g->ctx = clCreateContext(NULL, 1, &g->device, NULL, NULL, NULL);
    if (!g->ctx) { LOG_FATAL("clCreateContext failed\n"); return -1; }
    const cl_queue_properties qp[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0};
    g->queue = clCreateCommandQueueWithProperties(g->ctx, g->device, qp, NULL);
    if (!g->queue) { LOG_FATAL("clCreateCommandQueueWithProperties failed\n"); return -1; }
    const char *src = qtc_kernel_source();
    if (!src) { LOG_FATAL("kernel source unavailable\n"); return -1; }
    size_t len = strlen(src);
    cl_int err = 0;
    g->prog = clCreateProgramWithSource(g->ctx, 1, &src, &len, &err);
    if (!g->prog || err != CL_SUCCESS) { LOG_FATAL("clCreateProgramWithSource: %d\n", (int)err); return -1; }
    char opts[512];
    snprintf(opts, sizeof opts, "-cl-std=CL1.2 -cl-finite-math-only %s", env("QTC_CL_OPTS", ""));
    err = clBuildProgram(g->prog, 1, &g->device, opts, NULL, NULL);
    if (err != CL_SUCCESS) {
        size_t loglen = 0;
        clGetProgramBuildInfo(g->prog, g->device, CL_PROGRAM_BUILD_LOG, 0, NULL, &loglen);
        char *log = malloc(loglen + 1);
        if (log) {
            clGetProgramBuildInfo(g->prog, g->device, CL_PROGRAM_BUILD_LOG, loglen, log, NULL);
            log[loglen] = '\0';
            LOG_FATAL("kernel build failed:\n%s\n", log);
            free(log);
        }
        return -1;
    }
    g->kernel = clCreateKernel(g->prog, "qhash_search", &err);
    if (!g->kernel || err != CL_SUCCESS) { LOG_FATAL("clCreateKernel: %d\n", (int)err); return -1; }
    g->built = 1;
    LOG_STATUS("kernel built\n");
    return 0;
}

static void gpu_set_tables(qtc_gpu_t *g, uint32_t d) {
    if (g->d == d && g->gpair && g->gsingle) return;
    /* Free old buffers (small-pool carve is monotonic; a new job reuses
     * the same two buffers after re-uploading). */
    if (g->gpair) clReleaseMemObject(g->gpair);
    if (g->gsingle) clReleaseMemObject(g->gsingle);
    float pair[256][4];
    float single[16][2];
    for (int a = 0; a < 16; a++) {
        double A = (2.0 * a + d) * M_PI / 16.0;
        for (int b = 0; b < 16; b++) {
            double B = (2.0 * b + d) * M_PI / 16.0;
            pair[a * 16 + b][0] = (float)cos(A);
            pair[a * 16 + b][1] = (float)(sin(A) * cos(B));
            pair[a * 16 + b][2] = (float)(sin(A) * sin(B));
            pair[a * 16 + b][3] = 0.0f;
        }
    }
    for (int n = 0; n < 16; n++) {
        double A = (2.0 * n + d) * M_PI / 16.0;
        single[n][0] = (float)cos(A);
        single[n][1] = (float)sin(A);
    }
    /* Allocate from the engine-supplied small pool via pm_alloc, then
     * copy host-side into the carved range. The carved range is engine
     * memory (device-mapped in production; host-mapped in tests), so we
     * write through the pointer pm_alloc returns, then upload via
     * clEnqueueWriteBuffer rather than CL_MEM_COPY_HOST_PTR. */
    void *pair_ptr = NULL, *single_ptr = NULL;
    if (pm_alloc(&pair_ptr, sizeof pair) != hipSuccess ||
        pm_alloc(&single_ptr, sizeof single) != hipSuccess) {
        LOG_FATAL("pm_alloc failed for angle tables\n");
        g->gpair = g->gsingle = NULL;
        return;
    }
    memcpy(pair_ptr, pair, sizeof pair);
    memcpy(single_ptr, single, sizeof single);
    g->gpair = clCreateBuffer(g->ctx, CL_MEM_READ_ONLY, sizeof pair, NULL, NULL);
    g->gsingle = clCreateBuffer(g->ctx, CL_MEM_READ_ONLY, sizeof single, NULL, NULL);
    if (g->gpair)
        clEnqueueWriteBuffer(g->queue, g->gpair, CL_TRUE, 0, sizeof pair, pair, 0, NULL, NULL);
    if (g->gsingle)
        clEnqueueWriteBuffer(g->queue, g->gsingle, CL_TRUE, 0, sizeof single, single, 0, NULL, NULL);
    g->d = d;
}

static void gpu_set_out(qtc_gpu_t *g) {
    if (g->out[0]) return;
    /* One output buffer per flight, so all flights can be queued
     * before any harvest. */
    for (int b = 0; b < QTC_KERNEL_DEPTH; b++) {
        void *ptr = NULL;
        if (pm_alloc(&ptr, QTC_OUT_WORDS * sizeof(uint32_t)) != hipSuccess) {
            LOG_FATAL("pm_alloc failed for output buffer %d\n", b);
            return;
        }
        memset(ptr, 0, QTC_OUT_WORDS * sizeof(uint32_t));
        g->out[b] = clCreateBuffer(g->ctx, CL_MEM_READ_WRITE,
                                   QTC_OUT_WORDS * sizeof(uint32_t), NULL, NULL);
        if (g->out[b]) {
            uint32_t zeros[QTC_OUT_WORDS] = {0};
            clEnqueueWriteBuffer(g->queue, g->out[b], CL_TRUE, 0,
                                 QTC_OUT_WORDS * sizeof(uint32_t), zeros, 0, NULL, NULL);
        }
    }
}

/* Header words 0..2 (tail) are the same for every nonce, so SHA-256 rounds
 * 0..2, most of round 3 and parts of W16..W19 are computed once here. The
 * scalar unit has no rotate, so the compiler would otherwise do this work
 * on the vector units for every nonce. */
static void sha256_prefix(const uint32_t mid[8], const uint32_t tail[3],
                          cl_uint st[8], cl_uint pre[4]) {
    uint32_t v[8];
    memcpy(v, mid, sizeof v);
    for (int i = 0; i < 4; i++) {
        uint32_t a = v[(64 - i) & 7], b = v[(65 - i) & 7], c = v[(66 - i) & 7];
        uint32_t e = v[(68 - i) & 7], f = v[(69 - i) & 7], g = v[(70 - i) & 7];
        uint32_t t1 = v[(71 - i) & 7] + (rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25)) +
                      ((e & f) ^ (~e & g)) + SHA256_K[i] + (i < 3 ? tail[i] : 0u);
        v[(67 - i) & 7] += t1;
        v[(71 - i) & 7] = t1 + (rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22)) +
                          ((a & b) ^ (a & c) ^ (b & c));
    }
    for (int i = 0; i < 8; i++) st[i] = v[i]; /* round 3 still lacks +W3 */
#define S0_(x) (rotr32((x), 7) ^ rotr32((x), 18) ^ ((x) >> 3))
#define S1_(x) (rotr32((x), 17) ^ rotr32((x), 19) ^ ((x) >> 10))
    uint32_t w16 = tail[0] + S0_(tail[1]);
    uint32_t w17 = tail[1] + S0_(tail[2]) + S1_(640u);
    pre[0] = w16;
    pre[1] = w17;
    pre[2] = tail[2] + S1_(w16);
    pre[3] = S0_(0x80000000u) + S1_(w17);
#undef S0_
#undef S1_
}

static void gpu_set_job_args_buf(qtc_gpu_t *g, int buf, const unsigned char header[80],
                                 uint64_t target_hi, const unsigned char target_be[32]) {
    uint32_t mid[8];
    sha256_midstate(header, mid);
    uint32_t tail[3];
    tail[0] = ((uint32_t)header[64] << 24) | ((uint32_t)header[65] << 16) |
              ((uint32_t)header[66] << 8) | (uint32_t)header[67];
    tail[1] = ((uint32_t)header[68] << 24) | ((uint32_t)header[69] << 16) |
              ((uint32_t)header[70] << 8) | (uint32_t)header[71];
    tail[2] = ((uint32_t)header[72] << 24) | ((uint32_t)header[73] << 16) |
              ((uint32_t)header[74] << 8) | (uint32_t)header[75];
    cl_uint mid8[8];
    memcpy(mid8, mid, sizeof mid8);
    cl_uint st8[8], pre[4];
    sha256_prefix(mid, tail, st8, pre);
    if (getenv("QTC_DEBUG_MID")) {
        fprintf(stderr, "[miner] midstate: ");
        for (int i = 0; i < 8; i++) fprintf(stderr, "%08x ", mid[i]);
        fprintf(stderr, " tail: %08x %08x %08x\n", tail[0], tail[1], tail[2]);
    }
    cl_uint thi = (cl_uint)target_hi;
    cl_int e = CL_SUCCESS;
    e |= clSetKernelArg(g->kernel, 0, sizeof(cl_uint8), mid8);
    e |= clSetKernelArg(g->kernel, 1, sizeof(cl_uint8), st8);
    e |= clSetKernelArg(g->kernel, 2, sizeof(cl_uint4), pre);
    e |= clSetKernelArg(g->kernel, 3, sizeof(uint32_t), &tail[0]);
    e |= clSetKernelArg(g->kernel, 4, sizeof(uint32_t), &tail[1]);
    e |= clSetKernelArg(g->kernel, 5, sizeof(uint32_t), &tail[2]);
    e |= clSetKernelArg(g->kernel, 6, sizeof(cl_mem), &g->gpair);
    e |= clSetKernelArg(g->kernel, 7, sizeof(cl_mem), &g->gsingle);
    e |= clSetKernelArg(g->kernel, 8, 256 * 16, NULL); /* __local float4[256] */
    e |= clSetKernelArg(g->kernel, 9, 16 * 8, NULL);   /* __local float2[16] */
    e |= clSetKernelArg(g->kernel, 10, sizeof(cl_uint), &thi);
    e |= clSetKernelArg(g->kernel, 11, sizeof(cl_mem), &g->out[buf]);
    if (e != CL_SUCCESS) {
        LOG_FATAL("kernel arguments rejected: is qhash_rdna2_v2.cl the matching version?\n");
        pm_exit(1);
    }
    (void)target_be;
}

static int gpu_launch(qtc_gpu_t *g, uint32_t offset, uint32_t batch, cl_event *ev_out) {
    /* Fault injection for engine-isolation tests: QTC_FAULT_LAUNCH=N
     * makes the Nth launch fail as if clEnqueueNDRangeKernel errored,
     * driving pm_exit(1) exactly as a real launch fault would. Set N=1
     * for a deterministic fault on the first mining batch. */
    static int launch_count = 0;
    const char *fault_env = getenv("QTC_FAULT_LAUNCH");
    if (fault_env && *fault_env) {
        launch_count++;
        if (launch_count == atoi(fault_env)) {
            LOG_FATAL("clEnqueueNDRangeKernel: %d (injected fault %d)\n",
                      (int)-5, launch_count);
            return -1;
        }
    }
    size_t off = offset, gs = batch, ls = QTC_KERNEL_WORKGROUP;
    cl_int err = clEnqueueNDRangeKernel(g->queue, g->kernel, 1, &off, &gs, &ls,
                                        0, NULL, ev_out);
    if (err != CL_SUCCESS) {
        LOG_FATAL("clEnqueueNDRangeKernel: %d\n", (int)err);
        return -1;
    }
    return 0;
}

static void gpu_zero_out(qtc_gpu_t *g, int buf) {
    static const uint32_t zeros[QTC_OUT_WORDS];
    clEnqueueWriteBuffer(g->queue, g->out[buf], CL_FALSE, 0,
                         QTC_OUT_WORDS * sizeof(uint32_t), zeros, 0, NULL, NULL);
}

/* ------------------------------------------------------------------ */
/* Unmineable Quantus login protocol                                  */
/* ------------------------------------------------------------------ */
/* Unmineable pools do not speak Yiimp: mining.* calls get -32601
 * "Unsupported Quantus method". Instead:
 *   login    {"id":1,"method":"login","params":{"agent","login","pass",
 *              "algo","rigid"}} -> result.id = session, result.job
 *   push     {"method":"job","params":{"job":{job_id, mining_hash,
 *              extranonce, difficulty, target}}}
 *   submit   {"method":"submit","params":{"id":session,"job_id",
 *              "nonce":hex(64B),"result":hex(512-bit hash BE)}}
 *   keepalive{"method":"keepalived","params":{"id":session}} (30 s)
 * PoW is Poseidon2 over mining_hash[32] || nonce[64] (qhash_poseidon.cl);
 * nonce = nonce_high[32] (pool extranonce || 8-byte salt, zero-padded)
 * || nonce_low[32] with the counter in its last 8 bytes. This path is
 * selected by protocol=unmineable or a host containing "unmineable".
 * When fee>0 the worker rotates to the fixed QTC Yiimp fee pool
 * (QTC_FEE_HOST/QTC_FEE_PORT, qtc-sg.lproute.com:8610) as a
 * QTC_CONTRIBUTORS wallet for the first fee_seconds of every hour;
 * see run_qtc_fee_session(). The Yiimp worker is untouched. */
typedef struct {
    int fd;
    char host[256], worker[128], wallet[256], agent[64], algo[32];
    char login[384]; /* wallet[.worker] as sent in login */
    char session[128];
    int have_session, keepalive;
    char job_id[128];
    unsigned char header[32];
    unsigned char extranonce[32];
    int extranonce_len;
    uint64_t difficulty;
    unsigned char target_be[64];
    int have_job;
    uint64_t job_seq;
    int next_id;
    int pending_ids[1024];
    int pending_n;
    uint64_t accepted, rejected, stale;
    char rx[16384];
    size_t rx_len;
} um_pool_t;

int um_port_value = 3333; /* set by worker_unmineable from cfg/env */

/* Bounded QTC/Yiimp fee session (defined after the Yiimp pipeline):
 * mines the fee pool as QTC_CONTRIBUTORS[idx] until `deadline`
 * (wall clock). Returns 0 when the window elapsed, 1 when the fee
 * pool could not be connected (retry_at is set, production
 * continues). Handles pm_want_pause internally. */
static int run_qtc_fee_session(time_t deadline, int idx, time_t *retry_at);

static int um_connect(um_pool_t *p) {
    struct addrinfo hints = {0}, *res = NULL;
    hints.ai_socktype = SOCK_STREAM;
    char portstr[16];
    snprintf(portstr, sizeof portstr, "%d", um_port_value);
    if (getaddrinfo(p->host, portstr, &hints, &res) != 0) return -1;
    int fd = -1;
    for (struct addrinfo *ai = res; ai; ai = ai->ai_next) {
        fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (fd < 0) continue;
        struct timeval tv = {30, 0};
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
        if (connect(fd, ai->ai_addr, ai->ai_addrlen) == 0) break;
        close(fd); fd = -1;
    }
    freeaddrinfo(res);
    if (fd < 0) return -1;
    p->fd = fd;
    p->rx_len = 0;
    p->next_id = 1;
    p->have_job = 0;
    p->have_session = 0;
    p->pending_n = 0;
    return 0;
}

static int um_send_json(um_pool_t *p, const char *fmt, ...) {
    char buf[4096];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    if (n < 0 || (size_t)n >= sizeof buf) return -1;
    buf[n] = '\n';
    size_t off = 0, total = (size_t)n + 1;
    while (off < total) {
        ssize_t w = send(p->fd, buf + off, total - off, MSG_NOSIGNAL);
        if (w <= 0) return -1;
        off += (size_t)w;
    }
    return 0;
}

static int um_read_line(um_pool_t *p, char *buf, size_t cap) {
    size_t off = 0;
    while (off + 1 < cap) {
        char c;
        ssize_t r = recv(p->fd, &c, 1, 0);
        if (r <= 0) return -1;
        if (c == '\n') break;
        buf[off++] = c;
    }
    buf[off] = '\0';
    return 0;
}

/* String value of `key`, searched from p on. Returns -1 if absent or
 * not a quoted string. */
static int um_json_str_after(const char *p, const char *key, char *out, size_t cap) {
    char pat[128];
    snprintf(pat, sizeof pat, "\"%s\"", key);
    const char *q = strstr(p, pat);
    if (!q) return -1;
    q += strlen(pat);
    while (*q == ' ' || *q == '\t' || *q == ':') q++;
    if (*q != '"') return -1;
    q++;
    size_t i = 0;
    while (*q && *q != '"') {
        if (*q == '\\' && q[1]) q++;
        if (i + 1 < cap) out[i++] = *q;
        q++;
    }
    out[i] = '\0';
    return 0;
}

/* Unsigned integer value of `key` from p: JSON number or decimal
 * string. */
static int um_json_u64_after(const char *p, const char *key, uint64_t *out) {
    char pat[128];
    snprintf(pat, sizeof pat, "\"%s\"", key);
    const char *q = strstr(p, pat);
    if (!q) return -1;
    q += strlen(pat);
    while (*q == ' ' || *q == '\t' || *q == ':') q++;
    if (*q == '"') {
        char s[64];
        size_t i = 0;
        for (q++; *q && *q != '"' && i + 1 < sizeof s; q++) s[i++] = *q;
        s[i] = '\0';
        return qtc_poseidon_parse_difficulty(s, out);
    }
    if (!isdigit((unsigned char)*q)) return -1;
    char *end = NULL;
    unsigned long long v = strtoull(q, &end, 10);
    if (end == q) return -1;
    *out = (uint64_t)v;
    return 0;
}

static int um_parse_job(const char *line, um_pool_t *p) {
    const char *anchor = strstr(line, "\"job\"");
    if (!anchor) return -1;
    char mining_hash[80], job_id[128], extranonce_hex[80];
    if (um_json_str_after(anchor, "mining_hash", mining_hash, sizeof mining_hash) != 0 ||
        um_json_str_after(anchor, "job_id", job_id, sizeof job_id) != 0 ||
        um_json_u64_after(anchor, "difficulty", &p->difficulty) != 0 ||
        p->difficulty == 0)
        return -1;
    if (hex_decode(mining_hash, p->header, 32) != 32) return -1;
    p->extranonce_len = 0;
    if (um_json_str_after(anchor, "extranonce", extranonce_hex, sizeof extranonce_hex) == 0) {
        int n = hex_decode(extranonce_hex, p->extranonce, 32);
        if (n < 0) return -1;
        p->extranonce_len = n;
    }
    snprintf(p->job_id, sizeof p->job_id, "%s", job_id);
    qtc_poseidon_target_from_difficulty(p->difficulty, p->target_be);
    p->have_job = 1;
    p->job_seq++;
    LOG_STATUS("unmineable job %s diff=%llu extranonce=%dB\n", p->job_id,
               (unsigned long long)p->difficulty, p->extranonce_len);
    return 0;
}

static int um_line_id(const char *line) {
    const char *q = strstr(line, "\"id\"");
    if (!q) return -1;
    q += 4;
    while (*q == ' ' || *q == ':' || *q == '\t') q++;
    if (!isdigit((unsigned char)*q)) return -1;
    return atoi(q);
}

/* True when the line's "error" value is a non-null object. */
static int um_has_error(const char *line, const char **err_at) {
    const char *q = strstr(line, "\"error\"");
    if (!q) return 0;
    q += 6;
    while (*q == ' ' || *q == '\t' || *q == ':') q++;
    if (*q == '{') { if (err_at) *err_at = q; return 1; }
    return 0;
}

static void um_handle_line(um_pool_t *p, const char *line) {
    if (strstr(line, "\"method\":\"job\"") || strstr(line, "\"method\": \"job\"")) {
        if (um_parse_job(line, p) != 0) LOG_DEBUG("unmineable: bad job push\n");
        return;
    }
    int id = um_line_id(line);
    if (id <= 0 || id == 1) return;
    int slot = -1;
    for (int i = 0; i < p->pending_n; i++)
        if (p->pending_ids[i] == id) { slot = i; break; }
    if (slot < 0) return; /* keepalive reply or unknown id */
    memmove(&p->pending_ids[slot], &p->pending_ids[slot + 1],
            (size_t)(p->pending_n - slot - 1) * sizeof(int));
    p->pending_n--;
    const char *err_at = NULL;
    if (um_has_error(line, &err_at)) {
        char msg[256];
        if (err_at && um_json_str_after(err_at, "message", msg, sizeof msg) == 0 &&
            strcasestr(msg, "stale")) {
            p->stale++;
            LOG_STATUS("SHARE STALE (%llu)\n", (unsigned long long)p->stale);
        } else {
            p->rejected++;
            LOG_STATUS("SHARE REJECTED (%llu)\n", (unsigned long long)p->rejected);
            LOG_DEBUG("unmineable submit rejected: %s\n", line);
        }
        return;
    }
    if (strstr(line, "\"OK\"") || json_result_true(line)) {
        p->accepted++;
        LOG_STATUS("SHARE ACCEPTED (%llu)\n", (unsigned long long)p->accepted);
    } else {
        p->rejected++;
        LOG_STATUS("SHARE REJECTED (%llu)\n", (unsigned long long)p->rejected);
        LOG_DEBUG("unmineable submit reply: %s\n", line);
    }
}

static void um_drain(um_pool_t *p) {
    while (p->fd >= 0) {
        ssize_t r = recv(p->fd, p->rx + p->rx_len, sizeof p->rx - p->rx_len, MSG_DONTWAIT);
        if (r < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) break;
        if (r <= 0) { close(p->fd); p->fd = -1; p->rx_len = 0; break; }
        p->rx_len += (size_t)r;
        char *line = p->rx, *nl;
        while ((nl = memchr(line, '\n', (size_t)(p->rx + p->rx_len - line)))) {
            *nl = '\0';
            um_handle_line(p, line);
            line = nl + 1;
        }
        p->rx_len -= (size_t)(line - p->rx);
        memmove(p->rx, line, p->rx_len);
        if (p->rx_len == sizeof p->rx) { close(p->fd); p->fd = -1; p->rx_len = 0; }
    }
}

static int um_login(um_pool_t *p) {
    if (um_send_json(p, "{\"id\":1,\"method\":\"login\",\"params\":"
                        "{\"agent\":\"%s\",\"login\":\"%s\",\"pass\":\"x\","
                        "\"algo\":\"%s\",\"rigid\":\"%s\"}}",
                     p->agent, p->login, p->algo, p->worker) != 0)
        return -1;
    char line[8192];
    for (int tries = 0; tries < 32; tries++) {
        if (um_read_line(p, line, sizeof line) != 0) return -1;
        if (strstr(line, "\"method\":\"job\"") || strstr(line, "\"method\": \"job\"")) {
            um_parse_job(line, p);
            continue;
        }
        if (um_line_id(line) != 1) continue;
        const char *err_at = NULL;
        if (um_has_error(line, &err_at)) {
            LOG_STATUS("unmineable login failed: %.*s\n", 300, line);
            return -1;
        }
        const char *result = strstr(line, "\"result\"");
        if (!result || um_json_str_after(result, "id", p->session, sizeof p->session) != 0) {
            LOG_STATUS("unmineable login reply without session id: %.*s\n", 300, line);
            return -1;
        }
        p->keepalive = strstr(line, "\"keepalive\"") != NULL;
        p->have_session = 1;
        if (strstr(line, "\"job\"")) um_parse_job(line, p);
        LOG_STATUS("unmineable logged in (keepalive=%s)\n", p->keepalive ? "yes" : "no");
        return 0;
    }
    return -1;
}

static void hex_encode(const unsigned char *in, size_t n, char *out) {
    static const char d[] = "0123456789abcdef";
    for (size_t i = 0; i < n; i++) {
        out[2 * i] = d[in[i] >> 4];
        out[2 * i + 1] = d[in[i] & 15];
    }
    out[2 * n] = '\0';
}

static int um_submit(um_pool_t *p, const unsigned char nonce[64],
                     const unsigned char hash[64]) {
    int id = p->next_id++;
    char nonce_hex[129], hash_hex[129];
    hex_encode(nonce, 64, nonce_hex);
    hex_encode(hash, 64, hash_hex);
    if (um_send_json(p, "{\"id\":%d,\"method\":\"submit\",\"params\":"
                        "{\"id\":\"%s\",\"job_id\":\"%s\",\"nonce\":\"%s\",\"result\":\"%s\"}}",
                     id, p->session, p->job_id, nonce_hex, hash_hex) != 0) {
        p->rejected++;
        LOG_DEBUG("unmineable submit send failed job=%s\n", p->job_id);
        return -1;
    }
    if (p->pending_n < 1024) p->pending_ids[p->pending_n++] = id;
    return 0;
}

static void um_random_salt(unsigned char out[8]) {
    FILE *f = fopen("/dev/urandom", "rb");
    if (f) {
        int ok = fread(out, 1, 8, f) == 8;
        fclose(f);
        if (ok) return;
    }
    uint64_t v = (uint64_t)time(NULL) ^ ((uint64_t)getpid() << 32) ^ (uint64_t)clock();
    for (int i = 0; i < 8; i++) out[i] = (unsigned char)(v >> (8 * i));
}

/* Poseidon2 GPU host for the Unmineable path. */
typedef struct {
    cl_context ctx;
    cl_device_id device;
    cl_command_queue queue;
    cl_program prog;
    cl_kernel kernel;
    cl_mem m_state, m_high, m_out;
    uint8_t out_host[4 + 63 * 64];
} um_gpu_t;

/* Poseidon2 kernel source path: env QTC_POSEIDON_KERNEL wins, else the
 * build-time default (build.sh bakes an absolute path when
 * QTC_POSEIDON_KERNEL is set; the engine's cwd is not qhash-idle). */
#ifndef QTC_POSEIDON_KERNEL
#define QTC_POSEIDON_KERNEL "qhash_poseidon.cl"
#endif
static int um_gpu_init(um_gpu_t *g) {
    memset(g, 0, sizeof *g);
    cl_uint nplat = 0;
    if (clGetPlatformIDs(0, NULL, &nplat) != CL_SUCCESS || nplat == 0) return -1;
    cl_platform_id *plats = malloc(nplat * sizeof *plats);
    if (!plats || clGetPlatformIDs(nplat, plats, NULL) != CL_SUCCESS) { free(plats); return -1; }
    for (cl_uint pi = 0; pi < nplat; pi++) {
        cl_uint ndev = 0;
        if (clGetDeviceIDs(plats[pi], 0xFFFFFFFFu, 0, NULL, &ndev) != CL_SUCCESS || ndev == 0)
            continue;
        cl_device_id *devs = malloc(ndev * sizeof *devs);
        if (!devs || clGetDeviceIDs(plats[pi], 0xFFFFFFFFu, ndev, devs, NULL) != CL_SUCCESS) {
            free(devs); continue;
        }
        char vendor[128] = {0};
        clGetDeviceInfo(devs[0], CL_DEVICE_VENDOR, sizeof vendor, vendor, NULL);
        if (strstr(vendor, "Advanced Micro Devices") || strstr(vendor, "AMD")) {
            g->device = devs[0];
            free(devs);
            break;
        }
        free(devs);
    }
    free(plats);
    if (!g->device) { LOG_FATAL("no AMD OpenCL device found\n"); return -1; }
    g->ctx = clCreateContext(NULL, 1, &g->device, NULL, NULL, NULL);
    if (!g->ctx) { LOG_FATAL("clCreateContext failed\n"); return -1; }
    const cl_queue_properties qp[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0};
    g->queue = clCreateCommandQueueWithProperties(g->ctx, g->device, qp, NULL);
    if (!g->queue) { LOG_FATAL("clCreateCommandQueueWithProperties failed\n"); return -1; }
    const char *path = env("QTC_POSEIDON_KERNEL", QTC_POSEIDON_KERNEL);
    FILE *f = fopen(path, "rb");
    if (!f) { LOG_FATAL("poseidon kernel source not found: %s\n", path); return -1; }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    if (n <= 0) { fclose(f); return -1; }
    rewind(f);
    char *src = malloc((size_t)n + 1);
    if (!src || fread(src, 1, (size_t)n, f) != (size_t)n) {
        free(src); fclose(f); return -1;
    }
    fclose(f);
    src[n] = '\0';
    size_t len = (size_t)n;
    cl_int err = 0;
    g->prog = clCreateProgramWithSource(g->ctx, 1, (const char **)&src, &len, &err);
    free(src);
    if (!g->prog || err != CL_SUCCESS) { LOG_FATAL("clCreateProgramWithSource: %d\n", (int)err); return -1; }
    /* v4 kernel is built with -DFAST_REDUCE (inexact reduction on
     * ~1-in-10^6 hashes). Safe only because the worker CPU-verifies
     * every candidate (qtc_poseidon_hash + meets_target) before any
     * submit; keep that check. QTC_POSEIDON_CL_OPTS appends extra flags. */
    char build_opts[512];
    snprintf(build_opts, sizeof build_opts, "-cl-std=CL1.2 -DFAST_REDUCE %s",
             env("QTC_POSEIDON_CL_OPTS", ""));
    err = clBuildProgram(g->prog, 1, &g->device, build_opts, NULL, NULL);
    if (err != CL_SUCCESS) {
        size_t loglen = 0;
        clGetProgramBuildInfo(g->prog, g->device, CL_PROGRAM_BUILD_LOG, 0, NULL, &loglen);
        char *log = malloc(loglen + 1);
        if (log) {
            clGetProgramBuildInfo(g->prog, g->device, CL_PROGRAM_BUILD_LOG, loglen, log, NULL);
            log[loglen] = '\0';
            LOG_FATAL("poseidon kernel build failed:\n%s\n", log);
            free(log);
        }
        return -1;
    }
    g->kernel = clCreateKernel(g->prog, "qtc_poseidon_search", &err);
    if (!g->kernel || err != CL_SUCCESS) { LOG_FATAL("clCreateKernel: %d\n", (int)err); return -1; }
    g->m_state = clCreateBuffer(g->ctx, CL_MEM_READ_WRITE, 12 * sizeof(uint64_t), NULL, NULL);
    g->m_high = clCreateBuffer(g->ctx, CL_MEM_READ_WRITE, 32, NULL, NULL);
    g->m_out = clCreateBuffer(g->ctx, CL_MEM_READ_WRITE, sizeof g->out_host, NULL, NULL);
    if (!g->m_state || !g->m_high || !g->m_out) { LOG_FATAL("poseidon buffers failed\n"); return -1; }
    LOG_STATUS("poseidon kernel built (%s)\n", path);
    return 0;
}

/* Run one batch. Returns candidate count (0..63) or -1 on GPU error. */
static int um_launch(um_gpu_t *g, const uint64_t state_in[12],
                     const unsigned char nonce_high[32], uint64_t batch_base,
                     uint32_t target_hi, unsigned char target_b4, size_t batch) {
    if (clEnqueueWriteBuffer(g->queue, g->m_state, CL_TRUE, 0,
                             12 * sizeof(uint64_t), state_in, 0, NULL, NULL) != CL_SUCCESS)
        return -1;
    if (clEnqueueWriteBuffer(g->queue, g->m_high, CL_TRUE, 0, 32, nonce_high, 0, NULL, NULL) != CL_SUCCESS)
        return -1;
    static const uint8_t zeros[4 + 63 * 64];
    if (clEnqueueWriteBuffer(g->queue, g->m_out, CL_TRUE, 0, sizeof g->out_host,
                             zeros, 0, NULL, NULL) != CL_SUCCESS)
        return -1;
    clSetKernelArg(g->kernel, 0, sizeof g->m_state, &g->m_state);
    clSetKernelArg(g->kernel, 1, sizeof g->m_high, &g->m_high);
    clSetKernelArg(g->kernel, 2, sizeof batch_base, &batch_base);
    clSetKernelArg(g->kernel, 3, sizeof target_hi, &target_hi);
    clSetKernelArg(g->kernel, 4, sizeof target_b4, &target_b4);
    clSetKernelArg(g->kernel, 5, sizeof g->m_out, &g->m_out);
    size_t gs = batch;
    size_t local = 256; /* v2 kernel: work-group 256 measured ~2x vs no local size */
    if (clEnqueueNDRangeKernel(g->queue, g->kernel, 1, NULL, &gs, &local, 0, NULL, NULL) != CL_SUCCESS)
        return -1;
    if (clFinish(g->queue) != CL_SUCCESS) return -1;
    if (clEnqueueReadBuffer(g->queue, g->m_out, CL_TRUE, 0, sizeof g->out_host,
                            g->out_host, 0, NULL, NULL) != CL_SUCCESS)
        return -1;
    uint32_t count = *(uint32_t *)g->out_host;
    return count > 63 ? 63 : (int)count;
}

static void *worker_unmineable(void *unused) {
    (void)unused;
    um_pool_t pool;
    memset(&pool, 0, sizeof pool);
    pool.fd = -1;
    snprintf(pool.host, sizeof pool.host, "%s", cfg_or_env(g_cfg_host, "PM_HOST", "127.0.0.1"));
    um_port_value = atoi(cfg_or_env(g_cfg_port, "PM_PORT", "3333"));
    snprintf(pool.worker, sizeof pool.worker, "%s", cfg_or_env(g_cfg_worker, "PM_WORKER", "idle"));
    snprintf(pool.wallet, sizeof pool.wallet, "%s",
             cfg_or_env(g_cfg_wallet, "QTC_WALLET", env("MINER_WALLET", "")));
    snprintf(pool.agent, sizeof pool.agent, "qtc_idle/1.0 (OpenCL RDNA2)");
    snprintf(pool.algo, sizeof pool.algo, "%s",
             g_cfg_algo[0] ? g_cfg_algo : env("QTC_ALGO", "quantus"));
    if (strchr(pool.wallet, ':'))
        snprintf(pool.login, sizeof pool.login, "%s", pool.wallet);
    else
        snprintf(pool.login, sizeof pool.login, "%s.%s", pool.wallet, pool.worker);

    if (g_cfg_log_level >= 0) { g_level = g_cfg_log_level; g_level_set = 1; }
    if (g_cfg_status_secs >= 0) { g_status_secs = g_cfg_status_secs; g_status_set = 1; }
    if (g_level_set == 0) {
        const char *ll = env("PM_LOG_LEVEL", env("QTC_LOG_LEVEL", ""));
        if (*ll) {
            int lv = parse_log_level(ll);
            if (lv >= 0) g_level = lv;
        } else if (env("PM_QUIET", "")[0] == '1' || env("QTC_QUIET", "")[0] == '1') {
            g_level = QTC_LOG_STATUS;
        }
    }
    if (g_status_set == 0) {
        const char *ss = env("PM_STATUS_SECS", env("QTC_STATUS_SECS", ""));
        if (*ss) g_status_secs = atoi(ss);
    }
    /* Cross-protocol fee: during the first fee_seconds of every hour
     * mine QTC on the Yiimp fee pool instead of Quantus here. */
    FeeState fee; memset(&fee, 0, sizeof fee);
    {
        const char *fv = g_cfg_fee[0] ? g_cfg_fee : env("QTC_FEE", "0.5");
        fee.percent = atof(fv);
        fee.enabled = fee.percent > 0.0;
        fee.fee_seconds = fee.enabled ? (int)(fee.percent * 36.0 + 0.5) : 0;
        fee.cur_idx = -1; fee.pending_idx = -1;
        LOG_STATUS("protocol=unmineable host=%s port=%d algo=%s fee %s: %.4g%% -> %d s/hr windows, K=%d, fee pool %s:%s (QTC/Yiimp)\n",
                   pool.host, um_port_value, pool.algo,
                   fee.enabled ? "ON" : "OFF", fee.percent, fee.fee_seconds,
                   fee_ncontrib(),
                   env("QTC_FEE_HOST", QTC_FEE_HOST),
                   env("QTC_FEE_PORT", QTC_FEE_PORT));
    }

    while (!pm_gpu_enter()) pm_wait_resume();
    if (hipSetDevice(0) != hipSuccess) {
        LOG_FATAL("hipSetDevice failed\n");
        pm_exit(1);
    }
    um_gpu_t gpu;
    if (um_gpu_init(&gpu) != 0) {
        LOG_FATAL("unmineable GPU init failed\n");
        pm_exit(1);
    }
    size_t batch = 1u << 22; /* 4 Mi: best measured for the v2 kernel */
    const char *bs = getenv("QTC_POSEIDON_BATCH");
    if (bs && *bs && (batch = (size_t)strtoull(bs, NULL, 10)) == 0) batch = 1u << 22;

    unsigned char nonce_high[32];
    uint64_t state_in[12];
    uint32_t target_hi = 0;
    unsigned char target_b4 = 0;
    uint64_t counter = 0, built_seq = 0;
    int job_built = 0;
    uint64_t scanned = 0;
    time_t last_status = time(NULL), last_keepalive = 0;
    double window_start = mono_secs();

    for (;;) {
        if (pm_want_pause()) {
            clFinish(gpu.queue);
            pm_gpu_leave();
            pm_wait_resume();
            continue;
        }
        /* Fee window: switch to the QTC Yiimp fee pool for the rest
         * of the window. The burst owns the GPU until the deadline
         * (or a connect failure, which retries after 15 s); falling
         * through resumes production, reconnecting if the Unmineable
         * socket went stale while the fee pool was used. */
        if (fee.enabled && fee_window_active(fee_now(), fee.fee_seconds) &&
            time(NULL) >= fee.retry_at) {
            time_t now_fee = fee_now();
            run_qtc_fee_session((now_fee / 3600) * 3600 + fee.fee_seconds,
                                fee_window_contrib(now_fee), &fee.retry_at);
            continue;
        }
        if (pool.fd < 0) {
            clFinish(gpu.queue);
            pm_gpu_leave();
            int ok = 0;
            for (int attempt = 0; attempt < 8 && !pm_want_pause(); attempt++) {
                LOG_DEBUG("unmineable connect attempt %d to %s:%d\n", attempt, pool.host, um_port_value);
                if (um_connect(&pool) != 0) { LOG_DEBUG("connect failed\n"); sleep(1 << attempt < 30 ? 1 << attempt : 30); continue; }
                if (um_login(&pool) != 0) { close(pool.fd); pool.fd = -1; sleep(1 << attempt < 30 ? 1 << attempt : 30); continue; }
                ok = 1;
                break;
            }
            job_built = 0;
            counter = 0;
            if (!ok) { if (!pm_gpu_enter()) pm_wait_resume(); continue; }
            if (!pm_gpu_enter()) pm_wait_resume();
        }
        um_drain(&pool);
        if (pool.fd < 0) continue;
        if (pool.keepalive && pool.have_session && time(NULL) - last_keepalive >= 30) {
            if (um_send_json(&pool, "{\"id\":%d,\"method\":\"keepalived\",\"params\":{\"id\":\"%s\"}}",
                             pool.next_id++, pool.session) == 0)
                last_keepalive = time(NULL);
        }
        if (!pool.have_job) {
            struct timespec ts = {0, 100 * 1000000L};
            nanosleep(&ts, NULL);
            continue;
        }
        if (!job_built || pool.job_seq != built_seq) {
            if (pool.extranonce_len > 24) {
                LOG_DEBUG("unmineable job %s: extranonce %dB too long, waiting\n",
                          pool.job_id, pool.extranonce_len);
                struct timespec ts = {0, 100 * 1000000L};
                nanosleep(&ts, NULL);
                continue;
            }
            memset(nonce_high, 0, 32);
            memcpy(nonce_high, pool.extranonce, (size_t)pool.extranonce_len);
            unsigned char salt[8];
            um_random_salt(salt);
            memcpy(nonce_high + pool.extranonce_len, salt, 8);
            uint8_t prefix[64];
            memcpy(prefix, pool.header, 32);
            memcpy(prefix + 32, nonce_high, 32);
            qtc_poseidon_absorb_prefix(prefix, state_in);
            target_hi = ((uint32_t)pool.target_be[0] << 24) |
                        ((uint32_t)pool.target_be[1] << 16) |
                        ((uint32_t)pool.target_be[2] << 8) | (uint32_t)pool.target_be[3];
            target_b4 = pool.target_be[4];
            counter = 0;
            built_seq = pool.job_seq;
            job_built = 1;
        }
        int n = um_launch(&gpu, state_in, nonce_high, counter, target_hi, target_b4, batch);
        if (n < 0) {
            LOG_FATAL("unmineable launch failed\n");
            pm_exit(1);
        }
        counter += batch;
        scanned += batch;
        uint64_t launch_seq = built_seq;
        for (int i = 0; i < n; i++) {
            const unsigned char *nonce = gpu.out_host + 4 + i * 64;
            uint8_t hash[64];
            qtc_poseidon_hash(pool.header, nonce, hash);
            if (!qtc_poseidon_meets_target(hash, pool.target_be)) continue;
            if (pool.job_seq != launch_seq) continue; /* job moved on mid-launch */
            um_submit(&pool, nonce, hash);
        }
        time_t now = time(NULL);
        int interval = g_status_secs > 0 ? g_status_secs : QTC_STATUS_DEFAULT_SECS;
        if (g_level > QTC_LOG_SILENT && interval > 0 && now - last_status >= interval) {
            double active = mono_secs() - window_start;
            LOG_STATUS("status: scanned=%llu accepted=%llu rejected=%llu stale=%llu job=%s rate=%.3f MH/s\n",
                       (unsigned long long)scanned, (unsigned long long)pool.accepted,
                       (unsigned long long)pool.rejected, (unsigned long long)pool.stale,
                       pool.job_id, active > 0 ? (double)scanned / active / 1e6 : 0.0);
            last_status = now;
            scanned = 0;
            window_start = mono_secs();
        }
    }
}

/* ------------------------------------------------------------------ */
/* Worker thread                                                       */
/* ------------------------------------------------------------------ */
/* ------------------------------------------------------------------ */
/* Rolling pipeline                                                    */
/* ------------------------------------------------------------------ */
typedef struct {
    cl_event kernel_ev, read_ev;
    uint32_t out[QTC_OUT_WORDS];
    /* Snapshot taken at launch: a new job may arrive before harvest. */
    unsigned char header[80], target_be[32];
    char job_id[64], extranonce2[65];
} Flight;

typedef struct {
    Flight f[QTC_KERNEL_DEPTH];
    int head, inflight;
    uint32_t batch;
    uint64_t scanned;
    /* rate window */
    uint64_t win_nonces, win_busy_ns;
    double win_active, span_start; /* span_start < 0: GPU not in use */
} Pipe;

static double mono_secs(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

static void pipe_launch(Pipe *pp, qtc_gpu_t *g, qtc_pool_t *p, uint32_t nonce) {
    int slot = (pp->head + pp->inflight) % QTC_KERNEL_DEPTH;
    Flight *f = &pp->f[slot];
    memcpy(f->header, p->header, 80);
    memcpy(f->target_be, p->target_be, 32);
    snprintf(f->job_id, sizeof f->job_id, "%s", p->job_id);
    snprintf(f->extranonce2, sizeof f->extranonce2, "%s", p->extranonce2);
    if (pp->span_start < 0) pp->span_start = mono_secs();
    gpu_set_job_args_buf(g, slot, p->header, p->target_hi, p->target_be);
    gpu_zero_out(g, slot);
    if (gpu_launch(g, nonce, pp->batch, &f->kernel_ev) != 0) pm_exit(1);
    /* Queue the read behind its kernel now; wait for it later. */
    if (cl_check(clEnqueueReadBuffer(g->queue, g->out[slot], CL_FALSE, 0, sizeof f->out,
                                     f->out, 0, NULL, &f->read_ev), "read") != CL_SUCCESS)
        pm_exit(1);
    clFlush(g->queue);
    pp->inflight++;
}

/* Wait for the oldest flight only, then pass its candidates on. */
static void pipe_harvest(Pipe *pp) {
    Flight *f = &pp->f[pp->head];
    if (cl_check(clWaitForEvents(1, &f->read_ev), "wait") != CL_SUCCESS) pm_exit(1);
    cl_ulong t0 = 0, t1 = 0;
    if (clGetEventProfilingInfo(f->kernel_ev, CL_PROFILING_COMMAND_START, sizeof t0, &t0, NULL) == CL_SUCCESS &&
        clGetEventProfilingInfo(f->kernel_ev, CL_PROFILING_COMMAND_END, sizeof t1, &t1, NULL) == CL_SUCCESS && t1 > t0)
        pp->win_busy_ns += t1 - t0;
    clReleaseEvent(f->kernel_ev);
    clReleaseEvent(f->read_ev);
    pp->scanned += pp->batch;
    pp->win_nonces += pp->batch;
    uint32_t count = f->out[0] < QTC_MAX_CANDIDATES ? f->out[0] : QTC_MAX_CANDIDATES;
    for (uint32_t i = 0; i < count; i++) {
        CandItem it;
        memset(&it, 0, sizeof it);
        memcpy(it.header, f->header, 80);
        memcpy(it.target_be, f->target_be, 32);
        it.nonce = f->out[1 + i];
        snprintf(it.job_id, sizeof it.job_id, "%s", f->job_id);
        snprintf(it.extranonce2, sizeof it.extranonce2, "%s", f->extranonce2);
        it.ntime = (uint32_t)f->header[68] | ((uint32_t)f->header[69] << 8) |
                   ((uint32_t)f->header[70] << 16) | ((uint32_t)f->header[71] << 24);
        cand_enqueue(&it);
    }
    pp->head = (pp->head + 1) % QTC_KERNEL_DEPTH;
    pp->inflight--;
}

/* Finish everything queued. Required before releasing the GPU or doing
 * anything that can block (hipDeviceSynchronize does not cover OpenCL). */
static void pipe_drain(Pipe *pp) {
    while (pp->inflight) pipe_harvest(pp);
    if (pp->span_start >= 0) {
        pp->win_active += mono_secs() - pp->span_start;
        pp->span_start = -1;
    }
}

static void *worker(void *unused) {
    (void)unused;
    qtc_pool_t pool;
    memset(&pool, 0, sizeof pool);
    pool.fd = -1; /* no connection yet */
    snprintf(pool.host, sizeof pool.host, "%s", cfg_or_env(g_cfg_host, "PM_HOST", "127.0.0.1"));
    pool.port = atoi(cfg_or_env(g_cfg_port, "PM_PORT", "3333"));
    snprintf(pool.worker, sizeof pool.worker, "%s", cfg_or_env(g_cfg_worker, "PM_WORKER", "idle"));
    snprintf(pool.wallet, sizeof pool.wallet, "%s",
             cfg_or_env(g_cfg_wallet, "QTC_WALLET", env("MINER_WALLET", "")));
    snprintf(pool.agent, sizeof pool.agent, "qtc_idle/1.0 (OpenCL RDNA2)");

    if (g_cfg_log_level >= 0) { g_level = g_cfg_log_level; g_level_set = 1; }
    if (g_cfg_status_secs >= 0) { g_status_secs = g_cfg_status_secs; g_status_set = 1; }
    if (g_level_set == 0) {
        const char *ll = env("PM_LOG_LEVEL", env("QTC_LOG_LEVEL", ""));
        if (*ll) {
            int lv = parse_log_level(ll);
            if (lv >= 0) g_level = lv;
        } else if (env("PM_QUIET", "")[0] == '1' || env("QTC_QUIET", "")[0] == '1') {
            g_level = QTC_LOG_STATUS;
        }
    }
    if (g_status_set == 0) {
        const char *ss = env("PM_STATUS_SECS", env("QTC_STATUS_SECS", ""));
        if (*ss) g_status_secs = atoi(ss);
    }
    /* Diagnostic mode: diag= in args wins; otherwise PM_DIAG/QTC_DIAG. */
    if (!g_diag) {
        const char *dv = env("PM_DIAG", env("QTC_DIAG", ""));
        if (!strcmp(dv, "1") || !strcmp(dv, "on") || !strcmp(dv, "yes") ||
            !strcmp(dv, "true")) {
            g_diag = 1;
        }
    }
    if (g_diag) {
        diag_resolve_path();
        LOG_STATUS("diagnostic mode ON: share records -> %s\n", g_diag_path);
    }

    /* Contributor fee: default 0.5% when the args omit fee=;
     * fee=0 disables. Stateless wall-clock windows:
     * first fee_seconds of every hour, round-robin contributors. */
    FeeState fee; memset(&fee, 0, sizeof fee);
    {
        const char *fv = g_cfg_fee[0] ? g_cfg_fee : env("QTC_FEE", "0.5");
        fee.percent = atof(fv);
        fee.enabled = fee.percent > 0.0;
        fee.fee_seconds = fee.enabled ? (int)(fee.percent * 36.0 + 0.5) : 0;
        fee.cur_idx = -1; fee.pending_idx = -1;
        LOG_STATUS("fee %s: %.4g%% -> %d s/hr windows, K=%d\n",
                   fee.enabled ? "ON" : "OFF", fee.percent, fee.fee_seconds,
                   fee_ncontrib());
    }

    /* GPU init happens once, inside the GPU loan. */
    LOG_DEBUG("worker: entering GPU loan\n");
    while (!pm_gpu_enter()) pm_wait_resume();
    hipError_t herr = hipSetDevice(0);
    if (herr != hipSuccess) {
        LOG_FATAL("hipSetDevice: %d\n", (int)herr);
        pm_exit(1);
    }
    qtc_gpu_t gpu;
    if (gpu_init(&gpu) != 0) {
        LOG_FATAL("GPU init failed\n");
        pm_exit(1);
    }
    gpu_set_out(&gpu);

    /* Verify threads: FP64-check harvested candidates and hand
     * verified nonces back for submission on this connection.
     * Stopped only on worker exit (pm_exit). The kernel filters on the
     * top 32 bits of the hash, so candidates are about 1 in 2^32. */
    cand_stop = 0;
    {
        int nverify = 8;
        const char *nv = getenv("QTC_VERIFY_THREADS");
        if (nv && *nv) nverify = atoi(nv);
        if (nverify < 1) nverify = 1;
        if (nverify > 32) nverify = 32;
        for (int i = 0; i < nverify; i++) {
            pthread_t vt;
            if (pthread_create(&vt, NULL, verify_thread, NULL) == 0)
                pthread_detach(vt);
        }
    }

    uint32_t batch = g_cfg_batch > 0 ? (uint32_t)g_cfg_batch : QTC_KERNEL_BATCH;
    static Pipe pp;
    memset(&pp, 0, sizeof pp);
    pp.batch = batch;
    pp.span_start = -1;
    /* Persistent nonce cursor: never re-scans the same nonce twice
     * for a given job. Pearl's equivalent is sA = seedbase + job *
     * 0x100000001 + scan; here the cursor walks the 32-bit nonce
     * space monotonically and re-seeds from a job hash on every
     * new job (ntime changes per job, so the cursor re-seed also
     * changes the search phase). */
    uint32_t nonce_cursor = 0;
    uint32_t last_job_seq = 0;
    time_t last_status = time(NULL);

    for (;;) {
        if (pm_want_pause()) { pipe_drain(&pp); pm_gpu_leave(); pm_wait_resume(); continue; }
        /* Fee switch at a quiescent boundary (before the connect
         * check): prepare a fresh connection to the wanted wallet on
         * the same pool, then adopt it. A failed prepare keeps the
         * current connection and retries after 15 s — the fee is
         * never forced at the cost of a live session. */
        if (fee.enabled && fee_boundary_check(&fee, pool.wallet, fee_now())) {
            if (time(NULL) >= fee.retry_at) {
                qtc_pool_t next = pool;
                if (fee.pending_idx >= 0)
                    snprintf(next.wallet, sizeof next.wallet, "%s",
                             QTC_CONTRIBUTORS[fee.pending_idx]);
                /* Connecting blocks, so finish the GPU work first and
                 * read any replies already waiting. */
                pipe_drain(&pp);
                pool_drain(&pool);
                if (pool_connect_full(&next) == 0) {
                    if (pool.fd >= 0) close(pool.fd);
                    pool = next;
                    submit_reset();
                    fee.cur_mode = (fee.pending_idx >= 0) ? 1 : 0;
                    fee.cur_idx = fee.pending_idx;
                    fee.pending = 0;
                    LOG_STATUS("fee -> %s contributor#%d\n",
                               (fee.pending_idx >= 0) ? "CONTRIBUTOR" : "PRODUCTION",
                               fee.cur_idx);
                } else {
                    fee.pending = 0;
                    fee.retry_at = time(NULL) + 15;
                    LOG_DEBUG("fee switch prepare failed; staying on %s\n",
                              pool.wallet);
                }
            } else {
                fee.pending = 0;
            }
        }
        /* Connect / authorize outside the GPU loan (spec §4). */
        if (pool.fd < 0) {
            pipe_drain(&pp);
            pm_gpu_leave();
            submit_reset();
            int ok = 0;
            for (int attempt = 0; attempt < 5 && !pm_want_pause(); attempt++) {
                LOG_DEBUG("connect attempt %d to %s:%d\n", attempt, pool.host, pool.port);
                if (pool_connect(&pool) != 0) { LOG_DEBUG("connect failed\n"); sleep(1 << attempt); continue; }
                if (pool_subscribe(&pool) != 0 || pool_authorize(&pool) != 0) {
                    close(pool.fd); pool.fd = -1; sleep(1 << attempt); continue;
                }
                ok = 1;
                break;
            }
            if (!ok) { if (!pm_gpu_enter()) pm_wait_resume(); continue; }
            /* The pool sends set_difficulty + mining.notify immediately
             * after authorize; drain them before mining. The notify may
             * arrive a moment after authorize returns, so wait briefly. */
            for (int w = 0; w < 20 && !pool.have_job && !pm_want_pause(); w++) {
                pool_drain(&pool);
                if (pool.have_job) break;
                struct timespec ts = {0, 100 * 1000000L};
                nanosleep(&ts, NULL);
            }
            if (!pool.have_job) { sleep(1); continue; }
        }
        /* Read new jobs and submit replies, then send verified shares.
         * Neither waits for the network. */
        pool_drain(&pool);
        if (pool.fd < 0) continue;
        for (;;) {
            pthread_mutex_lock(&ver_mu);
            if (ver_q_len == 0) { pthread_mutex_unlock(&ver_mu); break; }
            VerifiedItem v = ver_q[ver_q_head];
            ver_q_head = (ver_q_head + 1) % QTC_VER_Q_CAP;
            ver_q_len--;
            pthread_cond_signal(&ver_cv);
            pthread_mutex_unlock(&ver_mu);
            /* The target may have tightened since this batch was launched.
             * final_hash is populated unconditionally (diag reuses it). */
            if (!diag_hash_meets_target(v.final_hash, pool.target_be)) { g_dropped++; continue; }
            if (pool_submit_snap(&pool, &v) != 0) g_rejected++;
        }
        /* Never hash without a job: an unparsed or late mining.notify
         * would otherwise leave an all-zero header being mined. */
        if (!pool.have_job) {
            pipe_drain(&pp);
            struct timespec ts = {0, 100 * 1000000L};
            nanosleep(&ts, NULL);
            continue;
        }
        /* Pause requested: the top of the loop drains and leaves. */
        if (!pm_gpu_enter()) continue;

        if (pool.job_seq != last_job_seq) {
            last_job_seq = pool.job_seq;
            nonce_cursor = 0;
        }
        uint32_t ntime = (uint32_t)pool.header[68] | ((uint32_t)pool.header[69] << 8) |
                         ((uint32_t)pool.header[70] << 16) | ((uint32_t)pool.header[71] << 24);
        gpu_set_tables(&gpu, ntime >= 1758762000u ? 1 : 0);

        /* Top the queue up, then wait for the oldest batch only. The
         * others keep the GPU busy while the host does the next pass. */
        while (pp.inflight < QTC_KERNEL_DEPTH) {
            if (nonce_cursor > 0xFFFFFFFFu - batch) {
                pool.en2++;           /* fresh 2^32 search space */
                build_merkle(&pool);
                nonce_cursor = 0;
            }
            pipe_launch(&pp, &gpu, &pool, nonce_cursor);
            nonce_cursor += batch;
        }
        pipe_harvest(&pp);

        time_t now = time(NULL);
        int interval = g_status_secs > 0 ? g_status_secs : QTC_STATUS_DEFAULT_SECS;
        if (g_level > QTC_LOG_SILENT && interval > 0 && now - last_status >= interval) {
            double m = mono_secs();
            double active = pp.win_active + (pp.span_start >= 0 ? m - pp.span_start : 0);
            double busy_s = 1e-9 * (double)pp.win_busy_ns;
            LOG_STATUS("status: scanned=%llu accepted=%llu rejected=%llu pending=%llu dropped=%llu job=%s "
                       "rate=%.3f GH/s kernel=%.3f GH/s gpu_busy=%.1f%%\n",
                       (unsigned long long)pp.scanned, (unsigned long long)g_accepted,
                       (unsigned long long)g_rejected, (unsigned long long)g_pending,
                       (unsigned long long)g_dropped, pool.job_id,
                       active > 0 ? (double)pp.win_nonces / active / 1e9 : 0.0,
                       busy_s > 0 ? (double)pp.win_nonces / busy_s / 1e9 : 0.0,
                       active > 0 ? 100.0 * busy_s / active : 0.0);
            last_status = now;
            pp.win_nonces = pp.win_busy_ns = 0;
            pp.win_active = 0;
            if (pp.span_start >= 0) pp.span_start = m;
        }
    }
}

/* ------------------------------------------------------------------ */
/* Cross-protocol fee session (Unmineable production -> QTC/Yiimp)    */
/* ------------------------------------------------------------------ */
/* Mines the QTC Yiimp fee pool as QTC_CONTRIBUTORS[idx] until
 * `deadline` (end of the fee window: start of hour + fee_seconds),
 * then returns so the caller can resume the Unmineable session. The Yiimp GPU context and the
 * FP64 verify threads are built once and cached across windows;
 * only the pool connection and job state are per-burst. A fee-pool
 * connect failure returns 1 with *retry_at set (production
 * continues); the fee is never forced at the cost of a live
 * session. Handles pm_want_pause internally. */
static int run_qtc_fee_session(time_t deadline, int idx, time_t *retry_at) {
    static qtc_gpu_t fee_gpu;
    static int fee_gpu_ready = 0, fee_verify_started = 0;
    if (!fee_gpu_ready) {
        if (gpu_init(&fee_gpu) != 0) {
            LOG_STATUS("fee: QTC kernel init failed; staying on unmineable\n");
            *retry_at = time(NULL) + 15;
            return 1;
        }
        gpu_set_out(&fee_gpu);
        fee_gpu_ready = 1;
    }
    if (!fee_verify_started) {
        cand_stop = 0;
        int nverify = 8;
        const char *nv = getenv("QTC_VERIFY_THREADS");
        if (nv && *nv) nverify = atoi(nv);
        if (nverify < 1) nverify = 1;
        if (nverify > 32) nverify = 32;
        for (int i = 0; i < nverify; i++) {
            pthread_t vt;
            if (pthread_create(&vt, NULL, verify_thread, NULL) == 0)
                pthread_detach(vt);
        }
        fee_verify_started = 1;
    }
    qtc_pool_t pool;
    memset(&pool, 0, sizeof pool);
    pool.fd = -1;
    snprintf(pool.host, sizeof pool.host, "%s", env("QTC_FEE_HOST", QTC_FEE_HOST));
    pool.port = atoi(env("QTC_FEE_PORT", QTC_FEE_PORT));
    snprintf(pool.worker, sizeof pool.worker, "%s",
             cfg_or_env(g_cfg_worker, "PM_WORKER", "idle"));
    snprintf(pool.wallet, sizeof pool.wallet, "%s",
             idx >= 0 && idx < fee_ncontrib() ? QTC_CONTRIBUTORS[idx] : QTC_CONTRIBUTORS[0]);
    snprintf(pool.agent, sizeof pool.agent, "qtc_idle/1.0 (OpenCL RDNA2)");
    LOG_STATUS("fee -> QTC contributor#%d (QTC/Yiimp %s:%d)\n",
               idx, pool.host, pool.port);

    Pipe pp;
    memset(&pp, 0, sizeof pp);
    pp.batch = g_cfg_batch > 0 ? (uint32_t)g_cfg_batch : QTC_KERNEL_BATCH;
    pp.span_start = -1;
    uint32_t nonce_cursor = 0;
    uint32_t last_job_seq = 0;
    time_t last_status = time(NULL);

    for (;;) {
        if (fee_now() >= deadline) break;
        if (pm_want_pause()) { pipe_drain(&pp); pm_gpu_leave(); pm_wait_resume(); continue; }
        if (pool.fd < 0) {
            pipe_drain(&pp);
            pm_gpu_leave();
            submit_reset();
            int ok = 0;
            for (int attempt = 0; attempt < 5 && fee_now() < deadline &&
                 !pm_want_pause(); attempt++) {
                LOG_DEBUG("fee connect attempt %d to %s:%d\n", attempt, pool.host, pool.port);
                if (pool_connect(&pool) != 0) { LOG_DEBUG("fee connect failed\n"); sleep(1 << attempt); continue; }
                if (pool_subscribe(&pool) != 0 || pool_authorize(&pool) != 0) {
                    close(pool.fd); pool.fd = -1; sleep(1 << attempt); continue;
                }
                ok = 1;
                break;
            }
            if (!ok) {
                if (fee_now() >= deadline) break;
                if (pm_want_pause()) { pm_wait_resume(); continue; }
                *retry_at = time(NULL) + 15;
                LOG_STATUS("fee: QTC pool %s:%d unreachable; staying on unmineable\n",
                           pool.host, pool.port);
                return 1;
            }
            if (!pm_gpu_enter()) { pm_wait_resume(); continue; }
            for (int w = 0; w < 20 && !pool.have_job && !pm_want_pause() &&
                 fee_now() < deadline; w++) {
                pool_drain(&pool);
                if (pool.have_job) break;
                struct timespec ts = {0, 100 * 1000000L};
                nanosleep(&ts, NULL);
            }
            if (!pool.have_job) { sleep(1); continue; }
        }
        pool_drain(&pool);
        if (pool.fd < 0) continue;
        for (;;) {
            pthread_mutex_lock(&ver_mu);
            if (ver_q_len == 0) { pthread_mutex_unlock(&ver_mu); break; }
            VerifiedItem v = ver_q[ver_q_head];
            ver_q_head = (ver_q_head + 1) % QTC_VER_Q_CAP;
            ver_q_len--;
            pthread_cond_signal(&ver_cv);
            pthread_mutex_unlock(&ver_mu);
            if (!diag_hash_meets_target(v.final_hash, pool.target_be)) { g_dropped++; continue; }
            if (pool_submit_snap(&pool, &v) != 0) g_rejected++;
        }
        if (!pool.have_job) {
            pipe_drain(&pp);
            struct timespec ts = {0, 100 * 1000000L};
            nanosleep(&ts, NULL);
            continue;
        }
        if (!pm_gpu_enter()) continue;
        if (pool.job_seq != last_job_seq) {
            last_job_seq = pool.job_seq;
            nonce_cursor = 0;
        }
        uint32_t ntime = (uint32_t)pool.header[68] | ((uint32_t)pool.header[69] << 8) |
                         ((uint32_t)pool.header[70] << 16) | ((uint32_t)pool.header[71] << 24);
        gpu_set_tables(&fee_gpu, ntime >= 1758762000u ? 1 : 0);
        while (pp.inflight < QTC_KERNEL_DEPTH) {
            if (nonce_cursor > 0xFFFFFFFFu - pp.batch) {
                pool.en2++;
                build_merkle(&pool);
                nonce_cursor = 0;
            }
            pipe_launch(&pp, &fee_gpu, &pool, nonce_cursor);
            nonce_cursor += pp.batch;
        }
        pipe_harvest(&pp);
        time_t now = time(NULL);
        int interval = g_status_secs > 0 ? g_status_secs : QTC_STATUS_DEFAULT_SECS;
        if (g_level > QTC_LOG_SILENT && interval > 0 && now - last_status >= interval) {
            double m = mono_secs();
            double active = pp.win_active + (pp.span_start >= 0 ? m - pp.span_start : 0);
            double busy_s = 1e-9 * (double)pp.win_busy_ns;
            LOG_STATUS("fee status: scanned=%llu accepted=%llu rejected=%llu pending=%llu dropped=%llu job=%s "
                       "rate=%.3f GH/s kernel=%.3f GH/s gpu_busy=%.1f%%\n",
                       (unsigned long long)pp.scanned, (unsigned long long)g_accepted,
                       (unsigned long long)g_rejected, (unsigned long long)g_pending,
                       (unsigned long long)g_dropped, pool.job_id,
                       active > 0 ? (double)pp.win_nonces / active / 1e9 : 0.0,
                       busy_s > 0 ? (double)pp.win_nonces / busy_s / 1e9 : 0.0,
                       active > 0 ? 100.0 * busy_s / active : 0.0);
            last_status = now;
            pp.win_nonces = pp.win_busy_ns = 0;
            pp.win_active = 0;
            if (pp.span_start >= 0) pp.span_start = m;
        }
    }
    pipe_drain(&pp);
    if (pool.fd >= 0) close(pool.fd);
    submit_reset();
    LOG_STATUS("fee -> PRODUCTION (unmineable)\n");
    return 0;
}

/* ------------------------------------------------------------------ */
/* Public API                                                          */
/* ------------------------------------------------------------------ */
/* ranges: flat array of (address, bytes) pairs for evicted engine
 * weight blocks the miner may carve from. The engine keeps the
 * blocks allocated; only pm_alloc offsets move. Re-adopted (used
 * reset) on every start, since a pause may have changed the set. */
static int pm_start_impl(const uint64_t big[4], uint64_t small, uint64_t small_bytes,
                         const uint64_t *ranges, size_t n_ranges, const char *args) {
    int rc = 0;
    pthread_mutex_lock(&mu);
    const char *want_args = (args && *args) ? args : "";
    /* The big slots are handed out by pm_alloc only for exactly-512-MiB
     * requests, which the current kernel never makes; the small pool
     * is what GPU init carves from. After a completed pause the
     * engine may free and re-allocate the big slots (to make room
     * for restored weights), so adopt new big ranges then - but
     * never a new small pool or new args. */
    if (failed || (started && (small != g_small || small_bytes != g_small_bytes ||
                               strcmp(want_args, g_args))))
        rc = -1; /* small pool or init changed: off until restart */
    else {
        if (started && memcmp(big, g_big, sizeof g_big) != 0) {
            memcpy(g_big, big, sizeof g_big);
            g_nbig = 0;
        }
        if (!started) {
            g_cfg_host[0] = g_cfg_port[0] = g_cfg_worker[0] = g_cfg_outdir[0] =
                g_cfg_fee[0] = g_cfg_seedbase[0] = g_cfg_wallet[0] = g_cfg_kernel[0] =
                g_cfg_diag_file[0] = 0;
            g_cfg_log_level = -1; g_cfg_status_secs = -1; g_cfg_batch = -1;
            g_protocol = 0; g_cfg_algo[0] = 0;
            g_diag = 0; g_diag_file_set = 0; g_diag_file_bad = 0;
            g_small_used = 0; g_nbig = 0;
            if (parse_pm_args(args) != 0) {
                rc = -1; /* bad args: start nothing */
            } else {
                snprintf(g_args, sizeof g_args, "%s", want_args);
                memcpy(g_big, big, sizeof g_big);
                g_small = small; g_small_bytes = small_bytes;
                /* Protocol: explicit protocol= wins; otherwise a host
                 * containing "unmineable" selects the login protocol
                 * (Poseidon2 kernel), everything else stays Yiimp. */
                int is_um = (g_protocol == 2);
                if (g_protocol == 0) {
                    const char *h = g_cfg_host[0] ? g_cfg_host : env("PM_HOST", "127.0.0.1");
                    is_um = strcasestr(h, "unmineable") != NULL;
                }
                pthread_t t;
                if (pthread_create(&t, NULL, is_um ? worker_unmineable : worker, NULL)) {
                    rc = -1;
                } else {
                    pthread_detach(t);
                    started = 1;
                }
            }
        }
        if (!rc) {
            g_n_ranges = 0;
            if (ranges) {
                for (size_t i = 0; i + 1 < n_ranges && g_n_ranges < 256; i += 2) {
                    g_ranges[g_n_ranges].base = ranges[i];
                    g_ranges[g_n_ranges].size = ranges[i + 1];
                    g_ranges[g_n_ranges].used = 0;
                    g_n_ranges++;
                }
            }
            __atomic_store_n(&want, 1, __ATOMIC_RELEASE);
            pthread_cond_broadcast(&cv);
        }
    }
    pthread_mutex_unlock(&mu);
    return rc;
}

int pm_start_ex(const uint64_t big[4], uint64_t small, uint64_t small_bytes, const char *args) {
    return pm_start_impl(big, small, small_bytes, NULL, 0, args);
}

int pm_start_ranges(const uint64_t big[4], uint64_t small, uint64_t small_bytes,
                    const uint64_t *ranges, size_t n_ranges, const char *args) {
    return pm_start_impl(big, small, small_bytes, ranges, n_ranges, args);
}

int pm_start(const uint64_t big[4], uint64_t small, uint64_t small_bytes) {
    return pm_start_ex(big, small, small_bytes, NULL);
}

int pm_pause(int timeout_ms) {
    struct timespec t;
    int rc = 0;
    clock_gettime(CLOCK_REALTIME, &t);
    t.tv_sec += timeout_ms / 1000;
    t.tv_nsec += (long)(timeout_ms % 1000) * 1000000L;
    if (t.tv_nsec >= 1000000000L) { t.tv_sec++; t.tv_nsec -= 1000000000L; }
    pthread_mutex_lock(&mu);
    __atomic_store_n(&want, 0, __ATOMIC_RELEASE);
    pauses++;
    while (busy && !rc) rc = pthread_cond_timedwait(&cv, &mu, &t);
    rc = (busy || undrained) ? -1 : failed ? 1 : 0;
    pthread_mutex_unlock(&mu);
    return rc;
}
