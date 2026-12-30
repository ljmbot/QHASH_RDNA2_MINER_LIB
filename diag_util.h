/* diag_util.h — diagnostic-mode share records for qtc_idle.
 *
 * Pure helpers (no HIP/OpenCL, no globals) so the record format can be
 * unit-tested with plain gcc (see test_diag.c). qtc_idle.c fills a
 * DiagShare at submit time and hands it to diag_format_record() when
 * the pool reply arrives.
 *
 * The recorded header is the 80-byte template with the nonce patched
 * in (little-endian) at bytes 76..79, so a record can be re-checked
 * directly with check_nonce / analyze_rejects.py: header_hex,
 * target_hex and nonce_hex are all self-contained.
 */
#ifndef QTC_DIAG_UTIL_H
#define QTC_DIAG_UTIL_H

#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef struct {
    int id;                     /* stratum request id */
    double submit_mono;         /* CLOCK_MONOTONIC seconds at submit */
    long submit_ts;             /* epoch seconds at submit */
    char worker[128];           /* worker name only (no wallet, per logging policy) */
    char job_id[64];
    char extranonce1[128];      /* connection-bound, captured at submit */
    char extranonce2[65];
    char ntime_hex[16];         /* as submitted (header bytes 68..71, LE) */
    uint32_t nonce;
    unsigned char header[80];   /* nonce patched in (LE) at bytes 76..79 */
    unsigned char target_be[32];/* share target, MSB first */
    unsigned char final_hash[32];/* CPU-verify result (SHA-256 byte order) */
    double difficulty;          /* last set_difficulty at submit */
} DiagShare;

static void diag_hex_encode(const unsigned char *in, size_t len, char *out) {
    static const char hexd[] = "0123456789abcdef";
    for (size_t i = 0; i < len; i++) {
        out[2 * i] = hexd[in[i] >> 4];
        out[2 * i + 1] = hexd[in[i] & 15];
    }
    out[2 * len] = '\0';
}

static void diag_patch_nonce(unsigned char header[80], uint32_t nonce) {
    header[76] = (unsigned char)(nonce & 0xFF);
    header[77] = (unsigned char)((nonce >> 8) & 0xFF);
    header[78] = (unsigned char)((nonce >> 16) & 0xFF);
    header[79] = (unsigned char)((nonce >> 24) & 0xFF);
}

/* True if the little-endian 256-bit hash (hash[31] most significant)
 * is <= the big-endian target. Mirrors qcv_le_le_meets(). */
static int diag_hash_meets_target(const unsigned char hash[32],
                                  const unsigned char target_be[32]) {
    for (int i = 0; i < 32; i++) {
        if (hash[31 - i] < target_be[i]) return 1;
        if (hash[31 - i] > target_be[i]) return 0;
    }
    return 1;
}

/* Write src as JSON string content (no surrounding quotes) into dst.
 * Returns the number of characters written, excluding the NUL. */
static size_t diag_json_escape(char *dst, size_t cap, const char *src) {
    if (cap == 0) return 0;
    size_t n = 0;
    for (const unsigned char *p = (const unsigned char *)src; *p; p++) {
        char tmp[8];
        size_t tlen;
        switch (*p) {
            case '"':  memcpy(tmp, "\\\"", 2); tlen = 2; break;
            case '\\': memcpy(tmp, "\\\\", 2); tlen = 2; break;
            case '\n': memcpy(tmp, "\\n", 2); tlen = 2; break;
            case '\r': memcpy(tmp, "\\r", 2); tlen = 2; break;
            case '\t': memcpy(tmp, "\\t", 2); tlen = 2; break;
            default:
                if (*p < 0x20) {
                    snprintf(tmp, sizeof tmp, "\\u%04x", (unsigned)*p);
                    tlen = strlen(tmp);
                } else {
                    tmp[0] = (char)*p; tmp[1] = '\0'; tlen = 1;
                }
        }
        if (n + tlen + 1 > cap) break;
        memcpy(dst + n, tmp, tlen);
        n += tlen;
    }
    dst[n] = '\0';
    return n;
}

/* Extract the pool's rejection reason from a reply line: a string
 * "error": "..." or the second element of "error": [code, "..."].
 * Returns 1 if a reason string was written to out, 0 otherwise. */
static int diag_extract_error(const char *line, char *out, size_t cap) {
    if (!line || !out || cap == 0) return 0;
    const char *p = strstr(line, "\"error\"");
    if (!p) return 0;
    p += strlen("\"error\"");
    while (*p == ' ' || *p == '\t' || *p == ':') p++;
    if (*p == '"') {
        p++;
        size_t n = 0;
        while (*p && *p != '"') {
            char c = *p++;
            if (c == '\\' && *p) c = *p++;
            if (n + 1 < cap) out[n++] = c;
        }
        out[n] = '\0';
        return 1;
    }
    if (*p == '[') {
        /* Skip the first element (usually a numeric code), then take
         * the second if it is a string. */
        p++;
        while (*p == ' ' || *p == '\t' || *p == ',') p++;
        if (*p == '"') {
            while (*p && *p != '"') {
                if (*p == '\\' && p[1]) p++;
                p++;
            }
            if (*p == '"') p++;
        } else {
            while (*p && *p != ',' && *p != ']') p++;
        }
        while (*p == ' ' || *p == '\t' || *p == ',') p++;
        if (*p != '"') return 0;
        p++;
        size_t n = 0;
        while (*p && *p != '"') {
            char c = *p++;
            if (c == '\\' && *p) c = *p++;
            if (n + 1 < cap) out[n++] = c;
        }
        out[n] = '\0';
        return 1;
    }
    return 0;
}

typedef struct {
    char *p;
    size_t cap;
    size_t len;
    int overflow;
} DiagBuf;

static void diag_buf_putc(DiagBuf *b, char c) {
    if (b->len + 1 >= b->cap) { b->overflow = 1; return; }
    b->p[b->len++] = c;
    b->p[b->len] = '\0';
}

static void diag_buf_puts(DiagBuf *b, const char *s) {
    while (*s) diag_buf_putc(b, *s++);
}

static void diag_buf_fmt(DiagBuf *b, const char *fmt, ...) {
    char tmp[128];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(tmp, sizeof tmp, fmt, ap);
    va_end(ap);
    diag_buf_puts(b, tmp);
}

/* Append a JSON string value. If max_src > 0, only the first max_src
 * source bytes are emitted, followed by "..." when truncated. */
static void diag_buf_json_string(DiagBuf *b, const char *s, size_t max_src) {
    char tmp[8192];
    diag_buf_putc(b, '"');
    if (max_src > 0 && strlen(s) > max_src) {
        char cut[4100];
        memcpy(cut, s, max_src);
        cut[max_src] = '\0';
        diag_json_escape(tmp, sizeof tmp, cut);
        diag_buf_puts(b, tmp);
        diag_buf_puts(b, "...");
    } else {
        diag_json_escape(tmp, sizeof tmp, s);
        diag_buf_puts(b, tmp);
    }
    diag_buf_putc(b, '"');
}

static void diag_buf_hex(DiagBuf *b, const unsigned char *in, size_t len) {
    char tmp[256];
    diag_hex_encode(in, len, tmp);
    diag_buf_puts(b, tmp);
}

/* Format one share record as a single JSON line (no trailing newline).
 * outcome: "accepted", "rejected" or "send_failed".
 * current_job_id / current_difficulty describe the pool state when the
 * reply arrived (pass NULL/empty current_job_id when unknown).
 * pool_reply is the raw reply line, or NULL when none (send_failed).
 * error is the extracted reason, or NULL when none.
 * Returns the length written (excluding NUL), or -1 on overflow. */
static int diag_format_record(const DiagShare *s, const char *outcome,
                              const char *current_job_id, uint32_t current_job_seq,
                              double current_difficulty, const char *pool_reply,
                              const char *error, long latency_ms,
                              char *buf, size_t cap) {
    if (!s || !buf || cap == 0) return -1;
    DiagBuf b = { buf, cap, 0, 0 };
    buf[0] = '\0';
    char hex_tmp[256];
    unsigned char hi[4];

    diag_buf_puts(&b, "{\"v\":1,\"outcome\":");
    diag_buf_json_string(&b, outcome, 0);
    diag_buf_fmt(&b, ",\"submit_id\":%d,\"submit_ts\":%ld,\"latency_ms\":%ld",
                 s->id, s->submit_ts, latency_ms);
    diag_buf_puts(&b, ",\"worker\":");
    diag_buf_json_string(&b, s->worker, 0);
    diag_buf_puts(&b, ",\"job_id\":");
    diag_buf_json_string(&b, s->job_id, 0);
    diag_buf_puts(&b, ",\"extranonce1\":");
    diag_buf_json_string(&b, s->extranonce1, 0);
    diag_buf_puts(&b, ",\"extranonce2\":");
    diag_buf_json_string(&b, s->extranonce2, 0);
    diag_buf_puts(&b, ",\"ntime_hex\":");
    diag_buf_json_string(&b, s->ntime_hex, 0);
    diag_buf_puts(&b, ",\"nonce_hex\":");
    diag_hex_encode((const unsigned char *)&s->nonce, 4, hex_tmp);
    /* nonce_hex is the little-endian byte order as written into the
     * header (matches the wire submit param). */
    diag_buf_json_string(&b, hex_tmp, 0);
    diag_buf_puts(&b, ",\"header_hex\":\"");
    diag_buf_hex(&b, s->header, 80);
    diag_buf_putc(&b, '"');
    diag_buf_puts(&b, ",\"target_hex\":\"");
    diag_buf_hex(&b, s->target_be, 32);
    diag_buf_putc(&b, '"');
    memcpy(hi, s->target_be, 4);
    diag_buf_puts(&b, ",\"target_hi_hex\":\"");
    diag_buf_hex(&b, hi, 4);
    diag_buf_putc(&b, '"');
    diag_buf_puts(&b, ",\"final_hash_hex\":\"");
    diag_buf_hex(&b, s->final_hash, 32);
    diag_buf_putc(&b, '"');
    diag_buf_fmt(&b, ",\"difficulty\":%g,\"meets_target\":%s",
                 s->difficulty,
                 diag_hash_meets_target(s->final_hash, s->target_be) ? "true" : "false");
    diag_buf_puts(&b, ",\"current_job_id\":");
    if (current_job_id && *current_job_id)
        diag_buf_json_string(&b, current_job_id, 0);
    else
        diag_buf_puts(&b, "null");
    diag_buf_fmt(&b, ",\"current_job_seq\":%u,\"current_difficulty\":%g",
                 current_job_seq, current_difficulty);
    diag_buf_puts(&b, ",\"pool_reply\":");
    if (pool_reply) diag_buf_json_string(&b, pool_reply, 4096);
    else diag_buf_puts(&b, "null");
    diag_buf_puts(&b, ",\"error\":");
    if (error) diag_buf_json_string(&b, error, 0);
    else diag_buf_puts(&b, "null");
    diag_buf_putc(&b, '}');
    return b.overflow ? -1 : (int)b.len;
}

#endif /* QTC_DIAG_UTIL_H */
