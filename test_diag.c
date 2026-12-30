/* Tests for diag_util.h (share-record formatting / error extraction).
 * Plain gcc, no GPU. Build:
 *   gcc -O2 -Wall -Wextra -o build/test_diag test_diag.c -lm
 */
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include <stdlib.h>

#include "diag_util.h"

static int failures = 0;
#define CHECK(cond, what) do { \
    if (cond) printf("PASS %s\n", what); \
    else { printf("FAIL %s\n", what); failures++; } \
} while (0)

static void fill_share(DiagShare *s) {
    memset(s, 0, sizeof *s);
    s->id = 42;
    s->submit_mono = 123.5;
    s->submit_ts = 1759000000L;
    snprintf(s->worker, sizeof s->worker, "idle");
    snprintf(s->job_id, sizeof s->job_id, "123056_3210");
    snprintf(s->extranonce1, sizeof s->extranonce1, "dd3c5396");
    snprintf(s->extranonce2, sizeof s->extranonce2, "00000001");
    snprintf(s->ntime_hex, sizeof s->ntime_hex, "%08x", 1759000000u);
    s->nonce = 0xdeadbeefu;
    for (int i = 0; i < 80; i++) s->header[i] = (unsigned char)(i + 1);
    diag_patch_nonce(s->header, s->nonce);
    for (int i = 0; i < 32; i++) s->target_be[i] = 0x11;
    for (int i = 0; i < 32; i++) s->final_hash[i] = 0x00;
    s->difficulty = 16.0;
}

int main(void) {
    DiagShare s;
    fill_share(&s);
    char buf[16384];
    int n = diag_format_record(&s, "rejected", "123057_3211", 7, 16.0,
                               "{\"id\":42,\"result\":false,\"error\":[23,\"stale job\"]}",
                               "stale job", 123, buf, sizeof buf);
    CHECK(n > 0 && n < (int)sizeof buf, "record formats");
    CHECK(strstr(buf, "\"outcome\":\"rejected\"") != NULL, "outcome field");
    CHECK(strstr(buf, "\"submit_id\":42") != NULL, "submit_id field");
    CHECK(strstr(buf, "\"nonce_hex\":\"efbeadde\"") != NULL,
          "nonce_hex is little-endian byte order");
    CHECK(strstr(buf, "\"header_hex\":\"01") != NULL &&
          strstr(buf, "efbeadde") != NULL, "header contains patched nonce LE");
    CHECK(strstr(buf, "\"target_hi_hex\":\"11111111\"") != NULL, "target_hi");
    CHECK(strstr(buf, "\"meets_target\":true") != NULL, "zero hash meets target");
    CHECK(strstr(buf, "\"current_job_id\":\"123057_3211\"") != NULL, "current job");
    CHECK(strstr(buf, "\"error\":\"stale job\"") != NULL, "error field");
    CHECK(strstr(buf, "\"pool_reply\":\"{") != NULL, "pool_reply escaped");
    CHECK(strstr(buf, "\\\"id\\\":42") != NULL, "pool_reply quotes escaped");

    /* Hash above target must flip meets_target. */
    for (int i = 0; i < 32; i++) s.final_hash[i] = 0xff;
    n = diag_format_record(&s, "accepted", NULL, 0, 16.0, NULL, NULL, 0, buf, sizeof buf);
    CHECK(n > 0, "record formats with nulls");
    CHECK(strstr(buf, "\"meets_target\":false") != NULL, "0xff hash misses target");
    CHECK(strstr(buf, "\"current_job_id\":null") != NULL, "null current job");
    CHECK(strstr(buf, "\"pool_reply\":null") != NULL, "null pool_reply");
    CHECK(strstr(buf, "\"error\":null") != NULL, "null error");

    /* diag_hash_meets_target edge cases. */
    unsigned char zero[32] = {0}, ffs[32], tgt[32];
    memset(ffs, 0xff, sizeof ffs);
    memset(tgt, 0x11, sizeof tgt);
    CHECK(diag_hash_meets_target(zero, tgt) == 1, "zero hash <= target");
    CHECK(diag_hash_meets_target(ffs, tgt) == 0, "ff hash > target");
    CHECK(diag_hash_meets_target(tgt, tgt) == 1, "equal hash meets (<=)");

    /* diag_extract_error: string form, array form, absent, non-string. */
    char err[256];
    CHECK(diag_extract_error("{\"id\":1,\"result\":false,\"error\":\"duplicate\"}",
                             err, sizeof err) == 1 && !strcmp(err, "duplicate"),
          "error string form");
    CHECK(diag_extract_error("{\"id\":1,\"result\":false,\"error\":[23,\"stale job\"]}",
                             err, sizeof err) == 1 && !strcmp(err, "stale job"),
          "error array form");
    CHECK(diag_extract_error("{\"id\":1,\"result\":true,\"error\":null}",
                             err, sizeof err) == 0, "null error -> no reason");
    CHECK(diag_extract_error("{\"id\":1,\"result\":false,\"error\":[23]}",
                             err, sizeof err) == 0, "code-only error -> no reason");
    CHECK(diag_extract_error("{\"id\":1,\"result\":false}",
                             err, sizeof err) == 0, "missing error -> no reason");
    CHECK(diag_extract_error("{\"id\":1,\"result\":false,\"error\":\"bad \\\"nonce\\\"\"}",
                             err, sizeof err) == 1 && !strcmp(err, "bad \"nonce\""),
          "escaped quotes unescaped");

    /* diag_json_escape. */
    char esc[64];
    diag_json_escape(esc, sizeof esc, "a\"b\\c\nd");
    CHECK(!strcmp(esc, "a\\\"b\\\\c\\nd"), "json escape");

    /* Overflow guard. */
    char tiny[16];
    CHECK(diag_format_record(&s, "rejected", "j", 1, 16.0, "{}", "e", 1,
                             tiny, sizeof tiny) == -1, "small buffer -> -1");

    if (failures) { printf("%d FAILURES\n", failures); return 1; }
    printf("all diag tests pass\n");
    return 0;
}
