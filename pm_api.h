#ifndef PM_API_H
#define PM_API_H
#include <stdint.h>
#include <stddef.h>
/* The engine owns the memory. The library may write it only between a
 * successful pm_start and the return of pm_pause. */
/* pm_start_ex: as pm_start, plus an optional initialisation string:
 * whitespace-separated key=value tokens (an optional leading "--" is
 * ignored; a bare "quiet" token means log_level=status). Recognised keys:
 *   host, port, worker, outdir, fee, seedbase
 *   log_level = silent|none|off|0  (fatal errors only)
 *               status|info|quiet|1 (share/status events; per-pass stats
 *               suppressed, timing written to quiet_stats.txt instead)
 *               debug|verbose|full|2 (per-pass/per-job stats, default)
 *   quiet = 1 (same as log_level=status) or 0 (same as log_level=debug)
 *   status = off|0 (disable the periodic [miner] status line), on|1
 *            (30 s, the default), or <seconds> for a custom interval;
 *            status_secs=<seconds> is an alias for the interval form.
 *            The line prints at log_level status/debug, never at silent.
 *   kernel, batch (multiples of 256). Unset keys leave inherited
 *   QTC_* env untouched. fee defaults to 0.5 when absent; fee=0
 *   disables the contributor fee. Values in the string override the
 *   PM_* environment variables, which are still honoured when a key
 *   is absent. Unknown keys are ignored. Calling
 *   pm_start_ex again with different memory or a different args
 *   string returns -1. NULL/empty args behaves exactly like
 *   pm_start. */
int pm_start_ex(const uint64_t big[4], uint64_t small, uint64_t small_bytes, const char* args); /* 0 = running */
/* pm_start_ranges: as pm_start_ex, plus handed ranges: a flat array of
 * (address, bytes) pairs for engine-owned blocks the miner may carve
 * from during the loan. The engine keeps the blocks allocated; the
 * miner must never free them. Re-adopted on every start. */
int pm_start_ranges(const uint64_t big[4], uint64_t small, uint64_t small_bytes,
                    const uint64_t *ranges, size_t n_ranges, const char* args); /* 0 = running */
int pm_start(const uint64_t big[4], uint64_t small, uint64_t small_bytes); /* 0 = running */
int pm_pause(int timeout_ms); /* 0 drained; 1 drained but miner failed; -1 NOT drained */
#endif
