#!/usr/bin/env bash
# Sweep Poseidon2 kernel configs (LOCAL work-group size x BATCH) on the
# free GPU and record hashrate + power/temp/clock/voltage snapshots.
#
# Prereq: the GPU must be free. Mining pauses via the idle-miner skill:
#   touch ~/strata/terminal/idle_miner_disabled
#   curl -s -X POST http://127.0.0.1:8080/v1/chat/completions ... (tiny request)
# Then run this. Remove the marker afterwards to resume mining.
#
# Voltage / power-cap experiments need sudo (this script does not run
# them); apply by hand, e.g.:
#   echo "vo -50" | sudo tee /sys/class/drm/card0/device/pp_od_clk_voltage
#   echo "pc -1 180" | sudo tee /sys/class/drm/card0/device/pp_od_clk_voltage
#   echo "c" | sudo tee /sys/class/drm/card0/device/pp_od_clk_voltage
# then re-run this script and compare the snapshot columns.
#
# Usage: ./sweep_poseidon.sh [kernel_dir] [secs_per_config]
#   kernel_dir defaults to ~/qhash-poseidon-v2b/qhash-poseidon-v4
#   (must contain poseidon_check.c, qhash_poseidon_v2.cl,
#    qhash_poseidon_v4.cl, qtc_poseidon.c, qtc_poseidon_const.h)
set -u
KDIR="${1:-$HOME/qhash-poseidon-v2b/qhash-poseidon-v4}"
SECS="${2:-20}"
cd "$KDIR" || { echo "no such dir: $KDIR"; exit 1; }

gcc -O2 poseidon_check.c -o poseidon_check -lOpenCL || exit 1
OUT="sweep_results_$(date +%Y%m%d_%H%M%S).log"
echo "sweep $OUT  secs=$SECS  kdir=$KDIR" | tee "$OUT"

snapshot() { # tag -> load-time power/temp/clock/voltage snapshot (sampled
             # during the bench run, so it reflects load, not idle)
    local tag=$1 mp=0 mt=0 ms=0 v
    while kill -0 "$2" 2>/dev/null; do
        local p t s
        p=$(rocm-smi --showpower 2>/dev/null | grep -m1 'Average Graphics Package Power' | sed -E 's/.*:\s*([0-9.]+).*/\1/')
        t=$(rocm-smi --showtemp 2>/dev/null | grep -m1 'junction' | sed -E 's/.*:\s*([0-9.]+).*/\1/')
        s=$(rocm-smi --showclocks 2>/dev/null | grep -m1 'sclk clock level' | grep -oE '[0-9]+Mhz' | head -1 | tr -d 'Mhz')
        [ -n "$p" ] && awk -v a="$p" -v b="$mp" 'BEGIN { exit !(a > b) }' && mp=$p
        [ -n "$t" ] && awk -v a="$t" -v b="$mt" 'BEGIN { exit !(a > b) }' && mt=$t
        [ -n "$s" ] && [ "$s" -gt "$ms" ] 2>/dev/null && ms=$s
        sleep 1
    done
    v=$(tr '\0' '\n' < /sys/class/drm/card0/device/pp_od_clk_voltage 2>/dev/null \
        | grep -A1 OD_VDDGFX_OFFSET | tail -1)
    echo "  [$tag] peak_power=${mp}W peak_junction=${mt}C peak_sclk=${ms}Mhz vddgfx=${v:-?}" | tee -a "$OUT"
}

for B in 1048576 4194304 8388608; do
  for L in 64 128 256; do
    echo "== BATCH=$B LOCAL=$L ==" | tee -a "$OUT"
    BATCH=$B LOCAL=$L ./poseidon_check bench "$SECS" > bench_out.txt 2>&1 &
    bp=$!
    snapshot "B=$B L=$L" $bp
    wait $bp
    cat bench_out.txt | tee -a "$OUT"
    rm -f bench_out.txt
  done
done

echo "done -> $OUT" | tee -a "$OUT"
grep -E '^(==|  qhash|v4 against)' "$OUT"
