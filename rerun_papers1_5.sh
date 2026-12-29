#!/usr/bin/env bash
# Run chosen numerical follow-ups in a fresh, isolated working tree.
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
python="$root/../.venv/bin/python"
if [[ ! -x $python ]]; then python=$(command -v python3); fi
dry=0
if [[ ${1:-} == --dry-run ]]; then dry=1; shift; fi
if (( $# == 0 )); then
    echo "Usage: bash rerun_papers1_5.sh [--dry-run] core|time|regions|gram|attention|crossing|amp|cascade|gordon|anneal|codes ..."
    exit 0
fi
if [[ $1 == core ]]; then shift; set -- time regions gram attention "$@"; fi
for job in "$@"; do
    case $job in
        time|regions|gram|attention|crossing|amp|cascade|gordon|anneal|codes) ;;
        *) echo "Unknown job: $job" >&2; exit 2 ;;
    esac
done
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export CUBESM_WORKERS=${CUBESM_WORKERS:-4} CUI_WORKERS=${CUI_WORKERS:-6}
if (( ! dry )); then
    mkdir -p "$root/build"
    out=$(mktemp -d "$root/build/reruns-XXXXXXXX")
    echo "Results directory: $out"
    mkdir "$out"/{code,results,logs}
    for src in "$root"/paper[1-5]/python/*.py; do
        if [[ -f $src && ! -L $src ]]; then cp "$src" "$out/code/"; fi
    done
    cp "$root/paper3/python/cube_sa.c" "$root"/paper4/python/{cui_regions_M.npz,cui_offbranch_M.npz,cui_localise_M.npz,cui_se_cache.npz} "$out/code/"
    cp "$root"/paper4/results/cui_{point,linub,ampub}*.log "$out/results/"
    cd "$out/code"
    printf "%s\n" "$@" >"$out/jobs.txt"
fi
failed=0
run_log() {
    local name=$1
    shift
    printf '%s ' "$name"; printf '%q ' "$@"; echo
    if (( dry )); then return 0; fi
    if "$@" >"$out/logs/$name.log" 2>&1; then
        echo "$name OK" | tee -a "$out/status.txt"
    else
        echo "$name FAILED" | tee -a "$out/status.txt"
        failed=1
        return 1
    fi
}
for job in "$@"; do
    case $job in
        time)
            run_log dmft_long "$python" dmft_long.py 320 40000 1000 || continue
            run_log longtime "$python" longtime.py 3 || continue ;;
        regions)
            run_log extended_grid env CUI_EXTEND=1 "$python" cui_regions.py tab 100000 || continue
            run_log regions env CUI_EXTEND=1 "$python" cui_regions.py eval 0.01 1,1.1,1.15,1.2,1.25,1.3 ../results/cui_linub_lam0.01.log || continue
            run_log localise env CUI_EXTEND=1 "$python" cui_localise.py eval 0.01 || continue ;;
        gram) run_log rem_cubesm "$python" rem_cubesm.py || continue ;;
        attention)
            run_log linattn_dmft "$python" linattn_dmft.py 200000 250,500,1000,2000,4000 20 full 2 || continue
            run_log linattn_dmft_nocross "$python" linattn_dmft.py 200000 2000 20 nocross 2 || continue ;;
        crossing)
            run_log crossing_small "$python" crossing.py small || continue
            run_log crossing "$python" crossing.py || continue ;;
        amp)
            run_log amp_grid "$python" p5_amp.py grid 2 0.9 0.02 0.0005 4000 schedule.npz || continue
            for p in 2000 4000 8000 12000; do
                run_log "fixed_$p" "$python" p5_amp.py sim 2 0.9 0.02 "$p" 7 schedule.npz || break
            done ;;
        cascade)
            for n in 45 60 80 100; do
                run_log "cascade_$n" "$python" p5_cubeK.py 2 2 "$n" eval 0.1463 0.9622 0.02010 2.6151 5.1596 || break
            done ;;
        gordon) run_log match "$python" match.py 20,40,80 12 || continue ;;
        anneal)
            run_log compile gcc -O3 cube_sa.c -o cube_sa -lm || continue
            for seed in {1..8}; do
                run_log "sa_$seed" ./cube_sa 3200 2 1000000 "$seed" 1 || break
            done ;;
        codes) run_log rem_minmax "$python" rem_minmax.py 0.1 200 20 40 60 80 100 120 140 160 || continue ;;
        *) echo "Unknown job: $job" >&2; exit 2 ;;
    esac
done
exit "$failed"
