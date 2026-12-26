#!/usr/bin/env bash
# Run in a new extraction of the reproduction package. No network access required
# after fetch.py. Main and auxiliary analyses never change the public inputs.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-all}
case "$mode" in
 all|synthetic|traffic|fingerprint|assemble|audit|figures) ;;
 *) echo "Use bash src/run.sh {all|synthetic|traffic|fingerprint|assemble|audit|figures}" >&2; exit 2 ;;
esac
mkdir -p checks results/road tables logs datasets figs
export PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMBA_NUM_THREADS=4
export NUMBA_CACHE_DIR="$PWD/.numba_cache"
PLOT_PY=${PLOT_PY:-python}
phase() {
 local part="$1"
 local label="$1"
 if (( $# > 1 )); then label="$1_$2"; fi
 local interp=python
 if [[ $part == draw ]]; then interp=$PLOT_PY; fi
 printf '%s\tbegin\t%s\n' "$(date -u +%FT%TZ)" "$label" | tee -a logs/run.tsv
 if ! "$interp" -u "src/$part.py" "${@:2}" >"logs/$label.log" 2>&1; then
    tail -n 25 "logs/$label.log" >&2
    exit 1
 fi
 printf '%s\tend\t%s\n' "$(date -u +%FT%TZ)" "$label" | tee -a logs/run.tsv
}
if [[ "$mode" == all || "$mode" == synthetic ]]; then
  for prog in verify lag_check diffusion envelope capped correlation independent replay; do phase "$prog"; done
  phase coarse synthetic
  phase pair
fi
if [[ "$mode" == all || "$mode" == traffic ]]; then
  for prog in extract quality roads robust ordercheck certificates geometry speed delay minimax prefix sources; do phase "$prog"; done
  phase coarse traffic
fi
if [[ "$mode" == all || "$mode" == fingerprint ]]; then phase multiset; fi
if [[ "$mode" == all || "$mode" == assemble ]]; then phase tables; fi
if [[ "$mode" == all || "$mode" == figures ]]; then phase draw; fi
if [[ "$mode" == all || "$mode" == audit ]]; then phase audit; phase cellcheck; fi

