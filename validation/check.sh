#!/usr/bin/env bash
# Additional implementations for the published model. No writes to input folders.
set -euo pipefail
cd "$(dirname "$0")/.."
target=checks/secondary
mkdir -p "$target"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
test -e results/speed.csv
test -e results/road/I395_cases.csv.gz
test -e datasets/I80_8.npz
cp validation/independent_verify.py "$target/"
g++ -O2 -std=c++17 -Wall -Wextra -pedantic validation/independent_paths.cpp -o "$target/crosscheck"
python "$target/independent_verify.py" | tee "$target/physics.log"
python validation/independent_ng.py --raw data --ref datasets --out "$target/ng.json" | tee "$target/ng.log"
python validation/independent_tg.py --raw data --ref datasets --out "$target/tg.json" | tee "$target/tg.log"
python - <<'PY'
import json
from pathlib import Path
if not __debug__: raise RuntimeError('Assertions are required')
here=Path('checks/secondary')
ref=Path('reference/secondary')
for name in ['independent_physics.json','ng.json','tg.json']:
    a=json.loads((here/name).read_bytes())
    b=json.loads((ref/name).read_bytes())
    assert a==b, 'Secondary result differs from saved checks: '+name
    print('matched',name)
PY
