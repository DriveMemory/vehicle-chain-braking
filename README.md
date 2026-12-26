# First passage and delay tolerance in vehicle chains with discrete braking levels

How far along a line of vehicles can a braking wave travel before one follower runs out of feasible braking choices? The code tests every link for a strictly positive bumper gap from the start of the maneuver until both vehicles stop. Braking onset times are prescribed. The road calculations use recorded spacings as initial conditions and impose stopping profiles on them.

## Results

| Question | Data | Implementation |
| --- | --- | --- |
| How many nine-vehicle chains can stop without contact? | [Counts by road series](reference/results/main.csv) | [Road comparisons](src/roads.py) |
| How many consecutive followers can stop? | [Prefix counts](reference/results/prefix.csv) and [restricted means](reference/results/restricted.csv) | [Prefix calculation](src/prefix.py) |
| How much delay can a finite grid cost? | [Critical lags](reference/results/delay.csv) and [worst-case bounds](reference/results/minimax.csv) | [Critical delays](src/delay.py) and [grid comparison](src/minimax.py) |
| How does braking resolution affect the first failure in a random chain? | [Finite equations](reference/results/finite.csv) and [simulations](reference/results/montecarlo.csv) | [Passage calculations](src/diffusion.py) |
| Does a grid designed for many levels still work at low resolution? | [Small grids](reference/results/small_grid.csv) and [paired checks](reference/results/paired_check.csv) | [Grid transfer](src/coarse.py) |

[All result tables](reference/results/) · [Column definitions and units](docs/COLUMNS.md) · [Figure and table guide](docs/OUTPUTS.md) · [Data sources and DOIs](docs/SOURCES.md)

For example, the I-80 row of `main.csv` has `N = 2181` chains. A constant braking rate chosen anywhere in the allowed interval (`C`) permits 2,018 complete stops. With only the two endpoint rates (`D`), the count is 1,718. These are feasibility counts under a common stopping model. The same vehicle can appear at more than one observation time.

## Check the published tables

From the repository root, run the following commands on Linux with Python 3 and GNU coreutils. Neither check needs a network connection or downloaded trajectories.

```bash
sha256sum -c SHA256SUMS.txt
python3 src/quickcheck.py tables
```

The second command checks 2,213 numerical entries in 276 rows across 24 table bodies. It writes to `checks/quick/` and compares the output with the [reference checks](reference/checks/). The [table ledger](reference/tables/table_ledger.csv) lists the input partitions.

## Reproduce the calculations

See the [reference environment](docs/ENVIRONMENT.md) for exact dependency versions, fonts and numerical conventions. Run each route in a fresh working copy. Use Python 3.10 with assertions enabled.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Synthetic chains

The example solves the two gap sequences in Figure 1. The synthetic run covers the physical tests, first-passage calculations, grid design and Monte Carlo comparisons.

```bash
python src/example.py
bash src/run.sh synthetic
python src/quickcheck.py synthetic
```

### All calculations, including road data

The [input manifest](docs/INPUTS.csv) lists public U.S. Department of Transportation records, geometry files and checksums. Six dataset releases supply seven series, since NGSIM contributes both I-80 and US-101. The repository contains aggregate results. The retrieval and extraction scripts regenerate the input files and individual chain arrays.

```bash
python src/fetch.py --ngsim
unset NGSIM_DIR
export PLOT_PY=python
bash src/run.sh all
python src/compare.py
```

For a compute node without network access, run the retrieval step elsewhere and copy `data/` intact. Set `PLOT_PY` to the interpreter containing ReportLab and `FONT_DIR` to the Liberation Sans directory when needed. Logs go to `logs/`. The [comparison script](src/compare.py) checks new output against `reference/` and writes `checks/comparison.json`. Font files, package versions and numeric libraries can change the output bytes.

### Independent and supplementary calculations

After a full run, `bash validation/check.sh` repeats the extraction and trajectory checks with separate Python and C++17 implementations. Instructions and dependencies are in [validation notes](docs/SECOND_IMPLEMENTATIONS.md).

The five-level calculation uses the supplied reference CSV in a fresh working copy. To reproduce the symbolic certificate for Section S2.8, run

```bash
python -m pip install sympy==1.14.0
PYTHONPATH=src python validation/placement_transfer.py
cmp checks/placement_transfer.json reference/secondary/placement_transfer.json
```

The supplementary analyses cover [finite-chain delay loss](analysis/minimax_delay.md), [small grids](analysis/low_resolution.md) and [placement of five levels](analysis/placement_transfer.md).

## License

The [MIT Non-Commercial License (MIT-NC)](LICENSE) covers original software in `src/` and `validation/`. Commercial use requires prior written permission from the applicable copyright holders. The [source records](docs/SOURCES.md) and third-party dependencies retain their own terms.
