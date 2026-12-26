# Computational environment

The measurements and simulations used Linux x86-64, Ubuntu 22.04, Python 3.10.20, NumPy 1.24.4 with OpenBLAS, SciPy 1.15.3, pandas 2.3.3, Numba 0.66.0 and llvmlite 0.48.0. The plotting interpreter was Python 3.10.12 with ReportLab 3.6.8 and Liberation Sans. The public release downloader also needs Requests. Version pins in `requirements.txt` document the reference numerical packages and plotting version. Packages supplied by an operating system and pip builds can differ.

## Reproduction setup

A clean Python 3.10 environment can be prepared with the following commands on a machine with access to the package index. Standard POSIX tools, Bash, GNU sort, GNU gzip and the Liberation Sans TTF files are required. Confirm each package version on the chosen platform. Use the same versions for strict comparisons.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export FONT_DIR=/usr/share/fonts/truetype/liberation
export PLOT_PY=python
python src/fetch.py --ngsim
bash src/run.sh all
python src/compare.py
```

The launch script uses four Numba threads and one thread for BLAS and OpenMP. It does not invoke a GPU. The largest requests are the trajectory files, sorting the public records and constructing sparse or banded transition systems. Provide several gigabytes of temporary disk space and ample RAM for data-frame copies. The reference runs used a shared server and do not establish a minimum hardware requirement. A program can be run in isolation from this root after its inputs have been generated. Use a distinct working directory if you change a parameter.

## Fonts for strict vector output

| File | SHA256 |
| --- | --- |
| LiberationSans-Regular.ttf | 36efda825bcd7d1de846204c3adad51ced9d9b5cb7df571fb33edc21207e324a |
| LiberationSans-Bold.ttf | c2d334cafbd28522007cc16970db8db4a75256123594a43fe07f89cfceb5bacc |
| LiberationSans-Italic.ttf | f71f02009bd7320571db05b7459c7db92a1f5f68ac619009a2f637e18c7a93f9 |

ReportLab's invariant PDF mode removes wall-clock variation. Other releases of the fonts can change glyph metrics, subsetting and file hashes.

## Random numbers and arithmetic

Monte Carlo experiments use seeds stored by condition in the output tables or in the source for the corresponding numerical test. The NumPy, Numba and SciPy software versions affect stream generation and arithmetic. Shared random draws for optimal and reference grids are explicit in `pair.py`. The fixed ensemble comparisons and permutation sums need no resampling. Continuous variables use double precision. Use the values before print rounding when comparing differences.

If an installation differs, retain both outputs and the environment record. Check exact integer counts, keyed cohorts, interval inclusions, row totals, pass/fail decisions, residuals, standard errors and numeric values to the precision shown in the manuscript. A close numerical result and a byte match are separate observations. The checkers deliberately treat byte differences as failures.

The supplementary algebraic check (`validation/placement_transfer.py`) additionally requires SymPy 1.14.0. It is separate from the standard reanalysis. Install that version in the analysis environment to run the commands in the five-level check section of the README.
