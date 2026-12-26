# Variable and denominator key

All CSV files use a header row. Site identifiers are given in `SOURCES.md`. SI units are used after extraction. A positive deceleration denotes braking. A nonpositive minimum net gap is contact, including equality. Numerical tie handling and separate tolerance tests are part of the computational specification.

## Stops and sample sizes

| Name in the data | Meaning |
| --- | --- |
| `source`, `series`, `site` | One of seven site/capture series. Report the series separately. |
| `N`, `total` | Number of extracted chains on the indicated support. For `geometry` read `quantity` first, since a distribution can be over chains, vehicles or links. |
| `links`, `n` | Followers, one fewer than the number of vehicles. The default of eight links means nine vehicles. |
| `gap_m`, `headway_s` | Initial clear distance in metres and that distance divided by the assigned common speed. Neither includes a vehicle length. |
| `median_speed_ms`, `speed_range_ms`, `abs_speed_check_ms` | Speed in metres per second. In these three names, `ms` denotes m/s. By contrast `gain_ms` in `cap_roads` is a time difference in milliseconds. |
| `B_s` | Range of attainable stopping-distance savings, divided by speed, in seconds. Its value is `v (1/a − 1/b) / 2` for moderate rate `a` and strong rate `b`. |
| `K`, `K_clock` | Number of intervals. There are `K+1` profiles including both endpoints. A clock of step `d` gives `K = ceil(v/(a d))` in the common-speed model. A zero interval count inside a routine denotes a continuum and is never an actual finite grid. |
| `r`, `delay`, `lag` | Prescribed time in seconds between the braking onsets of successive vehicles. This differs from the time between opportunities to increase braking on one vehicle. |

In `main`, `runs` and the stop-count columns of the sensitivity tables each entry counts complete chains that admit a strictly collision-free stop for the given profile family. In `prefix`, `ok` counts chains reaching at least `length` links. In `restricted` the same profile keys give a **mean number of links**. In `delay` they give a **mean critical onset delay**. For exact variables see the equations in the paper and the functions `critical`, `reserve` and `event` in `kinematics.py`.

| Profile key | Admissible profiles |
| --- | --- |
| `C` | Sustained deceleration in the entire interval |
| `D` | Either endpoint, held to a stop |
| `S` | Moderate braking with one increase to the strong rate at any time, including immediate and no increase |
| `T` | Same as S with a 0.2 s clock for the switch. `T1` and `T4` use 0.1 s and 0.4 s. |
| `H`, `HD`, `HT` | Terminal-distance screens for the continuum, endpoints and switch clock. Success can miss contact before stopping. |
| `C4`, `B4`, `Sx4`, `Ss4`, `Cs4` | At four intervals, respectively sustained uniform in reciprocal rate, sustained uniform in rate, switches uniform in normalized stopping-distance savings, switches uniform in switch time, and sustained rates matching the last grid of savings. Other suffixes indicate other interval counts. |
| `equiX`, `equiB`, `matchT`, `equiS` | As many intervals as the switch clock, respectively sustained uniform in reciprocal rate, sustained uniform in rate, sustained matching the clock's final displacements, and timed increases uniform in the savings coordinate |
| `X`, `B`, `M` in `delay` | Shortened labels for `equiX`, `equiB` and `matchT`. `fast` and `slow` use the 0.1 s and 0.4 s clocks. |

## Set arithmetic and order

- `loss` counts chains feasible for C but infeasible for D. `rescue` is the intersection of that set with T. A recovery fraction uses `loss` as denominator. The share of all chains lost uses `N` and the share of feasible C stops lost uses `C`. A zero denominator is undefined.
- `AnotB` counts A-only success relative to B on the **same** chains. In `delay` the corresponding field gives the mean length of a delay interval, measured in seconds. Comparing totals alone can conceal changes in both directions.
- `original` and `count` in `order` refer to successes in the observed order and across all orders. The eight indexed gaps are permuted without replacement. `always`, `never` and `order_dependent` partition the chains. Permutations are conditional alternatives for a fixed set of gaps. They do not increase the number of observed chains.
- In `prefix_survival`, `successful_permutations` and `total_permutations` contain the exact counts for the D model at prefix k. `shuffled` is the fraction of reaching permutations out of `N × n!`. `restricted` sums the reaches from one link to the full length and reports the mean feasible prefix. `T_extends` and `X_extends` count strictly longer prefixes than D.
- In `delay`, `L_mean` and `R_mean` are the mean lengths of the C-only interval relative to D and the part covered by T. `coverage` divides the summed recovered widths by the summed lost widths. `frac_X`, `frac_B` and `frac_M` apply the same test to the matched sustained alternatives. `all` uses every nonnegative delay, `band` intersects with [0.5, 1.5] s. `pair_first` counts a two-link bottleneck strictly below the single-link bound for D.
- In `certificates`, `guaranteed` and `forced_fail` are analytical decisions. `undecided` is the part requiring the grid recursion. The half-step comparator is a heuristic.
- In `speed`, use `group` and `N` for the applicable denominator. `coast` and `weak_pre` record early restrictions before the follower acts. The full event tests use individual initial speeds. They are additional counterfactuals.

## Random-chain calculations

`inv` is the reciprocal of the noise scale ε. `chi` equals `1/(K ε²)`. `alpha` is imposed imbalance in the diffusion scaling. The increment laws `U` and `T` denote standardized uniform and triangular innovations, independent of the label T for a clock in the road tables. `x` is uniform in normalized stopping-distance savings, `b` uniform in braking rate, `s` uniform in switch time and `reg` a regularized nonuniform grid. `near` rounds to nearest as a diagnostic. Its rounding rule does not meet the strict physical lower bound.

`mean` is an expected first-failure index where the finite Markov equations are solved. `scaled` multiplies that value by ε². A first failure at link j permits a feasible prefix of length j−1. `limit` is the corresponding diffusion prediction. `residual` describes a numerical equation check. Monte Carlo standard errors refer to simulated paths, never to road samples. `M` or `paths` gives a path count. `seed` identifies the specified random stream. The independent and paired checks have separate seeds. `followup` includes the original estimates alongside the additional draws.

`gamma` limits the largest normalized interval relative to equal spacing. `bounded` denotes the density with a lower floor imposed by this limit. `mixture` denotes a regularization of the unconstrained solution using 5% uniform density. `share_pct` compares the capped gain to the unconstrained gain with the same uniform baseline. `gain_pct` and `delta_pct` are relative percentage changes. `only_bounded` and `only_x` refer to strict set differences at a fixed applied lag. The limiting conditional design, its finite quantiles and direct road comparisons have distinct experimental supports.
