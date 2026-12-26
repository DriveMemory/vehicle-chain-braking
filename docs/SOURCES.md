# Data sources and extraction decisions

The study uses the US Department of Transportation public trajectory portal. Access date for this study is 26 December 2026 (UTC+8). The `export_utc` field in `INPUTS.csv` gives the corresponding UTC time of the study download for each trajectory query. The analyses retain two NGSIM sites separately and treat each TGSIM release as its own set of geometries.

| Series key | Site or capture | Public table | Release |
| --- | --- | --- | --- |
| I80 | I-80 | [8ect-6jqj](https://data.transportation.gov/d/8ect-6jqj) | [10.21949/1504477](https://doi.org/10.21949/1504477) |
| US101 | US-101 | [8ect-6jqj](https://data.transportation.gov/d/8ect-6jqj) | [10.21949/1504477](https://doi.org/10.21949/1504477) |
| I294L1 | I-294 L1 | [7zjf-a4zf](https://data.transportation.gov/d/7zjf-a4zf) | [10.21949/1404217](https://doi.org/10.21949/1404217) |
| I294L2 | I-294 L2 | [tpsq-zrwa](https://data.transportation.gov/d/tpsq-zrwa) | [10.21949/1404224](https://doi.org/10.21949/1404224) |
| I90S | I-90/I-94, stationary | [9uas-hf8b](https://data.transportation.gov/d/9uas-hf8b) | [10.21949/1404218](https://doi.org/10.21949/1404218) |
| I90M | I-90/I-94, moving | [6a6e-vfvi](https://data.transportation.gov/d/6a6e-vfvi) | [10.21949/1404212](https://doi.org/10.21949/1404212) |
| I395 | I-395 | [97n2-kuqi](https://data.transportation.gov/d/97n2-kuqi) | [10.21949/1404222](https://doi.org/10.21949/1404222) |

The NGSIM release credits the US Department of Transportation, Federal Highway Administration (2017). The TGSIM releases credit J. Hourdos, the Federal Highway Administration and the University of Illinois at Urbana-Champaign (2024). Consult the persistent records for each release. The NGSIM portal metadata specify [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). The TGSIM table metadata retrieved for this study did not carry an explicit license field. No license on original records is inferred from their availability. The archive supplies the input queries, hashes, computational methods and resulting aggregate statistics. It does not redistribute any of the trajectory or map files. Reusers should check the current terms of the original resources, including attribution and share-alike conditions where applicable.

## Receipt and fingerprint conventions

`INPUTS.csv` lists the study-time snapshots of the public endpoints and file digests. Six metadata entries, 42 supporting attachments and seven trajectory exports are listed. The trajectories are stored locally as compressed CSV files by the downloader. For trajectories `sha256` records the gzip checksum and `csv_sha256` the decompressed checksum of the study download. `primary_csv_sha256` and `primary_sorted_lines_sha256` describe the inputs to the original computation, before and after line sorting. The NGSIM sites were first analysed from a previously downloaded copy and then requested afresh. Their raw row order can differ. The attachment and metadata checksums refer directly to the bytes served. Byte differences in compressed data can reflect the gzip implementation. A change in the uncompressed data can occur simply from row ordering by the portal. Compare in this order.

1. Column names, public release ID and row count.
2. Raw CSV digest, then the digest after sorting every physical CSV line in the C locale, retaining all repeated rows and the header. The exports used in this study contain no embedded line breaks in fields.
3. For NGSIM, a second digest after projecting and lexicographically sorting `vehicle_id, frame_id, global_time, local_y, v_length, lane_id, v_vel, preceding`, hashing the columns in that order in little-endian binary64 representation. This diagnoses whether changes touch the variables used. It does not waive the full sorted-line comparison.
4. The maps actually used are listed by recording in `reference/results/maps.csv`. Repeated filenames with identical contents do not create additional samples. No map is assigned to I-294 L1 run 1.

The regeneration script compares fresh outputs with the saved aggregates. If files have been updated by the publisher, retain both version records and investigate before drawing a conclusion. The raw API credentials and account tokens are not needed for the reference queries. Access conditions may change.

## Transformation and limits of inference

Each NGSIM trajectory is keyed to its recording origin. The analysis collapses repeated rows on the selected fields, converts feet to metres and uses the predecessor's length with the reported front coordinates. For TGSIM, filtered positions are treated as vehicle centres. Arc distance is estimated by projection onto the smoothed lane reference. Both half-lengths are subtracted from successive stations. The sensitivity analyses use chords, alternative length conventions and a tighter lane check. The disputed I-395 identifiers remain in the lane ordering and are ineligible to be selected. A link cannot cross one of these vehicles.

The index within a site and extraction consists of recording origin or run, central tick, lane and leading vehicle identifier. The full ordered membership is also checked. For the main sample the first central time is five seconds after the run begins, then every ten seconds. Adjacent vehicles must be contiguous for eleven frames, including the five frames on either side of the snapshot. A vehicle can be used again at a later time. Dynamic stop profiles are imposed from the snapshot. Subsequent recorded motions are not target labels. The alternative speed and mapping tests are reported separately. See the article supplement for the numerical thresholds and the formulas for all cases.
