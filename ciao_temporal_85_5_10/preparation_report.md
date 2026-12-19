# Ciao temporal dataset preparation

## Sources and schema

- Ratings source: `F:\Thesis\CLDS-original\data\raw\ciao\rating_with_timestamp.mat`; MATLAB variable `rating`, shape `(284086, 6)`, dtype `int32`.
- Official provider schema: [user ID, product ID, category ID, rating, helpfulness, timestamp](https://www.cse.msu.edu/~tangjili/datasetcode/README_rating_timestamp.txt); timestamp is Unix seconds.
- Provider data index: [Ciao dataset files](https://www.cse.msu.edu/~tangjili/datasetcode/).
- Raw trust source: `F:\Thesis\CLDS-original\data\raw\ciao\trust.mat`; MATLAB variable `trust`, shape `(57544, 2)`, two ID columns and no timestamp column.
- The selected repository trust file is therefore static side information. The provider also lists a separate timestamped trust variant; it was not used here.

## Raw data audit

- Rows: 284,086; users: 7,375; items: 105,114 (raw item IDs range 1–106797, with gaps).
- Timestamp range: 2000-05-30T07:00:00+00:00 to 2011-04-12T07:00:00+00:00; unique timestamp values: 3,965; rows beyond the first row at each shared timestamp: 280,121; invalid/missing/nonpositive timestamps: 0.
- Rating distribution: `{"0": 34, "1": 11049, "2": 14317, "3": 31294, "4": 88499, "5": 138893}`.
- Repeated user-item groups: 1,252; excess repeated event rows: 1,436.
- Raw trust edges: 57,544; unique endpoints: 2,342.

## Original CLDS preprocessing

- The checked-in loader reads pre-split user/item files; no Ciao preprocessing script is present in the repository.
- CLDS builds its interaction matrix from ones and ignores raw rating values. The exact raw-to-processed pair multiset matches after user ID minus one and sorted-unique item remapping, so per-pair source multiplicities are preserved. This includes 31 zero-rating-only user-item pairs; 3 additional zero-rating pairs share user-item pairs with other rating values, so their individual rating provenance cannot be recovered after ratings were removed.
- The CSR constructor sums duplicate coordinates, so the stored interaction matrix has multiplicity weights for repeated user-item events rather than explicit binarization.
- Processed interaction rows: 227,268 train + 56,818 test. Original train/test share 410 user-item pairs; this new temporal split prevents held-out target overlap.
- Processed trust exactly matches raw trust with both endpoint IDs minus one: True. Exact interaction mapping match: True.
- The original split-generation algorithm cannot be reconstructed from the checked-in source; only its stored row counts and mapped contents can be audited.

## Temporal protocol and generated splits

- global chronological 85%/5%/10% by event count; equal timestamps stay together; grouped timestamp boundaries minimize deviation from the requested cumulative event targets.
- Raw chronological event counts: train 241,513 (85.01%), validation 14,160 (4.98%), test 28,413 (10.00%).
- Train ends at 2009-07-20T07:00:00+00:00; validation ends at 2010-02-21T07:00:00+00:00.
- Raw timestamp quantiles (UTC): p01 2000-07-17T07:00:00+00:00; p25 2001-11-14T07:00:00+00:00; median 2005-01-16T07:00:00+00:00; p75 2008-03-13T07:00:00+00:00; p99 2011-03-09T07:00:00+00:00.
- **train:** 241,513 eligible interactions; 2000-05-30T07:00:00+00:00 to 2009-07-20T07:00:00+00:00; users 7,053, items 83,352; user history events median/p95/max 17/112.0/1064.
  - Distinct-item user history median/p95/max: 17/112.0/1058.
  - Timestamp quantiles (UTC): p01 2000-07-15T07:00:00+00:00; p25 2001-08-01T07:00:00+00:00; median 2004-03-07T07:00:00+00:00; p75 2006-11-06T07:00:00+00:00; p99 2009-06-11T07:00:00+00:00.
- **validation:** 4,714 eligible interactions; 2009-07-21T07:00:00+00:00 to 2010-02-21T07:00:00+00:00; users 478, items 3,671; user history events median/p95/max 3.0/37.0/159.
  - Distinct-item user history median/p95/max: 3.0/37.0/159.
  - Timestamp quantiles (UTC): p01 2009-07-22T07:00:00+00:00; p25 2009-09-01T07:00:00+00:00; median 2009-10-14T07:00:00+00:00; p75 2009-12-15T07:00:00+00:00; p99 2010-02-19T07:00:00+00:00.
- **test:** 4,205 eligible interactions; 2010-02-22T07:00:00+00:00 to 2011-04-12T07:00:00+00:00; users 409, items 3,430; user history events median/p95/max 4/42.6/201.
  - Distinct-item user history median/p95/max: 4/42.6/201.
  - Timestamp quantiles (UTC): p01 2010-02-23T07:57:36+00:00; p25 2010-04-29T07:00:00+00:00; median 2010-07-27T07:00:00+00:00; p75 2010-11-25T07:00:00+00:00; p99 2011-04-09T07:00:00+00:00.
- Unseen held-out events retained in audit files: validation 9,434/14,160 (66.62%; 124 unseen users, 6,817 unseen items); test 24,175/28,413 (85.08%; 283 unseen users, 15,954 unseen items).
- Warm-start main-split coverage: validation 33.29%; test 14.80% of chronological held-out events.
- Repeated held-out events excluded as targets but retained in audit files: validation 12, test 33.
- Eligible-split duplicate event rows: {"train_duplicate_event_rows": 1357, "validation_duplicate_event_rows": 0, "test_duplicate_event_rows": 0}; cross-split pair overlaps: {"train_validation": 0, "train_test": 0, "validation_test": 0}.
- Trust graph coverage: 2,085/2,342 endpoints and 39,594/57,544 edges mapped to training IDs; unmapped edges are in the audit file.

## Automated validation

- PASS — all raw events assigned once to chronological base split
- PASS — whole equal timestamp groups stay in one split
- PASS — each model split is chronologically ordered
- PASS — train before validation before test
- PASS — heldout user item pairs do not overlap any earlier split
- PASS — all model split ids are valid training mapping ids
- PASS — all trust ids are valid training user ids
- PASS — all events preserved in model splits or explicit audit files
- PASS — raw to original clds interaction mapping exact
- PASS — raw to original clds trust mapping exact

## Output files

- `F:\Thesis\ciao_temporal_85_5_10/train.csv`, `validation.csv`, `test.csv`: mapped user,item,timestamp records.
- `F:\Thesis\ciao_temporal_85_5_10/trust.txt`: mapped static trust edges (`user,friend`).
- `F:\Thesis\ciao_temporal_85_5_10/user_id_map.csv`, `item_id_map.csv`: training-only mappings.
- `F:\Thesis\ciao_temporal_85_5_10/split_boundaries.json`, `configuration.json`, `validation_report.json`.
- `F:\Thesis\ciao_temporal_85_5_10/audit/`: raw chronological splits, unseen held-out events, repeated held-out events, and unmapped trust edges; no raw events are silently discarded.

## Limitations

- The original provider URL did not respond to direct fetch in this session. Its official dataset-code index and timestamp README were accessible and confirm the six-column schema and Unix-second units.
- Raw ratings with value zero are retained because CLDS's verifiable implicit-feedback pipeline ignores rating values and creates interactions from every row; whether zero specifically means a valid positive interaction is a dataset semantics question the CLDS source does not resolve.
- No temporal graph weighting or model training was performed.
