# Phase 2B — Temporal evaluation protocol comparison

**Analysis date:** 2026-12-17  
**Scope:** Read-only comparison of four global chronological protocols and one per-user diagnostic on Ciao timestamped ratings. No model was trained, no model performance was used to choose a protocol, and no existing split or report was overwritten.

## Decision summary

**Recommendation for the eventual main evaluation: global chronological 85/5/10, pending review of the thesis evaluation plan.** It preserves strict chronology and equal-timestamp grouping, retains the same final test date range as the existing 80/10/10 split, and yields the largest warm-start test set among the global alternatives: 4,205 events for 409 evaluable users, compared with 2,835/321 for 80/10/10, 2,491/316 for 90/5/5, and 2,489/296 for 70/15/15. Its validation set has 4,714 warm-start events over 478 users. This is a sample-size and coverage judgment only; no model was run.

The 90/5/5 split has the highest test warm-start *share* (17.55%), but fewer usable test events (2,491) than 85/5/10. The existing 80/10/10 outputs remain intact and remain the already generated baseline; this recommendation does not regenerate or replace them. The 70/15/15 option provides more raw held-out events but substantially fewer warm-start test events. Per-user splitting is diagnostic only and is not recommended as a main temporal evaluation because it has extensive cross-user temporal leakage.

## Method and definitions

The analysis reads the original 284,086-row Ciao `rating_with_timestamp.mat` and its static two-column `trust.mat`. Global splits sort events by timestamp and keep every equal-timestamp group in one split, choosing boundaries nearest the requested cumulative event-count fractions. The per-user diagnostic applies the same nearest-fraction rule within each user's timeline; equal timestamps within each user stay together, but a timestamp shared across users can land in different splits. These rules match the accepted Phase 2 global split policy; its implementation and train-only mapping/repeat handling are documented at `T-CLDS/scripts/prepare_ciao.py:96-125,193-227`.

Mappings are fit on training users and items only. “Model-ready” held-out events are warm-start events whose user and item both occur in training, less any repeated user-item pair already present in an earlier split or repeated within that held-out split. Unseen-entity events are audited but are not model-ready. Category counts below classify **all raw held-out events** by whether the user and item are seen in the training mapping. Unique-pair counts deduplicate user-item pairs within each category. “Warm-start coverage” is model-ready events divided by raw events in that split. The interaction-graph sparsity is `1 − distinct training user-item pairs / (training users × training items)`; it is the observed density/sparsity of the train bipartite graph, not an additional model statistic. Static trust edge coverage counts source trust edges for which both endpoints have training mappings. Social user coverage is the share of model-ready held-out users with at least one incident edge among those mapped trust edges.

Dates below are UTC. All source timestamps are exactly at 07:00 UTC, so date-only display preserves their calendar boundaries; Phase 2 records the exact baseline boundaries as `2008-11-13T07:00:00+00:00` and `2010-02-21T07:00:00+00:00` (`research-notes/phase2_ciao_data.md:28-33`).

## Global chronological protocol comparison

### Counts and evaluable coverage

| Protocol | Train raw → ready events | Validation raw → ready (coverage) | Test raw → ready (coverage) | Evaluable users V/T | Distinct held-out items V/T | Evaluable users with a mapped social link V/T |
|---|---:|---:|---:|---:|---:|---:|
| Global 80/10/10 | 227,247 → 227,247 | 28,426 → 7,205 (25.35%) | 28,413 → 2,835 (9.98%) | 674 / 321 | 5,199 / 2,462 | 513/674 (76.11%) / 276/321 (85.98%) |
| Global 85/5/10 | 241,513 → 241,513 | 14,160 → 4,714 (33.29%) | 28,413 → 4,205 (14.80%) | 478 / 409 | 3,671 / 3,430 | 380/478 (79.50%) / 350/409 (85.57%) |
| Global 90/5/5 | 255,673 → 255,673 | 14,220 → 4,216 (29.65%) | 14,193 → 2,491 (17.55%) | 437 / 316 | 3,358 / 2,170 | 374/437 (85.58%) / 286/316 (90.51%) |
| Global 70/15/15 | 198,842 → 198,842 | 42,671 → 7,710 (18.07%) | 42,573 → 2,489 (5.85%) | 932 / 296 | 5,387 / 2,164 | 597/932 (64.06%) / 237/296 (80.07%) |

### Dates, training graph, trust coverage, and repeat exclusions

| Protocol | Train / validation / test date range | Train graph sparsity | Static trust edges mapped | Repeat exclusions V/T (events / unique pairs) |
|---|---|---:|---:|---:|
| Global 80/10/10 | 2000-05-30–2008-11-13 / 2008-11-14–2010-02-21 / 2010-02-22–2011-04-12 | 99.9575% | 32,262 / 57,544 (56.06%) | 23/23 / 26/23 |
| Global 85/5/10 | 2000-05-30–2009-07-20 / 2009-07-21–2010-02-21 / 2010-02-22–2011-04-12 | 99.9591% | 39,594 / 57,544 (68.81%) | 12/12 / 33/30 |
| Global 90/5/5 | 2000-05-30–2010-02-21 / 2010-02-22–2010-09-14 / 2010-09-15–2011-04-12 | 99.9607% | 44,351 / 57,544 (77.07%) | 19/19 / 19/16 |
| Global 70/15/15 | 2000-05-30–2007-07-28 / 2007-07-29–2009-07-20 / 2009-07-21–2011-04-12 | 99.9519% | 18,489 / 57,544 (32.13%) | 33/32 / 16/16 |

The corresponding distinct training user-item pair counts are 225,914; 240,156; 254,296; and 197,588. Training user/item counts are 6,868/77,322; 7,053/83,352; 7,177/90,169; and 6,311/65,134, respectively. All four global protocols have strict non-overlapping date intervals, and each tie group remains in a single split. The validation/test cutoff dates move with the requested proportions; no protocol was selected by model results.

## Baseline 80/10/10 held-out event diagnosis

These four categories partition each raw held-out split. “Unique pairs” means distinct user-item pairs in that category before the repeat exclusion policy is applied.

| User in training? | Item in training? | Validation events / unique pairs | Test events / unique pairs |
|---|---|---:|---:|
| Yes | Yes | 7,228 / 7,224 | 2,861 / 2,855 |
| Yes | No | 10,352 / 10,341 | 10,661 / 10,652 |
| No | Yes | 5,459 / 5,454 | 4,451 / 4,449 |
| No | No | 5,387 / 5,382 | 10,440 / 10,425 |
| **Either entity unseen** | **—** | **21,198 events** | **25,552 events** |

Of the both-seen events, 23 validation and 26 test events are repeat exclusions. The validation exclusions comprise 19 pairs seen in training and 4 within-validation repeats; test exclusions comprise 23 pairs seen in an earlier split and 3 within-test repeats. This leaves 7,205 validation and 2,835 test targets with no earlier user-item pair overlap. The original Phase 2 validator independently confirms zero train/validation, train/test, and validation/test pair overlaps and complete event accounting (`ciao_temporal/prepared/validation_report.json:212-233,243-253`).

### Baseline evaluable-user histories and social coverage

| Held-out split | Evaluable users | Train events per evaluable user (min / median / p95 / max) | Distinct train items per evaluable user (min / median / p95 / max) | Evaluable users with a mapped social link |
|---|---:|---:|---:|---:|
| Validation | 674 | 1 / 36 / 247 / 888 | 1 / 36 / 246 / 882 | 513 / 674 (76.11%) |
| Test | 321 | 1 / 49 / 331 / 888 | 1 / 49 / 331 / 882 | 276 / 321 (85.98%) |

The baseline training mapping covers 1,946 of 2,342 raw trust endpoints and retains 32,262 of 57,544 trust edges (56.06%). Of the retained edges, 1,927 distinct users are incident endpoints. The separate held-out social-coverage measure is restricted to users with at least one warm-start evaluation target, hence its different denominator.

## Per-user 80/10/10 diagnostic — do not select as main protocol

| Measure | Per-user validation | Per-user test |
|---|---:|---:|
| Raw events | 27,954 | 28,541 |
| Warm-start model-ready events | 19,096 | 18,424 |
| Warm-start coverage | 68.31% | 64.55% |
| Evaluable users / distinct held-out items | 5,502 / 11,830 | 6,014 / 11,360 |
| Mapped trust edge coverage | 57,544 / 57,544 (100%) | 57,544 / 57,544 (100%) |
| Evaluable users with an incident mapped trust edge | 1,911 / 5,502 (34.73%) | 1,965 / 6,014 (32.67%) |
| Repeated events excluded | 113 | 117 |

This split has high warm-start coverage because a user's own earlier interactions can appear in training even while other users' interactions from later timestamps are already in training. In the validation set, 27,953/27,954 raw events (99.996%) and all 19,096 model-ready events occur before at least one training event at a later timestamp. In the test set, 28,386/28,541 raw events (99.46%) and 18,368/18,424 model-ready events (99.70%) do so. Additionally, all 27,954 validation events have timestamps that also occur in training; 28,511 test events (99.89%) share a timestamp with training. The diagnostic assigns 3,889 of the dataset's 3,965 timestamp values to more than one split, covering 279,942 raw events. These measurements make the cross-user chronology violation explicit; the per-user result is not eligible for automatic protocol selection.

## Timestamp and temporal-activity diagnostics

- **Granularity:** 3,965 distinct timestamp values across 284,086 events. Every timestamp has the same seconds-of-day remainder (25,200 seconds, 07:00 UTC). Consecutive distinct timestamp values are 1 day apart at the median and up to 3 days apart. The source therefore supports daily ordering, not within-day ordering. Phase 2's timestamp audit records the complete range as 2000-05-30T07:00:00Z to 2011-04-12T07:00:00Z (`research-notes/phase2_ciao_data.md:11-17`).
- **User activity span:** first-to-last observed interaction duration per user is 281 days at the median, 2,018 days at p95, and 3,923 days maximum; 7,375 users are represented.
- **Within-user time gaps:** consecutive-event gap median 1 day, p95 49 days, max 3,258 days. There are 81,193 zero-day gaps, reflecting multiple events sharing a timestamp. Between distinct timestamps within a user, the median gap is 3 days, p95 76 days, and maximum 3,258 days.
- **Age of training interactions at the global 80/10/10 train cutoff (2008-11-13):** measured as cutoff minus event time for the 227,247 training events; median 1,816 days, p90 2,870, p95 2,975, p99 3,044, and max 3,089 days. Thus the training history spans a long interval and contains substantial age variation, but these summaries alone do not establish an appropriate temporal weighting function.

### Annual interaction and first-observed entity counts

“New” users/items are those whose first observed event in this ratings file falls in that UTC calendar year. This is descriptive and is not a forecast of the provider's actual entity creation date.

| Year | Interactions | New users | New items |
|---:|---:|---:|---:|
| 2000 | 22,198 | 791 | 10,059 |
| 2001 | 50,873 | 1,344 | 12,229 |
| 2002 | 18,742 | 577 | 4,999 |
| 2003 | 23,803 | 853 | 5,968 |
| 2004 | 25,423 | 863 | 8,275 |
| 2005 | 20,854 | 705 | 7,462 |
| 2006 | 22,077 | 713 | 9,516 |
| 2007 | 23,803 | 674 | 10,454 |
| 2008 | 21,568 | 378 | 9,303 |
| 2009 | 22,936 | 245 | 10,281 |
| 2010 | 24,265 | 197 | 12,536 |
| 2011 | 7,544 | 35 | 4,032 |

## Timestamped trust compatibility and preservation decision

The selected raw Ciao `trust.mat` is static with shape 57,544 × 2 and maps exactly to the trust data in the checked-in CLDS preprocessing after its ID offset; the existing Phase 2 validation records that exact mapping (`research-notes/phase2_ciao_data.md:8-9,19-26`). The official dataset index lists Ciao archives named `ciao.zip`, `ciao_with_personal_helpfulness_vote.rar`, `ciao_with_rating_timestamp.zip`, and `ciao_with_rating_timestamp_txt.zip`; the timestamped Ciao archive names concern ratings. The same index lists Epinions archives separately. It does **not** list a timestamped Ciao trust archive.

The provider's separate `README_trust_timestamp.txt` names `epinion_trust_with_timestamp.mat` and describes source-user, trusted-user, and timestamp columns. It identifies that file as Epinions data, not the Ciao trust network. No evidence was found that it is ID-compatible with Ciao or CLDS's Ciao trust edges. **Decision: retain the existing static Ciao trust network; do not substitute the Epinions timestamped trust file.**

Sources: [official dataset index](https://www.cse.msu.edu/~tangjili/datasetcode/), [timestamped trust README](https://www.cse.msu.edu/~tangjili/datasetcode/README_trust_timestamp.txt), [Ciao rating timestamp README](https://www.cse.msu.edu/~tangjili/datasetcode/README_rating_timestamp.txt).

## Interpretation, limits, and next decision

- The global alternatives trade off training coverage, validation/test size, and cold-start loss. The 85/5/10 split is recommended because its test remains the final 2010-02-22–2011-04-12 period and provides more warm-start test events than the other tested global fractions while retaining a substantial validation target set.
- The 90/5/5 split is a reasonable alternative if the later design explicitly prioritizes warm-start test *percentage* over test target count. The current evidence does not establish that either split produces better model performance.
- The recommendation changes the evaluated population relative to the already-prepared 80/10/10 data. Before adopting it for the thesis, record the protocol decision and create a separate output directory if alternative split files are later needed; do not overwrite `ciao_temporal/`.
- The dataset only resolves ordering to daily timestamp groups. Any evaluation or temporal feature at sub-day resolution would exceed the available timestamp precision.
- Annual first-observed entity counts are observation-based; they should not be described as true entity creation dates.
- No model training, metric computation, temporal weighting, trust-network replacement, or `CLDS-original` edit was performed.
