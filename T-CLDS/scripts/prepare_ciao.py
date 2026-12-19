#!/usr/bin/env python3
"""Prepare Ciao's timestamped ratings as leakage-safe temporal CLDS inputs.

Requires NumPy and SciPy (already used by the original CLDS implementation).
Run from any directory: python T-CLDS/scripts/prepare_ciao.py
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
from collections import Counter, defaultdict
from hashlib import sha256
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median

import numpy as np
import scipy
from scipy.io import loadmat

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RATINGS = PROJECT_ROOT / "CLDS-original/data/raw/ciao/rating_with_timestamp.mat"
DEFAULT_TRUST = PROJECT_ROOT / "CLDS-original/data/raw/ciao/trust.mat"
DEFAULT_PREPROCESSED = PROJECT_ROOT / "CLDS-original/data/preprocessed/ciao"
DEFAULT_OUTPUT = PROJECT_ROOT / "ciao_temporal"
RAW_COLUMNS = ["user_id", "item_id", "category_id", "rating", "helpfulness", "timestamp"]
RAW_AUDIT_COLUMNS = RAW_COLUMNS + ["source_row"]
SPLIT_COLUMNS = ["user", "item", "timestamp"]


def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def utc_date(timestamp: int) -> str:
    return datetime.fromtimestamp(int(timestamp), tz=timezone.utc).isoformat()


def quantiles(values: list[int]) -> dict:
    if not values:
        return {"count": 0}
    q = np.quantile(np.asarray(values, dtype=np.int64), [0, .01, .25, .5, .75, .99, 1])
    return {
        "count": len(values),
        "min": int(q[0]), "p01": float(q[1]), "p25": float(q[2]),
        "median": float(q[3]), "p75": float(q[4]), "p99": float(q[5]), "max": int(q[6]),
        "min_utc": utc_date(int(q[0])), "max_utc": utc_date(int(q[6])),
    }


def history_stats(rows: list[dict], key: str) -> dict:
    counts = Counter(row[key] for row in rows)
    vals = list(counts.values())
    if not vals:
        return {"entities": 0, "event_mean": 0, "event_median": 0, "event_p95": 0, "event_max": 0}
    return {
        "entities": len(vals),
        "event_mean": mean(vals),
        "event_median": median(vals),
        "event_p95": float(np.quantile(vals, .95)),
        "event_max": max(vals),
    }


def unique_item_history_stats(rows: list[dict]) -> dict:
    items_by_user = defaultdict(set)
    for row in rows:
        items_by_user[row["user"]].add(row["item"])
    lengths = [len(items) for items in items_by_user.values()]
    if not lengths:
        return {"users": 0, "median": 0, "p95": 0, "max": 0}
    return {"users": len(lengths), "median": median(lengths),
            "p95": float(np.quantile(lengths, .95)), "max": max(lengths)}


def choose_grouped_boundaries(
    timestamps: np.ndarray, train_fraction: float, validation_fraction: float
) -> tuple[int, int, list[int], list[int]]:
    """Choose event-count boundaries near the requested fractions, preserving timestamp groups."""
    unique_times, counts = np.unique(timestamps, return_counts=True)
    group_prefix = np.cumsum(counts).tolist()
    n = len(timestamps)
    if len(unique_times) < 3:
        raise ValueError("Need at least three distinct timestamps for non-empty train/validation/test splits")

    if not (0 < train_fraction < 1 and 0 < validation_fraction < 1 and
            train_fraction + validation_fraction < 1):
        raise ValueError("Train and validation fractions must be positive and sum to less than one")
    target_train = train_fraction * n
    target_train_val = (train_fraction + validation_fraction) * n
    best = None
    best_train_cut = None
    # Add one eligible train boundary per step; keep the closest to the 80% target.
    closest_train_boundary = None
    for end_groups in range(2, len(unique_times)):
        candidate_train = group_prefix[end_groups - 2]
        if (closest_train_boundary is None or
                (abs(candidate_train - target_train), candidate_train) <
                (abs(closest_train_boundary - target_train), closest_train_boundary)):
            closest_train_boundary = candidate_train
        val_end = group_prefix[end_groups - 1]
        score = (abs(closest_train_boundary - target_train) + abs(val_end - target_train_val),
                 abs(closest_train_boundary - target_train),
                 abs(val_end - target_train_val), closest_train_boundary, val_end)
        if best is None or score < best:
            best, best_train_cut = score, closest_train_boundary

    train_end_time = int(unique_times[np.searchsorted(group_prefix, best_train_cut)])
    val_end_time = int(unique_times[np.searchsorted(group_prefix, best[4])])
    # Each time value belongs wholly to one split. Return counts and cutoff timestamps.
    return best_train_cut, best[4], [int(x) for x in unique_times], [train_end_time, val_end_time]


def read_processed_pairs(preprocessed: Path) -> Counter:
    pairs = Counter()
    for filename in ("train_set.txt", "test_set.txt"):
        with (preprocessed / filename).open(newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None or not {"user", "item"}.issubset(reader.fieldnames):
                raise ValueError(f"Unexpected columns in {preprocessed / filename}: {reader.fieldnames}")
            for row in reader:
                pairs[(int(row["user"]), int(row["item"]))] += 1
    return pairs


def read_processed_trust(preprocessed: Path) -> Counter:
    path = preprocessed / "trust.txt"
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or not {"user", "friend"}.issubset(reader.fieldnames):
            raise ValueError(f"Unexpected columns in {path}: {reader.fieldnames}")
        return Counter((int(row["user"]), int(row["friend"])) for row in reader)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ratings", type=Path, default=DEFAULT_RATINGS)
    parser.add_argument("--trust", type=Path, default=DEFAULT_TRUST)
    parser.add_argument("--preprocessed", type=Path, default=DEFAULT_PREPROCESSED)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--train-fraction", type=float, default=0.80)
    parser.add_argument("--validation-fraction", type=float, default=0.10)
    args = parser.parse_args()
    test_fraction = round(1.0 - args.train_fraction - args.validation_fraction, 12)
    if test_fraction <= 0:
        raise ValueError("Train and validation fractions must leave a positive test fraction")

    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {args.output}. Choose a new --output path or move it first.")

    rating_mat = loadmat(args.ratings, variable_names=["rating"])
    trust_mat = loadmat(args.trust, variable_names=["trust"])
    if "rating" not in rating_mat or "trust" not in trust_mat:
        raise ValueError("Expected MATLAB variables 'rating' and 'trust' were not found")
    ratings = np.asarray(rating_mat["rating"])
    trust = np.asarray(trust_mat["trust"])
    if ratings.ndim != 2 or ratings.shape[1] != 6:
        raise ValueError(f"Expected rating matrix with 6 columns; got {ratings.shape}")
    if trust.ndim != 2 or trust.shape[1] != 2:
        raise ValueError(f"Expected static trust matrix with 2 columns; got {trust.shape}")
    if not np.issubdtype(ratings.dtype, np.number) or not np.isfinite(ratings).all():
        raise ValueError("Rating matrix contains non-numeric or non-finite values")
    if not np.equal(ratings, np.floor(ratings)).all():
        raise ValueError("Expected integral IDs, rating fields, and timestamps")
    if not np.issubdtype(trust.dtype, np.number) or not np.isfinite(trust).all() or not np.equal(trust, np.floor(trust)).all():
        raise ValueError("Trust matrix must contain finite integer IDs")
    if (trust <= 0).any():
        raise ValueError("Trust matrix contains non-positive source IDs")
    if not np.equal(ratings[:, 5], np.floor(ratings[:, 5])).all() or (ratings[:, 5] <= 0).any():
        raise ValueError("Timestamps must be positive integer seconds since Unix epoch")

    records = []
    for idx, row in enumerate(ratings):
        vals = [int(x) for x in row]
        records.append(dict(zip(RAW_COLUMNS, vals), source_row=idx))
    timestamps = ratings[:, 5].astype(np.int64)
    train_count, train_val_count, unique_timestamps, cut_times = choose_grouped_boundaries(
        timestamps, args.train_fraction, args.validation_fraction
    )
    train_cut_time, validation_cut_time = cut_times
    sorted_records = sorted(records, key=lambda row: (row["timestamp"], row["source_row"]))
    train_raw = sorted_records[:train_count]
    validation_raw = sorted_records[train_count:train_val_count]
    test_raw = sorted_records[train_val_count:]

    # Train-only mappings: stable, dense, zero-based IDs from sorted source IDs.
    user_ids = sorted({row["user_id"] for row in train_raw})
    item_ids = sorted({row["item_id"] for row in train_raw})
    user_map = {source: idx for idx, source in enumerate(user_ids)}
    item_map = {source: idx for idx, source in enumerate(item_ids)}
    train_rows = [
        {"user": user_map[row["user_id"]], "item": item_map[row["item_id"]], "timestamp": row["timestamp"]}
        for row in train_raw
    ]

    seen_pairs = {(row["user_id"], row["item_id"]) for row in train_raw}
    validation_rows, test_rows = [], []
    validation_unseen, test_unseen = [], []
    validation_repeats, test_repeats = [], []

    def map_heldout(rows: list[dict], out: list[dict], unseen: list[dict], repeats: list[dict]) -> None:
        split_seen = set()
        for row in rows:
            source_user, source_item = row["user_id"], row["item_id"]
            if source_user not in user_map or source_item not in item_map:
                unseen.append({**{k: row[k] for k in RAW_AUDIT_COLUMNS}, "reason": ",".join(
                    name for name, missing in (("unseen_user", source_user not in user_map),
                                               ("unseen_item", source_item not in item_map)) if missing)})
                continue
            pair = (source_user, source_item)
            if pair in seen_pairs or pair in split_seen:
                reason = "seen_in_earlier_split" if pair in seen_pairs else "duplicate_pair_within_split"
                repeats.append({**{k: row[k] for k in RAW_AUDIT_COLUMNS}, "reason": reason})
                continue
            split_seen.add(pair)
            out.append({"user": user_map[source_user], "item": item_map[source_item], "timestamp": row["timestamp"]})
        seen_pairs.update(split_seen)

    map_heldout(validation_raw, validation_rows, validation_unseen, validation_repeats)
    map_heldout(test_raw, test_rows, test_unseen, test_repeats)

    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "train.csv", SPLIT_COLUMNS, train_rows)
    write_csv(args.output / "validation.csv", SPLIT_COLUMNS, validation_rows)
    write_csv(args.output / "test.csv", SPLIT_COLUMNS, test_rows)
    write_csv(args.output / "trust.txt", ["user", "friend"], [
        {"user": user_map[int(u)], "friend": user_map[int(v)]}
        for u, v in trust if int(u) in user_map and int(v) in user_map
    ])
    write_csv(args.output / "user_id_map.csv", ["source_user_id", "mapped_user_id"], [
        {"source_user_id": source, "mapped_user_id": mapped} for source, mapped in user_map.items()
    ])
    write_csv(args.output / "item_id_map.csv", ["source_item_id", "mapped_item_id"], [
        {"source_item_id": source, "mapped_item_id": mapped} for source, mapped in item_map.items()
    ])

    audit_dir = args.output / "audit"
    for name, rows in (("raw_train_events.csv", train_raw),
                       ("raw_validation_events.csv", validation_raw),
                       ("raw_test_events.csv", test_raw)):
        write_csv(audit_dir / name, RAW_AUDIT_COLUMNS, [{k: row[k] for k in RAW_AUDIT_COLUMNS} for row in rows])
    for name, rows in (("validation_unseen.csv", validation_unseen), ("test_unseen.csv", test_unseen),
                       ("validation_repeats.csv", validation_repeats), ("test_repeats.csv", test_repeats)):
        write_csv(audit_dir / name, RAW_AUDIT_COLUMNS + ["reason"], rows)

    raw_user_ids = set(ratings[:, 0].astype(int))
    raw_item_ids = set(ratings[:, 1].astype(int))
    raw_pairs = Counter(zip(ratings[:, 0].astype(int), ratings[:, 1].astype(int)))
    repeated_pair_groups = sum(1 for count in raw_pairs.values() if count > 1)
    duplicate_events = len(records) - len(raw_pairs)
    raw_rating_distribution = {str(int(k)): int(v) for k, v in zip(*np.unique(ratings[:, 3], return_counts=True))}
    rating_counts_by_pair = defaultdict(Counter)
    for row in ratings:
        rating_counts_by_pair[(int(row[0]), int(row[1]))][int(row[3])] += 1
    zero_rating_only_pairs = sum(counts[0] > 0 and sum(counts.values()) == counts[0]
                                  for counts in rating_counts_by_pair.values())
    mixed_zero_rating_pairs = sum(counts[0] > 0 and sum(counts.values()) > counts[0]
                                   for counts in rating_counts_by_pair.values())

    # Audit exactly how CLDS's stored processed files relate to the raw data.
    sorted_item_map = {source: idx for idx, source in enumerate(sorted(raw_item_ids))}
    expected_clds_pairs = Counter((int(u) - 1, sorted_item_map[int(i)]) for u, i in zip(ratings[:, 0], ratings[:, 1]))
    clds_pairs = read_processed_pairs(args.preprocessed)
    processed_trust = read_processed_trust(args.preprocessed)
    expected_clds_trust = Counter((int(u) - 1, int(v) - 1) for u, v in trust)
    clds_mapping_exact = expected_clds_pairs == clds_pairs
    clds_trust_exact = expected_clds_trust == processed_trust

    # Build mapped edge output and retain edges not representable by train-only users.
    trust_rows = [row for row in csv.DictReader((args.output / "trust.txt").open(encoding="utf-8"))]
    trust_edges_kept = len(trust_rows)
    trust_edges_unmapped = len(trust) - trust_edges_kept
    raw_trust_endpoints = set(int(x) for x in trust.ravel())
    mapped_trust_endpoints = raw_trust_endpoints & set(user_map)
    trust_coverage = {
        "raw_unique_endpoints": len(raw_trust_endpoints),
        "endpoints_available_in_training_mapping": len(mapped_trust_endpoints),
        "endpoint_coverage_fraction": len(mapped_trust_endpoints) / len(raw_trust_endpoints) if raw_trust_endpoints else 1.0,
        "raw_edges": len(trust), "mapped_edges": trust_edges_kept,
        "unmapped_edges": trust_edges_unmapped,
        "edge_coverage_fraction": trust_edges_kept / len(trust) if len(trust) else 1.0,
    }
    write_csv(audit_dir / "unmapped_trust_edges.csv", ["source_user_id", "source_friend_id"], [
        {"source_user_id": int(u), "source_friend_id": int(v)}
        for u, v in trust if int(u) not in user_map or int(v) not in user_map
    ])

    all_split_raw = train_raw + validation_raw + test_raw
    split_partition_ok = len(all_split_raw) == len(records) and len({r["source_row"] for r in all_split_raw}) == len(records)
    equal_time_group_ok = (train_cut_time < validation_cut_time and
                           max(r["timestamp"] for r in train_raw) == train_cut_time and
                           min(r["timestamp"] for r in validation_raw) > train_cut_time and
                           max(r["timestamp"] for r in validation_raw) == validation_cut_time and
                           min(r["timestamp"] for r in test_raw) > validation_cut_time)
    train_pairs = {(row["user"], row["item"]) for row in train_rows}
    validation_pairs = {(row["user"], row["item"]) for row in validation_rows}
    test_pairs = {(row["user"], row["item"]) for row in test_rows}
    pair_overlaps = {
        "train_validation": len(train_pairs & validation_pairs),
        "train_test": len(train_pairs & test_pairs),
        "validation_test": len(validation_pairs & test_pairs),
    }
    duplicate_counts = {
        "train_duplicate_event_rows": len(train_rows) - len(train_pairs),
        "validation_duplicate_event_rows": len(validation_rows) - len(validation_pairs),
        "test_duplicate_event_rows": len(test_rows) - len(test_pairs),
    }
    leakage_ok = not any(pair_overlaps.values())
    valid_ids_ok = (
        all(0 <= row["user"] < len(user_map) and 0 <= row["item"] < len(item_map)
            for rows in (train_rows, validation_rows, test_rows) for row in rows)
    )
    chronological_rows_ok = all(
        [row["timestamp"] for row in rows] == sorted(row["timestamp"] for row in rows)
        for rows in (train_rows, validation_rows, test_rows)
    )
    trust_ids_ok = all(0 <= int(row["user"]) < len(user_map) and 0 <= int(row["friend"]) < len(user_map)
                       for row in trust_rows)
    accounted_events = len(train_rows) + len(validation_rows) + len(test_rows) + len(validation_unseen) + len(test_unseen) + len(validation_repeats) + len(test_repeats)
    all_events_accounted = accounted_events == len(records)
    checks = {
        "all_raw_events_assigned_once_to_chronological_base_split": split_partition_ok,
        "whole_equal_timestamp_groups_stay_in_one_split": equal_time_group_ok,
        "each_model_split_is_chronologically_ordered": chronological_rows_ok,
        "train_before_validation_before_test": max(r["timestamp"] for r in train_rows) < min(r["timestamp"] for r in validation_raw) and max(r["timestamp"] for r in validation_raw) < min(r["timestamp"] for r in test_raw),
        "heldout_user_item_pairs_do_not_overlap_any_earlier_split": leakage_ok,
        "all_model_split_ids_are_valid_training_mapping_ids": valid_ids_ok,
        "all_trust_ids_are_valid_training_user_ids": trust_ids_ok,
        "all_events_preserved_in_model_splits_or_explicit_audit_files": all_events_accounted,
        "raw_to_original_clds_interaction_mapping_exact": clds_mapping_exact,
        "raw_to_original_clds_trust_mapping_exact": clds_trust_exact,
    }

    split_rows = {"train": train_rows, "validation": validation_rows, "test": test_rows}
    split_ranges = {
        name: {"rows": len(rows), "min_timestamp": min((r["timestamp"] for r in rows), default=None),
               "max_timestamp": max((r["timestamp"] for r in rows), default=None),
               "min_utc": utc_date(min(r["timestamp"] for r in rows)) if rows else None,
               "max_utc": utc_date(max(r["timestamp"] for r in rows)) if rows else None,
               "timestamp_quantiles": quantiles([r["timestamp"] for r in rows]),
               "user_history_events": history_stats(rows, "user"),
               "user_history_unique_items": unique_item_history_stats(rows),
               "item_history_events": history_stats(rows, "item"),
               "distinct_user_item_pairs": len({(r["user"], r["item"]) for r in rows})}
        for name, rows in split_rows.items()
    }
    boundary = {
        "protocol": f"global chronological {args.train_fraction:.0%}/{args.validation_fraction:.0%}/{test_fraction:.0%} by event count; equal timestamps stay together",
        "raw_event_count": len(records), "train_event_count": len(train_raw),
        "validation_event_count": len(validation_raw), "test_event_count": len(test_raw),
        "train_last_timestamp": train_cut_time, "train_last_timestamp_utc": utc_date(train_cut_time),
        "validation_last_timestamp": validation_cut_time, "validation_last_timestamp_utc": utc_date(validation_cut_time),
        "validation_first_timestamp": min(r["timestamp"] for r in validation_raw),
        "test_first_timestamp": min(r["timestamp"] for r in test_raw),
        "unique_timestamp_count": len(unique_timestamps),
        "tie_policy": f"No timestamp value is divided across splits; choose group boundaries minimizing total absolute deviation from {args.train_fraction:.0%} and {args.train_fraction + args.validation_fraction:.0%} cumulative event targets.",
    }
    write_json(args.output / "split_boundaries.json", boundary)
    write_json(args.output / "configuration.json", {
        "ratings_source": str(args.ratings.resolve()), "ratings_sha256": file_sha256(args.ratings), "ratings_variable": "rating",
        "ratings_schema": RAW_COLUMNS, "timestamp_units": "Unix seconds (UTC)",
        "trust_source": str(args.trust.resolve()), "trust_sha256": file_sha256(args.trust), "trust_variable": "trust",
        "runtime": {"python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__, "scipy": scipy.__version__},
        "target_split_fractions": {"train": args.train_fraction, "validation": args.validation_fraction, "test": test_fraction},
        "trust_schema": ["source_user_id", "trusted_user_id"],
        "trust_policy": "static side information; repository trust.mat has no timestamps",
        "split_policy": boundary["protocol"], "mapping_policy": "sorted raw IDs observed in training only; dense zero-based IDs",
        "heldout_repeat_policy": "only first occurrence of a pair not seen in earlier splits is a model target; all later occurrences are retained in audit/repeat CSVs",
        "heldout_unseen_policy": "events with a user or item absent from training mappings are retained in audit/unseen CSVs, not mapped into model splits",
        "rating_semantics": "CLDS constructs an interaction row as one for every processed pair and ignores rating values; raw rating=0 records are therefore included in the implicit graph. Repeated CSR coordinates sum to multiplicity rather than being explicitly binarized.",
    })

    original_stats = {
        "raw_interactions": len(records), "raw_users": len(raw_user_ids), "raw_items": len(raw_item_ids),
        "raw_item_id_min_max": [int(ratings[:, 1].min()), int(ratings[:, 1].max())],
        "raw_repeated_pair_groups": repeated_pair_groups, "raw_duplicate_pair_excess_events": duplicate_events,
        "raw_rating_distribution": raw_rating_distribution,
        "zero_rating_only_user_item_pairs": int(zero_rating_only_pairs),
        "zero_rating_pairs_mixed_with_other_ratings": int(mixed_zero_rating_pairs),
        "raw_invalid_timestamps": int((~np.isfinite(timestamps)).sum() + (timestamps <= 0).sum()),
        "raw_timestamp_quantiles": quantiles(timestamps.tolist()),
        "raw_unique_timestamp_values": len(np.unique(timestamps)),
        "raw_timestamps_shared_by_multiple_events_excess": len(timestamps) - len(np.unique(timestamps)),
        "raw_trust_edges": len(trust), "raw_trust_unique_endpoints": len(set(trust.astype(int).ravel())),
        "raw_trust_users_covered_by_ratings": len(set(trust.astype(int).ravel()) & raw_user_ids),
        "clds_processed_interactions": sum(clds_pairs.values()),
        "clds_train_rows": sum(1 for _ in csv.DictReader((args.preprocessed / "train_set.txt").open(encoding="utf-8-sig"))),
        "clds_test_rows": sum(1 for _ in csv.DictReader((args.preprocessed / "test_set.txt").open(encoding="utf-8-sig"))),
        "clds_processed_trust_edges": sum(processed_trust.values()),
        "clds_processed_train_test_cross_split_user_item_pairs": len(
            set((int(r["user"]), int(r["item"])) for r in csv.DictReader((args.preprocessed / "train_set.txt").open(encoding="utf-8-sig"))) &
            set((int(r["user"]), int(r["item"])) for r in csv.DictReader((args.preprocessed / "test_set.txt").open(encoding="utf-8-sig")))
        ),
        "raw_mapping_to_clds_exact": clds_mapping_exact, "trust_mapping_to_clds_exact": clds_trust_exact,
        "trust_edges_in_temporal_trust_file": trust_edges_kept, "trust_edges_unmapped_by_training_users": trust_edges_unmapped,
    }
    unseen_stats = {
        split: {
            "events": len(rows), "unique_unseen_users": len({r["user_id"] for r in rows if r["user_id"] not in user_map}),
            "unique_unseen_items": len({r["item_id"] for r in rows if r["item_id"] not in item_map}),
        } for split, rows in (("validation", validation_unseen), ("test", test_unseen))
    }
    repeat_stats = {"validation_events": len(validation_repeats), "test_events": len(test_repeats),
                    "validation_reasons": dict(Counter(r["reason"] for r in validation_repeats)),
                    "test_reasons": dict(Counter(r["reason"] for r in test_repeats))}
    report = {
        "source": "https://web3.cse.msu.edu/~tangjili/trust.html",
        "official_readme": "https://www.cse.msu.edu/~tangjili/datasetcode/README_rating_timestamp.txt",
        "official_timestamp_schema": "The provider README specifies seconds since 1970-01-01 00:00:00.",
        "raw_shape": list(ratings.shape), "raw_dtype": str(ratings.dtype), "trust_shape": list(trust.shape),
        "trust_dtype": str(trust.dtype), "overall": original_stats,
        "split_boundaries": boundary, "generated_model_splits": split_ranges,
        "unseen_heldout": unseen_stats, "repeat_events_excluded_from_evaluation": repeat_stats,
        "eligible_split_duplicate_event_rows": duplicate_counts, "eligible_split_pair_overlaps": pair_overlaps,
        "trust_graph_coverage": trust_coverage,
        "validation_checks": checks,
    }
    write_json(args.output / "validation_report.json", report)

    lines = [
        "# Ciao temporal dataset preparation", "",
        "## Sources and schema", "",
        f"- Ratings source: `{args.ratings}`; MATLAB variable `rating`, shape `{ratings.shape}`, dtype `{ratings.dtype}`.",
        "- Official provider schema: [user ID, product ID, category ID, rating, helpfulness, timestamp](https://www.cse.msu.edu/~tangjili/datasetcode/README_rating_timestamp.txt); timestamp is Unix seconds.",
        "- Provider data index: [Ciao dataset files](https://www.cse.msu.edu/~tangjili/datasetcode/).",
        f"- Raw trust source: `{args.trust}`; MATLAB variable `trust`, shape `{trust.shape}`, two ID columns and no timestamp column.",
        "- The selected repository trust file is therefore static side information. The provider also lists a separate timestamped trust variant; it was not used here.",
        "", "## Raw data audit", "",
        f"- Rows: {len(records):,}; users: {len(raw_user_ids):,}; items: {len(raw_item_ids):,} (raw item IDs range {int(ratings[:,1].min())}–{int(ratings[:,1].max())}, with gaps).",
        f"- Timestamp range: {utc_date(int(timestamps.min()))} to {utc_date(int(timestamps.max()))}; unique timestamp values: {len(np.unique(timestamps)):,}; rows beyond the first row at each shared timestamp: {original_stats['raw_timestamps_shared_by_multiple_events_excess']:,}; invalid/missing/nonpositive timestamps: {original_stats['raw_invalid_timestamps']:,}.",
        f"- Rating distribution: `{json.dumps(raw_rating_distribution, sort_keys=True)}`.",
        f"- Repeated user-item groups: {repeated_pair_groups:,}; excess repeated event rows: {duplicate_events:,}.",
        f"- Raw trust edges: {len(trust):,}; unique endpoints: {len(set(trust.astype(int).ravel())):,}.",
        "", "## Original CLDS preprocessing", "",
        "- The checked-in loader reads pre-split user/item files; no Ciao preprocessing script is present in the repository.",
        f"- CLDS builds its interaction matrix from ones and ignores raw rating values. The exact raw-to-processed pair multiset matches after user ID minus one and sorted-unique item remapping, so per-pair source multiplicities are preserved. This includes {zero_rating_only_pairs} zero-rating-only user-item pairs; {mixed_zero_rating_pairs} additional zero-rating pairs share user-item pairs with other rating values, so their individual rating provenance cannot be recovered after ratings were removed.",
        "- The CSR constructor sums duplicate coordinates, so the stored interaction matrix has multiplicity weights for repeated user-item events rather than explicit binarization.",
        f"- Processed interaction rows: {original_stats['clds_train_rows']:,} train + {original_stats['clds_test_rows']:,} test. Original train/test share {original_stats['clds_processed_train_test_cross_split_user_item_pairs']:,} user-item pairs; this new temporal split prevents held-out target overlap.",
        f"- Processed trust exactly matches raw trust with both endpoint IDs minus one: {clds_trust_exact}. Exact interaction mapping match: {clds_mapping_exact}.",
        "- The original split-generation algorithm cannot be reconstructed from the checked-in source; only its stored row counts and mapped contents can be audited.",
        "", "## Temporal protocol and generated splits", "",
        f"- {boundary['protocol']}; grouped timestamp boundaries minimize deviation from the requested cumulative event targets.",
        f"- Raw chronological event counts: train {len(train_raw):,} ({len(train_raw)/len(records):.2%}), validation {len(validation_raw):,} ({len(validation_raw)/len(records):.2%}), test {len(test_raw):,} ({len(test_raw)/len(records):.2%}).",
        f"- Train ends at {utc_date(train_cut_time)}; validation ends at {utc_date(validation_cut_time)}.",
    ]
    raw_q = original_stats["raw_timestamp_quantiles"]
    lines.append(f"- Raw timestamp quantiles (UTC): p01 {utc_date(raw_q['p01'])}; p25 {utc_date(raw_q['p25'])}; median {utc_date(raw_q['median'])}; p75 {utc_date(raw_q['p75'])}; p99 {utc_date(raw_q['p99'])}.")
    for name, values in split_ranges.items():
        q = values["timestamp_quantiles"]
        users = values["user_history_events"]
        unique_history = values["user_history_unique_items"]
        lines.append(f"- **{name}:** {values['rows']:,} eligible interactions; {values['min_utc']} to {values['max_utc']}; users {users['entities']:,}, items {values['item_history_events']['entities']:,}; user history events median/p95/max {users['event_median']}/{users['event_p95']:.1f}/{users['event_max']}.")
        lines.append(f"  - Distinct-item user history median/p95/max: {unique_history['median']}/{unique_history['p95']:.1f}/{unique_history['max']}.")
        lines.append(f"  - Timestamp quantiles (UTC): p01 {utc_date(q['p01'])}; p25 {utc_date(q['p25'])}; median {utc_date(q['median'])}; p75 {utc_date(q['p75'])}; p99 {utc_date(q['p99'])}.")
    lines.extend([
        f"- Unseen held-out events retained in audit files: validation {len(validation_unseen):,}/{len(validation_raw):,} ({len(validation_unseen)/len(validation_raw):.2%}; {unseen_stats['validation']['unique_unseen_users']:,} unseen users, {unseen_stats['validation']['unique_unseen_items']:,} unseen items); test {len(test_unseen):,}/{len(test_raw):,} ({len(test_unseen)/len(test_raw):.2%}; {unseen_stats['test']['unique_unseen_users']:,} unseen users, {unseen_stats['test']['unique_unseen_items']:,} unseen items).",
        f"- Warm-start main-split coverage: validation {len(validation_rows)/len(validation_raw):.2%}; test {len(test_rows)/len(test_raw):.2%} of chronological held-out events.",
        f"- Repeated held-out events excluded as targets but retained in audit files: validation {len(validation_repeats):,}, test {len(test_repeats):,}.",
        f"- Eligible-split duplicate event rows: {json.dumps(duplicate_counts)}; cross-split pair overlaps: {json.dumps(pair_overlaps)}.",
        f"- Trust graph coverage: {trust_coverage['endpoints_available_in_training_mapping']:,}/{trust_coverage['raw_unique_endpoints']:,} endpoints and {trust_edges_kept:,}/{len(trust):,} edges mapped to training IDs; unmapped edges are in the audit file.",
        "", "## Automated validation", "",
    ])
    lines.extend(f"- {'PASS' if ok else 'FAIL'} — {name.replace('_', ' ')}" for name, ok in checks.items())
    lines.extend([
        "", "## Output files", "",
        f"- `{args.output.resolve()}/train.csv`, `validation.csv`, `test.csv`: mapped user,item,timestamp records.",
        f"- `{args.output.resolve()}/trust.txt`: mapped static trust edges (`user,friend`).",
        f"- `{args.output.resolve()}/user_id_map.csv`, `item_id_map.csv`: training-only mappings.",
        f"- `{args.output.resolve()}/split_boundaries.json`, `configuration.json`, `validation_report.json`.",
        f"- `{args.output.resolve()}/audit/`: raw chronological splits, unseen held-out events, repeated held-out events, and unmapped trust edges; no raw events are silently discarded.",
        "", "## Limitations", "",
        "- The original provider URL did not respond to direct fetch in this session. Its official dataset-code index and timestamp README were accessible and confirm the six-column schema and Unix-second units.",
        "- Raw ratings with value zero are retained because CLDS's verifiable implicit-feedback pipeline ignores rating values and creates interactions from every row; whether zero specifically means a valid positive interaction is a dataset semantics question the CLDS source does not resolve.",
        "- No temporal graph weighting or model training was performed.", "",
    ])
    report_path = args.output / "preparation_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")

    failed = [name for name, ok in checks.items() if not ok]
    print(json.dumps({"output": str(args.output.resolve()), "report": str(report_path.resolve()),
                      "raw_rows": len(records), "eligible_rows": {k: len(v) for k, v in split_rows.items()},
                      "unseen": unseen_stats, "repeat_events": repeat_stats, "checks": checks}, indent=2))
    if failed:
        raise SystemExit("Validation failed: " + ", ".join(failed))


if __name__ == "__main__":
    main()
