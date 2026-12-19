"""CLDS data and graph loading, isolated from the reference repository."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from scipy.sparse import csr_matrix

PROJECT_ROOT = Path(__file__).resolve().parent
GRAPH_CONFIG = {
    "interaction": "original_degree_norm_with_factored_adj2_v5",
    "interaction_weighting": "train_timestamp_exp2_half_life_v1",
    "social1": "original_train_degree_norm_times_common_items_plus_identity_v1",
    "social2": "original_social_degree_symmetric_norm_v1",
}


def _normalize_half_life_days(value):
    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() in ("inf", "infinity"):
        return float("inf")
    try:
        days = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("interaction_half_life_days must be positive or 'inf'") from exc
    if np.isnan(days) or days <= 0:
        raise ValueError("interaction_half_life_days must be positive or 'inf'")
    return days


def _event_decay_weights(timestamps, half_life_days):
    timestamps = np.asarray(timestamps, dtype=np.float64)
    if timestamps.size == 0 or not np.isfinite(timestamps).all():
        raise ValueError("temporal weighting requires finite training timestamps")
    age_days = (timestamps.max() - timestamps) / 86400.0
    return np.exp2(-age_days / half_life_days)


def _event_multi_scale_weights(timestamps, half_lives, alpha=1.0):
    half_lives = tuple(float(h) for h in half_lives)
    if not half_lives or any(h <= 0 or not np.isfinite(h) for h in half_lives):
        raise ValueError("multi-scale half-lives must be finite and positive")
    weights = sum(_event_decay_weights(timestamps, h) for h in half_lives) / len(half_lives)
    return (1.0 - float(alpha)) + float(alpha) * weights


def _read_split(path: Path | None, name: str) -> pd.DataFrame:
    if path is None:
        return pd.DataFrame(columns=["user", "item"])
    frame = pd.read_csv(path)
    if not {"user", "item"}.issubset(frame.columns):
        raise ValueError(f"{name} split {path} must have user,item columns")
    frame["user"] = pd.to_numeric(frame["user"], errors="raise").astype(np.int64)
    frame["item"] = pd.to_numeric(frame["item"], errors="raise").astype(np.int64)
    if (frame[["user", "item"]] < 0).any().any():
        raise ValueError(f"{name} split contains negative IDs")
    if "timestamp" in frame.columns:
        frame["timestamp"] = pd.to_numeric(frame["timestamp"], errors="raise")
    return frame


def _sparse_tensor(matrix: sp.spmatrix) -> torch.Tensor:
    csr = matrix.tocsr().astype(np.float32, copy=False)
    csr.sort_indices()
    return torch.sparse_csr_tensor(torch.from_numpy(csr.indptr), torch.from_numpy(csr.indices),
                                   torch.from_numpy(csr.data), size=csr.shape)


def _inverse_sqrt(degree: np.ndarray) -> np.ndarray:
    return np.divide(1, np.sqrt(degree), out=np.zeros_like(degree), where=degree > 0)


def _interaction_degrees(adjacency):
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    return _inverse_sqrt(degree), _inverse_sqrt(adjacency @ degree)


def _save_sparse_cache(path: Path, matrix: sp.spmatrix) -> None:
    temporary = path.with_name(path.stem + ".tmp.npz")
    sp.save_npz(temporary, matrix, compressed=False)
    temporary.replace(path)


def _original_common_count_sparse(R: sp.csr_matrix, user: int, friend: int) -> int:
    """Count coordinates where the original dense row sum is exactly two."""
    combined = R.getrow(user) + R.getrow(friend)
    return int(np.count_nonzero(combined.data == 2))


def assert_sparse_similarity_equivalence() -> None:
    """Check the sparse social weighting against the original dense expression."""
    R = csr_matrix(np.asarray([[1, 0, 2, 0], [1, 1, 0, 0],
                               [0, 1, 0, 2]], dtype=np.float32))
    dense = np.asarray(R.todense())
    for user, friend in ((0, 1), (0, 2), (1, 2)):
        expected = int(np.count_nonzero(dense[user] + dense[friend] == 2))
        assert _original_common_count_sparse(R, user, friend) == expected


def assert_sparse_graph_construction_equivalence() -> None:
    """Check sparse block adjacency construction against the original dense blocks."""
    R = csr_matrix(np.asarray([[1, 0, 2], [0, 1, 1]], dtype=np.float32))
    n_users, n_items = R.shape
    dense_R = R.toarray()
    dense_adj = np.block([[np.zeros((n_users, n_users)), dense_R],
                          [dense_R.T, np.zeros((n_items, n_items))]])
    dense_adj2 = np.block([[dense_R @ dense_R.T, np.zeros((n_users, n_items))],
                           [np.zeros((n_items, n_users)), dense_R.T @ dense_R]])
    sparse_adj = sp.bmat([[None, R], [R.T, None]], format="csr", dtype=np.float32)
    assert np.array_equal(sparse_adj.toarray(), dense_adj)
    d1 = np.power(dense_adj.sum(axis=1), -0.5)
    d2 = np.power(dense_adj2.sum(axis=1), -0.5)
    dense_norm1 = d1[:, None] * dense_adj * d1[None, :]
    dense_norm2 = d1[:, None] * dense_adj2 * d2[None, :]
    sparse_d1, sparse_d2 = _interaction_degrees(sparse_adj)
    basis = np.eye(n_users + n_items)
    factored_norm1 = sparse_d1[:, None] * (sparse_adj @ (sparse_d1[:, None] * basis))
    factored_norm2 = sparse_d1[:, None] * (sparse_adj @ (sparse_adj @ (sparse_d2[:, None] * basis)))
    assert np.allclose(factored_norm1, dense_norm1)
    assert np.allclose(factored_norm2, dense_norm2)


SOCIAL_HALF_LIVES = (365, 730, 1460)
SOCIAL_ALPHA = 0.5
SOCIAL_BETA = {"disabled": 0.0, "pure": 1.0, "residual": 0.5}


def _temporal_similarity(users, items, timestamps, edges, n_users):
    """Max per coordinate, then a sparse dot only on each directed trust row."""
    weights = _event_multi_scale_weights(timestamps, SOCIAL_HALF_LIVES, SOCIAL_ALPHA)
    rows = [{} for _ in range(n_users)]
    for u, i, w in zip(users, items, weights):
        rows[u][i] = max(rows[u].get(i, 0.0), w)
    scores = np.zeros(len(edges), dtype=np.float64)
    for index, (u, v) in enumerate(zip(edges.user, edges.friend)):
        a, b = rows[u], rows[v]
        if len(a) > len(b):
            a, b = b, a
        if a:
            dot = sum(w * b.get(i, 0.0) for i, w in a.items())
            scores[index] = dot / np.sqrt(len(a) * len(b))
    return scores


def _social_time_weights(times, cutoff):
    # Anchor decay to training time even if the last social record is older.
    return _event_multi_scale_weights(np.append(times, cutoff), SOCIAL_HALF_LIVES, SOCIAL_ALPHA)[:-1]


class SocialGraphDataset:
    """Load original CLDS text splits or timestamped CSV splits explicitly."""

    def __init__(self, src="ciao", *, train_path=None, validation_path=None,
                 test_path=None, trust_path=None, split_id=None, cache_root=None,
                 device="cpu", interaction_weight_mode="none",
                 interaction_half_life_days=None, interaction_half_lives=None,
                 interaction_residual_alpha=None, social_weighting="disabled",
                 social_beta=None, social_time_mode="none", social_events_path=None):
        if social_weighting not in SOCIAL_BETA:
            raise ValueError("unsupported social_weighting")
        if social_time_mode not in ("none", "creation", "activity"):
            raise ValueError("unsupported social_time_mode")
        self.social_weighting = social_weighting
        self.social_time_mode = social_time_mode
        self.social_beta = SOCIAL_BETA[social_weighting] if social_beta is None else float(social_beta)
        if not 0 <= self.social_beta <= 1 or (social_weighting == "disabled" and self.social_beta != 0):
            raise ValueError("social_beta must be in [0,1] and zero when disabled")
        self._social_scores = None
        self._social_multiplier = None
        if interaction_weight_mode not in ("none", "single_decay", "multi_scale", "multi_scale_residual"):
            raise ValueError("unsupported interaction_weight_mode")
        if interaction_weight_mode in ("multi_scale", "multi_scale_residual"):
            half_lives = tuple(float(h) for h in (interaction_half_lives or (365, 730, 1460)))
            alpha = 1.0 if interaction_weight_mode == "multi_scale" else float(interaction_residual_alpha)
            if not 0 <= alpha <= 1:
                raise ValueError("interaction_residual_alpha must be in [0,1]")
            if not half_lives or any(h <= 0 or not np.isfinite(h) for h in half_lives):
                raise ValueError("interaction_half_lives must be positive finite values")
        else:
            half_lives, alpha = None, None
        half_life = _normalize_half_life_days(interaction_half_life_days)
        if interaction_weight_mode == "none" and half_life is not None:
            raise ValueError("interaction_half_life_days must be omitted when mode is 'none'")
        if interaction_weight_mode == "single_decay" and half_life is None:
            raise ValueError("single_decay requires interaction_half_life_days")
        self.interaction_weight_mode = interaction_weight_mode
        self.interaction_half_life_days = half_life
        self.interaction_half_lives = half_lives
        self.interaction_residual_alpha = alpha
        self.graph_config = {
            **GRAPH_CONFIG,
            "interaction_weight_mode": interaction_weight_mode,
            "interaction_half_life_days": "inf" if half_life is not None and np.isinf(half_life) else half_life,
            "interaction_half_lives": half_lives,
            "interaction_residual_alpha": alpha,
        }
        source = Path(src)
        if source.is_dir():
            base = source
            default_train = base / "train.csv"
            if not default_train.exists():
                default_train = base / "train_set.txt"
            default_validation = base / "validation.csv"
            default_test = base / "test.csv"
            if not default_test.exists():
                default_test = base / "test_set.txt"
            default_trust = base / "trust.txt"
            self.name = base.name
        else:
            base = PROJECT_ROOT / "data" / "preprocessed" / str(src)
            default_train, default_validation = base / "train_set.txt", base / "validation_set.txt"
            default_test, default_trust = base / "test_set.txt", base / "trust.txt"
            self.name = str(src)
        self.train_path = Path(train_path) if train_path else default_train
        self.validation_path = Path(validation_path) if validation_path else (default_validation if default_validation.exists() else None)
        self.test_path = Path(test_path) if test_path else default_test
        self.trust_path = Path(trust_path) if trust_path else default_trust
        for label, path in (("train", self.train_path), ("test", self.test_path)):
            if not path.is_file():
                raise FileNotFoundError(f"Missing {label} split: {path}")
        self.train_set = _read_split(self.train_path, "train")
        self.validation_set = _read_split(self.validation_path, "validation")
        self.test_set = _read_split(self.test_path, "test")
        if self.train_set.empty:
            raise ValueError("Training split must contain at least one interaction")
        self.timestamps = {"train": self.train_set.get("timestamp"),
                           "validation": self.validation_set.get("timestamp"),
                           "test": self.test_set.get("timestamp")}

        all_splits = pd.concat([self.train_set, self.validation_set, self.test_set], ignore_index=True)
        self.is_temporal = "timestamp" in self.train_set.columns
        if interaction_weight_mode in ("single_decay", "multi_scale", "multi_scale_residual") and not self.is_temporal:
            raise ValueError("temporal weighting requires timestamped training data")
        if interaction_weight_mode in ("single_decay", "multi_scale", "multi_scale_residual") and not np.isfinite(
                self.train_set.timestamp.to_numpy(dtype=np.float64)).all():
            raise ValueError("Training timestamps must be finite")
        dimension_rows = self.train_set if self.is_temporal else all_splits
        self.n_user = int(dimension_rows.user.max()) + 1
        self.m_item = int(dimension_rows.item.max()) + 1
        if self.is_temporal:
            for name, frame in (("validation", self.validation_set), ("test", self.test_set)):
                if not frame.empty and ((frame.user >= self.n_user).any() or (frame.item >= self.m_item).any()):
                    raise ValueError(f"{name} contains cold-start IDs outside the training-only mapping")
        self.n_users, self.m_items = self.n_user, self.m_item
        self.trainUser = self.train_set.user.to_numpy()
        self.trainUniqueUser = np.unique(self.trainUser)
        self.trainItem = self.train_set.item.to_numpy()
        self._trainDataSize = len(self.train_set)
        self._testDataSize = len(self.test_set)
        self.UserItemNet = csr_matrix((np.ones(self._trainDataSize, dtype=np.float32),
                                       (self.trainUser, self.trainItem)),
                                      shape=(self.n_user, self.m_item))
        self._allPos = self.getUserPosItems(np.arange(self.n_user))
        self.trainDict = self._dict(self.train_set)
        self.validationDict = self._dict(self.validation_set)
        self.testDict = self._dict(self.test_set)
        self.training_items = np.unique(self.trainItem)
        # Temporal mappings are train-only; original CLDS uses the full item catalog.
        self.candidate_items = self.training_items if self.is_temporal else np.arange(self.m_items)
        self.sampling_items = self.candidate_items
        if self.trust_path.is_file():
            self.friendNet = pd.read_csv(self.trust_path)
            if not {"user", "friend"}.issubset(self.friendNet.columns):
                raise ValueError(f"Trust file {self.trust_path} must have user,friend columns")
            self.friendNet = self.friendNet[(self.friendNet.user >= 0) & (self.friendNet.friend >= 0) &
                                            (self.friendNet.user < self.n_user) & (self.friendNet.friend < self.n_user)]
        else:
            self.friendNet = pd.DataFrame(columns=["user", "friend"])
        self._prepare_social_time(social_events_path)
        self.socialNet = csr_matrix((np.ones(len(self.friendNet), dtype=np.float32),
                                     (self.friendNet.user.astype(int), self.friendNet.friend.astype(int))),
                                    shape=(self.n_user, self.n_user))
        self.device = torch.device(device)
        self.interactionGraph = self.interactionGraph2 = None
        self.socialGraph1 = self.socialGraph2 = None
        self.cache_root = Path(cache_root) if cache_root else PROJECT_ROOT / "cache"
        fingerprint = self._split_fingerprint()
        self.split_id = f"{split_id}-{fingerprint}" if split_id else fingerprint

    def _prepare_social_time(self, events_path):
        """Filter topology before computing degrees. Times are Unix seconds."""
        edges = self.friendNet
        has_creation = "created_at" in edges and edges.created_at.notna().any()
        cutoff = None
        if self.social_beta or has_creation or (self.social_time_mode == "activity" and events_path):
            if not self.is_temporal or not np.isfinite(self.train_set.timestamp).all():
                raise ValueError("social weighting requires finite training timestamps")
            cutoff = float(self.train_set.timestamp.max())
        if has_creation:
            created = pd.to_numeric(edges.created_at, errors="raise")
            if not np.isfinite(created.dropna()).all():
                raise ValueError("created_at must be finite when supplied")
            edges = edges[created.isna() | (created <= cutoff)]
        self.friendNet = edges.reset_index(drop=True)
        self.social_time_factors = np.ones(len(edges), dtype=np.float64)
        if self.social_time_mode == "creation" and has_creation:
            known = self.friendNet.created_at.notna().to_numpy()
            dates = self.friendNet.created_at.to_numpy(dtype=np.float64)[known]
            self.social_time_factors[known] = _social_time_weights(dates, cutoff)
        elif self.social_time_mode == "activity" and events_path:
            events = pd.read_csv(events_path, usecols=["user", "friend", "timestamp"])
            if not np.isfinite(events.timestamp.dropna()).all():
                raise ValueError("activity timestamps must be finite when supplied")
            events = events[events.timestamp <= cutoff].copy()
            events["weight"] = _social_time_weights(events.timestamp.to_numpy(), cutoff)
            means = events.groupby(["user", "friend"]).weight.mean()
            keys = pd.MultiIndex.from_frame(edges[["user", "friend"]])
            self.social_time_factors = means.reindex(keys, fill_value=1.0).to_numpy()
        if self.social_weighting != "disabled" or self.social_time_mode != "none" or has_creation:
            self.graph_config["temporal_social"] = {
                "version": "max_mr_binary_count_post_base_v1", "mode": self.social_weighting,
                "beta": self.social_beta, "time_mode": self.social_time_mode,
                "cutoff": cutoff, "half_lives": SOCIAL_HALF_LIVES, "alpha": SOCIAL_ALPHA,
                "time_factors": hashlib.sha256(self.social_time_factors.tobytes()).hexdigest(),
            }

    def social_scores(self):
        """Return similarity and total multiplier aligned to eligible friendNet rows."""
        if self._social_scores is None:
            similarity = _temporal_similarity(self.trainUser, self.trainItem, self.timestamps["train"],
                                               self.friendNet, self.n_user)
            q = (1 - self.social_beta) + self.social_beta * similarity
            self._social_scores = similarity, q * self.social_time_factors
        return self._social_scores

    def _weight_social(self, base):
        if self.social_beta == 0 and np.all(self.social_time_factors == 1):
            return base
        if self._social_multiplier is None:
            # Repeated trust records already contribute to the source matrices.
            # Apply their shared multiplier only once per matrix coordinate.
            edges = self.friendNet
            unique = ~edges.duplicated(["user", "friend"])
            values = self.social_scores()[1][unique]
            self._social_multiplier = csr_matrix((values, (edges.user[unique], edges.friend[unique])),
                                                 shape=base.shape)
        weighted = base.multiply(self._social_multiplier).tocsr()
        weighted.eliminate_zeros()
        return weighted

    @staticmethod
    def _dict(frame):
        out = {}
        for row in frame.itertuples(index=False):
            out.setdefault(int(row.user), []).append(int(row.item))
        return out

    def _split_fingerprint(self):
        h = hashlib.sha256()
        for label, path in (("train", self.train_path), ("validation", self.validation_path),
                            ("test", self.test_path), ("trust", self.trust_path)):
            h.update(label.encode())
            if path and path.is_file():
                h.update(path.read_bytes())
            else:
                h.update(b"<missing>")
        return h.hexdigest()[:16]

    def _cache_dir(self):
        config = json.dumps(self.graph_config, sort_keys=True)
        config_hash = hashlib.sha256(config.encode()).hexdigest()
        if "temporal_social" not in self.graph_config:
            config_hash = config_hash[:12]  # Preserve Phase 4 cache paths.
        path = self.cache_root / self.name / self.split_id / config_hash
        path.mkdir(parents=True, exist_ok=True)
        return path

    def getUserPosItems(self, users):
        return [self.UserItemNet[int(user)].indices for user in users]

    @property
    def allPos(self):
        return self._allPos

    @property
    def trainDataSize(self):
        return self._trainDataSize

    def _interaction_user_item_matrix(self):
        if self.interaction_weight_mode == "none":
            return self.UserItemNet
        timestamps = self.train_set.timestamp.to_numpy(dtype=np.float64)
        if self.interaction_weight_mode == "single_decay":
            weights = _event_decay_weights(timestamps, self.interaction_half_life_days)
        else:
            weights = _event_multi_scale_weights(
                timestamps, self.interaction_half_lives, self.interaction_residual_alpha)

        matrix = csr_matrix(
            (weights.astype(np.float32), (self.trainUser, self.trainItem)),
            shape=(self.n_user, self.m_item), dtype=np.float32,
        )
        matrix.sum_duplicates()
        matrix.sort_indices()
        return matrix

    def _load_or_build_interaction_graphs(self):
        cache = self._cache_dir()
        path = cache / "interaction.npz"
        if path.is_file():
            try:
                return sp.load_npz(path)
            except (OSError, ValueError, EOFError, zipfile.BadZipFile):
                pass

        R = self._interaction_user_item_matrix()
        adj = sp.bmat([[None, R], [R.T, None]], format="csr", dtype=np.float32)
        _save_sparse_cache(path, adj)
        return adj

    def getInteractionGraph(self):
        if self.interactionGraph is None:
            adj = self._load_or_build_interaction_graphs()
            d1, d2 = _interaction_degrees(adj)
            graph = _sparse_tensor(adj).to(self.device)
            left = torch.from_numpy(d1).to(self.device).unsqueeze(1)
            right = torch.from_numpy(d2).to(self.device).unsqueeze(1)
            self.interactionGraph = (graph, left, left, 1)
            self.interactionGraph2 = (graph, left, right, 2)
        return self.interactionGraph, self.interactionGraph2

    def getSocialGraph1(self):
        if self.socialGraph1 is None:
            cache = self._cache_dir() / "social1.npz"
            if cache.is_file():
                norm_adj = sp.load_npz(cache)
            else:
                R = self.UserItemNet.tocsr()
                rowsum = np.asarray(R.sum(axis=1)).ravel()
                d_inv = np.power(rowsum, -0.5)
                d_inv[np.isinf(d_inv)] = 0.
                norm_adj = sp.diags(d_inv) @ self.socialNet @ sp.diags(d_inv)
                values = [_original_common_count_sparse(R, int(i), int(j))
                          for i, j in zip(self.friendNet.user, self.friendNet.friend)]
                sim_net = csr_matrix((np.asarray(values, dtype=np.float32),
                                      (self.friendNet.user.astype(int), self.friendNet.friend.astype(int))),
                                     shape=(self.n_user, self.n_user))
                norm_adj = (self._weight_social(norm_adj.multiply(sim_net)) + sp.eye(self.n_user)).tocsr()
                sp.save_npz(cache, norm_adj)
            self.socialGraph1 = _sparse_tensor(norm_adj).to(self.device)
        return self.socialGraph1

    def getSocialGraph2(self):
        if self.socialGraph2 is None:
            cache = self._cache_dir() / "social2.npz"
            if cache.is_file():
                norm_adj = sp.load_npz(cache)
            else:
                degree = np.asarray(self.socialNet.sum(axis=1)).ravel()
                d_inv = np.power(degree, -0.5)
                d_inv[np.isinf(d_inv)] = 0.
                d_mat = sp.diags(d_inv)
                norm_adj = self._weight_social((d_mat @ self.socialNet @ d_mat).tocsr())
                sp.save_npz(cache, norm_adj)
            self.socialGraph2 = _sparse_tensor(norm_adj).to(self.device)
        return self.socialGraph2

    def getDenseSocialGraph(self):
        return self.getSocialGraph1().to_dense(), self.getSocialGraph2().to_dense()


class GraphDataset(SocialGraphDataset):
    pass


class PairDataset(SocialGraphDataset):
    pass
