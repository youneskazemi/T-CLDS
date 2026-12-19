"""CLDS optimization and leakage-controlled ranking evaluation."""

import numpy as np
import torch

import utils


def BPR_train_original(dataset, recommend_model, loss_class, epoch, *, batch_size=2048):
    recommend_model.train()
    sampled, _ = utils.UniformSample_original(np.arange(dataset.n_users), dataset)
    if not len(sampled):
        raise ValueError("Training data has no user with both a positive and a negative candidate")
    np.random.shuffle(sampled)
    device = next(recommend_model.parameters()).device
    losses = []
    for batch in utils.minibatch(torch.as_tensor(sampled[:, 0], dtype=torch.long, device=device),
                                 torch.as_tensor(sampled[:, 1], dtype=torch.long, device=device),
                                 torch.as_tensor(sampled[:, 2], dtype=torch.long, device=device),
                                 batch_size=batch_size):
        losses.append(loss_class.stageOne(*batch, epoch))
    return float(np.mean(losses))


def evaluate(dataset, model, split="validation", *, batch_size=100, ks=(10, 20), epoch=2000):
    """Evaluate one split over training items, masking only train positives."""
    if split not in ("validation", "test"):
        raise ValueError("split must be 'validation' or 'test'")
    targets = dataset.validationDict if split == "validation" else dataset.testDict
    candidates = dataset.candidate_items
    candidate_set = set(candidates.tolist())
    all_items = len(candidates) == dataset.m_items
    max_k = max(ks)
    sums = {metric: np.zeros(len(ks), dtype=np.float64)
            for metric in ("precision", "recall", "ndcg")}
    evaluated_users = 0
    model.eval()
    with torch.no_grad():
        model.computer(epoch)
        users = sorted(targets)
        device = next(model.parameters()).device
        for start in range(0, len(users), batch_size):
            batch_users = users[start:start + batch_size]
            user_tensor = torch.as_tensor(batch_users, dtype=torch.long, device=device)
            ratings = model.getUsersRating(user_tensor).cpu().numpy()
            if not all_items:
                ratings = ratings[:, candidates]
            for row, user in enumerate(batch_users):
                positives = set(targets[user]) & candidate_set
                if not positives:
                    continue
                train_items = dataset.allPos[user]
                ratings[row, np.isin(candidates, train_items)] = -np.inf
                order = np.argsort(-ratings[row], kind="stable")[:min(max_k, len(candidates))]
                ranked = candidates[order]
                relevance = np.isin(ranked, list(positives)).astype(np.float64)
                evaluated_users += 1
                for idx, k in enumerate(ks):
                    top = relevance[:k]
                    hits = float(top.sum())
                    sums["precision"][idx] += hits / k
                    sums["recall"][idx] += hits / len(positives)
                    discounts = 1.0 / np.log2(np.arange(2, len(top) + 2))
                    dcg = float(np.sum(top * discounts))
                    ideal_len = min(k, len(positives))
                    idcg = float(np.sum(1.0 / np.log2(np.arange(2, ideal_len + 2))))
                    sums["ndcg"][idx] += dcg / idcg if idcg else 0.0
    if evaluated_users:
        for metric in sums:
            sums[metric] /= evaluated_users
    return {**{metric: values.tolist() for metric, values in sums.items()},
            "users": evaluated_users, "candidates": int(len(candidates)),
            "split": split}


def Test(dataset, Recmodel, epoch=None, cold=False, w=None):
    """Compatibility wrapper; test results are evaluated separately."""
    return evaluate(dataset, Recmodel, "test", epoch=2000 if epoch is None else epoch)
