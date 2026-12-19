"""Short diagnostic for sparse graphs, BPR, both CLDS branches, and evaluation."""

import argparse
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import pandas as pd
import scipy
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import Procedure
import utils
from dataloader import (SocialGraphDataset, assert_sparse_graph_construction_equivalence,
                        assert_sparse_similarity_equivalence)
from model import CLDS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--train", type=Path)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--test", type=Path)
    parser.add_argument("--trust", type=Path)
    parser.add_argument("--split-id")
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--recdim", type=int, default=64)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--batch-size-override", type=int)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=2020)
    parser.add_argument("--stage2-start-epoch", type=int, default=2000)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8")) if args.config else {}
    for key in ("recdim", "layers", "batch_size", "eval_batch_size", "lr", "decay",
                "seed", "stage2_start_epoch"):
        setattr(args, key, config.get(key, getattr(args, key)))
    if args.batch_size_override is not None:
        args.batch_size = args.batch_size_override
    weight_mode = config.get("interaction_weight_mode", "none")
    half_life = config.get("interaction_half_life_days")
    evaluate_test = config.get("test_evaluation", True)
    if not isinstance(evaluate_test, bool):
        raise ValueError("test_evaluation must be true or false")

    utils.set_seed(args.seed)
    assert_sparse_similarity_equivalence()
    assert_sparse_graph_construction_equivalence()
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but PyTorch cannot access a CUDA device")
    device = torch.device(device_name)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    dataset = SocialGraphDataset(args.data_dir, train_path=args.train,
                                 validation_path=args.validation, test_path=args.test,
                                 trust_path=args.trust, split_id=args.split_id,
                                 cache_root=args.cache_root, device=device,
                                 interaction_weight_mode=weight_mode,
                                 interaction_half_life_days=half_life,
                                 interaction_half_lives=config.get('interaction_half_lives'),
                                 interaction_residual_alpha=config.get('interaction_residual_alpha'),
                                 social_weighting=config.get('social_weighting', 'disabled'),
                                 social_beta=config.get('social_beta'),
                                 social_time_mode=config.get('social_time_mode', 'none'),
                                 social_events_path=config.get('social_events_path'))
    graph_start = time.perf_counter()
    first, second = dataset.getInteractionGraph()
    graphs = (first[0], dataset.getSocialGraph1(), dataset.getSocialGraph2())
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    graph_seconds = time.perf_counter() - graph_start
    for graph in graphs:
        assert graph.layout == torch.sparse_csr and torch.isfinite(graph.values()).all()
    for scale in (first[1], second[2]):
        assert torch.isfinite(scale).all()

    model_config = {"latent_dim_rec": args.recdim, "layer": args.layers,
                    "lr": args.lr, "decay": args.decay,
                    "stage2_start_epoch": args.stage2_start_epoch}
    model_config['contrastive_label_mode'] = config.get('contrastive_label_mode', 'legacy')
    if model_config['contrastive_label_mode'] == 'aligned' and evaluate_test:
        raise ValueError('Aligned diagnostics require test evaluation disabled')
    model = CLDS(model_config, dataset).to(device)
    propagation_totals = {"first_order_seconds": 0.0, "higher_order_seconds": 0.0,
                          "first_order_calls": 0, "higher_order_calls": 0}
    original_propagate = model._propagate_interaction

    def timed_propagate(graph, embeddings):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        output = original_propagate(graph, embeddings)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
        key = "first_order" if graph[3] == 1 else "higher_order"
        propagation_totals[f"{key}_seconds"] += elapsed
        propagation_totals[f"{key}_calls"] += 1
        return output

    model._propagate_interaction = timed_propagate
    sample_start = time.perf_counter()
    sampled, _ = utils.UniformSample_original(np.arange(dataset.n_users), dataset)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    sample_seconds = time.perf_counter() - sample_start
    assert len(sampled), "No valid train-only BPR triples could be sampled"

    training_items = set(dataset.training_items.tolist())
    for user, positive, negative in sampled[:min(len(sampled), args.batch_size)]:
        train_positive = set(dataset.allPos[int(user)].tolist())
        assert int(positive) in train_positive
        assert int(negative) not in train_positive
        if dataset.is_temporal:
            assert int(negative) in training_items

    diagnostics = []
    optimizer = utils.BPRLoss(model, model_config).opt
    model.train()
    for epoch in (0, args.stage2_start_epoch):
        for step, batch_rows in enumerate((sampled[:args.batch_size], sampled[-args.batch_size:])):
            users, positives, negatives = torch.as_tensor(batch_rows.T, dtype=torch.long, device=device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            started = time.perf_counter()
            propagation_before = dict(propagation_totals)
            optimizer.zero_grad(set_to_none=True)
            bpr, reg, attr, contrastive, tag = model.bpr_loss(users, positives, negatives, epoch)
            total = bpr + model_config["decay"] * reg + 9 * attr + (contrastive if tag else 0)
            total.backward()
            optimizer.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - started
            assert tag == (0 if epoch < args.stage2_start_epoch else 1)
            assert all(torch.isfinite(term).all() for term in (bpr, reg, attr, total))
            if tag:
                assert torch.isfinite(contrastive).all() and contrastive.detach().item() > 0
            gradients = [p.grad for p in model.parameters() if p.grad is not None]
            assert gradients and all(torch.isfinite(grad).all() for grad in gradients)
            diagnostics.append({"epoch_branch": epoch, "step": step, "bpr_loss": float(bpr.detach()),
                                "total_loss": float(total.detach()), "contrastive_active": bool(tag),
                                "step_seconds": elapsed, "finite_gradient_tensors": len(gradients),
                                "interaction_propagation_forward_seconds": (
                                    propagation_totals["first_order_seconds"]
                                    + propagation_totals["higher_order_seconds"]
                                    - propagation_before["first_order_seconds"]
                                    - propagation_before["higher_order_seconds"]
                                )})
            del total, bpr, reg, attr, contrastive, gradients
    optimizer.zero_grad(set_to_none=True)
    graph_propagation_training = dict(propagation_totals)

    eval_seconds = {}
    validation = test = None
    if not dataset.validation_set.empty:
        started = time.perf_counter()
        validation = Procedure.evaluate(dataset, model, "validation", batch_size=args.eval_batch_size,
                                         epoch=args.stage2_start_epoch)
        if device.type == "cuda": torch.cuda.synchronize(device)
        eval_seconds["validation"] = time.perf_counter() - started
    test = None
    if evaluate_test:
        started = time.perf_counter()
        test = Procedure.evaluate(dataset, model, "test", batch_size=args.eval_batch_size,
                                  epoch=args.stage2_start_epoch)
        if device.type == "cuda": torch.cuda.synchronize(device)
        eval_seconds["test"] = time.perf_counter() - started

    steps_per_epoch = int(np.ceil(len(sampled) / args.batch_size))
    epoch_estimates = {
        f"stage_{row['epoch_branch']}": sample_seconds + steps_per_epoch * row["step_seconds"]
        for row in diagnostics if row["step"] == 1
    }
    epochs = config.get("epochs", 10000)
    eval_interval = config.get("eval_interval", 10)
    evaluation_count = 0
    if config.get("mode", "chrono") == "chrono" and epochs >= args.stage2_start_epoch:
        evaluation_count = (epochs - args.stage2_start_epoch) // eval_interval + 1
        if (epochs - args.stage2_start_epoch) % eval_interval:
            evaluation_count += 1
    estimated_hours = (
        args.stage2_start_epoch * epoch_estimates[f"stage_0"]
        + (epochs - args.stage2_start_epoch + 1) * epoch_estimates[f"stage_{args.stage2_start_epoch}"]
        + evaluation_count * eval_seconds.get("validation", 0)
        + eval_seconds.get("test", 0)
    ) / 3600
    graph_storage_bytes = sum(tensor.numel() * tensor.element_size()
                              for graph in graphs
                              for tensor in (graph.crow_indices(), graph.col_indices(), graph.values()))
    graph_storage_bytes += sum(scale.numel() * scale.element_size() for scale in (first[1], second[2]))
    memory = None
    if device.type == "cuda":
        free, total_memory = torch.cuda.mem_get_info(device)
        memory = {"name": torch.cuda.get_device_name(device), "free_bytes_after_smoke": free,
                  "total_bytes": total_memory, "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                  "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)}
    report = {
        "split_id": dataset.split_id,
        "seed": args.seed, "device": str(device), "users": dataset.n_users,
        "interaction_weight_mode": dataset.interaction_weight_mode,
        "interaction_half_life_days": dataset.graph_config["interaction_half_life_days"],
        "interaction_half_lives": dataset.graph_config["interaction_half_lives"],
        "interaction_residual_alpha": dataset.graph_config["interaction_residual_alpha"],
        "social_weighting": dataset.social_weighting,
        "social_beta": dataset.social_beta,
        "social_time_mode": dataset.social_time_mode,
        "contrastive_label_mode": model_config['contrastive_label_mode'],
        "test_evaluation": "completed" if evaluate_test else "deferred",
        "items": dataset.m_items, "train_interactions": dataset.trainDataSize,
        "training_candidate_items": len(dataset.training_items), "cache_dir": str(dataset._cache_dir()),
        "graph_build_or_load_seconds": graph_seconds, "graph_storage_bytes": graph_storage_bytes,
        "negative_sampling_seconds": sample_seconds, "steps_per_epoch": steps_per_epoch,
        "full_data_updates": diagnostics, "batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size,
        "graph_propagation_training": graph_propagation_training,
        "validation": validation, "test": test, "evaluation_seconds": eval_seconds,
        "estimated_epoch_seconds": epoch_estimates,
        "estimated_schedule_epochs": epochs + 1,
        "estimated_max_schedule_hours": estimated_hours, "cuda": memory,
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "pandas": pd.__version__, "scipy": scipy.__version__,
                        "torch": torch.__version__, "torch_cuda": torch.version.cuda},
        "note": "Extrapolates the second measured update per stage, train sampling, and evaluation at the configured batch sizes. This is a local planning estimate for the maximum schedule without early stopping.",
    }
    text = json.dumps(report, indent=2)
    print(text)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
