"""Train CLDS with train-only sampling, validation selection, and full-state resume."""

import argparse
import csv
import json
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import Procedure
import utils
from dataloader import SocialGraphDataset
from model import CLDS

DEFAULTS = {
    "mode": "chrono",
    "epochs": 10000,
    "batch_size": 2048,
    "eval_batch_size": 100,
    "recdim": 64,
    "layers": 3,
    "lr": 0.001,
    "decay": 1e-4,
    "seed": 2020,
    "device": "auto",
    "eval_interval": 10,
    "checkpoint_interval": 10,
    "patience": 30,
    "stage2_start_epoch": 2000,
    "training_profile": "full",
    "min_finetune_epochs": 0,
    "interaction_weight_mode": "none",
    "interaction_half_life_days": None,
    "test_evaluation": True,
}


def validation_selection_score(validation):
    """Return the configured NDCG@10 selection score from validation only."""
    return validation["ndcg"][0] if validation["users"] else float("-inf")


def should_stop_for_patience(config, epoch, stale_evaluations, use_validation):
    finetune_epochs = epoch - config["stage2_start_epoch"] + 1
    return (
        use_validation and config["patience"] > 0
        and stale_evaluations >= config["patience"]
        and finetune_epochs >= config["min_finetune_epochs"]
    )


def rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    cuda_state = state.get("torch_cuda")
    if cuda_state is not None:
        if not torch.cuda.is_available() or len(cuda_state) != torch.cuda.device_count():
            raise RuntimeError("Checkpoint CUDA RNG state does not match available GPU devices")
        torch.cuda.set_rng_state_all(cuda_state)


def pretrain_validation(dataset, model, batch_size, epoch):
    # Stage one copies the social representation into user1 on every forward.
    state = rng_state()
    user1 = model.embedding_user1.weight.detach().clone()
    training = model.training
    try:
        return Procedure.evaluate(dataset, model, 'validation', batch_size=batch_size, epoch=epoch)
    finally:
        with torch.no_grad():
            model.embedding_user1.weight.copy_(user1)
        model.train(training)
        restore_rng_state(state)


def atomic_torch_save(payload, path):
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def write_validation_curve(log_path, curve_path):
    columns = ("precision", "recall", "ndcg")
    rows = {}
    if log_path.is_file():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            validation = record.get("validation")
            if validation:
                rows[int(record["epoch"])] = {
                    "epoch": int(record["epoch"]),
                    **{f"{metric}_at_{k}": validation[metric][index]
                       for metric in columns for index, k in enumerate((10, 20))},
                }
    fields = ["epoch"] + [f"{metric}_at_{k}" for metric in columns for k in (10, 20)]
    temporary = curve_path.with_name(curve_path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows[epoch] for epoch in sorted(rows))
    temporary.replace(curve_path)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--train", type=Path)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--test", type=Path)
    parser.add_argument("--trust", type=Path)
    parser.add_argument("--split-id")
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--stop-after-epoch", type=int, help="Save and pause after this epoch without evaluating test")
    parser.add_argument("--best-checkpoint", type=Path)
    parser.add_argument("--skip-test-evaluation", action="store_true")
    for key, typ in (("mode", str), ("epochs", int), ("batch-size", int),
                     ("eval-batch-size", int), ("recdim", int), ("layers", int),
                     ("lr", float), ("decay", float), ("seed", int), ("device", str),
                     ("eval-interval", int), ("checkpoint-interval", int),
                     ("patience", int), ("stage2-start-epoch", int),
                     ("training-profile", str), ("min-finetune-epochs", int),
                     ("interaction-weight-mode", str), ("interaction-half-life-days", str)):
        parser.add_argument("--" + key, dest=key.replace("-", "_"), type=typ)
    return parser


def main(argv=None):
    args = vars(build_parser().parse_args(argv))
    config_path = args.pop("config")
    config = {**DEFAULTS, **json.loads(config_path.read_text(encoding="utf-8"))}
    for key in DEFAULTS:
        if args.get(key) is not None:
            config[key] = args[key]
    if args["skip_test_evaluation"]:
        config["test_evaluation"] = False
    if not isinstance(config["test_evaluation"], bool):
        raise ValueError("test_evaluation must be true or false")
    label_mode = config.get('contrastive_label_mode', 'legacy')
    if label_mode == 'aligned' and (args['resume'] or args['best_checkpoint'] or config['test_evaluation']
                                    or config['mode'] != 'chrono'):
        raise ValueError('Aligned diagnostics require fresh chronological runs with test evaluation disabled')
    if config["mode"] not in ("original", "chrono"):
        raise ValueError("mode must be 'original' or 'chrono'")
    if any(config[key] <= 0 for key in ("epochs", "batch_size", "eval_batch_size", "recdim", "layers", "eval_interval", "checkpoint_interval")):
        raise ValueError("epoch, batch, dimension, layer, and interval settings must be positive")
    if config["training_profile"] not in ("full", "fast"):
        raise ValueError("training_profile must be 'full' or 'fast'")
    if config["stage2_start_epoch"] < 0 or config["patience"] < 0 or config["min_finetune_epochs"] < 0:
        raise ValueError("stage transition, patience, and minimum fine-tuning epochs must be nonnegative")
    if config["mode"] == "chrono" and config["min_finetune_epochs"] > (
            config["epochs"] - config["stage2_start_epoch"] + 1):
        raise ValueError("min_finetune_epochs exceeds the configured post-transition budget")

    device_name = config["device"]
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but PyTorch cannot access a CUDA device")
    device = torch.device(device_name)
    utils.set_seed(config["seed"])

    paths = {f"{key}_path": args.get(key) for key in ("train", "validation", "test", "trust")}
    dataset = SocialGraphDataset(
        args["data_dir"], **paths, split_id=args.get("split_id"),
        cache_root=args["cache_root"], device=device,
        interaction_weight_mode=config["interaction_weight_mode"],
        interaction_half_life_days=config.get("interaction_half_life_days"),
        interaction_half_lives=config.get("interaction_half_lives"),
        interaction_residual_alpha=config.get("interaction_residual_alpha"),
        social_weighting=config.get("social_weighting", "disabled"),
        social_beta=config.get("social_beta"),
        social_time_mode=config.get("social_time_mode", "none"),
        social_events_path=config.get("social_events_path"),
    )
    if config["mode"] == "chrono" and (not dataset.is_temporal or dataset.validation_set.empty):
        raise ValueError("Chronological runs require timestamped train data and an explicit validation split")
    use_validation = config["mode"] == "chrono"
    if use_validation and config["epochs"] < config["stage2_start_epoch"]:
        raise ValueError("Chronological runs must reach the second stage for validation selection")
    model_config = {"latent_dim_rec": config["recdim"], "layer": config["layers"],
                    "stage2_start_epoch": config["stage2_start_epoch"]}
    model_config['contrastive_label_mode'] = label_mode
    model = CLDS(model_config, dataset).to(device)
    optimizer = utils.BPRLoss(model, {"lr": config["lr"], "decay": config["decay"]})

    run_config = {
        **config, "resolved_device": str(device), "split_id": dataset.split_id,
        "graph_config": dataset.graph_config,
        "runtime": {"python": platform.python_version(), "torch": str(torch.__version__),
                    "torch_cuda": torch.version.cuda, "numpy": np.__version__,
                    "pandas": pd.__version__},
    }
    output = args["output_dir"] / dataset.name / dataset.split_id
    if label_mode == 'aligned':
        output = output / 'aligned'
    if config["training_profile"] == "fast":
        output = output / "fast"
    if dataset.interaction_weight_mode == "single_decay":
        half_life = dataset.interaction_half_life_days
        horizon = "inf" if np.isinf(half_life) else f"{half_life:g}d"
        output = output / f"single_decay_{horizon}"
    standard_stage2 = 200 if config["training_profile"] == "fast" else 2000
    if config["stage2_start_epoch"] != standard_stage2:
        output = output / f"stage2_start_{config['stage2_start_epoch']}"
    output.mkdir(parents=True, exist_ok=True)
    output_config = {**run_config, "paths": {"data_dir": str(args["data_dir"].resolve()),
                                             **{k: str(v.resolve()) if v else None for k, v in paths.items()},
                                             "cache_root": str(args["cache_root"].resolve())}}
    if not args["resume"] and any(output.iterdir()):
        raise FileExistsError(f"Run output already exists; choose a fresh output directory or resume: {output}")
    log_path, resume_path, best_path = (output / "training.jsonl",
                                         output / "last_checkpoint.pt",
                                         output / "best_validation.pt")

    start_epoch, best_epoch, best_ndcg, stale_evaluations = 0, None, float("-inf"), 0
    if args["resume"]:
        checkpoint = torch.load(args["resume"], map_location="cpu", weights_only=False)
        if checkpoint["split_id"] != dataset.split_id or checkpoint["config"] != run_config:
            raise ValueError("Resume checkpoint belongs to a different split or run configuration")
        model.load_state_dict(checkpoint["model"])
        optimizer.opt.load_state_dict(checkpoint["optimizer"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_epoch = checkpoint["best_epoch"]
        best_ndcg = float(checkpoint["best_ndcg_at_10"])
        stale_evaluations = int(checkpoint.get("stale_evaluations", 0))
        restore_rng_state(checkpoint["rng"])
        external_best = args["best_checkpoint"]
        if best_epoch is not None:
            source = external_best or best_path
            if not source.is_file():
                raise FileNotFoundError("Resume requires best_validation.pt from the same run; pass --best-checkpoint")
            best = torch.load(source, map_location="cpu", weights_only=False)
            if (best["config"] != run_config or best["epoch"] != best_epoch
                    or best["validation"]["ndcg"][0] != best_ndcg):
                raise ValueError("Best validation checkpoint does not match the resume checkpoint")
            if source.resolve() != best_path.resolve():
                atomic_torch_save(best, best_path)
            del best
        del checkpoint

    pause_epoch = args["stop_after_epoch"]
    if pause_epoch is not None and not start_epoch <= pause_epoch < config["epochs"]:
        raise ValueError("Pause epoch must fall within the remaining schedule before the final epoch")
    (output / "config.json").write_text(json.dumps(output_config, indent=2), encoding="utf-8")
    started = time.perf_counter()
    steps_per_epoch = int(np.ceil(dataset.trainDataSize / config["batch_size"]))
    last_completed = start_epoch - 1
    with log_path.open("a", encoding="utf-8") as log:
        for epoch in range(start_epoch, config["epochs"] + 1):
            epoch_start = time.perf_counter()
            loss = Procedure.BPR_train_original(dataset, model, optimizer, epoch,
                                                batch_size=config["batch_size"])
            last_completed = epoch
            record = {"type": "epoch", "epoch": epoch, "loss": loss,
                      "epoch_seconds": time.perf_counter() - epoch_start}
            if label_mode == 'aligned':
                record['components'] = optimizer.epoch_diagnostics()
                record['stage'] = 1 if epoch < config['stage2_start_epoch'] else 2
                if record['stage'] == 1 and (epoch % config['eval_interval'] == 0
                                             or epoch == config['stage2_start_epoch'] - 1):
                    record['pretrain_validation'] = pretrain_validation(
                        dataset, model, config['eval_batch_size'], epoch)
            validation_due = (
                use_validation and epoch >= config["stage2_start_epoch"]
                and ((epoch - config["stage2_start_epoch"]) % config["eval_interval"] == 0
                     or epoch == config["epochs"])
            )
            if validation_due:
                val = Procedure.evaluate(dataset, model, "validation",
                                         batch_size=config["eval_batch_size"], epoch=epoch)
                record["validation"] = val
                score = validation_selection_score(val)
                if score > best_ndcg:
                    best_ndcg, best_epoch, stale_evaluations = float(score), epoch, 0
                    atomic_torch_save({"model": model.state_dict(), "epoch": epoch,
                                       "validation": val, "config": run_config,
                                       "split_id": dataset.split_id}, best_path)
                else:
                    stale_evaluations += 1
            log.write(json.dumps(record) + "\n")
            log.flush()
            print(json.dumps(record))
            stop_for_patience = should_stop_for_patience(
                config, epoch, stale_evaluations, use_validation
            )
            if (epoch % config["checkpoint_interval"] == 0 or epoch == config["epochs"]
                    or stop_for_patience or epoch == pause_epoch or validation_due):
                checkpoint = {
                    "model": model.state_dict(), "optimizer": optimizer.opt.state_dict(),
                    "epoch": epoch, "best_epoch": best_epoch,
                    "best_ndcg_at_10": best_ndcg, "stale_evaluations": stale_evaluations,
                    "split_id": dataset.split_id, "config": run_config, "rng": rng_state(),
                }
                atomic_torch_save(checkpoint, resume_path)
            if stop_for_patience:
                break
            if epoch == pause_epoch:
                write_validation_curve(log_path, output / "validation_curve.csv")
                print(f"Paused at epoch {epoch}; resume from {resume_path}")
                return

    if last_completed < 0:
        raise RuntimeError("No training epoch was run; checkpoint is already beyond the configured epoch limit")
    write_validation_curve(log_path, output / "validation_curve.csv")
    selected_epoch = best_epoch if best_epoch is not None else last_completed
    selection = "validation_ndcg_at_10" if best_epoch is not None else "last_epoch_no_validation_selection"
    if best_epoch is not None:
        best = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(best["model"])
    test = None
    if config["test_evaluation"]:
        test = Procedure.evaluate(dataset, model, "test", batch_size=config["eval_batch_size"],
                                  epoch=selected_epoch)
    results = {
        "selection_rule": selection,
        "best_validation_epoch": best_epoch,
        "best_validation_ndcg_at_10": best_ndcg if best_epoch is not None else None,
        "test": test,
        "test_evaluation": "completed" if config["test_evaluation"] else "deferred",
        "selected_epoch": selected_epoch,
        "training_seconds_this_session": time.perf_counter() - started,
        "optimizer_steps_per_epoch": steps_per_epoch,
        "seed": config["seed"], "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
    }
    (output / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results))


if __name__ == "__main__":
    main()
