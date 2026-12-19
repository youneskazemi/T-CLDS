"""Evaluate a validation-selected checkpoint on test after tuning is complete."""

import argparse
import json
from pathlib import Path
import platform
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import Procedure
import utils
from dataloader import SocialGraphDataset
from model import CLDS
from train import DEFAULTS


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    config = {**DEFAULTS, **json.loads(args.config.read_text(encoding="utf-8"))}
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but PyTorch cannot access a CUDA device")
    device = torch.device(device_name)
    utils.set_seed(config["seed"])
    dataset = SocialGraphDataset(
        args.data_dir, cache_root=args.cache_root, device=device,
        interaction_weight_mode=config["interaction_weight_mode"],
        interaction_half_life_days=config["interaction_half_life_days"],
    )
    if not dataset.is_temporal or dataset.validation_set.empty:
        raise ValueError("Test-only evaluation requires the chronological validation-selected run")
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    run_config = checkpoint["config"]
    if checkpoint["split_id"] != dataset.split_id:
        raise ValueError("Checkpoint belongs to a different dataset split")
    if run_config["graph_config"] != dataset.graph_config:
        raise ValueError("Checkpoint interaction graph configuration does not match")
    for key in ("mode", "seed", "recdim", "layers", "stage2_start_epoch",
                "training_profile", "interaction_weight_mode", "interaction_half_life_days"):
        if run_config[key] != config[key]:
            raise ValueError(f"Checkpoint configuration mismatch for {key}")
    if checkpoint.get("validation") is None:
        raise ValueError("Checkpoint has no validation metrics and cannot be selected for test evaluation")

    model = CLDS({
        "latent_dim_rec": config["recdim"], "layer": config["layers"],
        "stage2_start_epoch": config["stage2_start_epoch"],
    }, dataset).to(device)
    model.load_state_dict(checkpoint["model"])
    metrics = Procedure.evaluate(
        dataset, model, "test", batch_size=config["eval_batch_size"],
        epoch=int(checkpoint["epoch"]),
    )
    result = {
        "selection_rule": "validation_ndcg_at_10",
        "selected_epoch": int(checkpoint["epoch"]),
        "validation_ndcg_at_10": float(checkpoint["validation"]["ndcg"][0]),
        "interaction_weight_mode": dataset.interaction_weight_mode,
        "interaction_half_life_days": dataset.graph_config["interaction_half_life_days"],
        "test": metrics,
        "checkpoint": str(args.checkpoint.resolve()),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "python": platform.python_version(),
        "torch": torch.__version__,
    }
    text = json.dumps(result, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_name(args.output.name + ".tmp")
        temporary.write_text(text + "\n", encoding="utf-8")
        temporary.replace(args.output)


if __name__ == "__main__":
    main()
