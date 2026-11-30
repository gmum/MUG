"""Evaluate final-layer MUG occlusion fidelity on trained GCN checkpoints."""

import argparse
from itertools import islice
import json
from pathlib import Path

import pandas as pd
import torch
from torch_geometric.loader import DataLoader
from tqdm.auto import tqdm

from experiments.common import DATASET_LABELS, DATASETS, load_gcn, seed_for
from src.attribution import isolated_torch_seed, mug_signed_attribution, prepare_mc_dropout
from src.config import DEFAULT_CONFIG, ROOT, load_configs
from src.device import best_device

from .metrics import METRICS, fidelity_statistics, rank_atoms


def occluded(data, indices):
    graph = data.detach().clone()
    graph.x[indices.tolist()] = 0.0
    return graph


def predictive_variance(model, data, num_samples, mc_batch_size, seed):
    with isolated_torch_seed(model.device, seed), torch.no_grad():
        _, variance = model(data, n_models=num_samples, collect_grad=False, mc_batch_size=mc_batch_size)
    return float(variance.reshape(-1)[0].cpu())


def evaluate_checkpoint(model, dataset, dataset_name, model_seed, args):
    rows = []
    mc_batch_size = min(args.mc_batch_size, args.num_samples)
    prepare_mc_dropout(model)
    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    count = min(len(loader), args.max_molecules or len(loader))
    progress = tqdm(islice(loader, count), total=count, desc=f"{dataset_name}, seed {model_seed}")
    for index, data in enumerate(progress):
        data = data.to(model.device)
        uncertainty_seed = seed_for(model_seed, dataset_name, index, "uncertainty")
        with isolated_torch_seed(model.device, uncertainty_seed):
            model.zero_grad(set_to_none=True)
            _, variance = model(
                data, n_models=args.num_samples, collect_grad=True,
                collect_input_grad=False, mc_batch_size=mc_batch_size,
            )
            variance.reshape(-1)[0].backward()
            scores = mug_signed_attribution(
                model.final_conv_acts, model.final_conv_grads, data.num_nodes
            ).detach().cpu().numpy()

        top, bottom = rank_atoms(scores)
        fidelity_seed = seed_for(model_seed, dataset_name, index, "fidelity")
        base_var, top_var, bottom_var = (
            predictive_variance(model, graph, args.num_samples, mc_batch_size, fidelity_seed)
            for graph in (data, occluded(data, top), occluded(data, bottom))
        )
        rows.append({
            "Attribution": "MUG",
            "Dataset": DATASET_LABELS[dataset_name],
            "Seed": model_seed,
            "Molecule index": index,
            "Top indices": json.dumps(top.tolist()),
            "Bottom indices": json.dumps(bottom.tolist()),
            "Base variance": base_var,
            "Top variance": top_var,
            "Bottom variance": bottom_var,
            **fidelity_statistics(base_var, top_var, bottom_var),
        })

    return pd.DataFrame(rows)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--model-indices", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    parser.add_argument("--num-samples", type=int, default=800)
    parser.add_argument("--mc-batch-size", type=int, default=100)
    parser.add_argument("--max-molecules", type=int)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--model-dir", type=Path, help="Checkpoint directory override for a single dataset"
    )
    parser.add_argument("--run-root", type=Path, default=ROOT / "results" / "occlusion_fidelity")
    args = parser.parse_args()
    if args.num_samples < 2 or args.mc_batch_size < 1:
        parser.error("Use at least two MC samples and a positive MC batch size")
    if args.max_molecules is not None and args.max_molecules < 1:
        parser.error("--max-molecules must be positive")
    if any(index < 1 for index in args.model_indices):
        parser.error("--model-indices must be positive")
    if args.model_dir is not None and len(args.datasets) != 1:
        parser.error("--model-dir requires exactly one dataset")
    return args


def main():
    args = parse_args()
    configs = load_configs(args.config)
    checkpoint_root = args.model_dir.expanduser() if args.model_dir is not None else None
    device = best_device(args.device)
    parts = args.run_root / "parts"
    molecules = args.run_root / "molecules"
    parts.mkdir(parents=True, exist_ok=True)
    molecules.mkdir(parents=True, exist_ok=True)

    for dataset_name in args.datasets:
        for model_index in args.model_indices:
            model, dataset, seed = load_gcn(
                config=configs[dataset_name], split="scaffold",
                model_index=model_index, checkpoint_root=checkpoint_root,
            )
            label = DATASET_LABELS[dataset_name]
            frame = evaluate_checkpoint(model.to(device), dataset, dataset_name, seed, args)
            if frame.empty:
                raise ValueError(f"{dataset_name} has no test molecules")
            valid = frame.dropna(subset=list(METRICS))
            name = f"{label}_seed_{seed}.csv"
            frame.to_csv(molecules / name, index=False)
            pd.DataFrame([{
                "Attribution": "MUG",
                "Dataset": label,
                "Seed": seed,
                "Num samples": args.num_samples,
                "MC batch size": min(args.num_samples, args.mc_batch_size),
                "Complete test set": len(frame) == len(dataset),
                "Molecules": len(valid),
                "Excluded molecules": len(frame) - len(valid),
                **valid[list(METRICS)].mean().to_dict(),
            }]).to_csv(parts / name, index=False)
            print(f"Wrote {parts / name}", flush=True)


if __name__ == "__main__":
    main()
