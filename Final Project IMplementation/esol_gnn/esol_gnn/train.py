"""Load or train an ESOL graph regression model and export its results."""

import argparse
import csv
import json
import math
from pathlib import Path
import random

import torch
import torch.nn.functional as F
from rdkit import rdBase
from torch_geometric.loader import DataLoader
import torch_geometric

from dataset import SPLITS, TARGET, prepare_dataset, write_json
from model import ResGatedGraphConvRegression

HERE = Path(__file__).resolve().parent


@torch.no_grad()
def predict(model, loader):
    """Return predictions in measured log mol/L units."""
    model.eval()
    predictions = torch.cat([model(b.x, b.edge_index, b.edge_attr, b.batch).flatten()
                             for b in loader])
    return predictions


def export_results(out, model, graphs, rows, manifest, evaluate_test=True):
    metrics = {}
    with (out / "predictions.csv").open("w", newline="") as handle:
        fields = ["row_index", "compound_id", "smiles", "split", "y_true", "y_pred",
                  "error", "absolute_error", "squared_error", "split_rmse"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for name in (SPLITS if evaluate_test else SPLITS[:2]):
            indices = manifest["indices"][name]
            pred = predict(model, DataLoader([graphs[i] for i in indices], batch_size=128))
            true = torch.tensor([graphs[i].y.item() for i in indices])
            error = pred - true
            rmse = error.square().mean().sqrt().item()
            metrics[name] = {"n": len(indices), "rmse": rmse}
            for i, y, p, e in zip(indices, true.tolist(), pred.tolist(), error.tolist()):
                writer.writerow(dict(zip(fields, [i, rows[i].get("Compound ID", ""),
                    rows[i]["smiles"], name, y, p, e, abs(e), e * e, rmse])))
    write_json(out / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data" / "delaney-processed.csv",
                        help="ESOL CSV (defaults to the included data)")
    parser.add_argument("--out", type=Path, default=Path("run"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", type=Path, default=HERE / "reference" / "split.json",
                        help="Scaffold manifest to reuse, or a new path to create with DeepChem")
    parser.add_argument("--validation-only", action="store_true",
                        help="Export train/validation only; defer test evaluation during model selection")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--dim", type=int, default=32)
    parser.add_argument("--checkpoint", type=Path, help="Evaluate a supplied checkpoint instead of training")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.num_layers < 1 or args.dim < 1:
        parser.error("--num-layers and --dim must be positive")
    if args.out.exists() and any(p.name != "split.json" for p in args.out.iterdir()):
        parser.error("Use a new/empty output folder (an existing split.json is allowed).")
    torch.set_num_threads(1)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True) if args.checkpoint else None
    rows, graphs, schema, manifest = prepare_dataset(
        args.data, args.out, args.seed, args.split, checkpoint)
    if checkpoint:
        config = checkpoint["config"]
    else:
        config = {"num_node_features": graphs[0].x.shape[1], "num_edge_features": 1,
                  "dim": args.dim, "num_layers": args.num_layers, "dropout": 0.15}
    model = ResGatedGraphConvRegression(**config)
    provenance = {"seed": manifest["seed"], "epochs": args.epochs, "batch_size": 128,
                  "optimizer": "Adam", "lr": 0.001, "weight_decay": 0.0,
                  "pooling": "add", "device": "cpu", "threads": 1,
                  "torch": str(torch.__version__), "torch_geometric": torch_geometric.__version__,
                  "rdkit": rdBase.rdkitVersion, "target": TARGET,
                  "metric_units": "log mol/L"}
    provenance["split_type"] = manifest["split_type"]
    if checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
        provenance = {"mode": "evaluation", "source_checkpoint": str(args.checkpoint),
                      "training": checkpoint["training"], "evaluation_environment": provenance}
    else:
        train_loader = DataLoader([graphs[i] for i in manifest["indices"]["train"]],
                                  batch_size=128, shuffle=True)
        val_graphs = [graphs[i] for i in manifest["indices"]["validation"]]
        val_loader = DataLoader(val_graphs, batch_size=128)
        val_true = torch.tensor([g.y.item() for g in val_graphs])
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        best = math.inf
        with (args.out / "history.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["epoch", "train_mse_during_training", "validation_rmse"])
            for epoch in range(1, args.epochs + 1):
                model.train()
                total = 0.0
                for batch in train_loader:
                    optimizer.zero_grad()
                    targets = batch.y
                    loss = F.mse_loss(model(batch.x, batch.edge_index, batch.edge_attr, batch.batch), targets)
                    if not torch.isfinite(loss):
                        raise ValueError("Non-finite training loss.")
                    loss.backward()
                    optimizer.step()
                    total += loss.item() * batch.num_graphs
                val_rmse = (predict(model, val_loader) - val_true).square().mean().sqrt().item()
                writer.writerow([epoch, total / len(train_loader.dataset), val_rmse])
                if val_rmse < best:
                    best = val_rmse
                    torch.save({"model_state_dict": model.state_dict(), "config": config,
                                "feature_schema": schema, "split": manifest,
                                "training": provenance, "epoch": epoch,
                                "validation_rmse": best}, args.out / "best_model.pt")
                if epoch == 1 or epoch % 50 == 0:
                    print(f"Epoch {epoch}: validation RMSE {val_rmse:.4f}", flush=True)
        checkpoint = torch.load(args.out / "best_model.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"])
    write_json(args.out / "config.json", {"model": config, "run": provenance,
                                         "best_epoch": checkpoint["epoch"]})
    export_results(args.out, model, graphs, rows, manifest,
                   evaluate_test=not args.validation_only)


if __name__ == "__main__":
    main()
