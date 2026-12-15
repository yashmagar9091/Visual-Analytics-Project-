# Run: python task2_explanations.py
# ==========================================
# TASK 2: SHAPLEY VALUE SAMPLING EXPLANATIONS & EVALUATION
# Evaluates the fixed 3-layer ResGatedGraphConv checkpoint on all 113 Test molecules
# ==========================================

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from captum.attr import ShapleyValueSampling
from rdkit import Chem

from Model_Training import (
    ResGatedGraphConvRegression,
    TARGET,
    build_reference_graphs,
)

# ==========================================
# CONFIGURATION
# ==========================================
N_SAMPLES = 25          # Permutations per Shapley run
STABILITY_SEEDS = [42, 43, 44]
TOP_K_FRAC = 0.20       # Mask top 20% atoms (min 1) for Fidelity+ / Fidelity-
N_RANDOM_MASKS = 10     # Equal-size random masks per molecule


def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def predict_single(model, x, edge_index, edge_attr):
    with torch.no_grad():
        batch = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
        return float(model(x, edge_index, edge_attr, batch).view(-1).item())


def compute_atom_shapley(model, graph, n_samples=N_SAMPLES, seed=42):
    """Compute signed atom-level Shapley values via Captum ShapleyValueSampling."""
    set_all_seeds(seed)
    x = graph.x.clone()
    edge_index = graph.edge_index
    edge_attr = graph.edge_attr
    num_atoms = x.shape[0]

    # Captum expects dim 0 to be batch size -> (B, num_atoms, num_features)
    def forward_fn(x_in):
        outs = []
        for i in range(x_in.shape[0]):
            xi = x_in[i]
            batch = torch.zeros(xi.shape[0], dtype=torch.long, device=xi.device)
            outs.append(model(xi, edge_index, edge_attr, batch).view(-1))
        return torch.cat(outs, dim=0)

    svs = ShapleyValueSampling(forward_fn)
    x_batched = x.unsqueeze(0)                              # (1, num_atoms, 11)
    baseline = torch.zeros_like(x_batched)                  # (1, num_atoms, 11)
    feature_mask = (
        torch.arange(num_atoms, dtype=torch.long)
        .view(1, num_atoms, 1)
        .expand_as(x_batched)
        .contiguous()
    )

    attr = svs.attribute(
        inputs=x_batched,
        baselines=baseline,
        feature_mask=feature_mask,
        n_samples=n_samples,
    )
    # All 11 features of atom i share the same group Shapley value
    atom_scores = attr[0, :, 0].detach().cpu().numpy().astype(float)
    return atom_scores


def compute_regression_fidelity(model, graph, atom_scores, top_k_frac=TOP_K_FRAC, n_rand=N_RANDOM_MASKS):
    """Compute Fidelity+, Fidelity-, and equal-size random baselines (zero-feature masking)."""
    x = graph.x
    edge_index = graph.edge_index
    edge_attr = graph.edge_attr
    num_atoms = x.shape[0]
    k = max(1, int(round(top_k_frac * num_atoms)))

    orig_pred = predict_single(model, x, edge_index, edge_attr)
    baseline_pred = predict_single(model, torch.zeros_like(x), edge_index, edge_attr)

    # Top-k atoms by absolute attribution magnitude (native PyTorch LongTensor)
    top_idx = torch.tensor(np.argsort(-np.abs(atom_scores))[:k], dtype=torch.long)

    # Fidelity+: remove top-k important atoms (zero out their features) -> larger change is better
    x_removed = x.clone()
    x_removed[top_idx] = 0.0
    pred_removed = predict_single(model, x_removed, edge_index, edge_attr)
    fid_plus = abs(orig_pred - pred_removed)

    # Fidelity-: keep ONLY top-k important atoms (zero out all others) -> smaller change is better
    x_kept = torch.zeros_like(x)
    x_kept[top_idx] = x[top_idx]
    pred_kept = predict_single(model, x_kept, edge_index, edge_attr)
    fid_minus = abs(orig_pred - pred_kept)

    # Equal-size random mask baseline (averaged over n_rand draws)
    rng = np.random.default_rng(42)
    rand_plus_list, rand_minus_list = [], []
    for _ in range(n_rand):
        rand_idx = torch.tensor(rng.choice(num_atoms, size=k, replace=False), dtype=torch.long)

        xr_rem = x.clone()
        xr_rem[rand_idx] = 0.0
        rand_plus_list.append(abs(orig_pred - predict_single(model, xr_rem, edge_index, edge_attr)))

        xr_kept = torch.zeros_like(x)
        xr_kept[rand_idx] = x[rand_idx]
        rand_minus_list.append(abs(orig_pred - predict_single(model, xr_kept, edge_index, edge_attr)))

    rand_fid_plus = float(np.mean(rand_plus_list))
    rand_fid_minus = float(np.mean(rand_minus_list))

    return {
        "TopK_Atoms": k,
        "Baseline_Pred": baseline_pred,
        "Fidelity_Plus": fid_plus,
        "Rand_Fidelity_Plus": rand_fid_plus,
        "Fidelity_Plus_Gain": fid_plus - rand_fid_plus,
        "Fidelity_Minus": fid_minus,
        "Rand_Fidelity_Minus": rand_fid_minus,
        "Fidelity_Minus_Gain": rand_fid_minus - fid_minus,
    }


def compute_stability(runs_scores):
    """Mean pairwise Spearman rank correlation and mean atom-wise std across seeds."""
    arr = np.vstack(runs_scores)  # shape: (n_seeds, num_atoms)
    mean_std = float(np.mean(np.std(arr, axis=0)))

    if arr.shape[1] < 2:
        return 1.0, mean_std

    corrs = []
    n_runs = arr.shape[0]
    for i in range(n_runs):
        for j in range(i + 1, n_runs):
            s1 = pd.Series(arr[i])
            s2 = pd.Series(arr[j])
            c = s1.corr(s2, method="spearman")
            if np.isfinite(c):
                corrs.append(float(c))
    mean_spearman = float(np.mean(corrs)) if corrs else 1.0
    return mean_spearman, mean_std


def main():
    project_dir = Path(__file__).resolve().parent
    data_path = project_dir / "Data" / "delaney-processed.csv"
    results_dir = project_dir / "artifacts" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    ref_dir = project_dir / "esol_gnn" / "esol_gnn" / "reference"
    if not ref_dir.exists():
        ref_dir = project_dir / "esol_gnn" / "reference"

    ref_ckpt_path = ref_dir / "best_model.pt"
    ref_split_path = ref_dir / "split.json"

    device = torch.device("cpu")
    checkpoint = torch.load(ref_ckpt_path, map_location=device, weights_only=True)
    ref_config = checkpoint["config"]
    model = ResGatedGraphConvRegression(**ref_config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    df = pd.read_csv(data_path)
    atomic_nums = checkpoint.get("schema", {}).get("atomic_numbers", None)
    graphs = build_reference_graphs(df, atomic_numbers=atomic_nums)

    split_manifest = json.loads(ref_split_path.read_text(encoding="utf-8"))
    split_items = (
        [("Train", idx) for idx in split_manifest["indices"]["train"]]
        + [("Validation", idx) for idx in split_manifest["indices"]["validation"]]
        + [("Test", idx) for idx in split_manifest["indices"]["test"]]
    )

    print(f"Running Shapley Value Sampling (n_samples={N_SAMPLES}, seeds={STABILITY_SEEDS})")
    print(f"Evaluating all {len(split_items)} molecules (Train / Validation / Test)...")

    eval_rows = []
    atom_attr_store = {}

    for count, (split_name, mol_idx) in enumerate(split_items, start=1):
        row = df.iloc[mol_idx]
        graph = graphs[mol_idx]
        num_atoms = int(graph.x.shape[0])

        # Run across 3 seeds for repeated-run stability
        seed_runs = [
            compute_atom_shapley(model, graph, n_samples=N_SAMPLES, seed=s)
            for s in STABILITY_SEEDS
        ]
        primary_scores = seed_runs[0]  # Seed 42 primary explanation
        stab_spearman, stab_std = compute_stability(seed_runs)

        # Regression Fidelity+ and Fidelity-
        fid = compute_regression_fidelity(model, graph, primary_scores)

        pred_val = predict_single(model, graph.x, graph.edge_index, graph.edge_attr)
        meas_val = float(row[TARGET])
        signed_err = pred_val - meas_val

        eval_rows.append({
            "Molecule_Index": int(mol_idx),
            "Split": split_name,
            "Compound ID": str(row["Compound ID"]),
            "smiles": str(row["smiles"]),
            "Measured_logS": meas_val,
            "Predicted_logS": pred_val,
            "Error (Pred - Actual)": signed_err,
            "Absolute_Error": abs(signed_err),
            "Molecular Weight": float(row["Molecular Weight"]),
            "Number of Rings": int(row["Number of Rings"]),
            "Polar Surface Area": float(row["Polar Surface Area"]),
            "Num_Atoms": num_atoms,
            "TopK_Atoms": fid["TopK_Atoms"],
            "Baseline_Pred": fid["Baseline_Pred"],
            "Sum_Atom_Scores": float(np.sum(primary_scores)),
            "Fidelity_Plus": fid["Fidelity_Plus"],
            "Rand_Fidelity_Plus": fid["Rand_Fidelity_Plus"],
            "Fidelity_Plus_Gain": fid["Fidelity_Plus_Gain"],
            "Fidelity_Minus": fid["Fidelity_Minus"],
            "Rand_Fidelity_Minus": fid["Rand_Fidelity_Minus"],
            "Fidelity_Minus_Gain": fid["Fidelity_Minus_Gain"],
            "Stability_Spearman": stab_spearman,
            "Stability_Std": stab_std,
        })

        # Store atom symbols + signed Shapley scores for RDKit overlay in dashboard
        mol = Chem.MolFromSmiles(str(row["smiles"]))
        atom_symbols = [a.GetSymbol() for a in mol.GetAtoms()] if mol is not None else []
        atom_attr_store[str(mol_idx)] = {
            "compound_id": str(row["Compound ID"]),
            "split": split_name,
            "smiles": str(row["smiles"]),
            "atoms": atom_symbols,
            "scores": [round(float(v), 5) for v in primary_scores],
        }

        if count % 100 == 0 or count == len(split_items):
            print(f"  Processed {count}/{len(split_items)} molecules...")

    eval_df = pd.DataFrame(eval_rows)
    eval_csv_path = results_dir / "task2_shapley_eval.csv"
    attr_json_path = results_dir / "task2_atom_attributions.json"

    eval_df.to_csv(eval_csv_path, index=False)
    attr_json_path.write_text(json.dumps(atom_attr_store, indent=2), encoding="utf-8")

    print("\n=== TASK 2 SUMMARY (ALL 113 TEST MOLECULES) ===")
    print(f"Mean Fidelity+ (Shapley):  {eval_df['Fidelity_Plus'].mean():.4f} log S")
    print(f"Mean Fidelity+ (Random):   {eval_df['Rand_Fidelity_Plus'].mean():.4f} log S")
    print(f"Beats Random (Fidelity+):  {(eval_df['Fidelity_Plus_Gain'] > 0).mean() * 100:.1f}%")
    print(f"Mean Fidelity- (Shapley):  {eval_df['Fidelity_Minus'].mean():.4f} log S")
    print(f"Mean Fidelity- (Random):   {eval_df['Rand_Fidelity_Minus'].mean():.4f} log S")
    print(f"Beats Random (Fidelity-):  {(eval_df['Fidelity_Minus_Gain'] > 0).mean() * 100:.1f}%")
    print(f"Mean Stability (Spearman): {eval_df['Stability_Spearman'].mean():.4f}")
    print(f"Mean Stability (Std):      {eval_df['Stability_Std'].mean():.4f}")
    print(f"\nSaved: {eval_csv_path}")
    print(f"Saved: {attr_json_path}")


if __name__ == "__main__":
    main()