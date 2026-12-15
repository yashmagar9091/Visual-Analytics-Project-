"""Load ESOL molecules, build graph features, and prepare scaffold partitions."""

import csv
import hashlib
import json
import math

import torch
from rdkit import Chem, rdBase
from rdkit.Chem.Scaffolds import MurckoScaffold
from torch_geometric.data import Data

TARGET = "measured log solubility in mols per litre"
SPLITS = ("train", "validation", "test")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def read_esol(path, atomic_numbers=None):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not {"smiles", TARGET}.issubset(reader.fieldnames or []):
            raise ValueError(f"CSV must contain 'smiles' and {TARGET!r}.")
        rows = list(reader)
    if len(rows) < 10:
        raise ValueError("Need at least 10 rows for nonempty 80/10/10 partitions.")
    molecules = []
    for i, row in enumerate(rows):
        row["smiles"] = row["smiles"].strip()
        mol = Chem.MolFromSmiles(row["smiles"])
        if mol is None or mol.GetNumAtoms() == 0:
            raise ValueError(f"Invalid or empty SMILES at zero-based row {i}.")
        if not math.isfinite(float(row[TARGET])):
            raise ValueError(f"Non-finite target at row {i}.")
        molecules.append(mol)
    if atomic_numbers is None:
        # Build the categorical atom vocabulary from the molecules.
        atomic_numbers = sorted({a.GetAtomicNum() for m in molecules for a in m.GetAtoms()})
    graphs = []
    bond_types = {Chem.BondType.SINGLE: 1, Chem.BondType.DOUBLE: 2,
                  Chem.BondType.TRIPLE: 3, Chem.BondType.AROMATIC: 4}
    for i, (row, mol) in enumerate(zip(rows, molecules)):
        features, edges, bonds = [], [], []
        for atom in mol.GetAtoms():
            if atom.GetAtomicNum() not in atomic_numbers:
                raise ValueError(f"Unknown atomic number at row {i}.")
            features.append([float(atom.GetAtomicNum() == n) for n in atomic_numbers]
                            + [atom.GetTotalNumHs(), atom.GetFormalCharge()])
        for bond in mol.GetBonds():
            u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            edges.extend([(u, v), (v, u)])
            bonds.extend([[bond_types[bond.GetBondType()]]] * 2)
        graphs.append(Data(
            x=torch.tensor(features, dtype=torch.float32),
            edge_index=torch.tensor(edges, dtype=torch.long).reshape(-1, 2).t().contiguous(),
            edge_attr=torch.tensor(bonds, dtype=torch.float32).reshape(-1, 1),
            y=torch.tensor([[float(row[TARGET])]], dtype=torch.float32),
        ))
    schema = {"atomic_numbers": atomic_numbers,
              "node_features": [f"AtomicNum={n}" for n in atomic_numbers]
                               + ["TotalNumHs", "FormalCharge"],
              "edge_features": ["bond_type"],
              "bond_type_values": {"single": 1, "double": 2, "triple": 3, "aromatic": 4}}
    # Bind the split to ordered model inputs and labels, independent of CSV formatting.
    identity = [[r["smiles"], float(r[TARGET])] for r in rows]
    digest = hashlib.sha256(json.dumps(identity, allow_nan=False).encode()).hexdigest()
    return rows, graphs, schema, digest


def load_split(path, graphs, digest, seed, rows):
    """Reuse a verified manifest or create a DeepChem 80/10/10 scaffold split."""
    split_type = "deepchem_scaffold"
    if path.exists():
        manifest = json.loads(path.read_text())
        if (manifest["dataset_digest"] != digest or manifest["seed"] != seed
                or manifest["split_type"] != split_type):
            raise ValueError("Saved split belongs to different data/order, seed, or split type.")
    else:
        if len(rows) != len(graphs):
            raise ValueError("Scaffold splitting requires the ordered CSV rows.")
        try:
            import deepchem as dc
            import numpy as np
        except ImportError as error:
            raise ImportError("Install the dependencies in requirements.txt to create a new split.") from error
        source = dc.data.NumpyDataset(X=np.zeros((len(rows), 1)),
                                      ids=[row["smiles"] for row in rows])
        partitions = dc.splits.ScaffoldSplitter().split(
            source, frac_train=0.8, frac_valid=0.1, frac_test=0.1)
        indices = {name: [int(i) for i in part] for name, part in zip(SPLITS, partitions)}
        splitter = {"name": "deepchem.splits.ScaffoldSplitter",
                    "deepchem_version": dc.__version__, "rdkit_version": rdBase.rdkitVersion}
        manifest = {"dataset_digest": digest, "seed": seed, "split_type": split_type,
                    "ratios": [0.8, 0.1, 0.1], "num_samples": len(graphs),
                    "indices": indices}
        if splitter:
            manifest["splitter"] = splitter
    indices = manifest["indices"]
    flat = [i for name in SPLITS for i in indices[name]]
    if (any(not indices[name] for name in SPLITS)
            or any(type(i) is not int for i in flat)
            or sorted(flat) != list(range(len(graphs)))):
        raise ValueError("Split must cover every row exactly once with nonempty partitions.")
    if split_type == "deepchem_scaffold":
        if rows is None or len(rows) != len(graphs):
            raise ValueError("Scaffold validation requires the ordered CSV rows.")
        scaffolds = [MurckoScaffold.MurckoScaffoldSmiles(
            mol=Chem.MolFromSmiles(row["smiles"]), includeChirality=False) for row in rows]
        groups = [{scaffolds[i] for i in indices[name]} for name in SPLITS]
        if any(groups[i] & groups[j] for i in range(3) for j in range(i)):
            raise ValueError("Scaffold overlap between partitions.")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, manifest)
    return manifest


def prepare_dataset(data_path, out, seed, split_path, checkpoint=None):
    """Prepare graphs and validated partitions for training or checkpoint evaluation."""
    vocabulary = checkpoint["feature_schema"]["atomic_numbers"] if checkpoint else None
    rows, graphs, schema, digest = read_esol(data_path, vocabulary)
    out.mkdir(parents=True, exist_ok=True)
    saved_split = out / "split.json"
    if checkpoint:
        if checkpoint["feature_schema"] != schema or checkpoint["split"]["dataset_digest"] != digest:
            raise ValueError("Checkpoint features or ordered dataset do not match this CSV.")
        manifest = checkpoint["split"]
        # Evaluation always uses the checkpoint's own partitions and seed.
        write_json(saved_split, manifest)
        load_split(saved_split, graphs, digest, manifest["seed"], rows)
    else:
        manifest = load_split(saved_split if saved_split.exists() else split_path,
                              graphs, digest, seed, rows)
        write_json(saved_split, manifest)
    return rows, graphs, schema, manifest
