# ESOL molecular graph regression

Train a graph neural network (GNN) to predict measured aqueous solubility from
molecular structures. The dataset and a trained model are included.

You can train the supplied configuration to learn the workflow. **For all further
steps, use the provided checkpoint `reference/best_model.pt`.** This ensures
everyone continues with the same trained model.

## 1. Install

Use **Python 3.12**. The pinned DeepChem version does not support Python 3.13.
Run the commands below from this project folder.

If your terminal prompt includes `(.venv)`, first leave that environment:

```bash
deactivate
```

With Conda installed, create the environment and install the dependencies:

```bash
conda create -n esol-gnn python=3.12 pip -y &&
conda activate esol-gnn &&
python --version &&
python -m pip install -r requirements.txt
```

These commands install Python 3.12 inside the new environment; a separate
`python3.12` command is not needed. The `&&` stops the sequence if a command
fails. Check that the version shows `Python 3.12.x` and the prompt includes
`(esol-gnn)` before continuing.

In each new terminal session, activate the existing environment before running
the training or evaluation commands:

```bash
conda activate esol-gnn
```

If the `esol-gnn` environment already exists, activate it and run
`python -m pip install -r requirements.txt` instead of creating it again.
Leave any old `.venv` inactive while using Conda.

You can use any editor or IDE, such as PyCharm or Visual Studio Code, or run
everything from a terminal. If your editor runs Python directly, select the
Python interpreter from the `esol-gnn` Conda environment in its settings.
For commands run in an integrated terminal, activate the environment there
with `conda activate esol-gnn` as well.

## 2. Prepare and reuse the dataset

`train.py` calls `dataset.py` automatically to load the included CSV and build
molecular graphs. Graphs are rebuilt on each run; the supplied partitions in
`reference/split.json` are reused. Keep the CSV values and row order unchanged
when using these partitions or the provided checkpoint.

For the included dataset, the graph representation uses:

- **Atoms (nodes):** one-hot element encoding for C, N, O, F, P, S, Cl, Br and I,
  followed by total hydrogen count and formal charge (11 features per atom).
- **Bonds (edges):** each bond appears in both directions, with one bond-type
  feature: single=1, double=2, triple=3, aromatic=4.
- **Target:** the CSV column `measured log solubility in mols per litre`.

The split contains 902 training, 113 validation and 113 test molecules.
DeepChem's scaffold split groups molecules by their core chemical structure and
keeps each group within one partition. This tests how well the model predicts
solubility for molecules with core structures absent from training.

For a different CSV containing `smiles` and the target column, create new
partitions and train with:

```bash
python train.py --data /path/to/esol.csv --split custom_split.json --out run_custom
```

If `custom_split.json` already exists, its partitions are validated and reused.

## 3. Train a model

```bash
python train.py --out run
```

`train.py` trains a 3-layer GNN for 500 epochs and saves the checkpoint with
the lowest validation RMSE.

For a short practice run:

```bash
python train.py --epochs 10 --out run_practice
```

Use a new output directory for each run.

## 4. Evaluate a saved model

Evaluate the included model without training:

```bash
python train.py --checkpoint reference/best_model.pt --out evaluation
```

You can evaluate a practice run using `run/best_model.pt` and a new output
directory. Continue with `reference/best_model.pt` for subsequent work.

## 5. Read the results

Open these files in your output directory:

- `metrics.json`: RMSE for training, validation and test data; lower is better.
- `predictions.csv`: measured and predicted values, with errors for each molecule.
- `history.csv`: training loss and validation RMSE per epoch (training runs only).
- `best_model.pt`: the saved model (training runs only).
- `config.json` and `split.json`: settings and data partitions used by the run.

Predictions and RMSE are in log mol/L. Use validation results to guide changes;
reserve test results for the final evaluation. Add `--validation-only` while
experimenting to omit test predictions and metrics.

## Where to look in the code

- `dataset.py`: loading data, building molecular graphs and scaffold splitting.
- `train.py`: model loading, training and evaluation.
- `model.py`: the GNN architecture.
- `data/delaney-processed.csv`: molecular SMILES and measured solubility targets.
- `reference/`: the supplied model and its results.

Run `python train.py --help` for all available options.
