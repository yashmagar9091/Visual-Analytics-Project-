# Run: streamlit run Task1_dashboard.py
import json
import contextlib
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

try:
    from rdkit import Chem, DataStructs
    from rdkit.Chem import AllChem, Draw, rdDepictor
    try:
        rdDepictor.SetPreferCoordGen(True)
    except Exception:
        pass
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False

st.set_page_config(
    page_title="Molecular Solubility Dashboard",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.html("""
<style>
[data-testid="stMainBlockContainer"] {
    padding-top: 2rem !important;
}
[data-testid="stExpanderDetails"] {
    padding-top: 0.45rem !important;
    padding-bottom: 0.55rem !important;
}
[data-testid="stExpanderDetails"] [data-testid="stMetricValue"] {
    font-size: 1.35rem !important;
    line-height: 1.2 !important;
}
[data-testid="stExpanderDetails"] [data-testid="stMetricLabel"] p {
    font-size: 0.78rem !important;
}
[data-testid="stExpanderDetails"] hr {
    margin: 0.45rem 0 !important;
}
/* Faded box styling for tabs */
[data-testid="stTabs"] [role="tablist"] {
    gap: 0.5rem;
    border-bottom: none !important;
    padding-bottom: 0.25rem;
}

[data-testid="stTabs"] [role="tab"] {
    background-color: rgba(148, 163, 184, 0.08);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 8px;
    padding: 0.45rem 0.9rem;
    transition: background-color 0.2s ease, border-color 0.2s ease;
}

[data-testid="stTabs"] [role="tab"]:hover {
    background-color: rgba(148, 163, 184, 0.16);
    border-color: rgba(148, 163, 184, 0.35);
}

[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
    background-color: rgba(255, 75, 75, 0.14);
    border: 1px solid rgba(255, 75, 75, 0.5);
    font-weight: 600;
}

/* Hide the default bottom underline so the boxes look clean */
[data-testid="stTabs"] [data-baseweb="tab-highlight"] {
    display: none !important;
}
</style>
""")

st.title("Molecular Solubility Dashboard")

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Data" / "delaney-processed.csv"
RESULTS_DIR = BASE_DIR / "artifacts" / "results"

DESC_COLS = [
    "Molecular Weight",
    "Polar Surface Area",
    "Number of Rings",
    "Number of H-Bond Donors",
    "Number of Rotatable Bonds",
    "Minimum Degree",
]
ESOL_COL = "ESOL predicted log solubility in mols per litre"
SPLIT_COLORS = {"Train": "#6366f1", "Validation": "#f97316", "Test": "#10b981"}


@st.cache_data
def load_data():
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)
    return pd.DataFrame()


@st.cache_data
def load_results(filename):
    path = RESULTS_DIR / filename
    if path.exists():
        return pd.read_csv(path)
    return None


def make_display_label(row):
    return (
        f"{row['Compound ID']} | {row['Split']} | "
        f"Err: {float(row['Error (Pred - Actual)']):+.2f} log S"
    )


def render_mol_image(smiles, size=(420, 270)):
    if not RDKIT_AVAILABLE:
        return None
    mol_obj = Chem.MolFromSmiles(str(smiles))
    if mol_obj is None:
        return None
    try:
        rdDepictor.Compute2DCoords(mol_obj)
    except Exception:
        pass
    return Draw.MolToImage(mol_obj, size=size)
@st.cache_data
def load_json_results(filename):
    path = RESULTS_DIR / filename
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def render_mol_shapley_image(smiles, scores, size=(420, 270)):
    """Render 2D RDKit structure with per-atom signed Shapley highlights (Blue=+, Red=-)."""
    if not RDKIT_AVAILABLE:
        return None
    mol_obj = Chem.MolFromSmiles(str(smiles))
    if mol_obj is None:
        return None
    try:
        rdDepictor.Compute2DCoords(mol_obj)
    except Exception:
        pass

    scores_arr = np.asarray(scores, dtype=float)
    n_atoms = mol_obj.GetNumAtoms()
    max_abs = float(np.max(np.abs(scores_arr))) if len(scores_arr) > 0 else 0.0

    highlight_atoms = []
    highlight_colors = {}
    highlight_radii = {}
    if max_abs > 1e-9:
        for i in range(min(n_atoms, len(scores_arr))):
            val = float(scores_arr[i])
            t = min(1.0, abs(val) / max_abs)
            if t < 0.05:
                continue  # Leave near-zero atoms unhighlighted for visual clarity
            # Blend from white toward blue (+) or red (-)
            target = (0.15, 0.48, 0.96) if val >= 0 else (0.94, 0.25, 0.25)
            color = tuple(1.0 - t * (1.0 - c) for c in target)
            highlight_atoms.append(i)
            highlight_colors[i] = color
            highlight_radii[i] = 0.45

    try:
        from io import BytesIO
        from PIL import Image
        from rdkit.Chem.Draw import rdMolDraw2D

        drawer = rdMolDraw2D.MolDraw2DCairo(size[0], size[1])
        rdMolDraw2D.PrepareAndDrawMolecule(
            drawer,
            mol_obj,
            highlightAtoms=highlight_atoms,
            highlightBonds=[],
            highlightAtomColors=highlight_colors,
            highlightAtomRadii=highlight_radii,
        )
        drawer.FinishDrawing()
        return Image.open(BytesIO(drawer.GetDrawingText()))
    except Exception:
        return Draw.MolToImage(mol_obj, size=size)

def render_metric_bar(
    data,
    x_col,
    metric,
    title,
    x_label,
    palette=None,
    height=230,
    as_str=False,
    ref_line=None,
):
    plot_df = data.copy().reset_index(drop=True)
    if as_str:
        plot_df[x_col] = plot_df[x_col].astype(str)

    default_palette = ["#64748B", "#14B8A6", "#8B5CF6", "#F59E0B"]
    colors = (palette or default_palette)[: len(plot_df)]

    best_idx = int(plot_df[metric].idxmin())
    line_widths = [2.0 if i == best_idx else 0.0 for i in range(len(plot_df))]
    line_colors = [
        "rgba(255, 255, 255, 0.9)" if i == best_idx else "rgba(0, 0, 0, 0)"
        for i in range(len(plot_df))
    ]
    opacities = [1.0 if i == best_idx else 0.82 for i in range(len(plot_df))]

    y_vals = plot_df[metric].astype(float)
    y_max = float(y_vals.max())
    if ref_line is not None:
        y_max = max(y_max, float(ref_line[0]))

    fig = go.Figure(
        go.Bar(
            x=plot_df[x_col],
            y=y_vals,
            text=[f"{v:.4f}" for v in y_vals],
            textposition="outside",
            cliponaxis=False,
            marker=dict(
                color=colors,
                opacity=opacities,
                line=dict(color=line_colors, width=line_widths),
            ),
            hovertemplate=f"{x_label}: %{{x}}<br>{metric}: %{{y:.4f}} log S<extra></extra>",
        )
    )

    if ref_line is not None:
        ref_val, ref_label = ref_line
        fig.add_hline(
            y=ref_val,
            line_dash="dot",
            line_color="#F87171",
            line_width=1.6,
            annotation_text=ref_label,
            annotation_position="top right",
            annotation_font=dict(size=11, color="#FCA5A5"),
        )

    fig.update_layout(
        title=dict(text=title, font=dict(size=14), x=0.0, xanchor="left"),
        height=height,
        bargap=0.48,
        margin=dict(l=12, r=12, t=38, b=28),
        showlegend=False,
        paper_bgcolor="rgba(0, 0, 0, 0)",
        plot_bgcolor="rgba(0, 0, 0, 0)",
        xaxis=dict(
            title=x_label,
            type="category",
            showgrid=False,
            tickfont=dict(size=11),
        ),
        yaxis=dict(
            title=f"{metric}",
            range=[0, y_max * 1.24],
            gridcolor="rgba(148, 163, 184, 0.16)",
            zerolinecolor="rgba(148, 163, 184, 0.25)",
            tickfont=dict(size=11),
        ),
    )
    st.plotly_chart(fig, use_container_width=True)


def bin_descriptor(series, col_name):
    if col_name == "Molecular Weight":
        return pd.cut(
            series,
            bins=[-np.inf, 150, 250, 350, np.inf],
            labels=["<150", "150-250", "250-350", ">350"],
        )
    if col_name == "Polar Surface Area":
        return pd.cut(
            series,
            bins=[-np.inf, 0.001, 30, 60, np.inf],
            labels=["0 (Non-polar)", "1-30", "30-60", ">60"],
        )
    if col_name == "Number of Rings":
        return pd.cut(
            series,
            bins=[-np.inf, 0, 2, 3, np.inf],
            labels=["0 rings", "1-2 rings", "3 rings", "4+ rings"],
        )
    if col_name == "Number of H-Bond Donors":
        return pd.cut(
            series,
            bins=[-np.inf, 0, 1, 2, np.inf],
            labels=["0", "1", "2", "3+"],
        )
    if col_name == "Number of Rotatable Bonds":
        return pd.cut(
            series,
            bins=[-np.inf, 0, 5, 10, np.inf],
            labels=["0 (Rigid)", "1-5", "6-10", ">10 (Long)"],
        )
    return series.astype(int).astype(str)


def extract_clicked_mol_index(chart_event):
    """Safely extract Molecule_Index from a Streamlit Plotly selection event."""
    if chart_event is None:
        return None
    selection = getattr(chart_event, "selection", None)
    if selection is None and isinstance(chart_event, dict):
        selection = chart_event.get("selection")
    if not selection:
        return None
    points = getattr(selection, "points", None)
    if points is None and isinstance(selection, dict):
        points = selection.get("points")
    if not points:
        return None
    pt = points[0]
    cd = pt.get("customdata") if isinstance(pt, dict) else getattr(pt, "customdata", None)
    if cd is None:
        return None
    if isinstance(cd, (list, tuple, np.ndarray)):
        return int(cd[0]) if len(cd) > 0 else None
    try:
        return int(cd)
    except (TypeError, ValueError):
        return None


def compute_nearest_train_neighbors(mol_row, preds_df, top_k=3):
    train_df = preds_df[preds_df["Split"] == "Train"].copy()
    if train_df.empty:
        return pd.DataFrame()

    train_df = train_df[train_df["Molecule_Index"] != mol_row["Molecule_Index"]].reset_index(drop=True)
    if train_df.empty:
        return pd.DataFrame()

    train_vals = train_df[DESC_COLS].astype(float)
    mu = train_vals.mean()
    sd = train_vals.std().replace(0, 1.0)

    train_z = ((train_vals - mu) / sd).to_numpy(dtype=float)
    query_z = ((mol_row[DESC_COLS].astype(float) - mu) / sd).to_numpy(dtype=float)
    dists = np.sqrt(np.sum((train_z - query_z) ** 2, axis=1))

    top_idx = np.argsort(dists)[:top_k]
    neighbors = train_df.iloc[top_idx][
        ["Compound ID", "Measured_logS", "Molecular Weight", "Number of Rings", "Number of Rotatable Bonds", "smiles"]
    ].copy()
    neighbors["Descriptor Dist"] = np.round(dists[top_idx], 2)

    if RDKIT_AVAILABLE:
        try:
            query_mol = Chem.MolFromSmiles(str(mol_row["smiles"]))
            if query_mol is not None:
                q_fp = AllChem.GetMorganFingerprintAsBitVect(query_mol, 2, nBits=1024)
                sims = []
                for smi in neighbors["smiles"]:
                    n_mol = Chem.MolFromSmiles(str(smi))
                    if n_mol is not None:
                        n_fp = AllChem.GetMorganFingerprintAsBitVect(n_mol, 2, nBits=1024)
                        sims.append(round(float(DataStructs.TanimotoSimilarity(q_fp, n_fp)), 2))
                    else:
                        sims.append(np.nan)
                neighbors["Tanimoto Sim"] = sims
        except Exception:
            pass

    display_cols = [
        "Compound ID",
        "Measured_logS",
        "Molecular Weight",
        "Number of Rings",
        "Number of Rotatable Bonds",
        "Descriptor Dist",
    ]
    if "Tanimoto Sim" in neighbors.columns:
        display_cols.append("Tanimoto Sim")

    return neighbors[display_cols].rename(columns={
        "Measured_logS": "Train Measured (log S)",
        "Molecular Weight": "MW",
        "Number of Rings": "Rings",
        "Number of Rotatable Bonds": "Rot. Bonds",
    })


def diagnose_molecule(mol_row, neighbors_df):
    abs_err = float(mol_row["Absolute_Error"])
    signed_err = float(mol_row["Error (Pred - Actual)"])
    meas = float(mol_row["Measured_logS"])
    mw = float(mol_row["Molecular Weight"])
    rings = int(mol_row["Number of Rings"])
    rot_bonds = int(mol_row["Number of Rotatable Bonds"])
    psa = float(mol_row["Polar Surface Area"])
    smi = str(mol_row["smiles"])

    notes = []
    if abs_err <= 0.5:
        notes.append("Accurate prediction (within ±0.5 log S).")
        if -4.0 <= meas <= 0.0 and mw < 250:
            notes.append("Falls in the model's core regime (moderate-to-soluble organic, MW < 250 g/mol).")
    else:
        direction = "overpredicted solubility" if signed_err > 0 else "underpredicted solubility"
        notes.append(f"High error ({signed_err:+.2f} log S; model {direction}).")
        if rot_bonds >= 15 and psa == 0:
            notes.append("Ultra-long hydrophobic chain: sum pooling linearly accumulates carbon count and misses chain-folding plateaus.")
        elif rings >= 4 or (mw > 350 and rings >= 2):
            notes.append("Heavy polycyclic structure: 2D atom features omit 3D steric geometry and crystal-packing lattice energy.")
        elif mw > 350:
            notes.append("High molecular weight (>350 g/mol): larger structures are harder to capture from 2D atom counts alone.")
        if meas > 0:
            notes.append("Sparse highly soluble tail (>0 log S) with fewer training examples and strong polar hydration effects.")
        elif meas < -6:
            notes.append("Sparse very insoluble tail (<-6 log S) with fewer training examples.")
        if "P" in smi:
            notes.append("Organophosphate structure: most phosphorus compounds in the training split are insoluble pesticides.")
        if smi.count("F") + smi.count("Cl") + smi.count("Br") >= 4:
            notes.append("Heavily halogenated compound with strong electronic and packing effects.")

    if not neighbors_df.empty:
        min_dist = float(neighbors_df["Descriptor Dist"].min())
        mean_nb_sol = float(neighbors_df["Train Measured (log S)"].mean())
        if min_dist > 1.8:
            notes.append(f"Extrapolation risk: closest training neighbor is {min_dist:.2f} SD away in descriptor space.")
        elif abs_err > 1.0 and abs(mean_nb_sol - meas) > 2.0:
            notes.append(f"Neighborhood shift: closest training compounds average {mean_nb_sol:.2f} log S vs. measured {meas:.2f} log S.")
        elif min_dist < 0.5 and abs_err <= 0.5:
            notes.append(f"Well-supported by training data (closest neighbor distance {min_dist:.2f} SD).")

    return " ".join(notes)


df = load_data()

baseline_df = load_results("baseline_comparison.csv")
architecture_df = load_results("gnn_architecture_comparison.csv")
pooling_df = load_results("graphsage_pooling_comparison.csv")
hidden_df = load_results("hidden_dimension_comparison.csv")
layer_df = load_results("layer_comparison.csv")
lr_df = load_results("learning_rate_comparison.csv")
dropout_df = load_results("dropout_comparison.csv")
split_comp_df = load_results("split_comparison.csv")
final_df = load_results("final_model_results.csv")
curves_df = load_results("final_training_curves.csv")
mol_preds_df = load_results("molecule_predictions.csv")
task2_df = load_results("task2_shapley_eval.csv")
task2_attrs = load_json_results("task2_atom_attributions.json")
# Project overview and summary metrics
with st.expander("Project Overview & Fixed Reference Model Performance", expanded=False):
    st.caption(
        "ESOL aqueous solubility prediction (log S in mol/L) | "
        "Input: 11 atom features + 1 bond-type edge feature | "
        "Training: Adam (lr = 0.001), Dropout = 0.15, 500 epochs (Best Epoch 450) | "
        "DeepChem Scaffold Split (`reference/best_model.pt`)"
    )

    total_col, train_col, val_col, test_col, seed_col = st.columns(5)
    total_col.metric("Total Molecules", f"{len(df):,}" if not df.empty else "1,128")
    train_col.metric("Training (80%)", "902")
    val_col.metric("Validation (10%)", "113")
    test_col.metric("Test (10%)", "113")
    seed_col.metric("Split / Seed", "Scaffold (42)")

    st.divider()
    st.markdown("**Fixed Reference Model Performance (3-Layer ResGatedGraphConv, Sum Pooling, dim=32)**")

    if final_df is not None:
        result = final_df.iloc[0]
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Test RMSE (log S)", f"{result['Test RMSE']:.4f}")
        c2.metric("Test MAE (log S)", f"{result['Test MAE']:.4f}")
        c3.metric("Test R²", f"{result['Test R2']:.4f}")
        c4.metric("Within ±0.5 log S", f"{result['Accuracy ±0.5 (%)']:.2f}%")
        c5.metric("Within ±1.0 log S", f"{result['Accuracy ±1.0 (%)']:.2f}%")
    else:
        st.info("Run `Model_Training.py` to generate `final_model_results.csv`.")

TAB_LABELS = [
    "Model & Hyperparameter Comparisons",
    "Data Split & Training Curves",
    "Errors by Solubility, Structure & Split",
    "Molecule Inspector & Results",
    "Shapley Explanations & Fidelity",
]

def _go_to_tab(tab_label):
    st.session_state["nav_target_tab"] = tab_label


def _open_in_tab4(mol_idx, compound_name):
    st.session_state["tab4_pending_mol_idx"] = int(mol_idx)
    st.session_state["nav_target_tab"] = TAB_LABELS[3]
    st.session_state["tab4_from_tab3_mol"] = str(compound_name)
    st.session_state["tab4_scroll_to_inspector"] = True


_tabs_params = inspect.signature(st.tabs).parameters
_TABS_SUPPORTS_STATE = "key" in _tabs_params and "on_change" in _tabs_params

if "main_tabs" not in st.session_state:
    st.session_state["main_tabs"] = TAB_LABELS[0]

_nav_target = st.session_state.pop("nav_target_tab", None)
if _nav_target in TAB_LABELS:
    st.session_state["main_tabs"] = _nav_target

if _TABS_SUPPORTS_STATE:
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        TAB_LABELS,
        key="main_tabs",
        on_change="rerun",
    )
    show_tab1 = show_tab2 = show_tab3 = show_tab4 = show_tab5 = True
else:
    if hasattr(st, "segmented_control"):
        _seg_kwargs = dict(
            options=TAB_LABELS,
            key="main_tabs",
            label_visibility="collapsed",
        )
        if "width" in inspect.signature(st.segmented_control).parameters:
            _seg_kwargs["width"] = "stretch"
        _active_tab = st.segmented_control("Navigation", **_seg_kwargs)
    else:
        _active_tab = st.radio(
            "Navigation",
            options=TAB_LABELS,
            key="main_tabs",
            horizontal=True,
            label_visibility="collapsed",
        )
    if _active_tab is None:
        _active_tab = TAB_LABELS[0]
    tab1 = tab2 = tab3 = tab4 = tab5 = contextlib.nullcontext()
    show_tab1 = _active_tab == TAB_LABELS[0]
    show_tab2 = _active_tab == TAB_LABELS[1]
    show_tab3 = _active_tab == TAB_LABELS[2]
    show_tab4 = _active_tab == TAB_LABELS[3]
    show_tab5 = _active_tab == TAB_LABELS[4]
# Tab 1: Model architecture, pooling, and hyperparameter comparisons
with tab1:
    if show_tab1:
        st.caption(
            "Task 1 exploratory ablation study (70/15/15 random split, Seed 42) used to identify Sum Pooling and deeper GNNs "
            "before adopting the fixed course reference checkpoint (`ResGatedGraphConv`, 3L, Sum Pool) for final evaluation and Task 2."
        )
        ctrl_col, ref_col, _ = st.columns([1.0, 1.1, 1.8])
        with ctrl_col:
            selected_metric = st.selectbox(
                "Evaluation Metric (log S):",
                options=["Validation RMSE", "Validation MAE"],
                index=0,
                key="global_tab1_metric",
            )
        with ref_col:
            st.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)
            show_mean_ref = st.checkbox(
                "Overlay Mean Baseline Reference Line",
                value=False,
                key="tab1_show_mean_ref",
            )

        mean_ref_line = None
        if show_mean_ref and baseline_df is not None and not baseline_df.empty:
            mean_rows = baseline_df[baseline_df["Model"] == "Mean Baseline"]
            if not mean_rows.empty and selected_metric in mean_rows.columns:
                ref_val = float(mean_rows[selected_metric].iloc[0])
                mean_ref_line = (ref_val, f"Mean Baseline ({ref_val:.4f})")

        # Row 1: Architecture & Pooling
        col_a, col_b = st.columns(2, gap="medium")

        with col_a:
            with st.container(border=True):
                if architecture_df is not None:
                    render_metric_bar(
                        architecture_df, "Model", selected_metric,
                        "1. GNN Architecture (GCN vs GraphSAGE vs GAT)",
                        "GNN Architecture",
                        palette=["#64748B", "#14B8A6", "#8B5CF6"],
                        height=230,
                        ref_line=mean_ref_line,
                    )
                else:
                    st.warning("`gnn_architecture_comparison.csv` not found.")

        with col_b:
            with st.container(border=True):
                if pooling_df is not None:
                    render_metric_bar(
                        pooling_df, "Pooling", selected_metric,
                        "2. GraphSAGE Pooling (Mean vs Max vs Sum)",
                        "Pooling Method",
                        palette=["#F59E0B", "#FB7185", "#10B981"],
                        height=230,
                    )
                else:
                    st.warning("`graphsage_pooling_comparison.csv` not found.")

        # Row 2: Hyperparameter Sensitivity
        col_c, col_d = st.columns(2, gap="medium")

        with col_c:
            with st.container(border=True):
                if layer_df is not None:
                    render_metric_bar(
                        layer_df, "Layers", selected_metric,
                        "3. Message-Passing Depth (2 vs 3 vs 4 Layers)",
                        "Number of Layers",
                        palette=["#818CF8", "#38BDF8", "#06B6D4"],
                        height=230,
                        as_str=True,
                    )
                else:
                    st.info("Run `Model_Training.py` to generate `layer_comparison.csv`.")

        with col_d:
            with st.container(border=True):
                if lr_df is not None:
                    render_metric_bar(
                        lr_df, "Learning Rate", selected_metric,
                        "4. Adam Learning Rate (0.0005 vs 0.001 vs 0.005)",
                        "Learning Rate",
                        palette=["#C084FC", "#F472B6", "#FBBF24"],
                        height=230,
                        as_str=True,
                    )
                else:
                    st.info("Run `Model_Training.py` to generate `learning_rate_comparison.csv`.")

# Tab 2: Split comparison, training curves, and model progression
with tab2:
    if show_tab2:
        col_s1, col_s2 = st.columns([1.15, 1], gap="medium")

        with col_s1:
            st.subheader("Split Effects vs. Model Changes")
            st.caption(
                "GCN (Mean Pool) vs. 4-layer GraphSAGE (Sum Pool) across different random seeds and split ratios."
            )
            if split_comp_df is not None:
                split_metric = st.selectbox(
                    "Split Evaluation Metric",
                    [
                        "Validation RMSE (log S)",
                        "Validation MAE (log S)",
                        "Test RMSE (log S)",
                        "Test MAE (log S)",
                    ],
                    key="split_eval_metric",
                )
                fig_split = px.bar(
                    split_comp_df,
                    x="Split Setting",
                    y=split_metric,
                    color="Model",
                    barmode="group",
                    text_auto=".4f",
                    color_discrete_sequence=["#64748B", "#14B8A6"],
                    title="Model Comparison Within Each Data Split",
                )
                fig_split.update_traces(textposition="outside", cliponaxis=False)
                fig_split.update_layout(
                    title=dict(
                        text="Model Comparison Within Each Data Split",
                        font=dict(size=14),
                        x=0.0,
                        xanchor="left",
                    ),
                    height=275,
                    bargap=0.32,
                    bargroupgap=0.1,
                    margin=dict(l=12, r=12, t=56, b=28),
                    paper_bgcolor="rgba(0, 0, 0, 0)",
                    plot_bgcolor="rgba(0, 0, 0, 0)",
                    yaxis_title=split_metric.replace(" (log S)", ""),
                    xaxis_title="",
                    yaxis=dict(
                        range=[0, float(split_comp_df[split_metric].max()) * 1.22],
                        gridcolor="rgba(148, 163, 184, 0.16)",
                    ),
                    legend=dict(
                        title="",
                        orientation="h",
                        yanchor="bottom",
                        y=1.01,
                        xanchor="right",
                        x=1,
                    ),
                )
                st.plotly_chart(
                    fig_split,
                    use_container_width=True,
                    config={"displayModeBar": False},
                )
                st.dataframe(split_comp_df, use_container_width=True, hide_index=True, height=235)
            else:
                st.info("Run `Model_Training.py` to generate `split_comparison.csv`.")

        with col_s2:
            st.subheader("Training & Validation Curves")
            st.caption(
                "500 epochs (Seed 42, Best Epoch 450) for the fixed 3-layer ResGatedGraphConv (Sum Pool) reference model."
            )
            if curves_df is not None:
                loss_unit = st.radio(
                    "Loss Scale",
                    ["RMSE (log S)", "MSE (log S²)"],
                    horizontal=True,
                )
                y_cols = (
                    ["Train_RMSE", "Validation_RMSE"]
                    if "RMSE" in loss_unit
                    else ["Train_MSE", "Validation_MSE"]
                )
                best_row = curves_df.loc[curves_df["Validation_RMSE"].idxmin()]

                fig_curve = go.Figure()
                fig_curve.add_trace(go.Scatter(
                    x=curves_df["Epoch"],
                    y=curves_df[y_cols[0]],
                    mode="lines",
                    name="Train",
                    line=dict(color="#38BDF8", width=2),
                ))
                fig_curve.add_trace(go.Scatter(
                    x=curves_df["Epoch"],
                    y=curves_df[y_cols[1]],
                    mode="lines",
                    name="Validation",
                    line=dict(color="#F59E0B", width=2),
                ))
                fig_curve.add_vline(
                    x=int(best_row["Epoch"]),
                    line_dash="dash",
                    line_color="#10B981",
                    annotation_text=f"Best Epoch ({int(best_row['Epoch'])})",
                    annotation_position="top left",
                )
                fig_curve.update_layout(
                    title=dict(
                        text=f"Training vs. Validation {loss_unit}",
                        font=dict(size=14),
                        x=0.0,
                        xanchor="left",
                    ),
                    xaxis_title="Epoch",
                    yaxis_title="RMSE" if "RMSE" in loss_unit else "MSE",
                    height=275,
                    margin=dict(l=12, r=12, t=56, b=28),
                    paper_bgcolor="rgba(0, 0, 0, 0)",
                    plot_bgcolor="rgba(0, 0, 0, 0)",
                    xaxis=dict(showgrid=False),
                    yaxis=dict(gridcolor="rgba(148, 163, 184, 0.16)"),
                    legend=dict(
                        orientation="h",
                        yanchor="bottom",
                        y=1.01,
                        xanchor="right",
                        x=1,
                    ),
                )
                st.plotly_chart(
                    fig_curve,
                    use_container_width=True,
                    config={"displayModeBar": False},
                )
            else:
                st.warning("`final_training_curves.csv` not found. Run `Model_Training.py` first.")

            # Model Progression card placed right below Training Curves
            with st.container(border=True):
                stages = []
                if baseline_df is not None and not baseline_df.empty:
                    mean_rows = baseline_df[baseline_df["Model"] == "Mean Baseline"]
                    if not mean_rows.empty:
                        stages.append(("Mean", float(mean_rows["Validation RMSE"].iloc[0]), "Validation"))
                if architecture_df is not None and not architecture_df.empty:
                    for m_name, label in [("GCN", "GCN"), ("GraphSAGE", "SAGE 2L")]:
                        sub = architecture_df[architecture_df["Model"] == m_name]
                        if not sub.empty:
                            stages.append((label, float(sub["Validation RMSE"].iloc[0]), "Validation"))
                if pooling_df is not None and not pooling_df.empty:
                    sub = pooling_df[pooling_df["Pooling"] == "sum"]
                    if not sub.empty:
                        stages.append(("SAGE 2L Sum", float(sub["Validation RMSE"].iloc[0]), "Validation"))
                if layer_df is not None and not layer_df.empty:
                    sub = layer_df[layer_df["Layers"] == 4]
                    if not sub.empty:
                        stages.append(("SAGE 4L Sum", float(sub["Validation RMSE"].iloc[0]), "Validation"))
                if final_df is not None and not final_df.empty:
                    stages.append(("Ref Model (Test)", float(final_df["Test RMSE"].iloc[0]), "Held-Out Test"))

                if stages:
                    prog_df = pd.DataFrame(stages, columns=["Stage", "RMSE", "Split"])
                    st.markdown("**Model Progression (Task 1 Exploration → Fixed Reference Test)**")
                    if len(prog_df) >= 2:
                        start_val = prog_df["RMSE"].iloc[0]
                        best_val = prog_df[prog_df["Split"] == "Validation"]["RMSE"].min()
                        pct_drop = (1.0 - best_val / start_val) * 100
                        st.caption(
                            f"Validation RMSE dropped {pct_drop:.1f}% ({start_val:.4f} → {best_val:.4f} log S)."
                        )

                    fig_prog = px.bar(
                        prog_df,
                        x="Stage",
                        y="RMSE",
                        color="Split",
                        text_auto=".4f",
                        color_discrete_map={"Validation": "#3b82f6", "Held-Out Test": "#10b981"},
                        template="plotly_white",
                    )
                    fig_prog.update_traces(textposition="outside", cliponaxis=False)
                    fig_prog.update_layout(
                        height=170,
                        bargap=0.35,
                        margin=dict(l=8, r=8, t=22, b=18),
                        paper_bgcolor="rgba(0, 0, 0, 0)",
                        plot_bgcolor="rgba(0, 0, 0, 0)",
                        yaxis_title="RMSE",
                        xaxis_title="",
                        xaxis=dict(showgrid=False, tickfont=dict(size=9.5)),
                        yaxis=dict(
                            range=[0, float(prog_df["RMSE"].max()) * 1.28],
                            gridcolor="rgba(148, 163, 184, 0.14)",
                        ),
                        legend=dict(
                            title="",
                            orientation="h",
                            yanchor="bottom",
                            y=1.02,
                            xanchor="right",
                            x=1,
                            font=dict(size=10),
                        ),
                    )
                    st.plotly_chart(
                        fig_prog,
                        use_container_width=True,
                        config={"displayModeBar": False},
                    )
                else:
                    st.info("Run `Model_Training.py` to populate model progression metrics.")

# Tab 3: Interactive error analysis by solubility, structure, and split
with tab3:
    if show_tab3:
        if mol_preds_df is not None:
            min_sol_all = float(np.floor(mol_preds_df["Measured_logS"].min()))
            max_sol_all = float(np.ceil(mol_preds_df["Measured_logS"].max()))
            max_err_all = float(np.ceil(mol_preds_df["Absolute_Error"].max() * 10) / 10)

            def _reset_tab3_filters(sol_min, sol_max):
                default_splits = ["Train", "Validation", "Test"]
                st.session_state["tab3_splits"] = default_splits
                st.session_state["tab3_sol_range"] = (sol_min, sol_max)
                st.session_state["tab3_err_thresh"] = 0.0
                st.session_state["_saved_tab3_splits"] = default_splits
                st.session_state["_saved_tab3_sol_range"] = (sol_min, sol_max)
                st.session_state["_saved_tab3_err_thresh"] = 0.0
                st.session_state["tab3_active_idx"] = None

            saved_splits = st.session_state.get("_saved_tab3_splits", ["Train", "Validation", "Test"])
            saved_sol = st.session_state.get("_saved_tab3_sol_range", (min_sol_all, max_sol_all))
            saved_err = st.session_state.get("_saved_tab3_err_thresh", 0.0)

            # Compact unified filter + live KPI card
            with st.container(border=True):
                f1, f2, f3, f4 = st.columns([1.35, 1.3, 1.05, 0.55], gap="medium")
                with f1:
                    selected_splits = st.multiselect(
                        "Dataset Split:",
                        options=["Train", "Validation", "Test"],
                        default=saved_splits,
                        key="tab3_splits",
                    )
                with f2:
                    sol_range = st.slider(
                        "Measured Solubility Range (log S):",
                        min_value=min_sol_all,
                        max_value=max_sol_all,
                        value=saved_sol,
                        step=0.5,
                        key="tab3_sol_range",
                    )
                with f3:
                    min_abs_err = st.slider(
                        "Minimum |Error| Filter (log S):",
                        min_value=0.0,
                        max_value=max_err_all,
                        value=saved_err,
                        step=0.25,
                        key="tab3_err_thresh",
                    )
                with f4:
                    st.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)
                    st.button(
                        "Reset",
                        key="tab3_reset_btn",
                        use_container_width=True,
                        on_click=_reset_tab3_filters,
                        args=(min_sol_all, max_sol_all),
                    )

                st.session_state["_saved_tab3_splits"] = selected_splits
                st.session_state["_saved_tab3_sol_range"] = sol_range
                st.session_state["_saved_tab3_err_thresh"] = min_abs_err

                filtered_preds = mol_preds_df[
                    (mol_preds_df["Split"].isin(selected_splits))
                    & (mol_preds_df["Measured_logS"].between(sol_range[0], sol_range[1]))
                    & (mol_preds_df["Absolute_Error"] >= min_abs_err)
                ].copy()

                if not filtered_preds.empty:
                    sub_rmse = float(np.sqrt(np.mean(filtered_preds["Error (Pred - Actual)"] ** 2)))
                    sub_mae = float(filtered_preds["Absolute_Error"].mean())
                    sub_acc10 = float((filtered_preds["Absolute_Error"] <= 1.0).mean() * 100)
                    sub_max_err = float(filtered_preds["Absolute_Error"].max())

                    k1, k2, k3, k4, k5 = st.columns(5)
                    k1.metric("Molecules Shown", f"{len(filtered_preds):,} / {len(mol_preds_df):,}")
                    k2.metric("Filtered RMSE", f"{sub_rmse:.4f}")
                    k3.metric("Filtered MAE", f"{sub_mae:.4f}")
                    k4.metric("Within ±1.0 log S", f"{sub_acc10:.1f}%")
                    k5.metric("Max |Error|", f"{sub_max_err:.3f}")

            if filtered_preds.empty:
                st.warning("No molecules match the current filter combination. Click Reset or widen the sliders.")
            else:
                # Row 1: Parity Plot & Split Distribution (aligned bordered cards)
                row1_c1, row1_c2 = st.columns(2, gap="medium")

                with row1_c1:
                    with st.container(border=True):
                        hdr_a1, hdr_a2 = st.columns([2.2, 1.0])
                        with hdr_a1:
                            st.markdown("**A. Predicted vs. Measured Solubility** *(click point to inspect)*")
                        with hdr_a2:
                            show_tol_band = st.checkbox("±1.0 log S band", value=True, key="tab3_tol_band")

                        min_val = float(
                            min(filtered_preds["Measured_logS"].min(), filtered_preds["Predicted_logS"].min())
                        ) - 0.5
                        max_val = float(
                            max(filtered_preds["Measured_logS"].max(), filtered_preds["Predicted_logS"].max())
                        ) + 0.5

                        fig_parity = px.scatter(
                            filtered_preds,
                            x="Measured_logS",
                            y="Predicted_logS",
                            color="Split",
                            color_discrete_map=SPLIT_COLORS,
                            hover_name="Compound ID",
                            hover_data={
                                "smiles": True,
                                "Absolute_Error": ":.3f",
                                "Molecular Weight": ":.1f",
                                "Molecule_Index": False,
                            },
                            custom_data=["Molecule_Index"],
                            opacity=0.78,
                            template="plotly_white",
                        )
                        if show_tol_band:
                            fig_parity.add_trace(go.Scatter(
                                x=[min_val, max_val, max_val, min_val],
                                y=[min_val + 1.0, max_val + 1.0, max_val - 1.0, min_val - 1.0],
                                mode="lines",
                                fill="toself",
                                fillcolor="rgba(148, 163, 184, 0.14)",
                                line=dict(width=0),
                                hoverinfo="skip",
                                name="±1.0 Band",
                            ))
                        fig_parity.add_trace(go.Scatter(
                            x=[min_val, max_val],
                            y=[min_val, max_val],
                            mode="lines",
                            line=dict(dash="dash", color="#888888", width=1.8),
                            hoverinfo="skip",
                            name="Ideal (y=x)",
                        ))
                        fig_parity.update_layout(
                            height=295,
                            margin=dict(l=12, r=12, t=34, b=34),
                            paper_bgcolor="rgba(0, 0, 0, 0)",
                            plot_bgcolor="rgba(0, 0, 0, 0)",
                            xaxis_title="Measured Solubility (log S)",
                            yaxis_title="Predicted Solubility",
                            xaxis=dict(gridcolor="rgba(148, 163, 184, 0.14)"),
                            yaxis=dict(gridcolor="rgba(148, 163, 184, 0.14)"),
                            legend=dict(
                                title="",
                                orientation="h",
                                yanchor="bottom",
                                y=1.02,
                                xanchor="right",
                                x=1,
                                font=dict(size=11),
                            ),
                        )
                        parity_event = st.plotly_chart(
                            fig_parity,
                            use_container_width=True,
                            on_select="rerun",
                            selection_mode="points",
                            key="tab3_parity_chart",
                            config={"displayModeBar": False},
                        )

                with row1_c2:
                    with st.container(border=True):
                        st.markdown("**B. Error Distribution Across Splits**")

                        fig_box = px.box(
                            filtered_preds,
                            x="Split",
                            y="Absolute_Error",
                            color="Split",
                            color_discrete_map=SPLIT_COLORS,
                            points="outliers",
                            hover_name="Compound ID",
                            template="plotly_white",
                        )
                        fig_box.update_layout(
                            height=310,
                            margin=dict(l=12, r=12, t=34, b=34),
                            paper_bgcolor="rgba(0, 0, 0, 0)",
                            plot_bgcolor="rgba(0, 0, 0, 0)",
                            xaxis_title="Dataset Split",
                            yaxis_title="Absolute Error",
                            xaxis=dict(showgrid=False),
                            yaxis=dict(gridcolor="rgba(148, 163, 184, 0.14)"),
                            showlegend=False,
                        )
                        st.plotly_chart(
                            fig_box,
                            use_container_width=True,
                            config={"displayModeBar": False},
                        )

                # Row 2: Solubility Regimes & Molecular Characteristics (aligned bordered cards)
                row2_c1, row2_c2 = st.columns(2, gap="medium")

                with row2_c1:
                    with st.container(border=True):
                        st.markdown("**C. Errors by Solubility Level (Measured log S)**")
                        st.caption("RMSE & MAE across measured solubility regimes (n = molecules per bin).")
                        filtered_preds["Solubility Bin"] = pd.cut(
                            filtered_preds["Measured_logS"],
                            bins=[-np.inf, -6, -4, -2, 0, np.inf],
                            labels=[
                                "Very Insoluble<br>(<-6)",
                                "Low<br>(-6 to -4)",
                                "Moderate<br>(-4 to -2)",
                                "Soluble<br>(-2 to 0)",
                                "Highly Soluble<br>(>0)",
                            ],
                            include_lowest=True,
                        )
                        sol_bin_summary = (
                            filtered_preds.groupby("Solubility Bin", observed=False)
                            .agg(
                                MAE=("Absolute_Error", "mean"),
                                RMSE=("Error (Pred - Actual)", lambda x: np.sqrt(np.mean(x ** 2)) if len(x) else np.nan),
                                Count=("Compound ID", "count"),
                            )
                            .reset_index()
                        )
                        sol_bin_summary["Bin_Label"] = (
                            sol_bin_summary["Solubility Bin"].astype(str)
                            + "<br>n=" + sol_bin_summary["Count"].astype(str)
                        )
                        fig_sol_err = px.bar(
                            sol_bin_summary,
                            x="Bin_Label",
                            y=["MAE", "RMSE"],
                            barmode="group",
                            text_auto=".3f",
                            hover_data=["Count"],
                            template="plotly_white",
                        )
                        fig_sol_err.update_traces(textposition="outside", cliponaxis=False)
                        sol_max_y = float(sol_bin_summary[["MAE", "RMSE"]].max().max())
                        fig_sol_err.update_layout(
                            height=305,
                            bargap=0.28,
                            bargroupgap=0.08,
                            margin=dict(l=12, r=12, t=34, b=34),
                            paper_bgcolor="rgba(0, 0, 0, 0)",
                            plot_bgcolor="rgba(0, 0, 0, 0)",
                            xaxis_title="",
                            yaxis_title="Error",
                            xaxis=dict(showgrid=False, tickfont=dict(size=10.5)),
                            yaxis=dict(
                                range=[0, max(sol_max_y * 1.22, 0.5)] if np.isfinite(sol_max_y) else None,
                                gridcolor="rgba(148, 163, 184, 0.14)",
                            ),
                            legend=dict(
                                title="",
                                orientation="h",
                                yanchor="bottom",
                                y=1.02,
                                xanchor="right",
                                x=1,
                            ),
                        )
                        st.plotly_chart(
                            fig_sol_err,
                            use_container_width=True,
                            config={"displayModeBar": False},
                        )

                with row2_c2:
                    with st.container(border=True):
                        d_hdr1, d_hdr2 = st.columns([1.05, 1.45])
                        with d_hdr1:
                            st.markdown("**D. Errors by Feature**")
                        with d_hdr2:
                            struct_view = st.radio(
                                "Display Mode",
                                ["Binned RMSE & MAE", "Scatter Plot"],
                                horizontal=True,
                                label_visibility="collapsed",
                                key="struct_view_mode",
                            )
                        chosen_struct = st.selectbox(
                            "Molecular Characteristic",
                            DESC_COLS,
                            label_visibility="collapsed",
                            key="struct_feature_select",
                        )

                        struct_event = None
                        if struct_view == "Binned RMSE & MAE":
                            binned_tmp = filtered_preds.copy()
                            binned_tmp["Feature Bin"] = bin_descriptor(binned_tmp[chosen_struct], chosen_struct)
                            bin_summary = (
                                binned_tmp.groupby("Feature Bin", observed=False)
                                .agg(
                                    MAE=("Absolute_Error", "mean"),
                                    RMSE=("Error (Pred - Actual)", lambda x: np.sqrt(np.mean(x ** 2)) if len(x) else np.nan),
                                    Count=("Compound ID", "count"),
                                )
                                .reset_index()
                            )
                            bin_summary = bin_summary[bin_summary["Count"] > 0]
                            bin_summary["Bin_Label"] = (
                                bin_summary["Feature Bin"].astype(str)
                                + "<br>n=" + bin_summary["Count"].astype(str)
                            )
                            fig_struct = px.bar(
                                bin_summary,
                                x="Bin_Label",
                                y=["MAE", "RMSE"],
                                barmode="group",
                                text_auto=".3f",
                                hover_data=["Count"],
                                template="plotly_white",
                            )
                            fig_struct.update_traces(textposition="outside", cliponaxis=False)
                            st_max_y = float(bin_summary[["MAE", "RMSE"]].max().max())
                            fig_struct.update_layout(
                                height=295,
                                bargap=0.28,
                                bargroupgap=0.08,
                                margin=dict(l=12, r=12, t=34, b=34),
                                paper_bgcolor="rgba(0, 0, 0, 0)",
                                plot_bgcolor="rgba(0, 0, 0, 0)",
                                xaxis_title=chosen_struct,
                                yaxis_title="Error",
                                xaxis=dict(showgrid=False, tickfont=dict(size=10.5)),
                                yaxis=dict(
                                    range=[0, max(st_max_y * 1.22, 0.5)] if np.isfinite(st_max_y) else None,
                                    gridcolor="rgba(148, 163, 184, 0.14)",
                                ),
                                legend=dict(
                                    title="",
                                    orientation="h",
                                    yanchor="bottom",
                                    y=1.02,
                                    xanchor="right",
                                    x=1,
                                ),
                            )
                            st.plotly_chart(
                                fig_struct,
                                use_container_width=True,
                                config={"displayModeBar": False},
                            )
                        else:
                            fig_struct = px.scatter(
                                filtered_preds,
                                x=chosen_struct,
                                y="Absolute_Error",
                                color="Split",
                                color_discrete_map=SPLIT_COLORS,
                                hover_name="Compound ID",
                                hover_data={
                                    "Measured_logS": ":.3f",
                                    "Predicted_logS": ":.3f",
                                    "smiles": True,
                                    "Molecule_Index": False,
                                },
                                custom_data=["Molecule_Index"],
                                opacity=0.78,
                                template="plotly_white",
                            )
                            fig_struct.update_layout(
                                height=295,
                                margin=dict(l=12, r=12, t=34, b=34),
                                paper_bgcolor="rgba(0, 0, 0, 0)",
                                plot_bgcolor="rgba(0, 0, 0, 0)",
                                xaxis_title=chosen_struct,
                                yaxis_title="Absolute Error",
                                xaxis=dict(gridcolor="rgba(148, 163, 184, 0.14)"),
                                yaxis=dict(gridcolor="rgba(148, 163, 184, 0.14)"),
                                legend=dict(
                                    title="",
                                    orientation="h",
                                    yanchor="bottom",
                                    y=1.02,
                                    xanchor="right",
                                    x=1,
                                ),
                            )
                            struct_event = st.plotly_chart(
                                fig_struct,
                                use_container_width=True,
                                on_select="rerun",
                                selection_mode="points",
                                key="tab3_struct_chart",
                                config={"displayModeBar": False},
                            )

                # Track latest clicked molecule across Chart A and Chart D
                p_idx = extract_clicked_mol_index(parity_event)
                s_idx = extract_clicked_mol_index(struct_event)

                if p_idx != st.session_state.get("tab3_last_parity_idx"):
                    st.session_state["tab3_last_parity_idx"] = p_idx
                    if p_idx is not None:
                        st.session_state["tab3_active_idx"] = p_idx
                if s_idx != st.session_state.get("tab3_last_struct_idx"):
                    st.session_state["tab3_last_struct_idx"] = s_idx
                    if s_idx is not None:
                        st.session_state["tab3_active_idx"] = s_idx

                active_idx = st.session_state.get("tab3_active_idx")
                if active_idx is not None:
                    match_rows = mol_preds_df[mol_preds_df["Molecule_Index"] == active_idx]
                    if not match_rows.empty:
                        q_row = match_rows.iloc[0]
                        q_nb = compute_nearest_train_neighbors(q_row, mol_preds_df, top_k=3)
                        with st.container(border=True):
                            q_head1, q_head2, q_head3 = st.columns([2.5, 1.1, 0.7])
                            with q_head1:
                                st.markdown(
                                    f"##### Quick-Inspect Clicked Molecule: `{q_row['Compound ID']}` "
                                    f"(`{q_row['Split']}` split)"
                                )
                            with q_head2:
                                st.button(
                                    "Open in Tab 4 Deep-Dive →",
                                    key="tab3_send_tab4",
                                    type="primary",
                                    use_container_width=True,
                                    on_click=_open_in_tab4,
                                    args=(int(q_row["Molecule_Index"]), str(q_row["Compound ID"])),
                                )
                            with q_head3:
                                if st.button("Clear", key="tab3_clear_click", use_container_width=True):
                                    st.session_state["tab3_active_idx"] = None
                                    st.rerun()

                            qc1, qc2 = st.columns([1.4, 1])
                            with qc1:
                                qm1, qm2, qm3, qm4 = st.columns(4)
                                qm1.metric("Measured", f"{q_row['Measured_logS']:.3f}")
                                qm2.metric("GNN Pred", f"{q_row['Predicted_logS']:.3f}")
                                qm3.metric("Signed Error", f"{q_row['Error (Pred - Actual)']:+.3f}")
                                qm4.metric("ESOL Linear", f"{q_row[ESOL_COL]:.3f}")
                                st.info(f"Diagnosis: {diagnose_molecule(q_row, q_nb)}")
                                st.caption(
                                    f"SMILES: `{q_row['smiles']}` | MW: {q_row['Molecular Weight']:.1f} | "
                                    f"Rings: {int(q_row['Number of Rings'])} | "
                                    f"Rot. Bonds: {int(q_row['Number of Rotatable Bonds'])} | "
                                    f"PSA: {q_row['Polar Surface Area']:.1f}"
                                )
                            with qc2:
                                q_img = render_mol_image(q_row["smiles"], size=(360, 210))
                                if q_img is not None:
                                    st.image(q_img, caption=str(q_row["Compound ID"]))
        else:
            st.warning("`molecule_predictions.csv` not found. Run `Model_Training.py` first.")

# Tab 4: Deep-dive molecule inspector and test set highlights
with tab4:
    if show_tab4:
        st.html('<div id="molecule-inspector-anchor"></div>')

        if mol_preds_df is not None:
            # Apply any pending molecule selection BEFORE instantiating Tab 4 widgets
            pending_idx = st.session_state.pop("tab4_pending_mol_idx", None)
            if pending_idx is not None:
                pending_rows = mol_preds_df[mol_preds_df["Molecule_Index"] == pending_idx]
                if not pending_rows.empty:
                    target_row = pending_rows.iloc[0]
                    st.session_state["tab4_split_select"] = str(target_row["Split"])
                    st.session_state["tab4_filter_mode"] = "All Molecules"
                    st.session_state["tab4_search"] = ""
                    st.session_state["tab4_mol_select"] = make_display_label(target_row)

            # 1. Interactive Molecule Inspector (single unified bordered card)
            with st.container(border=True):
                t4_hdr1, t4_hdr2 = st.columns([3.0, 0.9])
                with t4_hdr1:
                    st.markdown("##### Interactive Molecule Inspector")
                with t4_hdr2:
                    st.button(
                        "← Back to Tab 3 Errors",
                        key="tab4_back_tab3",
                        use_container_width=True,
                        on_click=_go_to_tab,
                        args=(TAB_LABELS[2],),
                    )

                _tab4_open = getattr(tab4, "open", None)
                _tab4_is_visible = (_tab4_open if (_TABS_SUPPORTS_STATE and _tab4_open is not None) else show_tab4)
                if _tab4_is_visible:
                    _jumped_mol = st.session_state.pop("tab4_from_tab3_mol", None)
                    if _jumped_mol:
                        st.success(f"Jumped from Tab 3 to inspect `{_jumped_mol}`.")
                    if st.session_state.pop("tab4_scroll_to_inspector", False):
                        components.html(
                            """
                            <script>
                            setTimeout(function() {
                                try {
                                    const el = window.parent.document.getElementById("molecule-inspector-anchor");
                                    if (el) { el.scrollIntoView({behavior: "smooth", block: "start"}); }
                                } catch (e) {}
                            }, 150);
                            </script>
                            """,
                            height=0,
                        )

                ctrl_split, ctrl_preset, ctrl_search, ctrl_mol = st.columns([0.8, 1.25, 1.0, 1.8])

                with ctrl_split:
                    inspector_split = st.selectbox(
                        "Split:",
                        ["Test", "Validation", "Train", "All Splits"],
                        index=0,
                        key="tab4_split_select",
                    )

                with ctrl_preset:
                    filter_mode = st.selectbox(
                        "Preset:",
                        [
                            "Top 20 Worst Predictions",
                            "Top 20 Best Predictions",
                            "Highly Soluble Outliers (Measured > 0)",
                            "Reference Molecules (Phenol, Caffeine)",
                            "All Molecules",
                        ],
                        index=0,
                        key="tab4_filter_mode",
                    )

                with ctrl_search:
                    search_query = st.text_input(
                        "Search Name / SMILES:",
                        value="",
                        placeholder="hexacosane, Dimecron...",
                        key="tab4_search",
                    ).strip()

                if inspector_split == "All Splits":
                    split_df = mol_preds_df.copy()
                else:
                    split_df = mol_preds_df[mol_preds_df["Split"] == inspector_split].copy()

                fallback_note = None
                if filter_mode == "Top 20 Worst Predictions":
                    subset_df = split_df.sort_values("Absolute_Error", ascending=False).head(20)
                elif filter_mode == "Top 20 Best Predictions":
                    subset_df = split_df.sort_values("Absolute_Error", ascending=True).head(20)
                elif filter_mode == "Highly Soluble Outliers (Measured > 0)":
                    subset_df = split_df[split_df["Measured_logS"] > 0].sort_values("Absolute_Error", ascending=False)
                    if subset_df.empty:
                        fallback_note = f"No Measured > 0 molecules in {inspector_split}; showing all."
                        subset_df = split_df.sort_values("Absolute_Error", ascending=False)
                elif filter_mode == "Reference Molecules (Phenol, Caffeine)":
                    subset_df = split_df[
                        split_df["Compound ID"].str.lower().isin(["benzene", "phenol", "caffeine"])
                    ]
                    if subset_df.empty:
                        ref_all = mol_preds_df[
                            mol_preds_df["Compound ID"].str.lower().isin(["benzene", "phenol", "caffeine"])
                        ]
                        if not ref_all.empty:
                            fallback_note = f"Showing reference molecules across all splits (not in {inspector_split})."
                            subset_df = ref_all
                        else:
                            subset_df = split_df.sort_values("Absolute_Error", ascending=False)
                else:
                    subset_df = split_df.sort_values("Absolute_Error", ascending=False)

                if search_query:
                    split_mask = (
                        split_df["Compound ID"].astype(str).str.contains(search_query, case=False, na=False)
                        | split_df["smiles"].astype(str).str.contains(search_query, case=False, na=False)
                    )
                    matched_split = split_df[split_mask].sort_values("Absolute_Error", ascending=False)
                    if not matched_split.empty:
                        subset_df = matched_split
                        fallback_note = None
                    else:
                        all_mask = (
                            mol_preds_df["Compound ID"].astype(str).str.contains(search_query, case=False, na=False)
                            | mol_preds_df["smiles"].astype(str).str.contains(search_query, case=False, na=False)
                        )
                        matched_all = mol_preds_df[all_mask].sort_values("Absolute_Error", ascending=False)
                        if not matched_all.empty:
                            fallback_note = f"No '{search_query}' in {inspector_split}; showing matches across all splits."
                            subset_df = matched_all
                        else:
                            st.warning(f"No molecule matched '{search_query}'.")

                subset_df = subset_df.copy()
                subset_df["Display_Label"] = subset_df.apply(make_display_label, axis=1)
                label_options = subset_df["Display_Label"].tolist()

                if st.session_state.get("tab4_mol_select") not in label_options and label_options:
                    st.session_state["tab4_mol_select"] = label_options[0]

                with ctrl_mol:
                    selected_label = st.selectbox(
                        "Molecule:",
                        label_options,
                        key="tab4_mol_select",
                    )

                if fallback_note:
                    st.caption(fallback_note)

                mol_row = subset_df[subset_df["Display_Label"] == selected_label].iloc[0]
                current_mol_idx = int(mol_row["Molecule_Index"])
                neighbors_df = compute_nearest_train_neighbors(mol_row, mol_preds_df, top_k=3)

                esol_pred = float(mol_row[ESOL_COL])
                esol_err = abs(esol_pred - float(mol_row["Measured_logS"]))
                gnn_err = float(mol_row["Absolute_Error"])
                err_diff = esol_err - gnn_err

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Measured (log S)", f"{mol_row['Measured_logS']:.3f}")
                m2.metric("GNN Predicted (log S)", f"{mol_row['Predicted_logS']:.3f}")
                esol_delta_text = (
                    f"+{err_diff:.3f} better than ESOL"
                    if err_diff >= 0
                    else f"{err_diff:.3f} worse than ESOL"
                )
                m3.metric(
                    "GNN Signed Error",
                    f"{mol_row['Error (Pred - Actual)']:+.3f}",
                    delta=esol_delta_text,
                    delta_color="normal",
                )
                m4.metric("ESOL Linear Pred", f"{esol_pred:.3f}")

                st.info(f"**Diagnosis:** {diagnose_molecule(mol_row, neighbors_df)}")

                insp_col1, insp_col2 = st.columns([1.22, 0.95], gap="medium")

                with insp_col1:
                    st.caption(
                        f"**ID:** `{mol_row['Compound ID']}` | **Split:** `{mol_row['Split']}` | "
                        f"**Index:** `{mol_row['Molecule_Index']}` | **SMILES:** `{mol_row['smiles']}`"
                    )

                    desc_df = pd.DataFrame([{
                        "MW": round(float(mol_row["Molecular Weight"]), 1),
                        "PSA": round(float(mol_row["Polar Surface Area"]), 1),
                        "Rings": int(mol_row["Number of Rings"]),
                        "H-Donors": int(mol_row["Number of H-Bond Donors"]),
                        "Rot. Bonds": int(mol_row["Number of Rotatable Bonds"]),
                        "Min Deg.": int(mol_row["Minimum Degree"]),
                    }])
                    st.dataframe(desc_df, use_container_width=True, hide_index=True, height=74)

                    st.markdown("**Nearest Training References (Top 3 by Property Similarity)**")
                    if not neighbors_df.empty:
                        st.dataframe(neighbors_df, use_container_width=True, hide_index=True, height=144)
                        st.caption(
                            "**Reading Guide:** **Descriptor Dist** (< 0.5 = strong support; > 1.8 = extrapolation risk). "
                            "**Tanimoto Sim** (0.0 = distinct; 1.0 = identical structure)."
                        )

                with insp_col2:
                    st.markdown("**2D Structure (RDKit)**")
                    img = render_mol_image(mol_row["smiles"], size=(400, 260))
                    if img is not None:
                        st.image(img, caption=str(mol_row["Compound ID"]), use_container_width=True)
                    elif RDKIT_AVAILABLE:
                        st.warning("Could not parse SMILES with RDKit.")
                    else:
                        st.info("Install `rdkit` to display 2D molecular structures.")

            # 2. Clickable Test Highlights Table (bordered card)
            test_only = mol_preds_df[mol_preds_df["Split"] == "Test"].copy()
            show_cols = [
                "Compound ID", "Measured_logS", "Predicted_logS",
                "Error (Pred - Actual)", "Absolute_Error",
                "Molecular Weight", "Number of Rings", "Polar Surface Area", "smiles",
            ]
            rename_map = {
                "Measured_logS": "Measured",
                "Predicted_logS": "Predicted",
                "Error (Pred - Actual)": "Signed Err",
                "Absolute_Error": "|Error|",
                "Molecular Weight": "MW",
                "Number of Rings": "Rings",
                "Polar Surface Area": "PSA",
            }

            with st.container(border=True):
                st.markdown("**Test Set Highlights** *(click any row to load in the inspector above)*")
                tbl_t1, tbl_t2 = st.tabs([
                    "Top 5 Worst Test Failures",
                    "Top 5 Most Accurate Test Predictions",
                ])

                def _handle_table_click(event_obj, source_df, state_key):
                    sel = getattr(event_obj, "selection", None)
                    rows = getattr(sel, "rows", None) if sel is not None else None
                    if not rows:
                        st.session_state[state_key] = None
                        return
                    chosen_idx = int(source_df.iloc[rows[0]]["Molecule_Index"])
                    if (
                        chosen_idx != st.session_state.get(state_key)
                        and chosen_idx != current_mol_idx
                    ):
                        st.session_state[state_key] = chosen_idx
                        st.session_state["tab4_pending_mol_idx"] = chosen_idx
                        st.rerun()

                with tbl_t1:
                    worst5_src = test_only.sort_values("Absolute_Error", ascending=False).head(5).reset_index(drop=True)
                    ev_worst = st.dataframe(
                        worst5_src[show_cols].rename(columns=rename_map),
                        use_container_width=True,
                        hide_index=True,
                        height=212,
                        on_select="rerun",
                        selection_mode="single-row",
                        key="tab4_tbl_worst",
                    )
                    _handle_table_click(ev_worst, worst5_src, "tab4_last_tbl_worst")

                with tbl_t2:
                    best5_src = test_only.sort_values("Absolute_Error", ascending=True).head(5).reset_index(drop=True)
                    ev_best = st.dataframe(
                        best5_src[show_cols].rename(columns=rename_map),
                        use_container_width=True,
                        hide_index=True,
                        height=212,
                        on_select="rerun",
                        selection_mode="single-row",
                        key="tab4_tbl_best",
                    )
                    _handle_table_click(ev_best, best5_src, "tab4_last_tbl_best")

            # 3. Summarized Takeaway Cards (short, balanced 3-bullet cards)
            worst_mol = test_only.sort_values("Absolute_Error", ascending=False).iloc[0]
            best_mol = test_only.sort_values("Absolute_Error", ascending=True).iloc[0]
            test_rmse = float(np.sqrt(np.mean(test_only["Error (Pred - Actual)"] ** 2)))
            test_mae = float(test_only["Absolute_Error"].mean())
            acc_10 = float((test_only["Absolute_Error"] <= 1.0).mean() * 100)
            n_outliers = int((test_only["Absolute_Error"] > 2.0).sum())

            sum_c1, sum_c2, sum_c3 = st.columns(3, gap="medium")
            with sum_c1:
                with st.container(border=True):
                    st.markdown("**Where It Excels**")
                    st.markdown(
                        f"- **{acc_10:.1f}%** within ±1.0 log S (MAE `{test_mae:.4f}`).\n"
                        f"- Best in dense middle range (`-4 to 0`, MW `< 250`).\n"
                        f"- Top test hit: **`{best_mol['Compound ID']}`** (`{best_mol['Error (Pred - Actual)']:+.3f}`)."
                    )

            with sum_c2:
                with st.container(border=True):
                    st.markdown("**Main Failure Modes**")
                    st.markdown(
                        f"- Only **{n_outliers}/{len(test_only)}** test errors exceed `2.0` log S.\n"
                        f"- Worst outlier: **`{worst_mol['Compound ID']}`** (`{worst_mol['Error (Pred - Actual)']:+.3f}`).\n"
                        f"- Hardest cases: sparse tails (`<-6`, `>0`) & heavy rings."
                    )

            with sum_c3:
                with st.container(border=True):
                    st.markdown("**Phase 2 Reference Model**")
                    st.markdown(
                        f"- **Model:** 3-layer ResGatedGraphConv (Sum Pool, dim=32).\n"
                        f"- **Score:** `{test_rmse:.4f}` Test RMSE (Scaffold Split, 902/113/113).\n"
                        f"- **Next:** Graph XAI fidelity & RDKit atom overlays."
                    )
        else:
            st.warning("`molecule_predictions.csv` not found. Run `Model_Training.py` first.")


# Tab 5: Task 2 - Shapley Value Sampling Explanations & Fidelity Evaluation
# Tab 5: Task 2 - Shapley Value Sampling Explanations & Fidelity Evaluation
with tab5:
    if show_tab5:
        if task2_df is not None and not task2_df.empty:
            # Dataset split selector (defaults to Test for Task 2 evaluation)
            hdr_c1, hdr_c2 = st.columns([3.0, 1.0])
            with hdr_c2:
                has_split_col = "Split" in task2_df.columns
                split_opts = ["Test", "Validation", "Train", "All Splits"] if has_split_col else ["Test"]
                t5_split = st.selectbox(
                    "Dataset Split:",
                    options=split_opts,
                    index=0,
                    key="tab5_split_select",
                )

            if has_split_col and t5_split != "All Splits":
                t5_df = task2_df[task2_df["Split"] == t5_split].copy()
            else:
                t5_df = task2_df.copy()
            task2_df = t5_df

            with hdr_c1:
                st.caption(
                    f"Method: **Captum Shapley Value Sampling** (`n_samples=25`, atom-level grouping of 11 features, "
                    f"all-zero node baseline, fixed bonds) | Fidelity: **Top 20% atoms** (min 1) vs. 10 equal-size random masks | "
                    f"Stability: **3 seeds (42, 43, 44)** across **{len(task2_df):,} {t5_split}** molecules."
                )

            # 1. Top KPI Row
            with st.container(border=True):
                k1, k2, k3, k4, k5 = st.columns(5)
                mean_fp = float(task2_df["Fidelity_Plus"].mean())
                mean_rfp = float(task2_df["Rand_Fidelity_Plus"].mean())
                beat_fp = float((task2_df["Fidelity_Plus_Gain"] > 0).mean() * 100)

                mean_fm = float(task2_df["Fidelity_Minus"].mean())
                mean_rfm = float(task2_df["Rand_Fidelity_Minus"].mean())
                beat_fm = float((task2_df["Fidelity_Minus_Gain"] > 0).mean() * 100)

                mean_stab = float(task2_df["Stability_Spearman"].mean())
                mean_std = float(task2_df["Stability_Std"].mean())

                k1.metric("Mean Fidelity+ (↑)", f"{mean_fp:.4f}", delta=f"+{mean_fp - mean_rfp:.4f} vs Random")
                k2.metric("Beats Random (Fid+)", f"{beat_fp:.1f}%", delta=f"Random: {mean_rfp:.4f}", delta_color="off")
                k3.metric(
                    "Mean Fidelity- (↓)",
                    f"{mean_fm:.4f}",
                    delta=f"{mean_fm - mean_rfm:+.4f} vs Random",
                    delta_color="inverse",
                )
                k4.metric("Beats Random (Fid-)", f"{beat_fm:.1f}%", delta=f"Random: {mean_rfm:.4f}", delta_color="off")
                k5.metric("Run Stability (ρ)", f"{mean_stab:.4f}", delta=f"Mean Std: {mean_std:.4f}", delta_color="off")

            # 2. Global Evaluation Row: Fidelity vs Random + Fidelity vs Prediction Error
            t5_row1_c1, t5_row1_c2 = st.columns(2, gap="medium")

            with t5_row1_c1:
                with st.container(border=True):
                    st.markdown("**A. Regression Fidelity: Shapley vs. Equal-Size Random Masks**")
                    st.caption("Fidelity+ (higher = better removal impact) | Fidelity− (lower = better retention).")

                    fid_long = pd.concat([
                        pd.DataFrame({
                            "Metric": "Fidelity+ (Remove Top 20%)",
                            "Method": "Shapley",
                            "Prediction Change (log S)": task2_df["Fidelity_Plus"],
                            "Compound ID": task2_df["Compound ID"],
                        }),
                        pd.DataFrame({
                            "Metric": "Fidelity+ (Remove Top 20%)",
                            "Method": "Random Baseline",
                            "Prediction Change (log S)": task2_df["Rand_Fidelity_Plus"],
                            "Compound ID": task2_df["Compound ID"],
                        }),
                        pd.DataFrame({
                            "Metric": "Fidelity- (Keep Top 20%)",
                            "Method": "Shapley",
                            "Prediction Change (log S)": task2_df["Fidelity_Minus"],
                            "Compound ID": task2_df["Compound ID"],
                        }),
                        pd.DataFrame({
                            "Metric": "Fidelity- (Keep Top 20%)",
                            "Method": "Random Baseline",
                            "Prediction Change (log S)": task2_df["Rand_Fidelity_Minus"],
                            "Compound ID": task2_df["Compound ID"],
                        }),
                    ], ignore_index=True)

                    fig_fid_cmp = px.box(
                        fid_long,
                        x="Metric",
                        y="Prediction Change (log S)",
                        color="Method",
                        color_discrete_map={"Shapley": "#10b981", "Random Baseline": "#64748b"},
                        points="outliers",
                        hover_name="Compound ID",
                        template="plotly_white",
                    )
                    fig_fid_cmp.update_layout(
                        height=300,
                        margin=dict(l=12, r=12, t=28, b=28),
                        paper_bgcolor="rgba(0, 0, 0, 0)",
                        plot_bgcolor="rgba(0, 0, 0, 0)",
                        xaxis_title="",
                        yaxis=dict(gridcolor="rgba(148, 163, 184, 0.14)"),
                        legend=dict(
                            title="",
                            orientation="h",
                            yanchor="bottom",
                            y=1.02,
                            xanchor="right",
                            x=1,
                        ),
                    )
                    st.plotly_chart(fig_fid_cmp, use_container_width=True, config={"displayModeBar": False})

            with t5_row1_c2:
                with st.container(border=True):
                    err_hdr1, err_hdr2 = st.columns([1.4, 1.1])
                    with err_hdr1:
                        st.markdown("**B. Explanation Quality vs. Prediction Error**")
                    with err_hdr2:
                        y_eval_metric = st.selectbox(
                            "Y-Axis Metric",
                            [
                                "Fidelity_Plus_Gain",
                                "Fidelity_Plus",
                                "Fidelity_Minus",
                                "Fidelity_Minus_Gain",
                                "Stability_Spearman",
                            ],
                            index=0,
                            label_visibility="collapsed",
                            key="tab5_err_metric",
                        )

                    plot_t5 = task2_df.copy()
                    plot_t5["Error Regime"] = pd.cut(
                        plot_t5["Absolute_Error"],
                        bins=[-np.inf, 0.5, 1.5, np.inf],
                        labels=["Accurate (≤0.5)", "Moderate (0.5–1.5)", "Inaccurate (>1.5)"],
                    )
                    corr_val = float(plot_t5["Absolute_Error"].corr(plot_t5[y_eval_metric], method="spearman"))
                    st.caption(
                        f"Click any point to inspect its atom attributions below | "
                        f"Spearman ρ (`|Error|` vs `{y_eval_metric}`): **{corr_val:+.3f}**"
                    )

                    fig_err_fid = px.scatter(
                        plot_t5,
                        x="Absolute_Error",
                        y=y_eval_metric,
                        color="Error Regime",
                        color_discrete_map={
                            "Accurate (≤0.5)": "#10b981",
                            "Moderate (0.5–1.5)": "#f59e0b",
                            "Inaccurate (>1.5)": "#ef4444",
                        },
                        hover_name="Compound ID",
                        hover_data={
                            "Measured_logS": ":.3f",
                            "Predicted_logS": ":.3f",
                            "Num_Atoms": True,
                            "Molecule_Index": False,
                        },
                        custom_data=["Molecule_Index"],
                        opacity=0.82,
                        template="plotly_white",
                    )
                    fig_err_fid.update_layout(
                        height=280,
                        margin=dict(l=12, r=12, t=24, b=28),
                        paper_bgcolor="rgba(0, 0, 0, 0)",
                        plot_bgcolor="rgba(0, 0, 0, 0)",
                        xaxis_title="Model |Error| (log S)",
                        yaxis_title=y_eval_metric.replace("_", " "),
                        xaxis=dict(gridcolor="rgba(148, 163, 184, 0.14)"),
                        yaxis=dict(gridcolor="rgba(148, 163, 184, 0.14)"),
                        legend=dict(
                            title="",
                            orientation="h",
                            yanchor="bottom",
                            y=1.02,
                            xanchor="right",
                            x=1,
                            font=dict(size=10.5),
                        ),
                    )
                    t5_scatter_ev = st.plotly_chart(
                        fig_err_fid,
                        use_container_width=True,
                        on_select="rerun",
                        selection_mode="points",
                        key="tab5_err_scatter",
                        config={"displayModeBar": False},
                    )
                    clicked_t5_idx = extract_clicked_mol_index(t5_scatter_ev)
                    if clicked_t5_idx is not None and clicked_t5_idx != st.session_state.get("tab5_last_clicked_idx"):
                        st.session_state["tab5_last_clicked_idx"] = clicked_t5_idx
                        st.session_state["tab5_pending_mol_idx"] = clicked_t5_idx
                        st.rerun()

            # 3. Accurate vs. Inaccurate Regime Comparison Table
            with st.container(border=True):
                st.markdown("**C. Explanation Quality Across Prediction Accuracy Regimes**")
                regime_summary = (
                    plot_t5.groupby("Error Regime", observed=False)
                    .agg(
                        Molecules=("Compound ID", "count"),
                        Mean_Abs_Err=("Absolute_Error", "mean"),
                        Mean_Fid_Plus=("Fidelity_Plus", "mean"),
                        Mean_Fid_Plus_Gain=("Fidelity_Plus_Gain", "mean"),
                        Mean_Fid_Minus=("Fidelity_Minus", "mean"),
                        Mean_Stability=("Stability_Spearman", "mean"),
                    )
                    .reset_index()
                    .rename(columns={
                        "Mean_Abs_Err": "Mean |Error|",
                        "Mean_Fid_Plus": "Mean Fidelity+",
                        "Mean_Fid_Plus_Gain": "Mean Fid+ Gain",
                        "Mean_Fid_Minus": "Mean Fidelity-",
                        "Mean_Stability": "Mean Stability (ρ)",
                    })
                )
                for col in ["Mean |Error|", "Mean Fidelity+", "Mean Fid+ Gain", "Mean Fidelity-", "Mean Stability (ρ)"]:
                    regime_summary[col] = regime_summary[col].round(4)
                st.dataframe(regime_summary, use_container_width=True, hide_index=True, height=144)

            # 4. Interactive Molecule Explanation Inspector
            pending_t5 = st.session_state.pop("tab5_pending_mol_idx", None)
            if pending_t5 is not None:
                m_rows = task2_df[task2_df["Molecule_Index"] == pending_t5]
                if not m_rows.empty:
                    r0 = m_rows.iloc[0]
                    st.session_state["tab5_preset"] = "All Filtered Molecules"
                    st.session_state["tab5_mol_select"] = (
                        f"{r0['Compound ID']} | |Err| {r0['Absolute_Error']:.2f} | "
                        f"Fid+Gain {r0['Fidelity_Plus_Gain']:+.2f}"
                    )

            with st.container(border=True):
                st.markdown("##### Interactive Atom-Level Shapley Inspector")
                c_pre, c_sel = st.columns([1.1, 2.0])
                with c_pre:
                    t5_preset = st.selectbox(
                        "Filter Preset:",
                        [
                            "Strongest Fidelity+ Gain (Top 15)",
                            "Weakest Fidelity+ Gain (Bottom 15)",
                            "Top 15 Worst Model Predictions",
                            "Top 15 Most Accurate Predictions",
                            "Lowest Stability (Bottom 15)",
                            "All Filtered Molecules",
                        ],
                        index=0,
                        key="tab5_preset",
                    )

                if t5_preset == "Strongest Fidelity+ Gain (Top 15)":
                    t5_sub = task2_df.sort_values("Fidelity_Plus_Gain", ascending=False).head(15)
                elif t5_preset == "Weakest Fidelity+ Gain (Bottom 15)":
                    t5_sub = task2_df.sort_values("Fidelity_Plus_Gain", ascending=True).head(15)
                elif t5_preset == "Top 15 Worst Model Predictions":
                    t5_sub = task2_df.sort_values("Absolute_Error", ascending=False).head(15)
                elif t5_preset == "Top 15 Most Accurate Predictions":
                    t5_sub = task2_df.sort_values("Absolute_Error", ascending=True).head(15)
                elif t5_preset == "Lowest Stability (Bottom 15)":
                    t5_sub = task2_df.sort_values("Stability_Spearman", ascending=True).head(15)
                else:
                    t5_sub = task2_df.sort_values("Fidelity_Plus_Gain", ascending=False)

                t5_sub = t5_sub.copy()
                t5_sub["Label"] = t5_sub.apply(
                    lambda r: (
                        f"{r['Compound ID']} | |Err| {r['Absolute_Error']:.2f} | "
                        f"Fid+Gain {r['Fidelity_Plus_Gain']:+.2f}"
                    ),
                    axis=1,
                )
                t5_labels = t5_sub["Label"].tolist()
                if st.session_state.get("tab5_mol_select") not in t5_labels and t5_labels:
                    st.session_state["tab5_mol_select"] = t5_labels[0]

                with c_sel:
                    sel_t5_label = st.selectbox("Select Molecule:", t5_labels, key="tab5_mol_select")

                sel_row = t5_sub[t5_sub["Label"] == sel_t5_label].iloc[0]
                sel_mol_idx = int(sel_row["Molecule_Index"])
                attr_entry = task2_attrs.get(str(sel_mol_idx), {}) if task2_attrs else {}
                atoms_list = attr_entry.get("atoms", [])
                scores_list = attr_entry.get("scores", [])

                m1, m2, m3, m4, m5, m6 = st.columns(6)
                m1.metric("Measured", f"{sel_row['Measured_logS']:.3f}")
                m2.metric("Predicted", f"{sel_row['Predicted_logS']:.3f}")
                m3.metric("Signed Err", f"{sel_row['Error (Pred - Actual)']:+.3f}")
                m4.metric("Fidelity+ (↑)", f"{sel_row['Fidelity_Plus']:.3f}", delta=f"Rand {sel_row['Rand_Fidelity_Plus']:.3f}", delta_color="off")
                m5.metric("Fidelity- (↓)", f"{sel_row['Fidelity_Minus']:.3f}", delta=f"Rand {sel_row['Rand_Fidelity_Minus']:.3f}", delta_color="off")
                m6.metric("Stability (ρ)", f"{sel_row['Stability_Spearman']:.3f}")

                vis_c1, vis_c2 = st.columns([1.05, 1.2], gap="medium")
                with vis_c1:
                    st.markdown("**2D Structure with Signed Shapley Overlay**")
                    st.caption("Blue = pushes predicted log S higher (+) | Red = pushes predicted log S lower (−).")
                    if scores_list:
                        img_attr = render_mol_shapley_image(sel_row["smiles"], scores_list, size=(420, 260))
                        if img_attr is not None:
                            st.image(img_attr, caption=f"{sel_row['Compound ID']} ({sel_row['Num_Atoms']} atoms, Top-{sel_row['TopK_Atoms']} masked)", use_container_width=True)
                    else:
                        st.info("Atom attribution scores unavailable for this molecule.")
                    st.caption(
                        f"**Additivity Check:** Baseline (`{sel_row['Baseline_Pred']:.3f}`) + "
                        f"Σ Atom Shapley (`{sel_row['Sum_Atom_Scores']:+.3f}`) = "
                        f"`{sel_row['Baseline_Pred'] + sel_row['Sum_Atom_Scores']:.3f}` "
                        f"(Model Pred: `{sel_row['Predicted_logS']:.3f}`)"
                    )

                with vis_c2:
                    st.markdown("**Top Atom Attributions (Signed Shapley Values)**")
                    if atoms_list and scores_list:
                        atom_df = pd.DataFrame({
                            "Atom": [f"#{i} ({sym})" for i, sym in enumerate(atoms_list)],
                            "Shapley": scores_list,
                            "Abs_Shapley": np.abs(scores_list),
                        }).sort_values("Abs_Shapley", ascending=False).head(14).iloc[::-1]

                        atom_df["Direction"] = np.where(atom_df["Shapley"] >= 0, "Increases log S (+)", "Decreases log S (−)")
                        fig_atom = px.bar(
                            atom_df,
                            x="Shapley",
                            y="Atom",
                            orientation="h",
                            color="Direction",
                            color_discrete_map={
                                "Increases log S (+)": "#3b82f6",
                                "Decreases log S (−)": "#ef4444",
                            },
                            text_auto=".3f",
                            template="plotly_white",
                        )
                        fig_atom.update_traces(textposition="outside", cliponaxis=False)
                        fig_atom.add_vline(x=0, line_color="#94a3b8", line_width=1)
                        fig_atom.update_layout(
                            height=300,
                            margin=dict(l=8, r=28, t=28, b=24),
                            paper_bgcolor="rgba(0, 0, 0, 0)",
                            plot_bgcolor="rgba(0, 0, 0, 0)",
                            xaxis_title="Atom Shapley Value (log S)",
                            yaxis_title="",
                            xaxis=dict(gridcolor="rgba(148, 163, 184, 0.14)"),
                            legend=dict(
                                title="",
                                orientation="h",
                                yanchor="bottom",
                                y=1.02,
                                xanchor="right",
                                x=1,
                            ),
                        )
                        st.plotly_chart(fig_atom, use_container_width=True, config={"displayModeBar": False})

            # 5. Clickable Stronger vs. Weaker Explanation Highlights
            t5_cols = [
                "Compound ID", "Measured_logS", "Predicted_logS", "Absolute_Error",
                "Num_Atoms", "Fidelity_Plus", "Rand_Fidelity_Plus", "Fidelity_Plus_Gain",
                "Fidelity_Minus", "Stability_Spearman",
            ]
            t5_rename = {
                "Measured_logS": "Measured",
                "Predicted_logS": "Predicted",
                "Absolute_Error": "|Error|",
                "Num_Atoms": "Atoms",
                "Fidelity_Plus": "Fid+",
                "Rand_Fidelity_Plus": "Rand Fid+",
                "Fidelity_Plus_Gain": "Fid+ Gain",
                "Fidelity_Minus": "Fid-",
                "Stability_Spearman": "Stability ρ",
            }
            with st.container(border=True):
                st.markdown("**Stronger vs. Weaker Explanation Examples** *(click any row to inspect above)*")
                hl_t1, hl_t2 = st.tabs([
                    "Top 5 Strongest Explanations (Highest Fid+ Gain)",
                    "Top 5 Weakest Explanations (Lowest Fid+ Gain)",
                ])

                def _handle_t5_click(ev_obj, src_df, state_key):
                    sel = getattr(ev_obj, "selection", None)
                    rows = getattr(sel, "rows", None) if sel is not None else None
                    if not rows:
                        st.session_state[state_key] = None
                        return
                    chosen_idx = int(src_df.iloc[rows[0]]["Molecule_Index"])
                    if chosen_idx != st.session_state.get(state_key) and chosen_idx != sel_mol_idx:
                        st.session_state[state_key] = chosen_idx
                        st.session_state["tab5_pending_mol_idx"] = chosen_idx
                        st.rerun()

                with hl_t1:
                    strong5 = task2_df.sort_values("Fidelity_Plus_Gain", ascending=False).head(5).reset_index(drop=True)
                    ev_s5 = st.dataframe(
                        strong5[t5_cols].rename(columns=t5_rename),
                        use_container_width=True,
                        hide_index=True,
                        height=212,
                        on_select="rerun",
                        selection_mode="single-row",
                        key="tab5_tbl_strong",
                    )
                    _handle_t5_click(ev_s5, strong5, "tab5_last_strong")

                with hl_t2:
                    weak5 = task2_df.sort_values("Fidelity_Plus_Gain", ascending=True).head(5).reset_index(drop=True)
                    ev_w5 = st.dataframe(
                        weak5[t5_cols].rename(columns=t5_rename),
                        use_container_width=True,
                        hide_index=True,
                        height=212,
                        on_select="rerun",
                        selection_mode="single-row",
                        key="tab5_tbl_weak",
                    )
                    _handle_t5_click(ev_w5, weak5, "tab5_last_weak")
        else:
            st.warning("`task2_shapley_eval.csv` not found. Run `python task2_explanations.py` first.")