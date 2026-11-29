# Run: streamlit run Task1_dashboard.py

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

try:
    from rdkit import Chem, DataStructs
    from rdkit.Chem import AllChem, Draw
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
</style>
""")

st.title("Molecular Solubility Dashboard")
st.caption("ESOL Dataset (Delaney, 2004) | GNN Model Comparison and Error Analysis")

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


def render_metric_bar(data, x_col, metric, title, x_label, height=340, as_str=False):
    plot_df = data.copy()
    if as_str:
        plot_df[x_col] = plot_df[x_col].astype(str)

    fig = px.bar(
        plot_df,
        x=x_col,
        y=metric,
        color=x_col,
        text_auto=".4f",
        title=title,
        template="plotly_white",
    )
    fig.update_layout(
        height=height,
        showlegend=False,
        yaxis_title=f"{metric} (log S)",
        xaxis_title=x_label,
    )
    st.plotly_chart(fig, use_container_width=True)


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

# Project overview and summary metrics
with st.expander("Project Overview & Current Best Model Performance", expanded=False):
    st.write(
        "Summary of Task 1 (model training and comparison) and Question 1 (error analysis) "
        "for predicting aqueous solubility ($\\log S$ in mol/L) from molecular graphs on the ESOL dataset."
    )

    total_col, train_col, val_col, test_col, seed_col = st.columns(5)
    total_col.metric("Total Molecules", f"{len(df):,}" if not df.empty else "1,128")
    train_col.metric("Training Split (70%)", "789")
    val_col.metric("Validation Split (15%)", "169")
    test_col.metric("Test Split (15%)", "170")
    seed_col.metric("Random Seed", "42")

    st.divider()
    st.markdown("##### Best Model Performance (GraphSAGE, Sum Pooling, 64 Hidden, 4 Layers)")

    if final_df is not None:
        result = final_df.iloc[0]
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Test RMSE (log S)", f"{result['Test RMSE']:.4f} log S")
        c2.metric("Test MAE (log S)", f"{result['Test MAE']:.4f} log S")
        c3.metric("Test R²", f"{result['Test R2']:.4f}")
        c4.metric("Within ±0.5 log S", f"{result['Accuracy ±0.5 (%)']:.2f}%")
        c5.metric("Within ±1.0 log S", f"{result['Accuracy ±1.0 (%)']:.2f}%")
    else:
        st.info("Run `model_training.py` to generate `final_model_results.csv`.")

tab1, tab2, tab3, tab4 = st.tabs([
    "Task 1: Model & Hyperparameter Comparisons",
    "Task 1: Data Split & Training Curves",
    "Question 1: Errors by Solubility, Structure & Split",
    "Question 1: Molecule Inspector & Overall Results",
])

# Tab 1: Model architecture, pooling, and hyperparameter comparisons
with tab1:
    st.subheader("Core Architecture, Pooling & Hidden Size")

    ctrl_col, _ = st.columns([1, 2])
    with ctrl_col:
        selected_metric = st.selectbox(
            "Evaluation Metric (log S):",
            options=["Validation RMSE", "Validation MAE"],
            index=0,
            key="global_tab1_metric",
        )

    col_a, col_b, col_c = st.columns(3)

    with col_a:
        st.markdown("##### 1. GNN Architecture Comparison")
        if architecture_df is not None:
            render_metric_bar(
                architecture_df, "Model", selected_metric,
                "GCN vs GraphSAGE vs GAT", "GNN Architecture", height=350,
            )
        else:
            st.warning("`gnn_architecture_comparison.csv` not found.")

    with col_b:
        st.markdown("##### 2. GraphSAGE Pooling Comparison")
        if pooling_df is not None:
            render_metric_bar(
                pooling_df, "Pooling", selected_metric,
                "Mean vs Max vs Sum Pooling", "Pooling Method", height=350,
            )
        else:
            st.warning("`graphsage_pooling_comparison.csv` not found.")

    with col_c:
        st.markdown("##### 3. Hidden Dimension Comparison")
        if hidden_df is not None:
            render_metric_bar(
                hidden_df, "Hidden Channels", selected_metric,
                "GraphSAGE: 64 vs 128 Channels", "Hidden Channels", height=350, as_str=True,
            )
        else:
            st.warning("`hidden_dimension_comparison.csv` not found.")

    st.divider()
    st.subheader("Hyperparameter Sensitivity (Layers, Learning Rate & Dropout)")
    col_d, col_e, col_f = st.columns(3)

    with col_d:
        st.markdown("##### 4. Number of GNN Layers (2 vs 3 vs 4)")
        if layer_df is not None:
            render_metric_bar(
                layer_df, "Layers", selected_metric,
                "Effect of Message-Passing Depth", "Number of Layers", as_str=True,
            )
        else:
            st.info("Run `model_training.py` to generate `layer_comparison.csv`.")

    with col_e:
        st.markdown("##### 5. Learning Rate (0.0005 vs 0.001 vs 0.005)")
        if lr_df is not None:
            render_metric_bar(
                lr_df, "Learning Rate", selected_metric,
                "Effect of Adam Learning Rate", "Learning Rate", as_str=True,
            )
        else:
            st.info("Run `model_training.py` to generate `learning_rate_comparison.csv`.")

    with col_f:
        st.markdown("##### 6. Dropout Regularization (0.0 vs 0.2 vs 0.4)")
        if dropout_df is not None:
            render_metric_bar(
                dropout_df, "Dropout", selected_metric,
                "Effect of Dropout Rate", "Dropout Probability", as_str=True,
            )
        else:
            st.info("Run `model_training.py` to generate `dropout_comparison.csv`.")


# Tab 2: Split comparison and training curves
with tab2:
    col_s1, col_s2 = st.columns([1.15, 1])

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
                title="Model Comparison Within Each Data Split",
                template="plotly_white",
            )
            fig_split.update_layout(height=380, yaxis_title=split_metric)
            st.plotly_chart(fig_split, use_container_width=True)
            st.dataframe(split_comp_df, use_container_width=True, hide_index=True)
        else:
            st.info("Run `model_training.py` to generate `split_comparison.csv`.")

    with col_s2:
        st.subheader("Training & Validation Curves")
        st.caption("100 epochs (Seed 42) for the selected 4-layer GraphSAGE (Sum Pool) model.")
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
                x=curves_df["Epoch"], y=curves_df[y_cols[0]], mode="lines", name="Train"
            ))
            fig_curve.add_trace(go.Scatter(
                x=curves_df["Epoch"], y=curves_df[y_cols[1]], mode="lines", name="Validation"
            ))
            fig_curve.add_vline(
                x=int(best_row["Epoch"]),
                line_dash="dash",
                line_color="green",
                annotation_text=f"Best Epoch ({int(best_row['Epoch'])})",
            )
            fig_curve.update_layout(
                title=f"Training vs. Validation {loss_unit}",
                xaxis_title="Epoch",
                yaxis_title=loss_unit,
                template="plotly_white",
                height=420,
            )
            st.plotly_chart(fig_curve, use_container_width=True)
        else:
            st.warning("`final_training_curves.csv` not found. Run `model_training.py` first.")

# Tab 3: Error analysis by solubility, structure, and split
with tab3:
    st.subheader("Question 1: Where does the model perform well, and where does it fail?")

    if mol_preds_df is not None:
        selected_splits = st.multiselect(
            "Filter by Dataset Split:",
            options=["Train", "Validation", "Test"],
            default=["Train", "Validation", "Test"],
        )
        filtered_preds = mol_preds_df[mol_preds_df["Split"].isin(selected_splits)].copy()

        if filtered_preds.empty:
            st.warning("Select at least one dataset split to view the plots.")
        else:
            row1_c1, row1_c2 = st.columns(2)

            with row1_c1:
                st.markdown("##### A. Predicted vs. Measured Solubility by Split")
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
                    hover_name="Compound ID",
                    hover_data=["smiles", "Absolute_Error", "Molecular Weight"],
                    opacity=0.75,
                    title="Parity Plot: Measured vs. Predicted log S",
                    template="plotly_white",
                )
                fig_parity.add_trace(go.Scatter(
                    x=[min_val, max_val],
                    y=[min_val, max_val],
                    mode="lines",
                    line=dict(dash="dash", color="#888888", width=2),
                    name="Ideal (y = x)",
                ))
                fig_parity.update_layout(
                    xaxis_title="Measured Solubility (log S)",
                    yaxis_title="Predicted Solubility (log S)",
                    height=400,
                )
                st.plotly_chart(fig_parity, use_container_width=True)

            with row1_c2:
                st.markdown("##### B. Prediction Error Distribution Across Splits")
                fig_box = px.box(
                    filtered_preds,
                    x="Split",
                    y="Absolute_Error",
                    color="Split",
                    points="outliers",
                    hover_name="Compound ID",
                    title="Absolute Error (|Pred - Measured|) by Split (log S)",
                    template="plotly_white",
                )
                fig_box.update_layout(
                    xaxis_title="Dataset Split",
                    yaxis_title="Absolute Error (log S)",
                    height=400,
                    showlegend=False,
                )
                st.plotly_chart(fig_box, use_container_width=True)

            st.divider()
            row2_c1, row2_c2 = st.columns(2)

            with row2_c1:
                st.markdown("##### C. Errors by Solubility Level (Measured log S)")
                filtered_preds["Solubility Bin"] = pd.cut(
                    filtered_preds["Measured_logS"],
                    bins=[-np.inf, -6, -4, -2, 0, np.inf],
                    labels=[
                        "Very Insoluble (<-6)",
                        "Low (-6 to -4)",
                        "Moderate (-4 to -2)",
                        "Soluble (-2 to 0)",
                        "Highly Soluble (>0)",
                    ],
                    include_lowest=True,
                )
                sol_bin_summary = (
                    filtered_preds.groupby("Solubility Bin", observed=False)
                    .agg(
                        Mean_Abs_Error=("Absolute_Error", "mean"),
                        RMSE=("Error (Pred - Actual)", lambda x: np.sqrt(np.mean(x ** 2))),
                        Count=("Compound ID", "count"),
                    )
                    .reset_index()
                )
                fig_sol_err = px.bar(
                    sol_bin_summary,
                    x="Solubility Bin",
                    y=["Mean_Abs_Error", "RMSE"],
                    barmode="group",
                    text_auto=".3f",
                    hover_data=["Count"],
                    title="RMSE & MAE Across Solubility Regimes (log S)",
                    template="plotly_white",
                )
                fig_sol_err.update_layout(
                    xaxis_title="Measured Solubility Regime (log S)",
                    yaxis_title="Error (log S)",
                    height=400,
                )
                st.plotly_chart(fig_sol_err, use_container_width=True)

            with row2_c2:
                st.markdown("##### D. Errors by Molecular Structure Descriptor")
                struct_features = [
                    "Molecular Weight",
                    "Polar Surface Area",
                    "Number of Rings",
                    "Number of H-Bond Donors",
                    "Number of Rotatable Bonds",
                    "Minimum Degree",
                ]
                chosen_struct = st.selectbox(
                    "Structural Descriptor:",
                    struct_features,
                    key="struct_feature_select",
                )
                fig_struct = px.scatter(
                    filtered_preds,
                    x=chosen_struct,
                    y="Absolute_Error",
                    color="Split",
                    hover_name="Compound ID",
                    hover_data=["Measured_logS", "Predicted_logS", "smiles"],
                    title=f"Absolute Error (log S) vs. {chosen_struct}",
                    template="plotly_white",
                )
                fig_struct.update_layout(
                    xaxis_title=chosen_struct,
                    yaxis_title="Absolute Error (log S)",
                    height=350,
                )
                st.plotly_chart(fig_struct, use_container_width=True)
    else:
        st.warning("`molecule_predictions.csv` not found. Run `model_training.py` first.")

# Tab 4: Overall results synthesis, benchmark comparison, and deep-dive molecule inspector
with tab4:
    st.subheader("Overall Results Summary & Classical ESOL Benchmark")

    # 1. Model Progression + GNN vs Delaney ESOL Benchmark
    ov_left, ov_right = st.columns([1.05, 1])

    with ov_left:
        st.markdown("##### 1. Model Progression (Baseline to Final 4-Layer GraphSAGE)")
        stages = []
        if baseline_df is not None and not baseline_df.empty:
            mean_rows = baseline_df[baseline_df["Model"] == "Mean Baseline"]
            if not mean_rows.empty:
                stages.append(("Mean Baseline", float(mean_rows["Validation RMSE"].iloc[0]), "Validation"))
        if architecture_df is not None and not architecture_df.empty:
            for m_name, label in [("GCN", "GCN (Mean)"), ("GraphSAGE", "SAGE 2L (Mean)")]:
                sub = architecture_df[architecture_df["Model"] == m_name]
                if not sub.empty:
                    stages.append((label, float(sub["Validation RMSE"].iloc[0]), "Validation"))
        if pooling_df is not None and not pooling_df.empty:
            sub = pooling_df[pooling_df["Pooling"] == "sum"]
            if not sub.empty:
                stages.append(("SAGE 2L (Sum)", float(sub["Validation RMSE"].iloc[0]), "Validation"))
        if layer_df is not None and not layer_df.empty:
            sub = layer_df[layer_df["Layers"] == 4]
            if not sub.empty:
                stages.append(("SAGE 4L (Sum)", float(sub["Validation RMSE"].iloc[0]), "Validation"))
        if final_df is not None and not final_df.empty:
            stages.append(("Final Test (4L)", float(final_df["Test RMSE"].iloc[0]), "Held-Out Test"))

        if stages:
            prog_df = pd.DataFrame(stages, columns=["Stage", "RMSE", "Split"])
            if len(prog_df) >= 2:
                start_val = prog_df["RMSE"].iloc[0]
                best_val = prog_df[prog_df["Split"] == "Validation"]["RMSE"].min()
                pct_drop = (1.0 - best_val / start_val) * 100
                st.caption(
                    f"Validation RMSE dropped by {pct_drop:.1f}% from {start_val:.4f} to {best_val:.4f} log S "
                    f"across architecture, sum pooling, and depth tuning."
                )

            fig_prog = px.bar(
                prog_df,
                x="Stage",
                y="RMSE",
                color="Split",
                text_auto=".4f",
                color_discrete_map={"Validation": "#3b82f6", "Held-Out Test": "#10b981"},
                title="Iterative RMSE Reduction Across Modeling Stages",
                template="plotly_white",
            )
            fig_prog.update_layout(
                height=340,
                yaxis_title="RMSE (log S)",
                xaxis_title="",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_prog, use_container_width=True)
        else:
            st.info("Run `model_training.py` to populate model progression metrics.")

    with ov_right:
        st.markdown("##### 2. GraphSAGE (4L) vs. Delaney ESOL Linear Equation (Test Split)")
        if mol_preds_df is not None and ESOL_COL in mol_preds_df.columns:
            test_sub = mol_preds_df[mol_preds_df["Split"] == "Test"].copy()
            test_sub["ESOL_Abs_Error"] = (test_sub[ESOL_COL] - test_sub["Measured_logS"]).abs()

            gnn_mae = float(test_sub["Absolute_Error"].mean())
            esol_mae = float(test_sub["ESOL_Abs_Error"].mean())
            gnn_wins = int((test_sub["Absolute_Error"] < test_sub["ESOL_Abs_Error"]).sum())
            win_pct = gnn_wins / len(test_sub) * 100

            st.caption(
                f"On {len(test_sub)} unseen test molecules, our GNN beats Delaney's equation on "
                f"{gnn_wins}/{len(test_sub)} compounds ({win_pct:.1f}%) with lower Test MAE "
                f"({gnn_mae:.4f} vs. {esol_mae:.4f} log S)."
            )

            tol_rows = []
            for tol in [0.5, 1.0, 1.5, 2.0]:
                tol_rows.append({
                    "Tolerance": f"±{tol:.1f} log S",
                    "Model": "4-Layer GraphSAGE",
                    "Share (%)": float((test_sub["Absolute_Error"] <= tol).mean() * 100),
                })
                tol_rows.append({
                    "Tolerance": f"±{tol:.1f} log S",
                    "Model": "ESOL Linear Equation",
                    "Share (%)": float((test_sub["ESOL_Abs_Error"] <= tol).mean() * 100),
                })
            tol_df = pd.DataFrame(tol_rows)

            fig_tol = px.bar(
                tol_df,
                x="Tolerance",
                y="Share (%)",
                color="Model",
                barmode="group",
                text_auto=".1f",
                color_discrete_map={"4-Layer GraphSAGE": "#10b981", "ESOL Linear Equation": "#64748b"},
                title="Test Predictions Within Error Tolerance Bands (%)",
                template="plotly_white",
            )
            fig_tol.update_layout(
                height=340,
                yaxis_title="Test Molecules (%)",
                yaxis_range=[0, 110],
                xaxis_title="Absolute Error Threshold",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_tol, use_container_width=True)
        else:
            st.warning("`molecule_predictions.csv` unavailable for ESOL comparison.")

    st.divider()

    # 2. Deep-Dive Molecule Inspector & Diagnosis
    st.subheader("Interactive Molecule Inspector & Error Diagnosis")

    if mol_preds_df is not None:
        ctrl_split, ctrl_preset, ctrl_search, ctrl_mol = st.columns([0.85, 1.3, 1.0, 1.75])

        with ctrl_split:
            inspector_split = st.selectbox(
                "Dataset Split:",
                ["Test", "Validation", "Train", "All Splits"],
                index=0,
                key="tab4_split_select",
            )

        with ctrl_preset:
            filter_mode = st.selectbox(
                "Preset Filter:",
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
                "Search Name or SMILES:",
                value="",
                placeholder="e.g., hexacosane, Dimecron, Nerol",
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
                fallback_note = f"No molecules with Measured log S > 0 in {inspector_split}. Showing all {inspector_split} molecules."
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
                    fallback_note = (
                        f"Reference molecules are not in the {inspector_split} split; "
                        "showing matching reference molecules across all splits."
                    )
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
                    fallback_note = (
                        f"No match for '{search_query}' in {inspector_split}; showing matches across all splits."
                    )
                    subset_df = matched_all
                else:
                    st.warning(f"No molecule matched '{search_query}'. Showing active preset instead.")

        subset_df = subset_df.copy()
        subset_df["Display_Label"] = (
            subset_df["Compound ID"].astype(str)
            + " | " + subset_df["Split"].astype(str)
            + " | Err: " + subset_df["Error (Pred - Actual)"].map(lambda v: f"{v:+.2f}") + " log S"
        )

        with ctrl_mol:
            selected_label = st.selectbox(
                "Select a Molecule to Inspect:",
                subset_df["Display_Label"].tolist(),
                key="tab4_mol_select",
            )

        if fallback_note:
            st.caption(fallback_note)

        mol_row = subset_df[subset_df["Display_Label"] == selected_label].iloc[0]
        neighbors_df = compute_nearest_train_neighbors(mol_row, mol_preds_df, top_k=3)

        esol_pred = float(mol_row[ESOL_COL])
        esol_err = abs(esol_pred - float(mol_row["Measured_logS"]))
        gnn_err = float(mol_row["Absolute_Error"])
        err_diff = esol_err - gnn_err  # positive means GNN was closer than ESOL

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Measured log S", f"{mol_row['Measured_logS']:.3f} log S")
        m2.metric("GNN Predicted log S", f"{mol_row['Predicted_logS']:.3f} log S")
        m3.metric(
            "GNN Signed Error",
            f"{mol_row['Error (Pred - Actual)']:+.3f} log S",
            delta=f"{err_diff:+.3f} vs ESOL",
            delta_color="normal",
        )
        m4.metric("ESOL Linear Pred", f"{esol_pred:.3f} log S")

        st.info(f"Diagnosis: {diagnose_molecule(mol_row, neighbors_df)}")

        insp_col1, insp_col2 = st.columns([1.15, 1])

        with insp_col1:
            st.markdown(
                f"**Compound ID:** `{mol_row['Compound ID']}` | "
                f"**Split:** `{mol_row['Split']}` | "
                f"**Molecule Index:** `{mol_row['Molecule_Index']}`"
            )
            st.markdown(f"**SMILES:** `{mol_row['smiles']}`")

            desc_df = pd.DataFrame([{
                "Molecular Weight": round(float(mol_row["Molecular Weight"]), 2),
                "Polar Surface Area": round(float(mol_row["Polar Surface Area"]), 2),
                "Rings": int(mol_row["Number of Rings"]),
                "H-Bond Donors": int(mol_row["Number of H-Bond Donors"]),
                "Rotatable Bonds": int(mol_row["Number of Rotatable Bonds"]),
                "Min Degree": int(mol_row["Minimum Degree"]),
            }])
            st.dataframe(desc_df, use_container_width=True, hide_index=True)

            st.markdown("##### Closest Molecules Seen During Training")
            st.caption(
                "Top 3 training-set neighbors by standardized physicochemical descriptor distance "
                "(reveals extrapolation risk or conflicting solubility neighborhoods)."
            )
            if not neighbors_df.empty:
                st.dataframe(neighbors_df, use_container_width=True, hide_index=True)

        with insp_col2:
            sub_struct, sub_parity = st.tabs(["2D Chemical Structure (RDKit)", "Position on Parity Plot"])

            with sub_struct:
                if RDKIT_AVAILABLE:
                    mol_obj = Chem.MolFromSmiles(str(mol_row["smiles"]))
                    if mol_obj is not None:
                        img = Draw.MolToImage(mol_obj, size=(420, 270))
                        st.image(img, caption=f"{mol_row['Compound ID']} ({mol_row['smiles']})")
                    else:
                        st.warning("Could not parse SMILES with RDKit.")
                else:
                    st.info("Install `rdkit` to display 2D molecular structures.")

            with sub_parity:
                bg_df = split_df if not split_df.empty else mol_preds_df
                bg_label = "All Molecules" if inspector_split == "All Splits" else f"{inspector_split} Molecules"
                min_v = float(min(
                    bg_df["Measured_logS"].min(),
                    bg_df["Predicted_logS"].min(),
                    mol_row["Measured_logS"],
                    mol_row["Predicted_logS"],
                )) - 0.5
                max_v = float(max(
                    bg_df["Measured_logS"].max(),
                    bg_df["Predicted_logS"].max(),
                    mol_row["Measured_logS"],
                    mol_row["Predicted_logS"],
                )) + 0.5

                fig_ctx = go.Figure()
                fig_ctx.add_trace(go.Scatter(
                    x=bg_df["Measured_logS"],
                    y=bg_df["Predicted_logS"],
                    mode="markers",
                    marker=dict(size=6, color="#64748b", opacity=0.45),
                    text=bg_df["Compound ID"],
                    hovertemplate="%{text}<br>Measured: %{x:.2f}<br>Predicted: %{y:.2f}<extra></extra>",
                    name=bg_label,
                ))
                fig_ctx.add_trace(go.Scatter(
                    x=[min_v, max_v],
                    y=[min_v, max_v],
                    mode="lines",
                    line=dict(dash="dash", color="#888888", width=1.8),
                    name="Ideal (y = x)",
                ))
                fig_ctx.add_trace(go.Scatter(
                    x=[mol_row["Measured_logS"], mol_row["Measured_logS"]],
                    y=[mol_row["Measured_logS"], mol_row["Predicted_logS"]],
                    mode="lines",
                    line=dict(color="#ef4444", width=2, dash="dot"),
                    showlegend=False,
                ))
                fig_ctx.add_trace(go.Scatter(
                    x=[mol_row["Measured_logS"]],
                    y=[mol_row["Predicted_logS"]],
                    mode="markers",
                    marker=dict(size=14, symbol="star", color="#ef4444", line=dict(color="white", width=1)),
                    name=f"GNN: {mol_row['Compound ID']}",
                ))
                fig_ctx.add_trace(go.Scatter(
                    x=[mol_row["Measured_logS"]],
                    y=[esol_pred],
                    mode="markers",
                    marker=dict(size=10, symbol="diamond", color="#f59e0b", line=dict(color="white", width=1)),
                    name="ESOL Linear Pred",
                ))
                fig_ctx.update_layout(
                    height=310,
                    margin=dict(l=10, r=10, t=30, b=10),
                    xaxis_title="Measured Solubility (log S)",
                    yaxis_title="Predicted Solubility (log S)",
                    template="plotly_white",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                )
                st.plotly_chart(fig_ctx, use_container_width=True)

        st.divider()

        # 3. Best vs. Worst Test Showcase & Live Presentation Takeaways
        st.subheader("Test Set Highlights & Presentation Takeaways")

        test_only = mol_preds_df[mol_preds_df["Split"] == "Test"].copy()
        show_cols = [
            "Compound ID", "Measured_logS", "Predicted_logS",
            "Error (Pred - Actual)", "Absolute_Error",
            "Molecular Weight", "Number of Rings", "Polar Surface Area", "smiles",
        ]
        rename_map = {
            "Measured_logS": "Measured (log S)",
            "Predicted_logS": "Predicted (log S)",
            "Error (Pred - Actual)": "Signed Error",
            "Absolute_Error": "|Error|",
            "Molecular Weight": "MW",
            "Number of Rings": "Rings",
            "Polar Surface Area": "PSA",
        }

        tbl_t1, tbl_t2, tbl_t3 = st.tabs([
            "Top 5 Worst Test Failures",
            "Top 5 Most Accurate Test Predictions",
            "Full Predictions Table (All Splits)",
        ])

        with tbl_t1:
            worst5 = test_only.sort_values("Absolute_Error", ascending=False).head(5)[show_cols].rename(columns=rename_map)
            st.dataframe(worst5, use_container_width=True, hide_index=True)

        with tbl_t2:
            best5 = test_only.sort_values("Absolute_Error", ascending=True).head(5)[show_cols].rename(columns=rename_map)
            st.dataframe(best5, use_container_width=True, hide_index=True)

        with tbl_t3:
            full_view = mol_preds_df[
                ["Molecule_Index", "Split"] + show_cols
            ].sort_values("Absolute_Error", ascending=False).rename(columns=rename_map)
            st.dataframe(full_view, use_container_width=True, hide_index=True)

        worst_mol = test_only.sort_values("Absolute_Error", ascending=False).iloc[0]
        best_mol = test_only.sort_values("Absolute_Error", ascending=True).iloc[0]
        test_rmse = float(np.sqrt(np.mean(test_only["Error (Pred - Actual)"] ** 2)))
        test_mae = float(test_only["Absolute_Error"].mean())
        acc_10 = float((test_only["Absolute_Error"] <= 1.0).mean() * 100)
        n_outliers = int((test_only["Absolute_Error"] > 2.0).sum())

        sum_c1, sum_c2, sum_c3 = st.columns(3)
        with sum_c1:
            with st.container(border=True):
                st.markdown("##### Where the Model Excels")
                st.markdown(
                    f"- **{acc_10:.1f}%** of unseen test predictions fall within **±1.0 log S** "
                    f"(Test MAE `{test_mae:.4f}` log S, outperforming Delaney's ESOL linear MAE).\n"
                    f"- Strongest in the dense middle regimes (`-4 to 0 log S`, small organics with MW `< 250`).\n"
                    f"- Best test prediction: **`{best_mol['Compound ID']}`** (error `{best_mol['Error (Pred - Actual)']:+.3f}` log S)."
                )

        with sum_c2:
            with st.container(border=True):
                st.markdown("##### Main Failure Modes")
                st.markdown(
                    f"- Only **{n_outliers}/{len(test_only)}** test molecules exceed `2.0 log S` error, driving the RMSE-MAE gap.\n"
                    f"- **Worst outlier:** **`{worst_mol['Compound ID']}`** (error `{worst_mol['Error (Pred - Actual)']:+.3f}` log S) - sum pooling over-extrapolates ultra-long chains.\n"
                    f"- Higher error on sparse extremes (`<-6` and `>0 log S`), heavy polycyclics, and polar organophosphates."
                )

        with sum_c3:
            with st.container(border=True):
                st.markdown("##### Phase 2 Shared Model Candidate")
                st.markdown(
                    f"- **Checkpoint:** `artifacts/checkpoints/final_graphsage_model.pt` "
                    f"(4-layer GraphSAGE, Sum Pool, 64 hidden).\n"
                    f"- **Test RMSE:** `{test_rmse:.4f}` log S | **Split IDs:** `split_ids.csv` (`Seed = 42`).\n"
                    f"- **Next (Q2 & Q3):** Run graph XAI fidelity checks and overlay atom attributions onto RDKit structures."
                )
    else:
        st.warning("`molecule_predictions.csv` not found. Run `model_training.py` first.")
