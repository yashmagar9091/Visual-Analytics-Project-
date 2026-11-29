# Run: streamlit run Task1_dashboard.py

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

try:
    from rdkit import Chem
    from rdkit.Chem import Draw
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


df = load_data()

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
    "Question 1: Molecule Inspector & Findings",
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
                    line=dict(dash="dash", color="#888888",width=2),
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

# Tab 4: Molecule inspector and written findings
with tab4:
    st.subheader("Molecule Inspector")

    if mol_preds_df is not None:
        insp_col1, insp_col2 = st.columns([1.2, 1])

        with insp_col1:
            filter_mode = st.radio(
                "Quick Filter:",
                [
                    "All Molecules",
                    "Top 20 Worst Predictions (Test Split)",
                    "Top 20 Best Predictions (Test Split)",
                    "Reference Molecules (Benzene, Phenol, Caffeine)",
                ],
                horizontal=False,
            )

            if filter_mode == "Top 20 Worst Predictions (Test Split)":
                subset_df = (
                    mol_preds_df[mol_preds_df["Split"] == "Test"]
                    .sort_values("Absolute_Error", ascending=False)
                    .head(20)
                )
            elif filter_mode == "Top 20 Best Predictions (Test Split)":
                subset_df = (
                    mol_preds_df[mol_preds_df["Split"] == "Test"]
                    .sort_values("Absolute_Error", ascending=True)
                    .head(20)
                )
            elif filter_mode == "Reference Molecules (Benzene, Phenol, Caffeine)":
                subset_df = mol_preds_df[
                    mol_preds_df["Compound ID"].str.lower().isin(["benzene", "phenol", "caffeine"])
                ]
                if subset_df.empty:
                    subset_df = mol_preds_df
            else:
                subset_df = mol_preds_df.sort_values("Absolute_Error", ascending=False)

            subset_df = subset_df.copy()
            subset_df["Display_Label"] = (
                subset_df["Compound ID"].astype(str)
                + " | Split: " + subset_df["Split"].astype(str)
                + " | |Error|: " + subset_df["Absolute_Error"].round(3).astype(str) + " log S"
            )

            selected_label = st.selectbox(
                "Select a Molecule:",
                subset_df["Display_Label"].tolist(),
            )
            mol_row = subset_df[subset_df["Display_Label"] == selected_label].iloc[0]

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Measured log S", f"{mol_row['Measured_logS']:.3f} log S")
            m2.metric("GNN Predicted log S", f"{mol_row['Predicted_logS']:.3f} log S")
            m3.metric("Signed Error", f"{mol_row['Error (Pred - Actual)']:+.3f} log S")
            m4.metric(
                "ESOL Linear Pred",
                f"{mol_row['ESOL predicted log solubility in mols per litre']:.3f} log S",
            )

            st.markdown(
                f"**Compound ID:** `{mol_row['Compound ID']}` | "
                f"**Split:** `{mol_row['Split']}` | "
                f"**Molecule Index:** `{mol_row['Molecule_Index']}`"
            )
            st.markdown(f"**SMILES:** `{mol_row['smiles']}`")

            desc_df = pd.DataFrame([{
                "Molecular Weight": mol_row["Molecular Weight"],
                "Polar Surface Area": mol_row["Polar Surface Area"],
                "Rings": mol_row["Number of Rings"],
                "H-Bond Donors": mol_row["Number of H-Bond Donors"],
                "Rotatable Bonds": mol_row["Number of Rotatable Bonds"],
                "Min Degree": mol_row["Minimum Degree"],
            }])
            st.dataframe(desc_df, use_container_width=True, hide_index=True)

        with insp_col2:
            st.markdown("##### 2D Chemical Structure (RDKit)")
            if RDKIT_AVAILABLE:
                mol_obj = Chem.MolFromSmiles(str(mol_row["smiles"]))
                if mol_obj is not None:
                    img = Draw.MolToImage(mol_obj, size=(380, 300))
                    st.image(img, caption=f"{mol_row['Compound ID']} ({mol_row['smiles']})")
                else:
                    st.warning("Could not parse SMILES with RDKit.")
            else:
                st.info("Install `rdkit` to display 2D molecular structures.")

        with st.expander("View Full Molecule Predictions Table"):
            st.dataframe(
                mol_preds_df[[
                    "Molecule_Index", "Compound ID", "Split", "Measured_logS",
                    "Predicted_logS", "Error (Pred - Actual)", "Absolute_Error",
                    "Molecular Weight", "Number of Rings", "Polar Surface Area", "smiles",
                ]].sort_values("Absolute_Error", ascending=False),
                use_container_width=True,
                hide_index=True,
            )
