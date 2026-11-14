import streamlit as st  # type: ignore
import pandas as pd
import plotly.express as px  # type: ignore
from pyvis.network import Network  # type: ignore
import streamlit.components.v1 as components  # type: ignore
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODULES_DIR = PROCESSED_DIR / "modules"

MODULE_LABELS = {
    "advanced_link_prediction": "Advanced Link Prediction",
    "influence_maximization": "Influence Maximization",
    "community_quality": "Community Quality",
    "generative_models": "Generative Network Models",
}

DATASET_LABELS = {
    "moltbook": "Moltbook",
    "reddit_reply": "Reddit Reply",
}

MODULE_TABLES = {
    "advanced_link_prediction": ["feature_importance.csv", "ablation_metrics.csv"],
    "influence_maximization": ["seed_sets.csv", "baseline_seed_comparison.csv"],
    "community_quality": ["community_quality.csv", "resolution_sweep.csv"],
    "generative_models": ["model_comparison.csv", "degree_distribution_comparison.csv"],
}

st.set_page_config(page_title="SNA Dashboard", layout="wide")


def _read_csv_optional(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except FileNotFoundError:
        return pd.DataFrame()


def _read_json_optional(path: Path) -> dict:
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


def _load_optional_module_bundle(module_dir: Path) -> dict:
    module_name = module_dir.name
    tables = {"metrics.csv": _read_csv_optional(module_dir / "metrics.csv")}
    for filename in MODULE_TABLES.get(module_name, []):
        tables[filename] = _read_csv_optional(module_dir / filename)
    return {
        "summary": _read_json_optional(module_dir / "summary.json"),
        "tables": tables,
    }


def _load_optional_module_artifacts() -> dict[str, dict[str, dict]]:
    artifacts: dict[str, dict] = {}
    if not MODULES_DIR.exists():
        return artifacts

    for dataset_dir in sorted(path for path in MODULES_DIR.iterdir() if path.is_dir()):
        if dataset_dir.name in MODULE_TABLES:
            artifacts.setdefault("moltbook", {})[dataset_dir.name] = _load_optional_module_bundle(
                dataset_dir
            )
            continue

        dataset_modules = {}
        for module_dir in sorted(path for path in dataset_dir.iterdir() if path.is_dir()):
            if module_dir.name in MODULE_TABLES:
                dataset_modules[module_dir.name] = _load_optional_module_bundle(module_dir)
        if dataset_modules:
            artifacts[dataset_dir.name] = dataset_modules
    return artifacts


@st.cache_data
def load_data():
    nodes_df = pd.read_csv(PROCESSED_DIR / "nodes_with_metrics.csv")
    edges_df = pd.read_csv(PROCESSED_DIR / "top_edges.csv")
    temporal_df = pd.read_csv(PROCESSED_DIR / "temporal_stats.csv")
    with (PROCESSED_DIR / "temporal_summary.json").open("r", encoding="utf-8") as f:
        temporal_summary = json.load(f)
    link_metrics = _read_json_optional(PROCESSED_DIR / "link_metrics.json")
    link_summary = _read_json_optional(PROCESSED_DIR / "link_prediction_summary.json")
    community_metrics = _read_json_optional(PROCESSED_DIR / "community_metrics.json")
    community_summary = _read_csv_optional(PROCESSED_DIR / "community_summary.csv")
    top_community_nodes = _read_csv_optional(PROCESSED_DIR / "top_community_nodes.csv")
    community_method_metrics = _read_csv_optional(PROCESSED_DIR / "community_method_metrics.csv")
    community_assignments = _read_csv_optional(PROCESSED_DIR / "community_assignments.csv")
    community_stability = _read_csv_optional(PROCESSED_DIR / "community_stability.csv")
    baseline_metrics = _read_csv_optional(PROCESSED_DIR / "baseline_metrics.csv")
    feature_importance = _read_csv_optional(PROCESSED_DIR / "feature_importance.csv")

    try:
        link_scores = pd.read_csv(PROCESSED_DIR / "top_k_predictions.csv")
    except FileNotFoundError:
        try:
            link_scores = pd.read_csv(PROCESSED_DIR / "link_scores.csv")
        except FileNotFoundError:
            link_scores = pd.DataFrame()

    try:
        comparison_df = pd.read_csv(PROCESSED_DIR / "comparison_metrics.csv")
    except FileNotFoundError:
        comparison_df = pd.DataFrame()

    community_comparison_df = _read_csv_optional(PROCESSED_DIR / "community_comparison_metrics.csv")
    module_artifacts = _load_optional_module_artifacts()

    return (
        nodes_df,
        edges_df,
        temporal_df,
        temporal_summary,
        link_metrics,
        link_summary,
        link_scores,
        comparison_df,
        community_comparison_df,
        community_metrics,
        community_summary,
        top_community_nodes,
        community_method_metrics,
        community_assignments,
        community_stability,
        baseline_metrics,
        feature_importance,
        module_artifacts,
    )

st.title("SNA Professional Upgrade - Dashboard")

nodes_df = pd.DataFrame()
edges_df = pd.DataFrame()
temporal_df = pd.DataFrame()
temporal_summary = {}
link_metrics = {}
link_summary = {}
link_scores = pd.DataFrame()
comparison_df = pd.DataFrame()
community_comparison_df = pd.DataFrame()
community_metrics = {}
community_summary = pd.DataFrame()
top_community_nodes = pd.DataFrame()
community_method_metrics = pd.DataFrame()
community_assignments = pd.DataFrame()
community_stability = pd.DataFrame()
baseline_metrics = pd.DataFrame()
feature_importance = pd.DataFrame()
module_artifacts = {}

try:
    (
        nodes_df,
        edges_df,
        temporal_df,
        temporal_summary,
        link_metrics,
        link_summary,
        link_scores,
        comparison_df,
        community_comparison_df,
        community_metrics,
        community_summary,
        top_community_nodes,
        community_method_metrics,
        community_assignments,
        community_stability,
        baseline_metrics,
        feature_importance,
        module_artifacts,
    ) = load_data()
except Exception as e:
    st.error(f"Error loading data: {e}")
    st.stop()

tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "Network Topology",
    "Community Detection",
    "Key Influencers",
    "Temporal Activity",
    "Link Prediction",
    "Comparison",
    "Advanced Modules",
])

with tab1:
    st.header("Network Topology (Top 500 Nodes)")

    # Cap to top 500 nodes by PageRank
    top_nodes = nodes_df.nlargest(500, 'pagerank')
    valid_nodes = list(top_nodes['node_id'])

    # Filter edges to only include those between top 500 nodes
    sub_edges = edges_df[edges_df['from'].isin(valid_nodes) & edges_df['to'].isin(valid_nodes)]

    # Generate PyVis network
    net = Network(height="600px", width="100%", bgcolor="#ffffff", font_color="black", cdn_resources="remote")  # type: ignore
    net.force_atlas_2based()

    # Define a color palette for communities
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]

    for _, row in top_nodes.iterrows():
        comm = int(row['community'])
        color = colors[comm % len(colors)]
        title = f"Node: {row['node_id']}<br>Community: {row['community']}<br>PageRank: {row['pagerank']:.4f}<br>Degree: {row['degree']:.4f}"
        net.add_node(row['node_id'], label=row['node_id'], title=title, color=color, size=15)

    for _, row in sub_edges.iterrows():
        net.add_edge(row['from'], row['to'], value=row['interactions'])

    try:
        html_data = net.generate_html()
        components.html(html_data, height=650)
    except Exception as e:
        st.error(f"Could not render network: {e}")

with tab2:
    st.header("Community Detection")

    primary_method = str(community_metrics.get("primary_method", "leiden"))
    st.caption(f"Primary method: {primary_method.title()}")

    method_columns = [
        col.removeprefix("community_")
        for col in community_assignments.columns
        if col.startswith("community_")
    ]
    if not method_columns:
        method_columns = [primary_method]
    default_index = method_columns.index(primary_method) if primary_method in method_columns else 0
    selected_method = st.selectbox(
        "Community method",
        method_columns,
        index=default_index,
        format_func=lambda value: value.replace("_", " ").title(),
    )
    selected_community_col = f"community_{selected_method}"

    selected_nodes = nodes_df.copy()
    if (
        not community_assignments.empty
        and selected_community_col in community_assignments.columns
        and "node_id" in community_assignments.columns
    ):
        selected_nodes = selected_nodes.drop(columns=["community"], errors="ignore").merge(
            community_assignments[["node_id", selected_community_col]],
            on="node_id",
            how="left",
        )
        selected_nodes = selected_nodes.rename(columns={selected_community_col: "community"})

    selected_metrics = {}
    if not community_method_metrics.empty and "method" in community_method_metrics.columns:
        method_row = community_method_metrics[community_method_metrics["method"] == selected_method]
        if not method_row.empty:
            selected_metrics = method_row.iloc[0].to_dict()
    if not selected_metrics and selected_method == primary_method:
        selected_metrics = community_metrics

    selected_counts = (
        selected_nodes["community"].value_counts()
        if not selected_nodes.empty and "community" in selected_nodes.columns
        else pd.Series(dtype=int)
    )
    fallback_community_count = int(selected_nodes["community"].nunique()) if "community" in selected_nodes.columns else 0
    fallback_largest = int(selected_counts.max()) if not selected_counts.empty else 0

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Communities", int(selected_metrics.get("community_count", fallback_community_count)))
    col2.metric("Modularity", f"{float(selected_metrics.get('modularity', 0)):.4f}")
    col3.metric("Largest Community", int(selected_metrics.get("largest_community_size", fallback_largest)))
    col4.metric("Singletons", int(selected_metrics.get("singleton_communities", 0)))

    st.subheader("Method Comparison")
    if community_method_metrics.empty:
        st.info("Community method comparison is not available yet. Run the pipeline to generate community_method_metrics.csv.")
    else:
        st.dataframe(community_method_metrics, use_container_width=True)
        metric_cols = [
            col
            for col in ["modularity", "coverage", "performance", "community_count"]
            if col in community_method_metrics.columns
        ]
        if metric_cols:
            comparison_melted = community_method_metrics.melt(
                id_vars=["method"],
                value_vars=metric_cols,
                var_name="metric",
                value_name="value",
            )
            fig_methods = px.bar(
                comparison_melted,
                x="metric",
                y="value",
                color="method",
                barmode="group",
                title="Community Detection Method Comparison",
            )
            st.plotly_chart(fig_methods, use_container_width=True)

    if selected_method == primary_method and not community_summary.empty:
        comm_counts = community_summary[["community", "size"]].copy()
        st.subheader("Primary Community Summary")
        st.dataframe(community_summary.head(20), use_container_width=True)
    elif selected_nodes.empty or "community" not in selected_nodes.columns:
        st.info("Community summary artifact is not available yet. Run the pipeline to generate community_summary.csv.")
        comm_counts = pd.DataFrame({"community": [], "size": []})
    else:
        comm_counts = selected_nodes["community"].value_counts().reset_index()
        comm_counts.columns = ["community", "size"]

    fig_comm = px.bar(
        comm_counts.head(20),
        x="community",
        y="size",
        title=f"Top 20 {selected_method.replace('_', ' ').title()} Communities by Size",
        labels={"community": "Community ID", "size": "Number of Nodes"},
    )
    fig_comm.update_layout(xaxis_type="category")
    st.plotly_chart(fig_comm, use_container_width=True)

    st.subheader("Top Nodes per Community")
    if selected_nodes.empty or "community" not in selected_nodes.columns:
        st.dataframe(pd.DataFrame(), use_container_width=True)
    elif selected_method == primary_method and not top_community_nodes.empty:
        st.dataframe(top_community_nodes.head(50), use_container_width=True)
    else:
        top_nodes_by_method = (
            selected_nodes.sort_values("pagerank", ascending=False)
            .groupby("community", dropna=True)
            .head(5)
            .copy()
        )
        top_nodes_by_method["rank"] = top_nodes_by_method.groupby("community")["pagerank"].rank(
            method="first",
            ascending=False,
        )
        st.dataframe(
            top_nodes_by_method[["community", "rank", "node_id", "pagerank"]].head(50),
            use_container_width=True,
        )

    st.subheader("Seed Stability")
    if community_stability.empty:
        st.info("Community stability artifact is not available yet. Run the pipeline to generate community_stability.csv.")
    else:
        st.dataframe(community_stability, use_container_width=True)
        stability_cols = [col for col in ["ari_vs_baseline", "nmi_vs_baseline"] if col in community_stability.columns]
        if stability_cols:
            stability_melted = community_stability.melt(
                id_vars=["method", "seed"],
                value_vars=stability_cols,
                var_name="metric",
                value_name="value",
            )
            fig_stability = px.line(
                stability_melted,
                x="seed",
                y="value",
                color="method",
                line_dash="metric",
                markers=True,
                title="Seed Stability vs Baseline Seed",
            )
            st.plotly_chart(fig_stability, use_container_width=True)

with tab3:
    st.header("Key Influencers")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Top Nodes by PageRank")
        top_pr = nodes_df.nlargest(20, 'pagerank')[['node_id', 'pagerank', 'community']]
        st.dataframe(top_pr, use_container_width=True)

    with col2:
        st.subheader("Top Nodes by Eigenvector Centrality")
        top_eig = nodes_df.nlargest(20, 'eigenvector')[['node_id', 'eigenvector', 'community']]
        st.dataframe(top_eig, use_container_width=True)

    st.subheader("Community Distribution")
    comm_counts = nodes_df['community'].value_counts().reset_index()
    comm_counts.columns = ['community', 'count']
    fig = px.bar(comm_counts.head(20), x='community', y='count', title="Top 20 Communities by Size",
                 labels={'community': 'Community ID', 'count': 'Number of Nodes'})
    fig.update_layout(xaxis_type='category')
    st.plotly_chart(fig, use_container_width=True)

with tab4:
    st.header("Temporal Activity")

    st.write(f"**Period:** {temporal_summary.get('start_date', '')} to {temporal_summary.get('end_date', '')}")
    st.write(f"**Total Posts:** {temporal_summary.get('total_posts', 0)}")
    st.write(f"**Total Comments:** {temporal_summary.get('total_comments', 0)}")

    temporal_df['date'] = pd.to_datetime(temporal_df['date'])
    temporal_df = temporal_df.sort_values('date')

    fig2 = px.line(temporal_df, x='date', y=['posts', 'comments'],
                   title="Daily Activity",
                   labels={'value': 'Count', 'variable': 'Metric', 'date': 'Date'})
    st.plotly_chart(fig2, use_container_width=True)

with tab5:
    st.header("Link Prediction")

    link_status = (link_summary or {}).get("status")
    model_status = (link_summary or {}).get("model_status")
    if link_summary:
        st.caption(f"Data status: {link_status or 'unknown'} | Model status: {model_status or 'unknown'}")
        if link_status == "missing_interaction_events":
            st.warning(
                "Temporal link prediction has not been generated from posts_full yet. "
                "Build data/processed/interaction_events.csv first, then rerun the pipeline."
            )

    metrics_ready = bool(link_metrics) and model_status not in {"not_run", "xgboost_missing", "skipped_by_env"}
    if metrics_ready:
        # Display metrics
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("ROC AUC", f"{link_metrics.get('roc_auc') or 0:.4f}" if link_metrics.get('roc_auc') is not None else "N/A")
        col2.metric("Precision@K", f"{link_metrics.get('precision_at_k', 0):.4f}")
        col3.metric("Recall@K", f"{link_metrics.get('recall_at_k', 0):.4f}")
        col4.metric("MAP", f"{link_metrics.get('map', 0):.4f}")
    else:
        st.info("No posts_full-based link prediction metrics available yet.")

    st.subheader("Baseline Comparison")
    if baseline_metrics.empty:
        st.info("No baseline metrics available yet. Rerun the pipeline to generate baseline_metrics.csv.")
    else:
        st.dataframe(baseline_metrics, use_container_width=True)
        metric_cols = [col for col in ["roc_auc", "precision_at_k", "recall_at_k", "map"] if col in baseline_metrics.columns]
        if metric_cols:
            baseline_melted = baseline_metrics.melt(
                id_vars=["model"],
                value_vars=metric_cols,
                var_name="metric",
                value_name="value",
            )
            fig_baseline = px.bar(
                baseline_melted,
                x="metric",
                y="value",
                color="model",
                barmode="group",
                title="Heuristic Baselines vs XGBoost",
            )
            st.plotly_chart(fig_baseline, use_container_width=True)

    st.subheader("Feature Importance")
    if feature_importance.empty:
        st.info("No feature importance available. XGBoost may have been skipped or unavailable.")
    else:
        fig_importance = px.bar(
            feature_importance.sort_values("importance", ascending=False),
            x="feature",
            y="importance",
            title="XGBoost Feature Importance",
        )
        st.plotly_chart(fig_importance, use_container_width=True)

    st.subheader("Top Predicted Links")

    # Determine max K based on available scores. slider_max min bound must be 11 to exceed min_value=10.
    max_possible_k = len(link_scores) if link_scores is not None and not link_scores.empty else 0
    slider_max = min(500, max(11, max_possible_k))
    slider_val = min(100, slider_max) if max_possible_k > 0 else 10

    k_val = st.slider("Select K (Top predictions to view)", min_value=10, max_value=slider_max, value=slider_val)

    if link_scores is None or link_scores.empty:
        st.warning("No link prediction scores available. Please run the link prediction pipeline step to generate scores.")
        st.dataframe(pd.DataFrame(), use_container_width=True)
    else:
        top_k_df = link_scores.nlargest(k_val, 'score') if 'score' in link_scores.columns else link_scores.head(k_val)
        st.dataframe(top_k_df, use_container_width=True)

with tab6:
    st.header("Dataset Comparison")
    st.subheader("Link Prediction")
    if comparison_df.empty:
        st.info("No comparison metrics available. Run the pipeline with SNA_DATASET=all after preparing Reddit artifacts.")
    else:
        st.dataframe(comparison_df, use_container_width=True)
        metric_cols = [col for col in ["roc_auc", "precision_at_k", "recall_at_k", "map"] if col in comparison_df.columns]
        if metric_cols:
            melted = comparison_df.melt(
                id_vars=["dataset"],
                value_vars=metric_cols,
                var_name="metric",
                value_name="value",
            )
            fig3 = px.bar(
                melted,
                x="metric",
                y="value",
                color="dataset",
                barmode="group",
                title="Link Prediction Metrics by Dataset",
            )
            st.plotly_chart(fig3, use_container_width=True)

    st.subheader("Community Detection")
    if community_comparison_df.empty:
        st.info("No community comparison metrics available. Run the pipeline with SNA_DATASET=all to generate community_comparison_metrics.csv.")
    else:
        st.dataframe(community_comparison_df, use_container_width=True)
        metric_cols = [
            col
            for col in ["modularity", "coverage", "performance", "community_count", "largest_community_ratio"]
            if col in community_comparison_df.columns
        ]
        if metric_cols:
            primary_df = community_comparison_df
            if "is_primary" in primary_df.columns:
                primary_df = primary_df[primary_df["is_primary"].astype(str).str.lower().isin({"true", "1"})]
            if primary_df.empty:
                primary_df = community_comparison_df
            melted = primary_df.melt(
                id_vars=["dataset", "method"],
                value_vars=metric_cols,
                var_name="metric",
                value_name="value",
            )
            fig4 = px.bar(
                melted,
                x="metric",
                y="value",
                color="dataset",
                pattern_shape="method",
                barmode="group",
                title="Community Detection Metrics by Dataset",
            )
            st.plotly_chart(fig4, use_container_width=True)

with tab7:
    st.header("Advanced Modules")
    if not module_artifacts:
        st.info("No optional module artifacts found. Run the pipeline with SNA_EXTRA_MODULES=all or a comma-separated module list.")
    else:
        dataset_names = list(module_artifacts)
        selected_dataset = st.selectbox(
            "Dataset",
            dataset_names,
            format_func=lambda value: DATASET_LABELS.get(value, value.replace("_", " ").title()),
        )
        dataset_artifacts = module_artifacts[selected_dataset]
        module_names = list(dataset_artifacts)
        selected_module = st.selectbox(
            "Module",
            module_names,
            format_func=lambda value: MODULE_LABELS.get(value, value.replace("_", " ").title()),
        )
        selected_artifacts = dataset_artifacts[selected_module]
        summary = selected_artifacts.get("summary", {})
        tables = selected_artifacts.get("tables", {})

        if summary:
            col1, col2, col3 = st.columns(3)
            col1.metric("Status", str(summary.get("status", "unknown")))
            col2.metric("Runtime (s)", f"{float(summary.get('runtime_seconds', 0.0)):.2f}")
            col3.metric("Nodes", int(summary.get("node_count", summary.get("graph_nodes", 0)) or 0))
            dataset_label = DATASET_LABELS.get(selected_dataset, selected_dataset)
            st.caption(f"Dataset: {dataset_label} | Module: {summary.get('module', selected_module)}")
        else:
            st.warning("summary.json is missing for this module.")

        metrics = tables.get("metrics.csv", pd.DataFrame())
        st.subheader("Metrics")
        if metrics.empty:
            st.info("metrics.csv is missing or empty for this module.")
        else:
            st.dataframe(metrics, use_container_width=True)
            numeric_cols = metrics.select_dtypes(include="number").columns.tolist()
            label_cols = [col for col in metrics.columns if col not in numeric_cols]
            if numeric_cols and label_cols:
                melted = metrics.melt(
                    id_vars=label_cols[:2],
                    value_vars=numeric_cols,
                    var_name="metric",
                    value_name="value",
                )
                fig_modules = px.bar(
                    melted,
                    x="metric",
                    y="value",
                    color=label_cols[0],
                    barmode="group",
                    title=f"{MODULE_LABELS.get(selected_module, selected_module)} Metrics",
                )
                st.plotly_chart(fig_modules, use_container_width=True)

        for filename, table in tables.items():
            if filename == "metrics.csv":
                continue
            st.subheader(filename.replace(".csv", "").replace("_", " ").title())
            if table.empty:
                st.info(f"{filename} is missing or empty for this module.")
            else:
                st.dataframe(table.head(100), use_container_width=True)
