"""Overview page: List of available result directories with some summary statistics."""

from dataclasses import dataclass
from datetime import datetime
from typing import TypedDict

import pandas as pd
import plotly.express as px
import streamlit as st

from entropice.dashboard.utils.colors import get_palette
from entropice.dashboard.utils.loaders import load_all_training_results
from entropice.ml.dataset import DatasetEnsemble
from entropice.utils.types import Grid, TargetDataset, Task


# Type definitions for dataset statistics
class GridConfig(TypedDict):
    """Grid configuration specification with metadata."""

    grid: Grid
    level: int
    grid_name: str
    grid_sort_key: str
    disable_alphaearth: bool


class SampleCountData(TypedDict):
    """Sample count statistics for a specific grid/target/task combination."""

    grid_config: GridConfig
    target: str
    task: str
    samples_coverage: int
    samples_labels: int
    samples_both: int


class FeatureCountData(TypedDict):
    """Feature count statistics for a specific grid configuration."""

    grid_config: GridConfig
    total_features: int
    data_sources: list[str]
    inference_cells: int
    total_samples: int
    member_breakdown: dict[str, int]


@dataclass(frozen=True)
class DatasetAnalysisCache:
    """Cache for dataset analysis data to avoid redundant computations."""

    grid_configs: list[GridConfig]
    sample_counts: list[SampleCountData]
    feature_counts: list[FeatureCountData]

    def get_sample_count_df(self) -> pd.DataFrame:
        """Convert sample count data to DataFrame."""
        rows = []
        for item in self.sample_counts:
            rows.append(
                {
                    "Grid": item["grid_config"]["grid_name"],
                    "Grid Type": item["grid_config"]["grid"],
                    "Level": item["grid_config"]["level"],
                    "Target": item["target"].replace("darts_", ""),
                    "Task": item["task"].capitalize(),
                    "Samples (Coverage)": item["samples_coverage"],
                    "Samples (Labels)": item["samples_labels"],
                    "Samples (Both)": item["samples_both"],
                    "Grid_Level_Sort": item["grid_config"]["grid_sort_key"],
                }
            )
        return pd.DataFrame(rows)

    def get_feature_count_df(self) -> pd.DataFrame:
        """Convert feature count data to DataFrame."""
        rows = []
        for item in self.feature_counts:
            rows.append(
                {
                    "Grid": item["grid_config"]["grid_name"],
                    "Grid Type": item["grid_config"]["grid"],
                    "Level": item["grid_config"]["level"],
                    "Total Features": item["total_features"],
                    "Data Sources": len(item["data_sources"]),
                    "Inference Cells": item["inference_cells"],
                    "Total Samples": item["total_samples"],
                    "AlphaEarth": "AlphaEarth" in item["data_sources"],
                    "Grid_Level_Sort": item["grid_config"]["grid_sort_key"],
                }
            )
        return pd.DataFrame(rows)

    def get_feature_breakdown_df(self) -> pd.DataFrame:
        """Convert feature breakdown data to DataFrame for stacked/donut charts."""
        rows = []
        for item in self.feature_counts:
            for source, count in item["member_breakdown"].items():
                rows.append(
                    {
                        "Grid": item["grid_config"]["grid_name"],
                        "Data Source": source,
                        "Number of Features": count,
                        "Grid_Level_Sort": item["grid_config"]["grid_sort_key"],
                    }
                )
        return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def load_dataset_analysis_data() -> DatasetAnalysisCache:
    """Load and cache all dataset analysis data.

    This function computes both sample counts and feature counts for all grid configurations.
    Results are cached to avoid redundant computations across different tabs.
    """
    # Define all possible grid configurations
    grid_configs_raw: list[tuple[Grid, int]] = [
        ("hex", 3),
        ("hex", 4),
        ("hex", 5),
        ("hex", 6),
        ("healpix", 6),
        ("healpix", 7),
        ("healpix", 8),
        ("healpix", 9),
        ("healpix", 10),
    ]

    # Create structured grid config objects
    grid_configs: list[GridConfig] = []
    for grid, level in grid_configs_raw:
        disable_alphaearth = (grid == "healpix" and level == 10) or (grid == "hex" and level == 6)
        grid_configs.append(
            {
                "grid": grid,
                "level": level,
                "grid_name": f"{grid}-{level}",
                "grid_sort_key": f"{grid}_{level:02d}",
                "disable_alphaearth": disable_alphaearth,
            }
        )

    # Compute sample counts
    sample_counts: list[SampleCountData] = []
    target_datasets: list[TargetDataset] = ["darts_rts", "darts_mllabels"]
    tasks: list[Task] = ["binary", "count", "density"]

    for grid_config in grid_configs:
        for target in target_datasets:
            # Create minimal ensemble just to get target data
            ensemble = DatasetEnsemble(
                grid=grid_config["grid"],
                level=grid_config["level"],
                target=target,
                members=[],  # type: ignore[arg-type]
            )
            targets = ensemble._read_target()

            for task in tasks:
                # Get task-specific column
                taskcol = ensemble.taskcol(task)  # type: ignore[arg-type]
                covcol = ensemble.covcol

                # Count samples with coverage and valid labels
                if covcol in targets.columns and taskcol in targets.columns:
                    valid_coverage = targets[covcol].sum()
                    valid_labels = targets[taskcol].notna().sum()
                    valid_both = (targets[covcol] & targets[taskcol].notna()).sum()

                    sample_counts.append(
                        {
                            "grid_config": grid_config,
                            "target": target,
                            "task": task,
                            "samples_coverage": valid_coverage,
                            "samples_labels": valid_labels,
                            "samples_both": valid_both,
                        }
                    )

    # Compute feature counts
    feature_counts: list[FeatureCountData] = []

    for grid_config in grid_configs:
        # Determine which members are available for this configuration
        if grid_config["disable_alphaearth"]:
            members = ["ArcticDEM", "ERA5-yearly", "ERA5-seasonal", "ERA5-shoulder"]
        else:
            members = ["AlphaEarth", "ArcticDEM", "ERA5-yearly", "ERA5-seasonal", "ERA5-shoulder"]

        # Use darts_rts as default target for comparison
        ensemble = DatasetEnsemble(
            grid=grid_config["grid"],
            level=grid_config["level"],
            target="darts_rts",
            members=members,  # type: ignore[arg-type]
        )
        stats = ensemble.get_stats()

        # Calculate minimum cells across all data sources
        min_cells = min(
            member_stats["dimensions"]["cell_ids"]  # type: ignore[index]
            for member_stats in stats["members"].values()
        )

        # Build member breakdown including lon/lat
        member_breakdown = {}
        for member, member_stats in stats["members"].items():
            member_breakdown[member] = member_stats["num_features"]

        if ensemble.add_lonlat:
            member_breakdown["Lon/Lat"] = 2

        feature_counts.append(
            {
                "grid_config": grid_config,
                "total_features": stats["total_features"],
                "data_sources": members + (["Lon/Lat"] if ensemble.add_lonlat else []),
                "inference_cells": min_cells,
                "total_samples": stats["num_target_samples"],
                "member_breakdown": member_breakdown,
            }
        )

    return DatasetAnalysisCache(
        grid_configs=grid_configs,
        sample_counts=sample_counts,
        feature_counts=feature_counts,
    )


def render_sample_count_overview(cache: DatasetAnalysisCache):
    """Render overview of sample counts per task+target+grid+level combination."""
    st.subheader("📊 Sample Counts by Configuration")

    st.markdown(
        """
        This visualization shows the number of available samples for each combination of:
        - **Task**: binary, count, density
        - **Target Dataset**: darts_rts, darts_mllabels
        - **Grid System**: hex, healpix
        - **Grid Level**: varying by grid type
        """
    )

    # Get sample count DataFrame from cache
    sample_df = cache.get_sample_count_df()
    target_datasets = ["darts_rts", "darts_mllabels"]

    # Create tabs for different views
    tab1, tab2, tab3 = st.tabs(["📈 Heatmap", "📊 Bar Chart", "📋 Data Table"])

    with tab1:
        st.markdown("### Sample Counts Heatmap")
        st.markdown("Showing counts of samples with both coverage and valid labels")

        # Create heatmap for each target dataset
        for target in target_datasets:
            target_df = sample_df[sample_df["Target"] == target.replace("darts_", "")]

            # Pivot for heatmap: Grid x Task
            pivot_df = target_df.pivot_table(index="Grid", columns="Task", values="Samples (Both)", aggfunc="mean")

            # Sort index by grid type and level
            sort_order = sample_df[["Grid", "Grid_Level_Sort"]].drop_duplicates().set_index("Grid")
            pivot_df = pivot_df.reindex(sort_order.sort_values("Grid_Level_Sort").index)

            # Get color palette for sample counts
            sample_colors = get_palette(f"sample_counts_{target}", n_colors=10)

            fig = px.imshow(
                pivot_df,
                labels={"x": "Task", "y": "Grid Configuration", "color": "Sample Count"},
                x=pivot_df.columns,
                y=pivot_df.index,
                color_continuous_scale=sample_colors,
                aspect="auto",
                title=f"Target: {target}",
            )

            # Add text annotations
            fig.update_traces(text=pivot_df.values, texttemplate="%{text:,}", textfont_size=10)

            fig.update_layout(height=400)
            st.plotly_chart(fig, width="stretch")

    with tab2:
        st.markdown("### Sample Counts Bar Chart")
        st.markdown("Showing counts of samples with both coverage and valid labels")

        # Create a faceted bar chart showing both targets side by side
        # Get color palette for tasks
        n_tasks = sample_df["Task"].nunique()
        task_colors = get_palette("task_types", n_colors=n_tasks)

        fig = px.bar(
            sample_df,
            x="Grid",
            y="Samples (Both)",
            color="Task",
            facet_col="Target",
            barmode="group",
            title="Sample Counts by Grid Configuration and Target Dataset",
            labels={"Grid": "Grid Configuration", "Samples (Both)": "Number of Samples"},
            color_discrete_sequence=task_colors,
            height=500,
        )

        # Update facet labels to be cleaner
        fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
        fig.update_xaxes(tickangle=-45)
        st.plotly_chart(fig, width="stretch")

    with tab3:
        st.markdown("### Detailed Sample Counts")

        # Display full table with formatting
        display_df = sample_df[
            ["Grid", "Target", "Task", "Samples (Coverage)", "Samples (Labels)", "Samples (Both)"]
        ].copy()

        # Format numbers with commas
        for col in ["Samples (Coverage)", "Samples (Labels)", "Samples (Both)"]:
            display_df[col] = display_df[col].apply(lambda x: f"{x:,}")

        st.dataframe(display_df, hide_index=True, width="stretch")


def render_feature_count_comparison(cache: DatasetAnalysisCache):
    """Render static comparison of feature counts across all grid configurations."""
    st.markdown("### Feature Count Comparison Across Grid Configurations")
    st.markdown("Comparing feature counts for all grid configurations with all data sources enabled")

    # Get data from cache
    comparison_df = cache.get_feature_count_df()
    breakdown_df = cache.get_feature_breakdown_df()
    breakdown_df = breakdown_df.sort_values("Grid_Level_Sort")

    # Create tabs for different comparison views
    comp_tab1, comp_tab2, comp_tab3 = st.tabs(["📊 Bar Chart", "📈 Breakdown", "📋 Data Table"])

    with comp_tab1:
        st.markdown("#### Total Features by Grid Configuration")

        # Get color palette for data sources
        unique_sources = breakdown_df["Data Source"].unique()
        n_sources = len(unique_sources)
        source_colors = get_palette("data_sources", n_colors=n_sources)

        # Create stacked bar chart
        fig = px.bar(
            breakdown_df,
            x="Grid",
            y="Number of Features",
            color="Data Source",
            barmode="stack",
            title="Total Features by Data Source Across Grid Configurations",
            labels={"Grid": "Grid Configuration", "Number of Features": "Number of Features"},
            color_discrete_sequence=source_colors,
            text_auto=False,
        )

        fig.update_layout(height=500, xaxis_tickangle=-45)
        st.plotly_chart(fig, width="stretch")

        # Add secondary metrics
        col1, col2 = st.columns(2)
        with col1:
            # Get color palette for grid configs
            n_grids = len(comparison_df)
            grid_colors = get_palette("grid_configs", n_colors=n_grids)

            fig_cells = px.bar(
                comparison_df,
                x="Grid",
                y="Inference Cells",
                color="Grid",
                title="Inference Cells by Grid Configuration",
                labels={"Grid": "Grid Configuration", "Inference Cells": "Number of Cells"},
                color_discrete_sequence=grid_colors,
                text="Inference Cells",
            )
            fig_cells.update_traces(texttemplate="%{text:,}", textposition="outside")
            fig_cells.update_layout(xaxis_tickangle=-45, showlegend=False)
            st.plotly_chart(fig_cells, width="stretch")

        with col2:
            fig_samples = px.bar(
                comparison_df,
                x="Grid",
                y="Total Samples",
                color="Grid",
                title="Total Samples by Grid Configuration",
                labels={"Grid": "Grid Configuration", "Total Samples": "Number of Samples"},
                color_discrete_sequence=grid_colors,
                text="Total Samples",
            )
            fig_samples.update_traces(texttemplate="%{text:,}", textposition="outside")
            fig_samples.update_layout(xaxis_tickangle=-45, showlegend=False)
            st.plotly_chart(fig_samples, width="stretch")

    with comp_tab2:
        st.markdown("#### Feature Breakdown by Data Source")
        st.markdown("Showing percentage contribution of each data source across all grid configurations")

        # Get color palette for data sources
        unique_sources = breakdown_df["Data Source"].unique()
        n_sources = len(unique_sources)
        source_colors = get_palette("data_sources", n_colors=n_sources)

        # Create donut charts for each grid configuration
        # Organize in a grid layout
        num_grids = len(comparison_df)
        cols_per_row = 3
        num_rows = (num_grids + cols_per_row - 1) // cols_per_row

        for row_idx in range(num_rows):
            cols = st.columns(cols_per_row)
            for col_idx in range(cols_per_row):
                grid_idx = row_idx * cols_per_row + col_idx
                if grid_idx < num_grids:
                    grid_config = comparison_df.iloc[grid_idx]["Grid"]
                    grid_data = breakdown_df[breakdown_df["Grid"] == grid_config]

                    with cols[col_idx]:
                        fig = px.pie(
                            grid_data,
                            names="Data Source",
                            values="Number of Features",
                            title=grid_config,
                            hole=0.4,
                            color_discrete_sequence=source_colors,
                        )
                        fig.update_traces(textposition="inside", textinfo="percent")
                        fig.update_layout(showlegend=True, height=350)
                        st.plotly_chart(fig, width="stretch")

    with comp_tab3:
        st.markdown("#### Detailed Feature Count Comparison")

        # Display full comparison table with formatting
        display_df = comparison_df[
            ["Grid", "Total Features", "Data Sources", "Inference Cells", "Total Samples", "AlphaEarth"]
        ].copy()

        # Format numbers with commas
        for col in ["Total Features", "Inference Cells", "Total Samples"]:
            display_df[col] = display_df[col].apply(lambda x: f"{x:,}")

        # Format boolean as Yes/No
        display_df["AlphaEarth"] = display_df["AlphaEarth"].apply(lambda x: "✓" if x else "✗")

        st.dataframe(display_df, hide_index=True, width="stretch")


@st.fragment
def render_feature_count_explorer(cache: DatasetAnalysisCache):
    """Render interactive detailed configuration explorer using fragments."""
    st.markdown("### Detailed Configuration Explorer")
    st.markdown("Select specific grid configuration and data sources for detailed statistics")

    # Grid selection
    grid_options = [gc["grid_name"] for gc in cache.grid_configs]

    col1, col2 = st.columns(2)

    with col1:
        grid_level_combined = st.selectbox(
            "Grid Configuration",
            options=grid_options,
            index=0,
            help="Select the grid system and resolution level",
            key="feature_grid_select",
        )

    with col2:
        target = st.selectbox(
            "Target Dataset",
            options=["darts_rts", "darts_mllabels"],
            index=0,
            help="Select the target dataset",
            key="feature_target_select",
        )

    # Find the selected grid config
    selected_grid_config = next(gc for gc in cache.grid_configs if gc["grid_name"] == grid_level_combined)
    grid = selected_grid_config["grid"]
    level = selected_grid_config["level"]
    disable_alphaearth = selected_grid_config["disable_alphaearth"]

    # Members selection
    st.markdown("#### Select Data Sources")

    all_members = ["AlphaEarth", "ArcticDEM", "ERA5-yearly", "ERA5-seasonal", "ERA5-shoulder"]

    # Use columns for checkboxes
    cols = st.columns(len(all_members))
    selected_members = []

    for idx, member in enumerate(all_members):
        with cols[idx]:
            if member == "AlphaEarth" and disable_alphaearth:
                st.checkbox(
                    member,
                    value=False,
                    disabled=True,
                    help=f"Not available for {grid} level {level}",
                    key=f"feature_member_{member}",
                )
            else:
                if st.checkbox(member, value=True, key=f"feature_member_{member}"):
                    selected_members.append(member)

    # Show results if at least one member is selected
    if selected_members:
        st.markdown("---")

        ensemble = DatasetEnsemble(grid=grid, level=level, target=target, members=selected_members)

        with st.spinner("Computing dataset statistics..."):
            stats = ensemble.get_stats()

        # High-level metrics
        col1, col2, col3, col4, col5 = st.columns(5)
        with col1:
            st.metric("Total Features", f"{stats['total_features']:,}")
        with col2:
            # Calculate minimum cells across all data sources (for inference capability)
            min_cells = min(
                member_stats["dimensions"]["cell_ids"]  # type: ignore[index]
                for member_stats in stats["members"].values()
            )
            st.metric("Inference Cells", f"{min_cells:,}", help="Number of union of cells across all data sources")
        with col3:
            st.metric("Data Sources", len(selected_members))
        with col4:
            st.metric("Total Samples", f"{stats['num_target_samples']:,}")
        with col5:
            # Calculate total data points
            total_points = stats["total_features"] * stats["num_target_samples"]
            st.metric("Total Data Points", f"{total_points:,}")

        # Feature breakdown by source
        st.markdown("#### Feature Breakdown by Data Source")

        breakdown_data = []
        for member, member_stats in stats["members"].items():
            breakdown_data.append(
                {
                    "Data Source": member,
                    "Number of Features": member_stats["num_features"],
                    "Percentage": f"{member_stats['num_features'] / stats['total_features'] * 100:.1f}%",  # type: ignore[operator]
                }
            )

        # Add lon/lat
        if ensemble.add_lonlat:
            breakdown_data.append(
                {
                    "Data Source": "Lon/Lat",
                    "Number of Features": 2,
                    "Percentage": f"{2 / stats['total_features'] * 100:.1f}%",
                }
            )

        breakdown_df = pd.DataFrame(breakdown_data)

        # Get color palette for data sources
        n_sources = len(breakdown_df)
        source_colors = get_palette("data_sources", n_colors=n_sources)

        # Create pie chart
        fig = px.pie(
            breakdown_df,
            names="Data Source",
            values="Number of Features",
            title="Feature Distribution by Data Source",
            hole=0.4,
            color_discrete_sequence=source_colors,
        )
        fig.update_traces(textposition="inside", textinfo="percent+label")
        st.plotly_chart(fig, width="stretch")

        # Show detailed table
        st.dataframe(breakdown_df, hide_index=True, width="stretch")

        # Detailed member information
        with st.expander("📦 Detailed Source Information", expanded=False):
            for member, member_stats in stats["members"].items():
                st.markdown(f"### {member}")

                metric_cols = st.columns(4)
                with metric_cols[0]:
                    st.metric("Features", member_stats["num_features"])
                with metric_cols[1]:
                    st.metric("Variables", member_stats["num_variables"])
                with metric_cols[2]:
                    dim_str = " x ".join([str(dim) for dim in member_stats["dimensions"].values()])  # type: ignore[union-attr]
                    st.metric("Shape", dim_str)
                with metric_cols[3]:
                    total_points = 1
                    for dim_size in member_stats["dimensions"].values():  # type: ignore[union-attr]
                        total_points *= dim_size
                    st.metric("Data Points", f"{total_points:,}")

                # Variables
                st.markdown("**Variables:**")
                vars_html = " ".join(
                    [
                        f'<span style="background-color: #e3f2fd; color: #1976d2; padding: 4px 8px; '
                        f'border-radius: 4px; margin: 2px; display: inline-block; font-size: 0.9em;">{v}</span>'
                        for v in member_stats["variables"]  # type: ignore[union-attr]
                    ]
                )
                st.markdown(vars_html, unsafe_allow_html=True)

                # Dimensions
                st.markdown("**Dimensions:**")
                dim_html = " ".join(
                    [
                        f'<span style="background-color: #f3e5f5; color: #7b1fa2; padding: 4px 8px; '
                        f'border-radius: 4px; margin: 2px; display: inline-block; font-size: 0.9em;">'
                        f"{dim_name}: {dim_size}</span>"
                        for dim_name, dim_size in member_stats["dimensions"].items()  # type: ignore[union-attr]
                    ]
                )
                st.markdown(dim_html, unsafe_allow_html=True)

                st.markdown("---")
    else:
        st.info("👆 Select at least one data source to see feature statistics")


def render_feature_count_section(cache: DatasetAnalysisCache):
    """Render the feature count section with comparison and explorer."""
    st.subheader("🔢 Feature Counts by Dataset Configuration")

    st.markdown(
        """
        This visualization shows the total number of features that would be generated
        for different combinations of data sources and grid configurations.
        """
    )

    # Static comparison across all grids
    render_feature_count_comparison(cache)

    st.divider()

    # Interactive explorer for detailed analysis
    render_feature_count_explorer(cache)


def render_dataset_analysis():
    """Render the dataset analysis section with sample and feature counts."""
    st.header("📈 Dataset Analysis")

    # Load all data once and cache it
    with st.spinner("Loading dataset analysis data..."):
        cache = load_dataset_analysis_data()

    # Create tabs for the two different analyses
    analysis_tabs = st.tabs(["📊 Sample Counts", "🔢 Feature Counts"])

    with analysis_tabs[0]:
        render_sample_count_overview(cache)

    with analysis_tabs[1]:
        render_feature_count_section(cache)


def render_training_results_summary(training_results):
    """Render summary metrics for training results."""
    st.header("📊 Training Results Summary")
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        tasks = {tr.settings.get("task", "Unknown") for tr in training_results}
        st.metric("Tasks", len(tasks))

    with col2:
        grids = {tr.settings.get("grid", "Unknown") for tr in training_results}
        st.metric("Grid Types", len(grids))

    with col3:
        models = {tr.settings.get("model", "Unknown") for tr in training_results}
        st.metric("Model Types", len(models))

    with col4:
        latest = training_results[0]  # Already sorted by creation time
        latest_date = datetime.fromtimestamp(latest.created_at).strftime("%Y-%m-%d")
        st.metric("Latest Run", latest_date)


def render_experiment_results(training_results):
    """Render detailed experiment results table and expandable details."""
    st.header("🎯 Experiment Results")
    st.subheader("Results Table")

    # Build a summary dataframe
    summary_data = []
    for tr in training_results:
        # Extract best scores from the results dataframe
        score_cols = [col for col in tr.results.columns if col.startswith("mean_test_")]

        best_scores = {}
        for col in score_cols:
            metric_name = col.replace("mean_test_", "")
            best_score = tr.results[col].max()
            best_scores[metric_name] = best_score

        # Get primary metric (usually the first one or accuracy)
        primary_metric = (
            "accuracy"
            if "mean_test_accuracy" in tr.results.columns
            else score_cols[0].replace("mean_test_", "")
            if score_cols
            else "N/A"
        )
        primary_score = best_scores.get(primary_metric, 0.0)

        summary_data.append(
            {
                "Date": datetime.fromtimestamp(tr.created_at).strftime("%Y-%m-%d %H:%M"),
                "Task": tr.settings.get("task", "Unknown"),
                "Grid": tr.settings.get("grid", "Unknown"),
                "Level": tr.settings.get("level", "Unknown"),
                "Model": tr.settings.get("model", "Unknown"),
                f"Best {primary_metric.title()}": f"{primary_score:.4f}",
                "Trials": len(tr.results),
                "Path": str(tr.path.name),
            }
        )

    summary_df = pd.DataFrame(summary_data)

    # Display with color coding for best scores
    st.dataframe(
        summary_df,
        width="stretch",
        hide_index=True,
    )

    st.divider()

    # Expandable details for each result
    st.subheader("Individual Experiment Details")

    for tr in training_results:
        with st.expander(tr.get_display_name("task_first")):
            col1, col2 = st.columns([1, 2])

            with col1:
                st.write("**Configuration:**")
                st.write(f"- **Task:** {tr.settings.get('task', 'Unknown')}")
                st.write(f"- **Grid:** {tr.settings.get('grid', 'Unknown')}")
                st.write(f"- **Level:** {tr.settings.get('level', 'Unknown')}")
                st.write(f"- **Model:** {tr.settings.get('model', 'Unknown')}")
                st.write(f"- **CV Splits:** {tr.settings.get('cv_splits', 'Unknown')}")
                st.write(f"- **Classes:** {tr.settings.get('classes', 'Unknown')}")

                st.write("\n**Files:**")
                st.write("- 📊 search_results.parquet")
                st.write("- 🧮 best_estimator_state.nc")
                st.write("- 🎯 predicted_probabilities.parquet")
                st.write("- ⚙️ search_settings.toml")

            with col2:
                st.write("**Best Scores:**")

                # Extract all test scores
                score_cols = [col for col in tr.results.columns if col.startswith("mean_test_")]

                if score_cols:
                    metric_data = []
                    for col in score_cols:
                        metric_name = col.replace("mean_test_", "").title()
                        best_score = tr.results[col].max()
                        mean_score = tr.results[col].mean()
                        std_score = tr.results[col].std()

                        metric_data.append(
                            {
                                "Metric": metric_name,
                                "Best": f"{best_score:.4f}",
                                "Mean": f"{mean_score:.4f}",
                                "Std": f"{std_score:.4f}",
                            }
                        )

                    metric_df = pd.DataFrame(metric_data)
                    st.dataframe(metric_df, width="stretch", hide_index=True)
                else:
                    st.write("No test scores found in results.")

                # Show parameter space explored
                if "initial_K" in tr.results.columns:  # Common parameter
                    st.write("\n**Parameter Ranges Explored:**")
                    for param in ["initial_K", "eps_cl", "eps_e"]:
                        if param in tr.results.columns:
                            min_val = tr.results[param].min()
                            max_val = tr.results[param].max()
                            unique_vals = tr.results[param].nunique()
                            st.write(f"- **{param}:** {unique_vals} values ({min_val:.2e} to {max_val:.2e})")

            st.write(f"\n**Path:** `{tr.path}`")


def render_overview_page():
    """Render the Overview page of the dashboard."""
    st.title("🏡 Entropice Overview")
    st.markdown(
        """
        Welcome to the Entropice Dashboard! This overview page provides a summary of your
        training experiments and dataset analyses.

        Use the sections below to explore training results, dataset sample counts,
        and feature configurations.
        """
    )
    # Load training results
    training_results = load_all_training_results()

    if not training_results:
        st.warning("No training results found. Please run some training experiments first.")
    else:
        st.write(f"Found **{len(training_results)}** training result(s)")

        st.divider()

        # Render training results sections
        render_training_results_summary(training_results)

        st.divider()

        render_experiment_results(training_results)

    st.divider()

    # Render dataset analysis section
    render_dataset_analysis()

    st.balloons()
