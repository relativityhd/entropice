"""Overview page: List of available result directories with some summary statistics."""

from datetime import datetime
from typing import cast

import pandas as pd
import plotly.express as px
import streamlit as st
from stopuhr import stopwatch

from entropice.dashboard.utils.colors import get_palette
from entropice.dashboard.utils.loaders import load_all_training_results
from entropice.dashboard.utils.stats import (
    DatasetStatistics,
    load_all_default_dataset_statistics,
)
from entropice.utils.types import (
    GridConfig,
    L2SourceDataset,
    TargetDataset,
    grid_configs,
)


def render_sample_count_overview():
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
    all_stats = load_all_default_dataset_statistics()
    sample_df = DatasetStatistics.get_sample_count_df(all_stats)
    target_datasets = ["darts_rts", "darts_mllabels"]

    # Create tabs for different views
    tab1, tab2, tab3 = st.tabs(["📈 Heatmap", "📊 Bar Chart", "📋 Data Table"])

    with tab1:
        st.markdown("### Sample Counts Heatmap")
        st.markdown("Showing counts of samples with coverage")

        # Create heatmap for each target dataset
        for target in target_datasets:
            target_df = sample_df[sample_df["Target"] == target.replace("darts_", "")]

            # Pivot for heatmap: Grid x Task
            pivot_df = target_df.pivot_table(
                index="Grid",
                columns="Task",
                values="Samples (Coverage)",
                aggfunc="mean",
            )

            # Sort index by grid type and level
            sort_order = sample_df[["Grid", "Grid_Level_Sort"]].drop_duplicates().set_index("Grid")
            pivot_df = pivot_df.reindex(sort_order.sort_values("Grid_Level_Sort").index)

            # Get color palette for sample counts
            sample_colors = get_palette(f"sample_counts_{target}", n_colors=10)

            fig = px.imshow(
                pivot_df,
                labels={
                    "x": "Task",
                    "y": "Grid Configuration",
                    "color": "Sample Count",
                },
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
        st.markdown("Showing counts of samples with coverage")

        # Create a faceted bar chart showing both targets side by side
        # Get color palette for tasks
        n_tasks = sample_df["Task"].nunique()
        task_colors = get_palette("task_types", n_colors=n_tasks)

        fig = px.bar(
            sample_df,
            x="Grid",
            y="Samples (Coverage)",
            color="Task",
            facet_col="Target",
            barmode="group",
            title="Sample Counts by Grid Configuration and Target Dataset",
            labels={
                "Grid": "Grid Configuration",
                "Samples (Coverage)": "Number of Samples",
            },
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
        display_df = sample_df[["Grid", "Target", "Task", "Samples (Coverage)", "Coverage %"]].copy()

        # Format numbers with commas
        display_df["Samples (Coverage)"] = display_df["Samples (Coverage)"].apply(lambda x: f"{x:,}")
        # Format coverage as percentage with 2 decimal places
        display_df["Coverage %"] = display_df["Coverage %"].apply(lambda x: f"{x:.2f}%")

        st.dataframe(display_df, hide_index=True, width="stretch")


def render_feature_count_comparison():
    """Render static comparison of feature counts across all grid configurations."""
    st.markdown("### Feature Count Comparison Across Grid Configurations")
    st.markdown("Comparing feature counts for all grid configurations with all data sources enabled")

    # Get data from cache
    all_stats = load_all_default_dataset_statistics()
    comparison_df = DatasetStatistics.get_feature_count_df(all_stats)
    breakdown_df = DatasetStatistics.get_feature_breakdown_df(all_stats)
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
            labels={
                "Grid": "Grid Configuration",
                "Number of Features": "Number of Features",
            },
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
                labels={
                    "Grid": "Grid Configuration",
                    "Inference Cells": "Number of Cells",
                },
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
                labels={
                    "Grid": "Grid Configuration",
                    "Total Samples": "Number of Samples",
                },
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
            [
                "Grid",
                "Total Features",
                "Data Sources",
                "Inference Cells",
                "Total Samples",
            ]
        ].copy()

        # Format numbers with commas
        for col in ["Total Features", "Inference Cells", "Total Samples"]:
            display_df[col] = display_df[col].apply(lambda x: f"{x:,}")

        st.dataframe(display_df, hide_index=True, width="stretch")


@st.fragment
def render_feature_count_explorer():
    """Render interactive detailed configuration explorer using fragments."""
    st.markdown("### Detailed Configuration Explorer")
    st.markdown("Select specific grid configuration and data sources for detailed statistics")

    # Grid selection
    grid_options = [gc.display_name for gc in grid_configs]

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
    selected_grid_config: GridConfig = next(gc for gc in grid_configs if gc.display_name == grid_level_combined)

    # Get available members from the stats
    all_stats = load_all_default_dataset_statistics()
    stats = all_stats[selected_grid_config.id]
    available_members = cast(list[L2SourceDataset], list(stats.members.keys()))

    # Members selection
    st.markdown("#### Select Data Sources")

    all_members = cast(
        list[L2SourceDataset],
        ["AlphaEarth", "ArcticDEM", "ERA5-yearly", "ERA5-seasonal", "ERA5-shoulder"],
    )

    # Use columns for checkboxes
    cols = st.columns(len(all_members))
    selected_members: list[L2SourceDataset] = []

    for idx, member in enumerate(all_members):
        with cols[idx]:
            default_value = member in available_members
            if st.checkbox(member, value=default_value, key=f"feature_member_{member}"):
                selected_members.append(cast(L2SourceDataset, member))

    # Show results if at least one member is selected
    if selected_members:
        st.markdown("---")

        # Get statistics from cache (already loaded)
        grid_stats = all_stats[selected_grid_config.id]

        # Filter to selected members only
        selected_member_stats = {m: grid_stats.members[m] for m in selected_members if m in grid_stats.members}

        # Calculate total features for selected members
        total_features = sum(ms.feature_count for ms in selected_member_stats.values())

        # Get target stats
        target_stats = grid_stats.target[cast(TargetDataset, target)]

        # High-level metrics
        col1, col2, col3, col4, col5 = st.columns(5)
        with col1:
            st.metric("Total Features", f"{total_features:,}")
        with col2:
            # Calculate minimum cells across all data sources (for inference capability)
            min_cells = min(member_stats.dimensions["cell_ids"] for member_stats in selected_member_stats.values())
            st.metric(
                "Inference Cells",
                f"{min_cells:,}",
                help="Number of union of cells across all data sources",
            )
        with col3:
            st.metric("Data Sources", len(selected_members))
        with col4:
            # Use binary task training cells as sample count
            st.metric("Total Samples", f"{target_stats.training_cells['binary']:,}")
        with col5:
            # Calculate total data points
            total_points = total_features * target_stats.training_cells["binary"]
            st.metric("Total Data Points", f"{total_points:,}")

        # Feature breakdown by source
        st.markdown("#### Feature Breakdown by Data Source")

        breakdown_data = []
        for member, member_stats in selected_member_stats.items():
            breakdown_data.append(
                {
                    "Data Source": member,
                    "Number of Features": member_stats.feature_count,
                    "Percentage": f"{member_stats.feature_count / total_features * 100:.1f}%",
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
            for member, member_stats in selected_member_stats.items():
                st.markdown(f"### {member}")

                metric_cols = st.columns(4)
                with metric_cols[0]:
                    st.metric("Features", member_stats.feature_count)
                with metric_cols[1]:
                    st.metric("Variables", len(member_stats.variable_names))
                with metric_cols[2]:
                    dim_str = " x ".join([str(dim) for dim in member_stats.dimensions.values()])
                    st.metric("Shape", dim_str)
                with metric_cols[3]:
                    total_points = 1
                    for dim_size in member_stats.dimensions.values():
                        total_points *= dim_size
                    st.metric("Data Points", f"{total_points:,}")

                # Variables
                st.markdown("**Variables:**")
                vars_html = " ".join(
                    [
                        f'<span style="background-color: #e3f2fd; color: #1976d2; padding: 4px 8px; '
                        f'border-radius: 4px; margin: 2px; display: inline-block; font-size: 0.9em;">{v}</span>'
                        for v in member_stats.variable_names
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
                        for dim_name, dim_size in member_stats.dimensions.items()
                    ]
                )
                st.markdown(dim_html, unsafe_allow_html=True)

                # Size on disk
                size_mb = member_stats.size_bytes / (1024 * 1024)
                st.markdown(f"**Size on Disk:** {size_mb:.2f} MB")

                st.markdown("---")
    else:
        st.info("👆 Select at least one data source to see feature statistics")


def render_feature_count_section():
    """Render the feature count section with comparison and explorer."""
    st.subheader("🔢 Feature Counts by Dataset Configuration")

    st.markdown(
        """
        This visualization shows the total number of features that would be generated
        for different combinations of data sources and grid configurations.
        """
    )

    # Static comparison across all grids
    render_feature_count_comparison()

    st.divider()

    # Interactive explorer for detailed analysis
    render_feature_count_explorer()


def render_dataset_analysis():
    """Render the dataset analysis section with sample and feature counts."""
    st.header("📈 Dataset Analysis")

    # Create tabs for the two different analyses
    analysis_tabs = st.tabs(["📊 Sample Counts", "🔢 Feature Counts"])

    with analysis_tabs[0]:
        render_sample_count_overview()

    with analysis_tabs[1]:
        render_feature_count_section()


def render_training_results_summary(training_results):
    """Render summary metrics for training results."""
    st.header("📊 Training Results Summary")
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        tasks = {tr.settings.task for tr in training_results}
        st.metric("Tasks", len(tasks))

    with col2:
        grids = {tr.settings.grid for tr in training_results}
        st.metric("Grid Types", len(grids))

    with col3:
        models = {tr.settings.model for tr in training_results}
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
                "Task": tr.settings.task,
                "Grid": tr.settings.grid,
                "Level": tr.settings.level,
                "Model": tr.settings.model,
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
        display_name = (
            f"{tr.display_info.task} | {tr.display_info.model} | {tr.display_info.grid}{tr.display_info.level}"
        )
        with st.expander(display_name):
            col1, col2 = st.columns([1, 2])

            with col1:
                st.write("**Configuration:**")
                st.write(f"- **Task:** {tr.settings.task}")
                st.write(f"- **Grid:** {tr.settings.grid}")
                st.write(f"- **Level:** {tr.settings.level}")
                st.write(f"- **Model:** {tr.settings.model}")
                st.write(f"- **CV Splits:** {tr.settings.cv_splits}")
                st.write(f"- **Classes:** {tr.settings.classes}")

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

    stopwatch.summary()
