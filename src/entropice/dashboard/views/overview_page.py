"""Overview page: List of available result directories with some summary statistics."""

from datetime import datetime
from typing import cast

import pandas as pd
import streamlit as st
from stopuhr import stopwatch

from entropice.dashboard.plots.overview import (
    create_feature_breakdown_donut,
    create_feature_count_stacked_bar,
    create_feature_distribution_pie,
    create_inference_cells_bar,
    create_sample_count_bar_chart,
)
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
    st.markdown(
        """
        This visualization shows the number of available training samples for each combination of:
        - **Task**: binary, count, density
        - **Target Dataset**: darts_rts, darts_mllabels
        - **Grid System**: hex, healpix
        - **Grid Level**: varying by grid type
        """
    )

    # Get sample count DataFrame from cache
    all_stats = load_all_default_dataset_statistics()
    sample_df = DatasetStatistics.get_sample_count_df(all_stats)

    # Get color palettes for each target dataset
    n_tasks = sample_df["Task"].nunique()
    target_color_maps = {
        "rts": get_palette("task_types", n_colors=n_tasks),
        "mllabels": get_palette("data_sources", n_colors=n_tasks),
    }

    # Create and display bar chart
    fig = create_sample_count_bar_chart(sample_df, target_color_maps=target_color_maps)
    st.plotly_chart(fig, use_container_width=True)

    # Display full table with formatting
    st.markdown("#### Detailed Sample Counts")
    display_df = sample_df[["Grid", "Target", "Task", "Samples (Coverage)", "Coverage %"]].copy()

    # Format numbers with commas
    display_df["Samples (Coverage)"] = display_df["Samples (Coverage)"].apply(lambda x: f"{x:,}")
    # Format coverage as percentage with 2 decimal places
    display_df["Coverage %"] = display_df["Coverage %"].apply(lambda x: f"{x:.2f}%")

    st.dataframe(display_df, hide_index=True, use_container_width=True)


def render_feature_count_comparison():
    """Render static comparison of feature counts across all grid configurations."""
    st.markdown(
        """
        Comparing dataset characteristics for all grid configurations with all data sources enabled.
        - **Features**: Total number of input features from all data sources
        - **Spatial Coverage**: Number of grid cells with complete data coverage
        """
    )

    # Get data from cache
    all_stats = load_all_default_dataset_statistics()
    comparison_df = DatasetStatistics.get_feature_count_df(all_stats)
    breakdown_df = DatasetStatistics.get_feature_breakdown_df(all_stats)
    breakdown_df = breakdown_df.sort_values("Grid_Level_Sort")

    # Get all unique data sources and create color map
    unique_sources = sorted(breakdown_df["Data Source"].unique())
    n_sources = len(unique_sources)
    source_color_list = get_palette("data_sources", n_colors=n_sources)
    source_color_map = dict(zip(unique_sources, source_color_list))

    # Create and display stacked bar chart
    fig = create_feature_count_stacked_bar(breakdown_df, source_color_map=source_color_map)
    st.plotly_chart(fig, use_container_width=True)

    # Add spatial coverage metric
    n_grids = len(comparison_df)
    grid_colors = get_palette("grid_configs", n_colors=n_grids)

    fig_cells = create_inference_cells_bar(comparison_df, grid_colors=grid_colors)
    st.plotly_chart(fig_cells, use_container_width=True)

    # Display full comparison table with formatting
    st.markdown("#### Detailed Comparison Table")
    display_df = comparison_df[
        [
            "Grid",
            "Total Features",
            "Data Sources",
            "Inference Cells",
        ]
    ].copy()

    # Format numbers with commas
    for col in ["Total Features", "Inference Cells"]:
        display_df[col] = display_df[col].apply(lambda x: f"{x:,}")

    st.dataframe(display_df, hide_index=True, use_container_width=True)


@st.fragment
def render_feature_count_explorer():
    """Render interactive detailed configuration explorer using fragments."""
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

        # Get all unique data sources and create color map
        unique_sources = sorted(breakdown_df["Data Source"].unique())
        n_sources = len(unique_sources)
        source_color_list = get_palette("data_sources", n_colors=n_sources)
        source_color_map = dict(zip(unique_sources, source_color_list))

        # Create and display pie chart
        fig = create_feature_distribution_pie(breakdown_df, source_color_map=source_color_map)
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


def render_dataset_analysis():
    """Render the dataset analysis section with sample and feature counts."""
    st.header("📈 Dataset Analysis")

    # Create tabs for different analysis views
    analysis_tabs = st.tabs(
        [
            "📊 Training Samples",
            "📈 Dataset Characteristics",
            "🔍 Feature Breakdown",
            "⚙️ Configuration Explorer",
        ]
    )

    with analysis_tabs[0]:
        st.subheader("Training Samples by Configuration")
        render_sample_count_overview()

    with analysis_tabs[1]:
        st.subheader("Dataset Characteristics Across Grid Configurations")
        render_feature_count_comparison()

    with analysis_tabs[2]:
        st.subheader("Feature Breakdown by Data Source")
        # Get data from cache
        all_stats = load_all_default_dataset_statistics()
        comparison_df = DatasetStatistics.get_feature_count_df(all_stats)
        breakdown_df = DatasetStatistics.get_feature_breakdown_df(all_stats)
        breakdown_df = breakdown_df.sort_values("Grid_Level_Sort")

        # Get all unique data sources and create color map
        unique_sources = sorted(breakdown_df["Data Source"].unique())
        n_sources = len(unique_sources)
        source_color_list = get_palette("data_sources", n_colors=n_sources)
        source_color_map = dict(zip(unique_sources, source_color_list))

        st.markdown("Showing percentage contribution of each data source across all grid configurations")

        # Sparse Resolution girds
        for res in ["sparse", "low", "medium"]:
            cols = st.columns(2)
            with cols[0]:
                grid_configs_res = [gc for gc in grid_configs if gc.res == res and gc.grid == "hex"]
                for gc in grid_configs_res:
                    grid_display = gc.display_name
                    grid_data = breakdown_df[breakdown_df["Grid"] == grid_display]
                    fig = create_feature_breakdown_donut(grid_data, grid_display, source_color_map=source_color_map)
                    st.plotly_chart(fig, width="stretch", key=f"donut_{grid_display}")
            with cols[1]:
                grid_configs_res = [gc for gc in grid_configs if gc.res == res and gc.grid == "healpix"]
                for gc in grid_configs_res:
                    grid_display = gc.display_name
                    grid_data = breakdown_df[breakdown_df["Grid"] == grid_display]
                    fig = create_feature_breakdown_donut(grid_data, grid_display, source_color_map=source_color_map)
                    st.plotly_chart(fig, width="stretch", key=f"donut_{grid_display}")

        # Create donut charts for each grid configuration
        # num_grids = len(comparison_df)
        # cols_per_row = 3
        # num_rows = (num_grids + cols_per_row - 1) // cols_per_row

        # for row_idx in range(num_rows):
        #     cols = st.columns(cols_per_row)
        #     for col_idx in range(cols_per_row):
        #         grid_idx = row_idx * cols_per_row + col_idx
        #         if grid_idx < num_grids:
        #             grid_config = comparison_df.iloc[grid_idx]["Grid"]
        #             grid_data = breakdown_df[breakdown_df["Grid"] == grid_config]

        #             with cols[col_idx]:
        #                 fig = create_feature_breakdown_donut(grid_data, grid_config, source_color_map=source_color_map)
        #                 st.plotly_chart(fig, use_container_width=True)

    with analysis_tabs[3]:
        st.subheader("Interactive Configuration Explorer")
        render_feature_count_explorer()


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
