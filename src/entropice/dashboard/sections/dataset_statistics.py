"""Dataset Statistics Section for Entropice Dashboard."""

import pandas as pd
import streamlit as st

from entropice.dashboard.plots.dataset_statistics import (
    create_feature_breakdown_donuts_grid,
    create_feature_count_stacked_bar,
    create_feature_distribution_pie,
    create_inference_cells_bar,
    create_member_details_table,
    create_sample_count_bar_chart,
)
from entropice.dashboard.utils.colors import get_palette
from entropice.dashboard.utils.stats import DatasetStatistics, load_all_default_dataset_statistics
from entropice.utils.types import (
    GridLevel,
    L2SourceDataset,
    TargetDataset,
    Task,
    TemporalMode,
    all_l2_source_datasets,
    grid_configs,
)

type DatasetStatsCache = dict[GridLevel, dict[TemporalMode, DatasetStatistics]]


def render_training_samples_tab(sample_df: pd.DataFrame):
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

    # Create and display bar chart
    fig = create_sample_count_bar_chart(sample_df)
    st.plotly_chart(fig, width="stretch")

    # Display full table with formatting
    st.markdown("#### Detailed Sample Counts")
    # Format numbers with commas
    sample_df["Samples (Coverage)"] = sample_df["Samples (Coverage)"].apply(lambda x: f"{x:,}")
    # Format coverage as percentage with 2 decimal places
    sample_df["Coverage %"] = sample_df["Coverage %"].apply(lambda x: f"{x:.2f}%")

    st.dataframe(sample_df, hide_index=True, width="stretch")


def render_dataset_characteristics_tab(
    breakdown_df: pd.DataFrame, sample_df: pd.DataFrame, comparison_df: pd.DataFrame
):
    """Render static comparison of feature counts across all grid configurations."""
    st.markdown(
        """
        Comparing dataset characteristics for all grid configurations with all data sources enabled.
        - **Features**: Total number of input features from all data sources
        - **Spatial Coverage**: Number of grid cells with complete data coverage
        """
    )

    # Get data from cache

    # Create and display stacked bar chart
    fig = create_feature_count_stacked_bar(breakdown_df)
    st.plotly_chart(fig, width="stretch")

    # Add spatial coverage metric
    fig_cells = create_inference_cells_bar(sample_df)
    st.plotly_chart(fig_cells, width="stretch")

    # Display full comparison table with formatting
    st.markdown("#### Detailed Comparison Table")
    st.dataframe(comparison_df, hide_index=True, width="stretch")


def render_feature_breakdown_tab(breakdown_df: pd.DataFrame):
    """Render feature breakdown by member across grid configurations and temporal modes."""
    st.markdown(
        """
        Visualizing feature contribution of each data source (member) across all grid configurations
        and temporal modes. Each donut chart represents the feature breakdown for a specific
        grid-temporal mode combination.
        """
    )
    # Create and display the grid of donut charts
    fig = create_feature_breakdown_donuts_grid(breakdown_df)
    st.plotly_chart(fig, width="stretch")

    # Display full breakdown table with formatting
    st.markdown("#### Detailed Breakdown Table")
    st.dataframe(breakdown_df, hide_index=True, width="stretch")


@st.fragment
def render_configuration_explorer_tab(dataset_stats: DatasetStatsCache):  # noqa: C901
    """Render interactive detailed configuration explorer."""
    st.markdown(
        """
        Explore detailed statistics for a specific dataset configuration.
        Select your grid, temporal mode, target dataset, task, and data sources to see comprehensive statistics.
        """
    )

    # Grid selection
    grid_options = [gc.display_name for gc in grid_configs]

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        selected_grid_display = st.selectbox(
            "Grid Configuration",
            options=grid_options,
            index=0,
            help="Select the grid system and resolution level",
            key="feature_grid_select",
        )

    with col2:
        # Create temporal mode options with proper formatting
        temporal_mode_options = ["feature", "synopsis"] + [str(year) for year in [2018, 2019, 2020, 2021, 2022, 2023]]
        temporal_mode_display = st.selectbox(
            "Temporal Mode",
            options=temporal_mode_options,
            index=0,
            help="Select the temporal mode (feature, synopsis, or specific year)",
            key="feature_temporal_mode_select",
        )
        # Convert back to proper type
        selected_temporal_mode: TemporalMode
        if temporal_mode_display.isdigit():
            selected_temporal_mode = int(temporal_mode_display)  # type: ignore[assignment]
        else:
            selected_temporal_mode = temporal_mode_display  # pyright: ignore[reportAssignmentType]

    with col3:
        selected_target: TargetDataset = st.selectbox(
            "Target Dataset",
            options=["darts_v1", "darts_mllabels"],
            index=0,
            help="Select the target dataset",
            key="feature_target_select",
        )

    with col4:
        selected_task: Task = st.selectbox(
            "Task",
            options=["binary", "count", "density", "count_regimes", "density_regimes"],
            index=0,
            help="Select the task type",
            key="feature_task_select",
        )

    # Find the selected grid config
    selected_grid_config = next(gc for gc in grid_configs if gc.display_name == selected_grid_display)

    # Get stats for the selected configuration
    mode_stats = dataset_stats[selected_grid_config.id]

    # Check if the selected temporal mode has stats
    if selected_temporal_mode not in mode_stats:
        st.warning(f"No statistics available for {selected_temporal_mode} mode with this grid configuration.")
        return

    stats = mode_stats[selected_temporal_mode]
    available_members = list(stats.members.keys())

    # Members selection
    st.markdown("#### Select Data Sources")

    # Use columns for checkboxes
    cols = st.columns(len(all_l2_source_datasets))
    selected_members: list[L2SourceDataset] = []

    for idx, member in enumerate(all_l2_source_datasets):
        with cols[idx]:
            default_value = member in available_members
            if st.checkbox(member, value=default_value, key=f"feature_member_{member}"):
                selected_members.append(member)  # type: ignore[arg-type]

    # Show results if at least one member is selected
    if selected_members:
        # Filter to selected members only
        selected_member_stats = {m: stats.members[m] for m in selected_members if m in stats.members}

        # Calculate total features for selected members
        total_features = sum(ms.feature_count for ms in selected_member_stats.values())

        # Get target stats if available
        if selected_target not in stats.target:
            st.warning(f"Target {selected_target} is not available for this configuration.")
            return

        target_stats = stats.target[selected_target]

        # Check if task is available
        if selected_task not in target_stats:
            st.warning(
                f"Task {selected_task} is not available for target {selected_target} in {selected_temporal_mode} mode."
            )
            return

        task_stats = target_stats[selected_task]

        # High-level metrics
        st.markdown("#### Configuration Summary")
        col1, col2, col3, col4, col5 = st.columns(5)
        with col1:
            st.metric("Total Features", f"{total_features:,}")
        with col2:
            # Calculate minimum cells across all data sources (for inference capability)
            if selected_member_stats:
                min_cells = min(member_stats.dimensions["cell_ids"] for member_stats in selected_member_stats.values())
            else:
                min_cells = 0
            st.metric(
                "Inference Cells",
                f"{min_cells:,}",
                help="Minimum number of cells across all selected data sources",
            )
        with col3:
            st.metric("Data Sources", len(selected_members))
        with col4:
            st.metric("Training Samples", f"{task_stats.training_cells:,}")
        with col5:
            # Calculate total data points
            total_points = total_features * task_stats.training_cells
            st.metric("Total Data Points", f"{total_points:,}")

        # Task-specific statistics
        st.markdown("#### Task Statistics")
        task_col1, task_col2, task_col3 = st.columns(3)
        with task_col1:
            st.metric("Task Type", selected_task.replace("_", " ").title())
        with task_col2:
            st.metric("Coverage", f"{task_stats.coverage:.2f}%")
        with task_col3:
            if task_stats.class_counts:
                st.metric("Number of Classes", len(task_stats.class_counts))
            else:
                st.metric("Task Mode", "Regression")

        # Class distribution for classification tasks
        if task_stats.class_distribution:
            st.markdown("#### Class Distribution")
            class_dist_df = pd.DataFrame(
                [
                    {
                        "Class": class_name,
                        "Count": task_stats.class_counts[class_name] if task_stats.class_counts else 0,
                        "Percentage": f"{pct:.2f}%",
                    }
                    for class_name, pct in task_stats.class_distribution.items()
                ]
            )
            st.dataframe(class_dist_df, hide_index=True, width="stretch")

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
        unique_members_for_color = sorted(selected_member_stats.keys())
        source_color_map_raw = {}
        for member in unique_members_for_color:
            source = member.split("-")[0]
            n_members = sum(1 for m in unique_members_for_color if m.split("-")[0] == source)
            palette = get_palette(source, n_colors=n_members + 2)
            idx = [m for m in unique_members_for_color if m.split("-")[0] == source].index(member)
            source_color_map_raw[member] = palette[idx + 1]

        # Create and display pie chart
        fig = create_feature_distribution_pie(breakdown_df, source_color_map=source_color_map_raw)
        st.plotly_chart(fig, width="stretch")

        # Show detailed table
        st.dataframe(breakdown_df, hide_index=True, width="stretch")

        # Detailed member information
        with st.expander("📦 Detailed Source Information", expanded=False):
            # Create detailed table
            member_details_dict = {
                member: {
                    "feature_count": ms.feature_count,
                    "variable_names": ms.variable_names,
                    "dimensions": ms.dimensions,
                    "size_bytes": ms.size_bytes,
                }
                for member, ms in selected_member_stats.items()
            }
            details_df = create_member_details_table(member_details_dict)
            st.dataframe(details_df, hide_index=True, width="stretch")

            # Individual member details
            for member, member_stats in selected_member_stats.items():
                st.markdown(f"### {member}")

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
                        f"{dim_name}: {dim_size:,}</span>"
                        for dim_name, dim_size in member_stats.dimensions.items()
                    ]
                )
                st.markdown(dim_html, unsafe_allow_html=True)

                st.markdown("---")
    else:
        st.info("👆 Select at least one data source to see feature statistics")


def render_dataset_statistics(all_stats: DatasetStatsCache):
    """Render the dataset statistics section with sample and feature counts."""
    st.header("📈 Dataset Statistics")

    all_stats: DatasetStatsCache = load_all_default_dataset_statistics()
    training_sample_df = DatasetStatistics.get_target_sample_count_df(all_stats)
    feature_breakdown_df = DatasetStatistics.get_feature_breakdown_df(all_stats)
    comparison_df = DatasetStatistics.get_comparison_df(all_stats)
    inference_sample_df = DatasetStatistics.get_inference_sample_count_df(all_stats)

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
        render_training_samples_tab(training_sample_df)

    with analysis_tabs[1]:
        st.subheader("Dataset Characteristics Across Grid Configurations")
        render_dataset_characteristics_tab(feature_breakdown_df, inference_sample_df, comparison_df)

    with analysis_tabs[2]:
        st.subheader("Feature Breakdown by Data Source")
        render_feature_breakdown_tab(feature_breakdown_df)

    with analysis_tabs[3]:
        st.subheader("Interactive Configuration Explorer")
        render_configuration_explorer_tab(all_stats)
