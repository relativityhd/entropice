"""Data page: Visualization of the data."""

from typing import cast

import streamlit as st
from stopuhr import stopwatch

from entropice.dashboard.sections.areas import render_area_information_tab
from entropice.dashboard.sections.dataset_statistics import render_ensemble_details
from entropice.dashboard.sections.targets import render_target_information_tab
from entropice.dashboard.utils.stats import DatasetStatistics
from entropice.ml.dataset import DatasetEnsemble, TrainingSet
from entropice.utils.types import (
    GridConfig,
    L2SourceDataset,
    TargetDataset,
    Task,
    TemporalMode,
    all_target_datasets,
    all_tasks,
    grid_configs,
)


def render_dataset_configuration_sidebar() -> DatasetEnsemble:
    """Render dataset configuration selector in sidebar with form.

    Stores the selected ensemble in session state when form is submitted.
    """
    with st.sidebar.form("dataset_config_form"):
        st.header("Dataset Configuration")

        # Grid selection
        grid_options = [gc.display_name for gc in grid_configs]

        grid_level_combined = st.selectbox(
            "Grid Configuration",
            options=grid_options,
            index=0,
            help="Select the grid system and resolution level",
        )

        # Find the selected grid config
        selected_grid_config: GridConfig = next(gc for gc in grid_configs if gc.display_name == grid_level_combined)

        # Temporal mode selection
        temporal_mode = st.selectbox(
            "Temporal Mode",
            options=cast(list[TemporalMode], ["synopsis", "feature", 2018, 2019, 2020, 2021, 2022, 2023]),
            index=0,
            format_func=lambda x: "Synopsis (all years)"
            if x == "synopsis"
            else "Years-as-Features"
            if x == "feature"
            else f"Year {x}",
            help="Select temporal mode: 'synopsis' for temporal features or specific year",
        )

        # Members selection
        st.subheader("Dataset Members")

        all_members = cast(
            list[L2SourceDataset],
            ["AlphaEarth", "ArcticDEM", "ERA5-yearly", "ERA5-seasonal", "ERA5-shoulder"],
        )
        selected_members: list[L2SourceDataset] = []

        for member in all_members:
            if st.checkbox(member, value=True, help=f"Include {member} in the dataset"):
                selected_members.append(member)

        # Form submit button
        submitted = st.form_submit_button(
            "Load Dataset",
            type="primary",
            use_container_width=True,
            disabled=len(selected_members) == 0,
        )

        if not submitted:
            st.info("👆 Click 'Load Dataset' to apply changes.")
            st.stop()

    ensemble = DatasetEnsemble(
        grid=selected_grid_config.grid,
        level=selected_grid_config.level,
        temporal_mode=cast(TemporalMode, temporal_mode),
        members=selected_members,
    )
    return ensemble


def render_dataset_page():
    """Render the Dataset page of the dashboard."""
    st.title("📊 Entropice Data Visualization")
    st.markdown(
        """
        This section allows you to visualize the source datasets and training data
        used in your experiments. Use the sidebar to configure the dataset parameters.
        """
    )

    # Get the selected dataset ensemble from sidebar
    ensemble = render_dataset_configuration_sidebar()

    # Display dataset ID in a styled container
    st.info(f"Loaded Dataset with ID `{ensemble.id()}`")

    st.divider()

    # Render dataset statistics section
    stats = DatasetStatistics.from_ensemble(ensemble)
    render_ensemble_details(ensemble.members, stats.members)

    st.divider()

    # Load data and precompute visualizations
    # First, load for all task - target combinations the training data
    train_data_dict: dict[TargetDataset, dict[Task, TrainingSet]] = {}
    for target in all_target_datasets:
        train_data_dict[target] = {}
        for task in all_tasks:
            train_data_dict[target][task] = ensemble.create_training_set(target=target, task=task)
    # Preload the grid GeoDataFrame
    grid_gdf = ensemble.read_grid()

    era5_members = [m for m in ensemble.members if m.startswith("ERA5")]
    # Create tabs for different data views
    tab_names = ["🎯 Targets", "📐 Areas"]
    # Add tabs for each member based on what's in the ensemble
    if "AlphaEarth" in ensemble.members:
        tab_names.append("🌍 AlphaEarth")
    if "ArcticDEM" in ensemble.members:
        tab_names.append("🏔️ ArcticDEM")
    if era5_members:
        tab_names.append("🌡️ ERA5")
    tabs = st.tabs(tab_names)

    with tabs[0]:
        st.header("🎯 Target Labels Visualization")
        if False:  #!  debug
            render_target_information_tab(train_data_dict)
    with tabs[1]:
        st.header("📐 Areas Visualization")
        render_area_information_tab(grid_gdf)
    tab_index = 2
    if "AlphaEarth" in ensemble.members:
        with tabs[tab_index]:
            st.header("🌍 AlphaEarth Visualization")
        tab_index += 1
    if "ArcticDEM" in ensemble.members:
        with tabs[tab_index]:
            st.header("🏔️ ArcticDEM Visualization")
        tab_index += 1
    if era5_members:
        with tabs[tab_index]:
            st.header("🌡️ ERA5 Visualization")

    st.balloons()
    stopwatch.summary()
