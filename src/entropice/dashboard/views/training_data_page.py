"""Training Data page: Visualization of training data distributions."""

from typing import cast

import streamlit as st
from stopuhr import stopwatch

from entropice.dashboard.plots.source_data import (
    render_alphaearth_map,
    render_alphaearth_overview,
    render_alphaearth_plots,
    render_arcticdem_map,
    render_arcticdem_overview,
    render_arcticdem_plots,
    render_areas_map,
    render_era5_map,
    render_era5_overview,
    render_era5_plots,
)
from entropice.dashboard.plots.training_data import (
    render_all_distribution_histograms,
    render_spatial_map,
)
from entropice.dashboard.utils.loaders import load_all_training_data, load_source_data
from entropice.ml.dataset import CategoricalTrainingDataset, DatasetEnsemble
from entropice.spatial import grids
from entropice.utils.types import GridConfig, L2SourceDataset, TargetDataset, Task, grid_configs


def render_dataset_configuration_sidebar():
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

        # Target feature selection
        target = st.selectbox(
            "Target Feature",
            options=["darts_rts", "darts_mllabels"],
            index=0,
            help="Select the target variable for training",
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
                selected_members.append(member)  # type: ignore[arg-type]

        # Form submit button
        load_button = st.form_submit_button(
            "Load Dataset",
            type="primary",
            use_container_width=True,
            disabled=len(selected_members) == 0,
        )

    # Create DatasetEnsemble only when form is submitted
    if load_button:
        ensemble = DatasetEnsemble(
            grid=selected_grid_config.grid,
            level=selected_grid_config.level,
            target=cast(TargetDataset, target),
            members=selected_members,
        )
        # Store ensemble in session state
        st.session_state["dataset_ensemble"] = ensemble
        st.session_state["dataset_loaded"] = True


def render_dataset_statistics(ensemble: DatasetEnsemble):
    """Render dataset statistics and configuration overview.

    Args:
        ensemble: The dataset ensemble configuration.

    """
    st.markdown("### 📊 Dataset Configuration")

    # Display current configuration in columns
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(label="Grid Type", value=ensemble.grid.upper())

    with col2:
        st.metric(label="Grid Level", value=ensemble.level)

    with col3:
        st.metric(label="Target Feature", value=ensemble.target.replace("darts_", ""))

    with col4:
        st.metric(label="Members", value=len(ensemble.members))

    # Display members in an expandable section
    with st.expander("🗂️ Dataset Members", expanded=False):
        members_cols = st.columns(len(ensemble.members))
        for idx, member in enumerate(ensemble.members):
            with members_cols[idx]:
                st.markdown(f"✓ **{member}**")

    # Display dataset ID in a styled container
    st.info(f"**Dataset ID:** `{ensemble.id()}`")

    # Display detailed dataset statistics
    st.markdown("---")
    st.markdown("### 📈 Dataset Statistics")

    with st.spinner("Computing dataset statistics..."):
        stats = ensemble.get_stats()

    # High-level summary metrics
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(label="Total Samples", value=f"{stats['num_target_samples']:,}")
    with col2:
        st.metric(label="Total Features", value=f"{stats['total_features']:,}")
    with col3:
        st.metric(label="Data Sources", value=len(stats["members"]))

    # Detailed member statistics in expandable section
    with st.expander("📦 Data Source Details", expanded=False):
        for member, member_stats in stats["members"].items():
            st.markdown(f"### {member}")

            # Create metrics for this member
            metric_cols = st.columns(4)
            with metric_cols[0]:
                st.metric("Features", member_stats["num_features"])
            with metric_cols[1]:
                st.metric("Variables", member_stats["num_variables"])
            with metric_cols[2]:
                # Display dimensions in a more readable format
                dim_str = " x ".join([f"{dim}" for dim in member_stats["dimensions"].values()])  # type: ignore[union-attr]
                st.metric("Shape", dim_str)
            with metric_cols[3]:
                # Calculate total data points
                total_points = 1
                for dim_size in member_stats["dimensions"].values():  # type: ignore[union-attr]
                    total_points *= dim_size
                st.metric("Data Points", f"{total_points:,}")

            # Show variables as colored badges
            st.markdown("**Variables:**")
            vars_html = " ".join(
                [
                    f'<span style="background-color: #e3f2fd; color: #1976d2; padding: 4px 8px; '
                    f'border-radius: 4px; margin: 2px; display: inline-block; font-size: 0.9em;">{v}</span>'
                    for v in member_stats["variables"]  # type: ignore[union-attr]
                ]
            )
            st.markdown(vars_html, unsafe_allow_html=True)

            # Show dimension details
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


def render_labels_view(ensemble: DatasetEnsemble, train_data_dict: dict[Task, CategoricalTrainingDataset]):
    """Render target labels distribution and spatial visualization.

    Args:
        ensemble: The dataset ensemble configuration.
        train_data_dict: Pre-loaded training data for all tasks.

    """
    st.markdown("### Target Labels Distribution and Spatial Visualization")

    # Calculate total samples (use binary as reference)
    total_samples = len(train_data_dict["binary"])
    train_samples = (train_data_dict["binary"].split == "train").sum().item()
    test_samples = (train_data_dict["binary"].split == "test").sum().item()

    st.success(f"Loaded {total_samples} samples ({train_samples} train, {test_samples} test) for all three tasks")

    # Render distribution histograms
    st.markdown("---")
    render_all_distribution_histograms(train_data_dict)  # type: ignore[arg-type]

    st.markdown("---")

    # Render spatial map
    binary_dataset = train_data_dict["binary"]
    assert "geometry" in binary_dataset.dataset.columns, "Geometry column missing in dataset"

    render_spatial_map(train_data_dict)


def render_areas_view(ensemble: DatasetEnsemble, grid_gdf):
    """Render grid cell areas and land/water distribution.

    Args:
        ensemble: The dataset ensemble configuration.
        grid_gdf: Pre-loaded grid GeoDataFrame.

    """
    st.markdown("### Grid Cell Areas and Land/Water Distribution")

    st.markdown(
        "This visualization shows the spatial distribution of cell areas, land areas, "
        "water areas, and land ratio across the grid. The grid has been filtered to "
        "include only cells in the permafrost region (>50° latitude, <85° latitude) "
        "with >10% land coverage."
    )

    st.success(
        f"Loaded {len(grid_gdf)} grid cells with areas ranging from "
        f"{grid_gdf['cell_area'].min():.2f} to {grid_gdf['cell_area'].max():.2f} km²"
    )

    # Show summary statistics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Cells", f"{len(grid_gdf):,}")
    with col2:
        st.metric("Avg Cell Area", f"{grid_gdf['cell_area'].mean():.2f} km²")
    with col3:
        st.metric("Avg Land Ratio", f"{grid_gdf['land_ratio'].mean():.1%}")
    with col4:
        total_land = grid_gdf["land_area"].sum()
        st.metric("Total Land Area", f"{total_land:,.0f} km²")

    st.markdown("---")

    # Check if we should skip map rendering for performance
    if (ensemble.grid == "hex" and ensemble.level == 6) or (ensemble.grid == "healpix" and ensemble.level == 10):
        st.warning(
            "🗺️ Spatial map rendering is disabled for this grid configuration (hex-6 or healpix-10) "
            "due to performance considerations."
        )
    else:
        render_areas_map(grid_gdf, ensemble.grid)


def render_alphaearth_view(ensemble: DatasetEnsemble, alphaearth_ds, targets):
    """Render AlphaEarth embeddings analysis.

    Args:
        ensemble: The dataset ensemble configuration.
        alphaearth_ds: Pre-loaded AlphaEarth dataset.
        targets: Pre-loaded targets GeoDataFrame.

    """
    st.markdown("### AlphaEarth Embeddings Analysis")

    st.success(f"Loaded AlphaEarth data with {len(alphaearth_ds['cell_ids'])} cells")

    render_alphaearth_overview(alphaearth_ds)
    render_alphaearth_plots(alphaearth_ds)

    st.markdown("---")

    # Check if we should skip map rendering for performance
    if (ensemble.grid == "hex" and ensemble.level == 6) or (ensemble.grid == "healpix" and ensemble.level == 10):
        st.warning(
            "🗺️ Spatial map rendering is disabled for this grid configuration (hex-6 or healpix-10) "
            "due to performance considerations."
        )
    else:
        render_alphaearth_map(alphaearth_ds, targets, ensemble.grid)


def render_arcticdem_view(ensemble: DatasetEnsemble, arcticdem_ds, targets):
    """Render ArcticDEM terrain analysis.

    Args:
        ensemble: The dataset ensemble configuration.
        arcticdem_ds: Pre-loaded ArcticDEM dataset.
        targets: Pre-loaded targets GeoDataFrame.

    """
    st.markdown("### ArcticDEM Terrain Analysis")

    st.success(f"Loaded ArcticDEM data with {len(arcticdem_ds['cell_ids'])} cells")

    render_arcticdem_overview(arcticdem_ds)
    render_arcticdem_plots(arcticdem_ds)

    st.markdown("---")

    # Check if we should skip map rendering for performance
    if (ensemble.grid == "hex" and ensemble.level == 6) or (ensemble.grid == "healpix" and ensemble.level == 10):
        st.warning(
            "🗺️ Spatial map rendering is disabled for this grid configuration (hex-6 or healpix-10) "
            "due to performance considerations."
        )
    else:
        render_arcticdem_map(arcticdem_ds, targets, ensemble.grid)


@st.fragment
def render_era5_view(ensemble: DatasetEnsemble, era5_data: dict[L2SourceDataset, tuple], targets):
    """Render ERA5 climate data analysis.

    Args:
        ensemble: The dataset ensemble configuration.
        era5_data: Dictionary mapping ERA5 member names to (dataset, temporal_type) tuples.
        targets: Pre-loaded targets GeoDataFrame.

    """
    st.markdown("### ERA5 Climate Data Analysis")

    # Let user select which ERA5 temporal aggregation to view
    era5_options = {
        "ERA5-yearly": "Yearly",
        "ERA5-seasonal": "Seasonal (Winter/Summer)",
        "ERA5-shoulder": "Shoulder Seasons (JFM/AMJ/JAS/OND)",
    }

    available_era5 = {k: v for k, v in era5_options.items() if k in era5_data}

    selected_era5 = st.selectbox(
        "Select ERA5 temporal aggregation",
        options=list(available_era5.keys()),
        format_func=lambda x: available_era5[x],
        key="era5_temporal_select",
    )

    if selected_era5 and selected_era5 in era5_data:
        era5_ds, temporal_type = era5_data[selected_era5]

        render_era5_overview(era5_ds, temporal_type)
        render_era5_plots(era5_ds, temporal_type)

        st.markdown("---")

        # Check if we should skip map rendering for performance
        if (ensemble.grid == "hex" and ensemble.level == 6) or (ensemble.grid == "healpix" and ensemble.level == 10):
            st.warning(
                "🗡️ Spatial map rendering is disabled for this grid configuration (hex-6 or healpix-10) "
                "due to performance considerations."
            )
        else:
            render_era5_map(era5_ds, targets, ensemble.grid, temporal_type)


def render_training_data_page():
    """Render the Training Data page of the dashboard."""
    st.title("🎯 Training Data")

    st.markdown(
        """
        Explore and visualize the training data for RTS prediction models.
        Configure your dataset by selecting grid configuration, target dataset,
        and data sources in the sidebar, then click "Load Dataset" to begin.
        """
    )

    # Render sidebar configuration
    render_dataset_configuration_sidebar()

    # Check if dataset is loaded in session state
    if not st.session_state.get("dataset_loaded", False) or "dataset_ensemble" not in st.session_state:
        st.info(
            "👈 Configure the dataset settings in the sidebar and click 'Load Dataset' to begin exploring training data"
        )
        return

    # Get ensemble from session state
    ensemble: DatasetEnsemble = st.session_state["dataset_ensemble"]

    st.divider()

    # Load all necessary data once
    with st.spinner("Loading dataset..."):
        # Load training data for all tasks
        train_data_dict = load_all_training_data(ensemble)

        # Load grid data
        grid_gdf = grids.open(ensemble.grid, ensemble.level)

        # Load targets (needed by all source data views)
        targets = ensemble._read_target()

        # Load AlphaEarth data if in members
        alphaearth_ds = None
        if "AlphaEarth" in ensemble.members:
            alphaearth_ds, _ = load_source_data(ensemble, "AlphaEarth")

        # Load ArcticDEM data if in members
        arcticdem_ds = None
        if "ArcticDEM" in ensemble.members:
            arcticdem_ds, _ = load_source_data(ensemble, "ArcticDEM")

        # Load ERA5 data for all temporal aggregations in members
        era5_data = {}
        era5_members = [m for m in ensemble.members if m.startswith("ERA5")]
        for era5_member in era5_members:
            era5_ds, _ = load_source_data(ensemble, era5_member)
            temporal_type = era5_member.split("-")[1]  # 'yearly', 'seasonal', or 'shoulder'
            era5_data[era5_member] = (era5_ds, temporal_type)

    st.success(
        f"Loaded dataset with {len(train_data_dict['binary'])} samples and {ensemble.get_stats()['total_features']} features"
    )

    # Render dataset statistics
    render_dataset_statistics(ensemble)

    st.markdown("---")

    # Create tabs for different data views
    tab_names = ["📊 Labels", "📐 Areas"]

    # Add tabs for each member based on what's in the ensemble
    if "AlphaEarth" in ensemble.members:
        tab_names.append("🌍 AlphaEarth")
    if "ArcticDEM" in ensemble.members:
        tab_names.append("🏔️ ArcticDEM")

    # Check for ERA5 members
    if era5_members:
        tab_names.append("🌡️ ERA5")

    tabs = st.tabs(tab_names)

    # Track current tab index
    tab_idx = 0

    # Labels tab
    with tabs[tab_idx]:
        render_labels_view(ensemble, train_data_dict)
    tab_idx += 1

    # Areas tab
    with tabs[tab_idx]:
        render_areas_view(ensemble, grid_gdf)
    tab_idx += 1

    # AlphaEarth tab
    if "AlphaEarth" in ensemble.members:
        with tabs[tab_idx]:
            render_alphaearth_view(ensemble, alphaearth_ds, targets)
        tab_idx += 1

    # ArcticDEM tab
    if "ArcticDEM" in ensemble.members:
        with tabs[tab_idx]:
            render_arcticdem_view(ensemble, arcticdem_ds, targets)
        tab_idx += 1

    # ERA5 tab (combining all temporal variants)
    if era5_members:
        with tabs[tab_idx]:
            render_era5_view(ensemble, era5_data, targets)

    # Show balloons once after all tabs are rendered
    st.balloons()
    stopwatch.summary()
