"""Training Data page: Visualization of training data distributions."""

import streamlit as st

from entropice.dashboard.plots.source_data import (
    render_alphaearth_map,
    render_alphaearth_overview,
    render_alphaearth_plots,
    render_arcticdem_map,
    render_arcticdem_overview,
    render_arcticdem_plots,
    render_era5_map,
    render_era5_overview,
    render_era5_plots,
)
from entropice.dashboard.plots.training_data import render_all_distribution_histograms, render_spatial_map
from entropice.dashboard.utils.data import load_all_training_data, load_source_data
from entropice.dataset import DatasetEnsemble


def render_training_data_page():
    """Render the Training Data page of the dashboard."""
    st.title("Training Data")

    # Sidebar widgets for dataset configuration in a form
    with st.sidebar.form("dataset_config_form"):
        st.header("Dataset Configuration")

        # Combined grid and level selection
        grid_options = [
            "hex-3",
            "hex-4",
            "hex-5",
            "hex-6",
            "healpix-6",
            "healpix-7",
            "healpix-8",
            "healpix-9",
            "healpix-10",
        ]

        grid_level_combined = st.selectbox(
            "Grid Configuration", options=grid_options, index=0, help="Select the grid system and resolution level"
        )

        # Parse grid type and level
        grid, level_str = grid_level_combined.split("-")
        level = int(level_str)

        # Target feature selection
        target = st.selectbox(
            "Target Feature",
            options=["darts_rts", "darts_mllabels"],
            index=0,
            help="Select the target variable for training",
        )

        # Members selection
        st.subheader("Dataset Members")

        # Check if AlphaEarth should be disabled
        disable_alphaearth = (grid == "healpix" and level == 10) or (grid == "hex" and level == 6)

        all_members = ["AlphaEarth", "ArcticDEM", "ERA5-yearly", "ERA5-seasonal", "ERA5-shoulder"]
        selected_members = []

        for member in all_members:
            if member == "AlphaEarth" and disable_alphaearth:
                # Show disabled checkbox with explanation
                st.checkbox(
                    member, value=False, disabled=True, help=f"AlphaEarth is not available for {grid} level {level}"
                )
            else:
                if st.checkbox(member, value=True, help=f"Include {member} in the dataset"):
                    selected_members.append(member)

        # Form submit button
        load_button = st.form_submit_button(
            "Load Dataset", type="primary", use_container_width=True, disabled=len(selected_members) == 0
        )

    # Create DatasetEnsemble only when form is submitted
    if load_button:
        ensemble = DatasetEnsemble(grid=grid, level=level, target=target, members=selected_members)
        # Store ensemble in session state
        st.session_state["dataset_ensemble"] = ensemble
        st.session_state["dataset_loaded"] = True

    # Display dataset information if loaded
    if st.session_state.get("dataset_loaded", False) and "dataset_ensemble" in st.session_state:
        ensemble = st.session_state["dataset_ensemble"]

        # Display current configuration
        st.subheader("📊 Current Configuration")

        # Create a visually appealing layout with columns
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

        # Display dataset statistics
        st.markdown("---")
        st.subheader("📈 Dataset Statistics")

        with st.spinner("Computing dataset statistics..."):
            stats = ensemble.get_stats()

        # Display target information
        col1, col2 = st.columns(2)
        with col1:
            st.metric(label="Target", value=stats["target"].replace("darts_", ""))
        with col2:
            st.metric(label="Number of Target Samples", value=f"{stats['num_target_samples']:,}")

        # Display member statistics
        st.markdown("**Member Statistics:**")

        for member, member_stats in stats["members"].items():
            with st.expander(f"📦 {member}", expanded=False):
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown(f"**Number of Features:** {member_stats['num_features']}")
                    st.markdown(f"**Number of Variables:** {member_stats['num_variables']}")
                with col2:
                    st.markdown(f"**Dimensions:** `{member_stats['dimensions']}`")

                # Display variables as a compact list
                st.markdown(f"**Variables ({member_stats['num_variables']}):**")
                vars_str = ", ".join([f"`{v}`" for v in member_stats["variables"]])
                st.markdown(vars_str)

        # Display total features
        st.metric(label="🎯 Total Number of Features", value=f"{stats['total_features']:,}")

        st.markdown("---")

        # Create tabs for different data views
        tab_names = ["📊 Labels"]

        # Add tabs for each member
        for member in ensemble.members:
            if member == "AlphaEarth":
                tab_names.append("🌍 AlphaEarth")
            elif member == "ArcticDEM":
                tab_names.append("🏔️ ArcticDEM")
            elif member.startswith("ERA5"):
                # Group ERA5 temporal variants
                if "🌡️ ERA5" not in tab_names:
                    tab_names.append("🌡️ ERA5")

        tabs = st.tabs(tab_names)

        # Labels tab
        with tabs[0]:
            st.markdown("### Target Labels Distribution and Spatial Visualization")

            # Load training data for all three tasks
            with st.spinner("Loading training data for all tasks..."):
                train_data_dict = load_all_training_data(ensemble)

            # Calculate total samples (use binary as reference)
            total_samples = len(train_data_dict["binary"])
            train_samples = (train_data_dict["binary"].split == "train").sum().item()
            test_samples = (train_data_dict["binary"].split == "test").sum().item()

            st.success(
                f"Loaded {total_samples} samples ({train_samples} train, {test_samples} test) for all three tasks"
            )

            # Render distribution histograms
            st.markdown("---")
            render_all_distribution_histograms(train_data_dict)

            st.markdown("---")

            # Render spatial map
            binary_dataset = train_data_dict["binary"]
            assert "geometry" in binary_dataset.dataset.columns, "Geometry column missing in dataset"

            render_spatial_map(train_data_dict)

        # AlphaEarth tab
        tab_idx = 1
        if "AlphaEarth" in ensemble.members:
            with tabs[tab_idx]:
                st.markdown("### AlphaEarth Embeddings Analysis")

                with st.spinner("Loading AlphaEarth data..."):
                    alphaearth_ds, targets = load_source_data(ensemble, "AlphaEarth")

                st.success(f"Loaded AlphaEarth data with {len(alphaearth_ds['cell_ids'])} cells")

                render_alphaearth_overview(alphaearth_ds)
                render_alphaearth_plots(alphaearth_ds)

                st.markdown("---")

                if (ensemble.grid == "hex" and ensemble.level == 6) or (
                    ensemble.grid == "healpix" and ensemble.level == 10
                ):
                    st.warning(
                        "🗺️ Spatial map rendering is disabled for this grid configuration (hex-6 or healpix-10) due to performance considerations."
                    )
                else:
                    render_alphaearth_map(alphaearth_ds, targets, ensemble.grid)

            tab_idx += 1

        # ArcticDEM tab
        if "ArcticDEM" in ensemble.members:
            with tabs[tab_idx]:
                st.markdown("### ArcticDEM Terrain Analysis")

                with st.spinner("Loading ArcticDEM data..."):
                    arcticdem_ds, targets = load_source_data(ensemble, "ArcticDEM")

                st.success(f"Loaded ArcticDEM data with {len(arcticdem_ds['cell_ids'])} cells")

                render_arcticdem_overview(arcticdem_ds)
                render_arcticdem_plots(arcticdem_ds)

                st.markdown("---")

                if (ensemble.grid == "hex" and ensemble.level == 6) or (
                    ensemble.grid == "healpix" and ensemble.level == 10
                ):
                    st.warning(
                        "🗺️ Spatial map rendering is disabled for this grid configuration (hex-6 or healpix-10) due to performance considerations."
                    )
                else:
                    render_arcticdem_map(arcticdem_ds, targets, ensemble.grid)

            tab_idx += 1

        # ERA5 tab (combining all temporal variants)
        era5_members = [m for m in ensemble.members if m.startswith("ERA5")]
        if era5_members:
            with tabs[tab_idx]:
                st.markdown("### ERA5 Climate Data Analysis")

                # Let user select which ERA5 temporal aggregation to view
                era5_options = {
                    "ERA5-yearly": "Yearly",
                    "ERA5-seasonal": "Seasonal (Winter/Summer)",
                    "ERA5-shoulder": "Shoulder Seasons (JFM/AMJ/JAS/OND)",
                }

                available_era5 = {k: v for k, v in era5_options.items() if k in era5_members}

                selected_era5 = st.selectbox(
                    "Select ERA5 temporal aggregation",
                    options=list(available_era5.keys()),
                    format_func=lambda x: available_era5[x],
                    key="era5_temporal_select",
                )

                if selected_era5:
                    temporal_type = selected_era5.split("-")[1]  # 'yearly', 'seasonal', or 'shoulder'

                    with st.spinner(f"Loading {selected_era5} data..."):
                        era5_ds, targets = load_source_data(ensemble, selected_era5)

                    st.success(f"Loaded {selected_era5} data with {len(era5_ds['cell_ids'])} cells")

                    render_era5_overview(era5_ds, temporal_type)
                    render_era5_plots(era5_ds, temporal_type)

                    st.markdown("---")

                    if (ensemble.grid == "hex" and ensemble.level == 6) or (
                        ensemble.grid == "healpix" and ensemble.level == 10
                    ):
                        st.warning(
                            "🗺️ Spatial map rendering is disabled for this grid configuration (hex-6 or healpix-10) due to performance considerations."
                        )
                    else:
                        render_era5_map(era5_ds, targets, ensemble.grid, temporal_type)

        # Show balloons once after all tabs are rendered
        st.balloons()

    else:
        st.info("Configure the dataset settings in the sidebar and click 'Load Dataset' to begin.")
