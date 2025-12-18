"""Training Data page: Visualization of training data distributions."""

import streamlit as st

from entropice.dashboard.plots.training_data import render_all_distribution_histograms, render_spatial_map
from entropice.dashboard.utils.data import load_all_training_data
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

        # Load training data for all three tasks
        train_data_dict = load_all_training_data(ensemble)

        # Calculate total samples (use binary as reference)
        total_samples = len(train_data_dict["binary"])
        train_samples = (train_data_dict["binary"].split == "train").sum().item()
        test_samples = (train_data_dict["binary"].split == "test").sum().item()

        st.success(f"Loaded {total_samples} samples ({train_samples} train, {test_samples} test) for all three tasks")

        # Render distribution histograms
        st.markdown("---")
        render_all_distribution_histograms(train_data_dict)

        st.markdown("---")

        # Render spatial map (as a fragment for efficient re-rendering)
        # Extract geometries from the X.data dataframe (which has geometry as a column)
        # The index should be cell_id
        binary_dataset = train_data_dict["binary"]
        assert "geometry" in binary_dataset.dataset.columns, "Geometry column missing in dataset"

        render_spatial_map(train_data_dict)

        # Add more components and visualizations as needed for training data.
    else:
        st.info("Configure the dataset settings in the sidebar and click 'Load Dataset' to begin.")
