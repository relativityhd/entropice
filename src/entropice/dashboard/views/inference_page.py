"""Inference page: Visualization of model inference results across the study region."""

import streamlit as st
from entropice.dashboard.utils.data import load_all_training_results

from entropice.dashboard.plots.inference import (
    render_class_comparison,
    render_class_distribution_histogram,
    render_inference_map,
    render_inference_statistics,
    render_spatial_distribution_stats,
)


def render_inference_page():
    """Render the Inference page of the dashboard."""
    st.title("🗺️ Inference Results")

    # Load all available training results
    training_results = load_all_training_results()

    if not training_results:
        st.warning("No training results found. Please run some training experiments first.")
        st.info("Run training using: `pixi run python -m entropice.training`")
        return

    # Sidebar: Training run selection
    with st.sidebar:
        st.header("Select Training Run")

        # Create selection options with task-first naming
        training_options = {tr.get_display_name("task_first"): tr for tr in training_results}

        selected_name = st.selectbox(
            "Training Run",
            options=list(training_options.keys()),
            index=0,
            help="Select a training run to view inference results",
        )

        selected_result = training_options[selected_name]

        st.divider()

        # Show run information in sidebar
        st.subheader("Run Information")

        settings = selected_result.settings

        st.markdown(f"**Task:** {settings.get('task', 'Unknown').capitalize()}")
        st.markdown(f"**Model:** {settings.get('model', 'Unknown').upper()}")
        st.markdown(f"**Grid:** {settings.get('grid', 'Unknown').capitalize()}")
        st.markdown(f"**Level:** {settings.get('level', 'Unknown')}")
        st.markdown(f"**Target:** {settings.get('target', 'Unknown')}")

    # Main content area - Run Information at the top
    st.header("📋 Run Configuration")

    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("Task", selected_result.settings.get("task", "Unknown").capitalize())
    with col2:
        st.metric("Model", selected_result.settings.get("model", "Unknown").upper())
    with col3:
        st.metric("Grid", selected_result.settings.get("grid", "Unknown").capitalize())
    with col4:
        st.metric("Level", selected_result.settings.get("level", "Unknown"))
    with col5:
        st.metric(
            "Target",
            selected_result.settings.get("target", "Unknown").replace("darts_", ""),
        )

    st.divider()

    # Check if predictions file exists
    preds_file = selected_result.path / "predicted_probabilities.parquet"
    if not preds_file.exists():
        st.error("No inference results found for this training run.")
        st.info("Inference results are generated automatically during training.")
        return

    # Load predictions for statistics
    import geopandas as gpd

    predictions_gdf = gpd.read_parquet(preds_file)
    task = selected_result.settings.get("task", "binary")

    # Inference Statistics Section
    render_inference_statistics(predictions_gdf, task)

    st.divider()

    # Spatial Coverage Section
    render_spatial_distribution_stats(predictions_gdf)

    st.divider()

    # 3D Map Visualization Section
    render_inference_map(selected_result)

    st.divider()

    # Class Distribution Section
    render_class_distribution_histogram(predictions_gdf, task)

    st.divider()

    # Class Comparison Section
    render_class_comparison(predictions_gdf, task)
