"""Inference page: Visualization of model inference results across the study region."""

import geopandas as gpd
import streamlit as st
from stopuhr import stopwatch

from entropice.dashboard.plots.inference import (
    render_class_comparison,
    render_class_distribution_histogram,
    render_inference_map,
    render_inference_statistics,
    render_spatial_distribution_stats,
)
from entropice.dashboard.utils.loaders import TrainingResult, load_all_training_results


def render_sidebar_selection(training_results: list[TrainingResult]) -> TrainingResult:
    """Render sidebar for training run selection.

    Args:
        training_results: List of available TrainingResult objects.

    Returns:
        Selected TrainingResult object.

    """
    st.header("Select Training Run")

    # Create selection options with task-first naming
    training_options = {tr.display_info.get_display_name("task_first"): tr for tr in training_results}

    selected_name = st.selectbox(
        "Training Run",
        options=list(training_options.keys()),
        index=0,
        help="Select a training run to view inference results",
        key="inference_run_select",
    )

    selected_result = training_options[selected_name]

    st.divider()

    # Show run information in sidebar
    st.subheader("Run Information")

    st.markdown(f"**Task:** {selected_result.settings.task.capitalize()}")
    st.markdown(f"**Model:** {selected_result.settings.model.upper()}")
    st.markdown(f"**Grid:** {selected_result.settings.grid.capitalize()}")
    st.markdown(f"**Level:** {selected_result.settings.level}")
    st.markdown(f"**Target:** {selected_result.settings.target.replace('darts_', '')}")

    return selected_result


def render_run_information(selected_result: TrainingResult):
    """Render training run configuration overview.

    Args:
        selected_result: The selected TrainingResult object.

    """
    st.header("📋 Run Configuration")

    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.metric("Task", selected_result.settings.task.capitalize())

    with col2:
        st.metric("Model", selected_result.settings.model.upper())

    with col3:
        st.metric("Grid", selected_result.settings.grid.capitalize())

    with col4:
        st.metric("Level", selected_result.settings.level)

    with col5:
        st.metric("Target", selected_result.settings.target.replace("darts_", ""))


def render_inference_statistics_section(predictions_gdf: gpd.GeoDataFrame, task: str):
    """Render inference summary statistics section.

    Args:
        predictions_gdf: GeoDataFrame with predictions.
        task: Task type ('binary', 'count_regimes', 'density_regimes', 'count', 'density').

    """
    st.header("📊 Inference Summary")
    render_inference_statistics(predictions_gdf, task)


def render_spatial_coverage_section(predictions_gdf: gpd.GeoDataFrame):
    """Render spatial coverage statistics section.

    Args:
        predictions_gdf: GeoDataFrame with predictions.

    """
    st.header("🌍 Spatial Coverage")
    render_spatial_distribution_stats(predictions_gdf)


def render_map_visualization_section(selected_result: TrainingResult):
    """Render 3D map visualization section.

    Args:
        selected_result: The selected TrainingResult object.

    """
    st.header("🗺️ Interactive Prediction Map")
    st.markdown(
        """
        3D visualization of predictions across the study region. The map shows predicted
        classes with color coding and spatial distribution of model outputs.
        """
    )
    render_inference_map(selected_result)


def render_class_distribution_section(predictions_gdf: gpd.GeoDataFrame, task: str):
    """Render class distribution histogram section.

    Args:
        predictions_gdf: GeoDataFrame with predictions.
        task: Task type ('binary', 'count_regimes', 'density_regimes', 'count', 'density').

    """
    st.header("📈 Class Distribution")
    st.markdown("Distribution of predicted classes across all inference cells.")
    render_class_distribution_histogram(predictions_gdf, task)


def render_class_comparison_section(predictions_gdf: gpd.GeoDataFrame, task: str):
    """Render class comparison analysis section.

    Args:
        predictions_gdf: GeoDataFrame with predictions.
        task: Task type ('binary', 'count_regimes', 'density_regimes', 'count', 'density').

    """
    st.header("🔍 Class Comparison Analysis")
    st.markdown(
        """
        Detailed comparison of predicted classes showing probability distributions
        and confidence metrics for different class predictions.
        """
    )
    render_class_comparison(predictions_gdf, task)


def render_inference_page():
    """Render the Inference page of the dashboard."""
    st.title("🗺️ Inference Results")

    st.markdown(
        """
        Explore spatial predictions from trained models across the Arctic permafrost region.
        Select a training run from the sidebar to visualize prediction maps, class distributions,
        and spatial coverage statistics.
        """
    )

    # Load all available training results
    training_results = load_all_training_results()

    if not training_results:
        st.warning("No training results found. Please run some training experiments first.")
        st.info("Run training using: `pixi run python -m entropice.ml.training`")
        return

    st.success(f"Found **{len(training_results)}** training result(s)")

    st.divider()

    # Sidebar: Training run selection
    with st.sidebar:
        selected_result = render_sidebar_selection(training_results)

    # Main content area - Run Information
    render_run_information(selected_result)

    st.divider()

    # Check if predictions file exists
    preds_file = selected_result.path / "predicted_probabilities.parquet"
    if not preds_file.exists():
        st.error("No inference results found for this training run.")
        st.info("Inference results are generated automatically during training.")
        return

    # Load predictions
    with st.spinner("Loading inference results..."):
        predictions_gdf = gpd.read_parquet(preds_file)
        task = selected_result.settings.task

    # Inference Statistics Section
    render_inference_statistics_section(predictions_gdf, task)

    st.divider()

    # Spatial Coverage Section
    render_spatial_coverage_section(predictions_gdf)

    st.divider()

    # 3D Map Visualization Section
    render_map_visualization_section(selected_result)

    st.divider()

    # Class Distribution Section
    render_class_distribution_section(predictions_gdf, task)

    st.divider()

    # Class Comparison Section
    render_class_comparison_section(predictions_gdf, task)

    st.balloons()
    stopwatch.summary()
