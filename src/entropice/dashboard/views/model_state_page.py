"""Model State page: Visualization of model internal state and feature importance."""

import streamlit as st
import xarray as xr
from stopuhr import stopwatch

from entropice.dashboard.plots.model_state import (
    plot_arcticdem_heatmap,
    plot_arcticdem_summary,
    plot_box_assignment_bars,
    plot_box_assignments,
    plot_common_features,
    plot_embedding_aggregation_summary,
    plot_embedding_heatmap,
    plot_era5_heatmap,
    plot_era5_summary,
    plot_era5_time_heatmap,
    plot_top_features,
)
from entropice.dashboard.utils.colors import generate_unified_colormap
from entropice.dashboard.utils.loaders import TrainingResult, load_all_training_results
from entropice.dashboard.utils.unsembler import (
    extract_arcticdem_features,
    extract_common_features,
    extract_embedding_features,
    extract_era5_features,
)
from entropice.utils.types import L2SourceDataset


def get_members_from_settings(settings) -> list[L2SourceDataset]:
    """Extract dataset members from training settings.

    Args:
        settings: TrainingSettings object containing dataset configuration.

    Returns:
        List of L2SourceDataset members used in training.

    """
    return settings.members


def render_sidebar_selection(training_results: list[TrainingResult]) -> TrainingResult:
    """Render sidebar for training run selection.

    Args:
        training_results: List of available TrainingResult objects.

    Returns:
        Selected TrainingResult object.

    """
    st.header("Select Training Run")

    # Result selection with task-first naming
    result_options = {tr.display_info.get_display_name("task_first"): tr for tr in training_results}
    selected_name = st.selectbox(
        "Training Run",
        options=list(result_options.keys()),
        index=0,
        help="Choose a training result to visualize model state",
        key="model_state_training_run_select",
    )
    selected_result = result_options[selected_name]

    return selected_result


def render_model_info(model_state: xr.Dataset, model_type: str):
    """Render basic model state information.

    Args:
        model_state: Xarray dataset containing model state.
        model_type: Type of model (espa, xgboost, rf, knn).

    """
    with st.expander("Model State Information", expanded=False):
        st.write(f"**Model Type:** {model_type.upper()}")
        st.write(f"**Variables:** {list(model_state.data_vars)}")
        st.write(f"**Dimensions:** {dict(model_state.sizes)}")
        st.write(f"**Coordinates:** {list(model_state.coords)}")
        st.write(f"**Attributes:** {dict(model_state.attrs)}")


def render_training_data_summary(members: list[L2SourceDataset]):
    """Render summary of training data sources.

    Args:
        members: List of dataset members used in training.

    """
    st.header("📊 Training Data Summary")

    st.markdown(
        f"""
    **Dataset Members Used in Training:** {len(members)}

    The following data sources were used to train this model:
    """
    )

    # Create a nice display of members with emojis
    member_display = {
        "AlphaEarth": "🛰️ AlphaEarth (Satellite Embeddings)",
        "ArcticDEM": "🏔️ ArcticDEM (Topography)",
        "ERA5-yearly": "⛅ ERA5 Yearly (Climate)",
        "ERA5-seasonal": "⛅ ERA5 Seasonal (Summer/Winter)",
        "ERA5-shoulder": "⛅ ERA5 Shoulder Seasons (JFM/AMJ/JAS/OND)",
    }

    cols = st.columns(min(len(members), 3))
    for idx, member in enumerate(members):
        with cols[idx % 3]:
            display_name = member_display.get(member, f"📁 {member}")
            st.info(display_name)


def render_model_state_page():
    """Render the Model State page of the dashboard."""
    st.title("🔬 Model State")
    st.markdown(
        """
        Comprehensive visualization of the best model's internal state and feature importance.
        Select a training run from the sidebar to explore model parameters, feature weights,
        and data source contributions.
        """
    )

    # Load available training results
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

    # Get the model type from settings
    model_type = selected_result.settings.model

    # Load model state
    with st.spinner("Loading model state..."):
        model_state = selected_result.load_model_state()
        if model_state is None:
            st.error("Could not load model state for this result.")
            st.info("The model state file (best_estimator_state.nc) may be missing from the training results.")
            return

    # Display basic model state info
    render_model_info(model_state, model_type)

    # Display dataset members summary
    members = get_members_from_settings(selected_result.settings)
    render_training_data_summary(members)

    st.divider()

    # Render model-specific visualizations
    if model_type == "espa":
        render_espa_model_state(model_state, selected_result)
    elif model_type == "xgboost":
        render_xgboost_model_state(model_state, selected_result)
    elif model_type == "rf":
        render_rf_model_state(model_state, selected_result)
    elif model_type == "knn":
        render_knn_model_state(model_state, selected_result)
    else:
        st.warning(f"Visualization for model type '{model_type}' is not yet implemented.")

    st.balloons()
    stopwatch.summary()


def render_espa_model_state(model_state: xr.Dataset, selected_result: TrainingResult):
    """Render visualizations for ESPA model.

    Args:
        model_state: Xarray dataset containing ESPA model state.
        selected_result: TrainingResult object containing training configuration.

    """
    # Scale feature weights by number of features
    n_features = model_state.sizes["feature"]
    model_state["feature_weights"] *= n_features

    # Get members used in training
    members = get_members_from_settings(selected_result.settings)

    # Extract different feature types based on what was used in training
    embedding_feature_array = None
    if "AlphaEarth" in members:
        embedding_feature_array = extract_embedding_features(model_state)

    era5_yearly_array = None
    era5_seasonal_array = None
    era5_shoulder_array = None
    if "ERA5-yearly" in members:
        era5_yearly_array = extract_era5_features(model_state, temporal_group="yearly")
    if "ERA5-seasonal" in members:
        era5_seasonal_array = extract_era5_features(model_state, temporal_group="seasonal")
    if "ERA5-shoulder" in members:
        era5_shoulder_array = extract_era5_features(model_state, temporal_group="shoulder")

    arcticdem_feature_array = None
    if "ArcticDEM" in members:
        arcticdem_feature_array = extract_arcticdem_features(model_state)

    common_feature_array = extract_common_features(model_state)

    # Generate unified colormaps (convert dataclass to dict)
    settings_dict = {"task": selected_result.settings.task, "classes": selected_result.settings.classes}
    _, _, altair_colors = generate_unified_colormap(settings_dict)

    # Feature importance section
    st.header("Feature Importance")
    st.markdown("The most important features based on learned feature weights from the best estimator.")

    @st.fragment
    def render_feature_importance():
        # Slider to control number of features to display
        top_n = st.slider(
            "Number of top features to display",
            min_value=5,
            max_value=50,
            value=10,
            step=5,
            help="Select how many of the most important features to visualize",
        )

        with st.spinner("Generating feature importance plot..."):
            feature_chart = plot_top_features(model_state, top_n=top_n)
            st.altair_chart(feature_chart, width="stretch")

        st.markdown(
            """
            **Interpretation:**
            - **Magnitude**: Larger absolute values indicate more important features
            - **Color**: Blue bars indicate positive weights, coral bars indicate negative weights
            """
        )

    render_feature_importance()

    # Box-to-Label Assignment Visualization
    st.header("Box-to-Label Assignments")
    st.markdown(
        """
        This visualization shows how the learned boxes (prototypes in feature space) are
        assigned to different class labels. The ESPA classifier learns K boxes and assigns
        them to classes through the Lambda matrix. Higher values indicate stronger assignment
        of a box to a particular class.
        """
    )

    with st.spinner("Generating box assignment visualizations..."):
        col1, col2 = st.columns([0.7, 0.3])

        with col1:
            st.markdown("### Assignment Heatmap")
            box_assignment_heatmap = plot_box_assignments(model_state)
            st.altair_chart(box_assignment_heatmap, width="stretch")

        with col2:
            st.markdown("### Box Count by Class")
            box_assignment_bars = plot_box_assignment_bars(model_state, altair_colors)
            st.altair_chart(box_assignment_bars, width="stretch")

    # Show statistics
    with st.expander("Box Assignment Statistics"):
        box_assignments = model_state["box_assignments"].to_pandas()
        st.write("**Assignment Matrix Statistics:**")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Boxes", len(box_assignments.columns))
        with col2:
            st.metric("Number of Classes", len(box_assignments.index))
        with col3:
            st.metric("Mean Assignment", f"{box_assignments.to_numpy().mean():.4f}")
        with col4:
            st.metric("Max Assignment", f"{box_assignments.to_numpy().max():.4f}")

        # Show which boxes are most strongly assigned to each class
        st.write("**Top Box Assignments per Class:**")
        for class_label in box_assignments.index:
            top_boxes = box_assignments.loc[class_label].nlargest(5)
            st.write(
                f"**Class {class_label}:** Boxes {', '.join(map(str, top_boxes.index.tolist()))} "
                f"(strengths: {', '.join(f'{v:.3f}' for v in top_boxes.to_numpy())})"
            )

    st.markdown(
        """
        **Interpretation:**
        - Each box can be assigned to multiple classes with different strengths
        - Boxes with higher assignment values for a class contribute more to that class's predictions
        - The distribution shows how the model partitions the feature space for classification
        """
    )

    # Embedding features analysis (if present)
    if embedding_feature_array is not None:
        render_embedding_features(embedding_feature_array)

    # ERA5 features analysis (if present) - split by temporal group
    if era5_yearly_array is not None:
        render_era5_features(era5_yearly_array, temporal_group="Yearly")

    if era5_seasonal_array is not None:
        render_era5_features(era5_seasonal_array, temporal_group="Seasonal")

    if era5_shoulder_array is not None:
        render_era5_features(era5_shoulder_array, temporal_group="Shoulder")

    # ArcticDEM features analysis (if present)
    if arcticdem_feature_array is not None:
        render_arcticdem_features(arcticdem_feature_array)

    # Common features analysis (if present)
    if common_feature_array is not None:
        render_common_features(common_feature_array)


def render_xgboost_model_state(model_state: xr.Dataset, selected_result: TrainingResult):
    """Render visualizations for XGBoost model.

    Args:
        model_state: Xarray dataset containing XGBoost model state.
        selected_result: TrainingResult object containing training configuration.

    """
    from entropice.dashboard.plots.model_state import (
        plot_xgboost_feature_importance,
        plot_xgboost_importance_comparison,
    )

    st.header("🌲 XGBoost Model Analysis")
    st.markdown(
        f"""
        XGBoost gradient boosted tree model with **{model_state.attrs.get("n_trees", "N/A")} trees**.

        **Objective:** {model_state.attrs.get("objective", "N/A")}
        """
    )

    # Feature importance with different types
    st.subheader("Feature Importance Analysis")
    st.markdown(
        """
        XGBoost provides multiple ways to measure feature importance:
        - **Weight**: Number of times a feature is used to split the data
        - **Gain**: Average gain across all splits using the feature
        - **Cover**: Average coverage across all splits using the feature
        - **Total Gain**: Total gain across all splits
        - **Total Cover**: Total coverage across all splits
        """
    )

    # Importance type selector
    importance_type = st.selectbox(
        "Select Importance Type",
        options=["gain", "weight", "cover", "total_gain", "total_cover"],
        index=0,
        help="Choose which importance metric to visualize",
        key="model_state_importance_type",
    )

    # Top N slider
    top_n = st.slider(
        "Number of top features to display",
        min_value=5,
        max_value=50,
        value=20,
        step=5,
        help="Select how many of the most important features to visualize",
    )

    with st.spinner("Generating feature importance plot..."):
        importance_chart = plot_xgboost_feature_importance(model_state, importance_type=importance_type, top_n=top_n)
        st.altair_chart(importance_chart, width="stretch")

    # Comparison of importance types
    st.subheader("Importance Type Comparison")
    st.markdown("Compare the top features across different importance metrics.")

    with st.spinner("Generating importance comparison..."):
        comparison_chart = plot_xgboost_importance_comparison(model_state, top_n=15)
        st.altair_chart(comparison_chart, width="stretch")

    # Statistics
    with st.expander("Model Statistics"):
        st.write("**Overall Statistics:**")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Number of Trees", model_state.attrs.get("n_trees", "N/A"))
        with col2:
            st.metric("Total Features", model_state.sizes.get("feature", "N/A"))

    # Feature source analysis
    st.subheader("Feature Importance by Data Source")
    st.markdown(
        """
        Breakdown of feature importance by data source (AlphaEarth embeddings, ERA5 climate,
        ArcticDEM topography, and common features).
        """
    )

    # Get members used in training
    members = get_members_from_settings(selected_result.settings)

    # Extract features by source using the selected importance type
    importance_var = f"feature_importance_{importance_type}"

    embedding_feature_array = None
    if "AlphaEarth" in members:
        embedding_feature_array = extract_embedding_features(model_state, importance_type=importance_var)

    era5_yearly_array = None
    era5_seasonal_array = None
    era5_shoulder_array = None
    if "ERA5-yearly" in members:
        era5_yearly_array = extract_era5_features(model_state, importance_type=importance_var, temporal_group="yearly")
    if "ERA5-seasonal" in members:
        era5_seasonal_array = extract_era5_features(
            model_state, importance_type=importance_var, temporal_group="seasonal"
        )
    if "ERA5-shoulder" in members:
        era5_shoulder_array = extract_era5_features(
            model_state, importance_type=importance_var, temporal_group="shoulder"
        )

    arcticdem_feature_array = None
    if "ArcticDEM" in members:
        arcticdem_feature_array = extract_arcticdem_features(model_state, importance_type=importance_var)

    common_feature_array = extract_common_features(model_state, importance_type=importance_var)

    # Render each source's features if present
    if embedding_feature_array is not None:
        render_embedding_features(embedding_feature_array)

    if era5_yearly_array is not None:
        render_era5_features(era5_yearly_array, temporal_group="Yearly")

    if era5_seasonal_array is not None:
        render_era5_features(era5_seasonal_array, temporal_group="Seasonal")

    if era5_shoulder_array is not None:
        render_era5_features(era5_shoulder_array, temporal_group="Shoulder")

    if arcticdem_feature_array is not None:
        render_arcticdem_features(arcticdem_feature_array)

    if common_feature_array is not None:
        render_common_features(common_feature_array)


def render_rf_model_state(model_state: xr.Dataset, selected_result: TrainingResult):
    """Render visualizations for Random Forest model.

    Args:
        model_state: Xarray dataset containing Random Forest model state.
        selected_result: TrainingResult object containing training configuration.

    """
    from entropice.dashboard.plots.model_state import plot_rf_feature_importance

    st.header("🌳 Random Forest Model Analysis")

    # Check if using cuML (which doesn't provide tree statistics)
    is_cuml = "cuML" in model_state.attrs.get("description", "")

    st.markdown(
        f"""
        Random Forest ensemble with **{model_state.attrs.get("n_estimators", "N/A")} trees**
        (max depth: {model_state.attrs.get("max_depth", "N/A")}).
        """
    )

    if is_cuml:
        st.info("ℹ️ Using cuML GPU-accelerated Random Forest. Individual tree statistics are not available.")

    # Display OOB score if available
    oob_score = model_state.attrs.get("oob_score")
    if oob_score is not None:
        st.info(f"**Out-of-Bag Score:** {oob_score:.4f}")

    # Feature importance
    st.subheader("Feature Importance (Gini Importance)")
    st.markdown(
        """
        Random Forest uses Gini impurity to measure feature importance. Features with higher
        importance values contribute more to the model's predictions.
        """
    )

    # Top N slider
    top_n = st.slider(
        "Number of top features to display",
        min_value=5,
        max_value=50,
        value=20,
        step=5,
        help="Select how many of the most important features to visualize",
    )

    with st.spinner("Generating feature importance plot..."):
        importance_chart = plot_rf_feature_importance(model_state, top_n=top_n)
        st.altair_chart(importance_chart, width="stretch")

    # Tree statistics (only if available - sklearn RF has them, cuML RF doesn't)
    if not is_cuml and "tree_depths" in model_state:
        from entropice.dashboard.plots.model_state import plot_rf_tree_statistics

        st.subheader("Tree Structure Statistics")
        st.markdown("Distribution of tree properties across the forest.")

        with st.spinner("Generating tree statistics..."):
            chart_depths, chart_leaves, chart_nodes = plot_rf_tree_statistics(model_state)
            col1, col2, col3 = st.columns(3)
            with col1:
                st.altair_chart(chart_depths, width="stretch")
            with col2:
                st.altair_chart(chart_leaves, width="stretch")
            with col3:
                st.altair_chart(chart_nodes, width="stretch")

        # Statistics
        with st.expander("Forest Statistics"):
            st.write("**Overall Statistics:**")
            depths = model_state["tree_depths"].to_pandas()
            leaves = model_state["tree_n_leaves"].to_pandas()
            nodes = model_state["tree_n_nodes"].to_pandas()

            col1, col2, col3 = st.columns(3)
            with col1:
                st.write("**Tree Depths:**")
                st.metric("Mean Depth", f"{depths.mean():.2f}")
                st.metric("Max Depth", f"{depths.max()}")
                st.metric("Min Depth", f"{depths.min()}")
            with col2:
                st.write("**Leaf Counts:**")
                st.metric("Mean Leaves", f"{leaves.mean():.2f}")
                st.metric("Max Leaves", f"{leaves.max()}")
                st.metric("Min Leaves", f"{leaves.min()}")
            with col3:
                st.write("**Node Counts:**")
                st.metric("Mean Nodes", f"{nodes.mean():.2f}")
                st.metric("Max Nodes", f"{nodes.max()}")
                st.metric("Min Nodes", f"{nodes.min()}")

    # Feature source analysis
    st.subheader("Feature Importance by Data Source")
    st.markdown(
        """
        Breakdown of feature importance by data source (AlphaEarth embeddings, ERA5 climate,
        ArcticDEM topography, and common features).
        """
    )

    # Get members used in training
    members = get_members_from_settings(selected_result.settings)

    # Extract features by source
    embedding_feature_array = None
    if "AlphaEarth" in members:
        embedding_feature_array = extract_embedding_features(model_state, importance_type="feature_importance")

    era5_yearly_array = None
    era5_seasonal_array = None
    era5_shoulder_array = None
    if "ERA5-yearly" in members:
        era5_yearly_array = extract_era5_features(
            model_state, importance_type="feature_importance", temporal_group="yearly"
        )
    if "ERA5-seasonal" in members:
        era5_seasonal_array = extract_era5_features(
            model_state, importance_type="feature_importance", temporal_group="seasonal"
        )
    if "ERA5-shoulder" in members:
        era5_shoulder_array = extract_era5_features(
            model_state, importance_type="feature_importance", temporal_group="shoulder"
        )

    arcticdem_feature_array = None
    if "ArcticDEM" in members:
        arcticdem_feature_array = extract_arcticdem_features(model_state, importance_type="feature_importance")

    common_feature_array = extract_common_features(model_state, importance_type="feature_importance")

    # Render each source's features if present
    if embedding_feature_array is not None:
        render_embedding_features(embedding_feature_array)

    if era5_yearly_array is not None:
        render_era5_features(era5_yearly_array, temporal_group="Yearly")

    if era5_seasonal_array is not None:
        render_era5_features(era5_seasonal_array, temporal_group="Seasonal")

    if era5_shoulder_array is not None:
        render_era5_features(era5_shoulder_array, temporal_group="Shoulder")

    if arcticdem_feature_array is not None:
        render_arcticdem_features(arcticdem_feature_array)

    if common_feature_array is not None:
        render_common_features(common_feature_array)


def render_knn_model_state(model_state: xr.Dataset, selected_result: TrainingResult):
    """Render visualizations for KNN model.

    Args:
        model_state: Xarray dataset containing KNN model state.
        selected_result: TrainingResult object containing training configuration.

    """
    st.header("🔍 K-Nearest Neighbors Model Analysis")
    st.markdown(
        """
        K-Nearest Neighbors is a non-parametric, instance-based learning algorithm.
        Unlike tree-based or parametric models, KNN doesn't learn feature weights or build
        a model structure. Instead, it memorizes the training data and makes predictions
        based on the k nearest neighbors.
        """
    )

    # Display model metadata
    st.subheader("Model Configuration")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Number of Neighbors (k)", model_state.attrs.get("n_neighbors", "N/A"))
        st.metric("Training Samples", model_state.attrs.get("n_samples_fit", "N/A"))
    with col2:
        st.metric("Weights", model_state.attrs.get("weights", "N/A"))
        st.metric("Algorithm", model_state.attrs.get("algorithm", "N/A"))
    with col3:
        st.metric("Metric", model_state.attrs.get("metric", "N/A"))

    st.info(
        """
        **Note:** KNN doesn't have traditional feature importance or model parameters to visualize.
        The model's behavior depends entirely on:
        - The number of neighbors (k)
        - The distance metric used
        - The weighting scheme for neighbors

        To understand the model better, consider visualizing the decision boundaries on a
        reduced-dimensional representation of your data (e.g., using PCA or t-SNE).
        """
    )


# Helper functions for embedding/era5/common features
def render_embedding_features(embedding_feature_array: xr.DataArray):
    """Render embedding feature visualizations.

    Args:
        embedding_feature_array: DataArray containing AlphaEarth embedding feature weights.

    """
    with st.container(border=True):
        st.header("🛰️ Embedding Feature Analysis")
        st.markdown(
            """
            Analysis of embedding features showing which aggregations, bands, and years
            are most important for the model predictions.
            """
        )

        # Summary bar charts
        st.markdown("### Importance by Dimension")
        with st.spinner("Generating dimension summaries..."):
            chart_agg, chart_band, chart_year = plot_embedding_aggregation_summary(embedding_feature_array)
            col1, col2, col3 = st.columns(3)
            with col1:
                st.altair_chart(chart_agg, width="stretch")
            with col2:
                st.altair_chart(chart_band, width="stretch")
            with col3:
                st.altair_chart(chart_year, width="stretch")

        # Detailed heatmap
        st.markdown("### Detailed Heatmap by Aggregation")
        st.markdown("Shows the weight of each band-year combination for each aggregation type.")
        with st.spinner("Generating heatmap..."):
            heatmap_chart = plot_embedding_heatmap(embedding_feature_array)
            st.altair_chart(heatmap_chart, width="stretch")

        # Statistics
        with st.expander("Embedding Feature Statistics"):
            st.write("**Overall Statistics:**")
            n_emb_features = embedding_feature_array.size
            mean_weight = float(embedding_feature_array.mean().values)
            max_weight = float(embedding_feature_array.max().values)
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Embedding Features", n_emb_features)
            with col2:
                st.metric("Mean Weight", f"{mean_weight:.4f}")
            with col3:
                st.metric("Max Weight", f"{max_weight:.4f}")

            # Show top embedding features
            st.write("**Top 10 Embedding Features:**")
            emb_df = embedding_feature_array.to_dataframe(name="weight").reset_index()
            top_emb = emb_df.nlargest(10, "weight")[["agg", "band", "year", "weight"]]
            st.dataframe(top_emb, width="stretch")


def render_era5_features(era5_feature_array: xr.DataArray, temporal_group: str = ""):
    """Render ERA5 feature visualizations.

    Args:
        era5_feature_array: ERA5 feature importance array.
        temporal_group: Name of the temporal grouping (e.g., "Yearly", "Seasonal", "Shoulder").

    """
    group_suffix = f" ({temporal_group})" if temporal_group else ""

    with st.container(border=True):
        st.header(f"⛅ ERA5 Feature Analysis{group_suffix}")
        temporal_suffix = f" for {temporal_group.lower()} aggregation" if temporal_group else ""
        st.markdown(
            f"""
            Analysis of ERA5 climate features{temporal_suffix} showing which variables and time periods
            are most important for the model predictions.
            """
        )

        # Summary bar charts
        st.markdown("### Importance by Dimension")
        with st.spinner("Generating ERA5 dimension summaries..."):
            charts = plot_era5_summary(era5_feature_array)

            # Check if this is seasonal/shoulder data (returns 3 charts) or yearly (returns 2 charts)
            if len(charts) == 3:
                chart_variable, chart_season, chart_year = charts
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.altair_chart(chart_variable, width="stretch")
                with col2:
                    st.altair_chart(chart_season, width="stretch")
                with col3:
                    st.altair_chart(chart_year, width="stretch")
            else:
                chart_variable, chart_time = charts
                col1, col2 = st.columns(2)
                with col1:
                    st.altair_chart(chart_variable, width="stretch")
                with col2:
                    st.altair_chart(chart_time, width="stretch")

        # Detailed heatmap
        st.markdown("### Detailed Heatmap")

        # Check if this is seasonal/shoulder data
        has_season = "season" in era5_feature_array.dims

        if has_season:
            st.markdown("Shows the weight of each variable-season-year combination.")
            with st.spinner("Generating ERA5 season heatmap..."):
                era5_heatmap_chart = plot_era5_heatmap(era5_feature_array)
                st.altair_chart(era5_heatmap_chart, width="stretch")

            # Add time-based heatmap for seasonal/shoulder
            st.markdown("### By Time Heatmap")
            st.markdown("Shows temporal trends by averaging over seasons.")
            with st.spinner("Generating ERA5 time heatmap..."):
                era5_time_heatmap_chart = plot_era5_time_heatmap(era5_feature_array)
                if era5_time_heatmap_chart is not None:
                    st.altair_chart(era5_time_heatmap_chart, width="stretch")
        else:
            st.markdown("Shows the weight of each variable-time combination.")
            with st.spinner("Generating ERA5 heatmap..."):
                era5_heatmap_chart = plot_era5_heatmap(era5_feature_array)
                st.altair_chart(era5_heatmap_chart, width="stretch")

        # Statistics
        with st.expander("ERA5 Feature Statistics"):
            st.write("**Overall Statistics:**")
            n_era5_features = era5_feature_array.size
            mean_weight = float(era5_feature_array.mean().values)
            max_weight = float(era5_feature_array.max().values)
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total ERA5 Features", n_era5_features)
            with col2:
                st.metric("Mean Weight", f"{mean_weight:.4f}")
            with col3:
                st.metric("Max Weight", f"{max_weight:.4f}")

            # Show top ERA5 features
            st.write("**Top 10 ERA5 Features:**")
            era5_df = era5_feature_array.to_dataframe(name="weight").reset_index()
            # Get all columns except 'weight' for display
            display_cols = [col for col in era5_df.columns if col != "weight"] + ["weight"]
            top_era5 = era5_df.nlargest(10, "weight")[display_cols]
            st.dataframe(top_era5, width="stretch")


def render_arcticdem_features(arcticdem_feature_array: xr.DataArray):
    """Render ArcticDEM feature visualizations.

    Args:
        arcticdem_feature_array: DataArray containing ArcticDEM feature weights.

    """
    with st.container(border=True):
        st.header("🏔️ ArcticDEM Feature Analysis")
        st.markdown(
            """
            Analysis of ArcticDEM topographic features showing which terrain variables and
            aggregations are most important for the model predictions.
            """
        )

        # Summary bar charts
        st.markdown("### Importance by Dimension")
        with st.spinner("Generating ArcticDEM dimension summaries..."):
            chart_variable, chart_agg = plot_arcticdem_summary(arcticdem_feature_array)
            col1, col2 = st.columns(2)
            with col1:
                st.altair_chart(chart_variable, width="stretch")
            with col2:
                st.altair_chart(chart_agg, width="stretch")

        # Detailed heatmap
        st.markdown("### Detailed Heatmap")
        st.markdown("Shows the weight of each variable-aggregation combination.")
        with st.spinner("Generating ArcticDEM heatmap..."):
            arcticdem_heatmap_chart = plot_arcticdem_heatmap(arcticdem_feature_array)
            st.altair_chart(arcticdem_heatmap_chart, width="stretch")

        # Statistics
        with st.expander("ArcticDEM Feature Statistics"):
            st.write("**Overall Statistics:**")
            n_arcticdem_features = arcticdem_feature_array.size
            mean_weight = float(arcticdem_feature_array.mean().values)
            max_weight = float(arcticdem_feature_array.max().values)
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total ArcticDEM Features", n_arcticdem_features)
            with col2:
                st.metric("Mean Weight", f"{mean_weight:.4f}")
            with col3:
                st.metric("Max Weight", f"{max_weight:.4f}")

            # Show top ArcticDEM features
            st.write("**Top 10 ArcticDEM Features:**")
            arcticdem_df = arcticdem_feature_array.to_dataframe(name="weight").reset_index()
            top_arcticdem = arcticdem_df.nlargest(10, "weight")[["variable", "agg", "weight"]]
            st.dataframe(top_arcticdem, width="stretch")


def render_common_features(common_feature_array: xr.DataArray):
    """Render common feature visualizations.

    Args:
        common_feature_array: DataArray containing common feature weights.

    """
    with st.container(border=True):
        st.header("🗺️ Common Feature Analysis")
        st.markdown(
            """
            Analysis of common features including cell area, water area, land area, land ratio,
            longitude, and latitude. These features provide spatial and geographic context.
            """
        )

        # Bar chart showing all common feature weights
        with st.spinner("Generating common features chart..."):
            common_chart = plot_common_features(common_feature_array)
            st.altair_chart(common_chart, width="stretch")

        # Statistics
        with st.expander("Common Feature Statistics"):
            st.write("**Overall Statistics:**")
            n_common_features = common_feature_array.size
            mean_weight = float(common_feature_array.mean().values)
            max_weight = float(common_feature_array.max().values)
            min_weight = float(common_feature_array.min().values)
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Common Features", n_common_features)
            with col2:
                st.metric("Mean Weight", f"{mean_weight:.4f}")
            with col3:
                st.metric("Max Weight", f"{max_weight:.4f}")
            with col4:
                st.metric("Min Weight", f"{min_weight:.4f}")

            # Show all common features sorted by importance
            st.write("**All Common Features (by absolute weight):**")
            common_df = common_feature_array.to_dataframe(name="weight").reset_index()
            common_df["abs_weight"] = common_df["weight"].abs()
            common_df = common_df.sort_values("abs_weight", ascending=False)
            st.dataframe(common_df[["feature", "weight", "abs_weight"]], width="stretch")

        st.markdown(
            """
            **Interpretation:**
            - **cell_area, water_area, land_area**: Spatial extent features that may indicate
              size-related patterns
            - **land_ratio**: Proportion of land vs water in each cell
            - **lon, lat**: Geographic coordinates that can capture spatial trends or regional patterns
            - Positive weights indicate features that increase the probability of the positive class
            - Negative weights indicate features that decrease the probability of the positive class
            """
        )
