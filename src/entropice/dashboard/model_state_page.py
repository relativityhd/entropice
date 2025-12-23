"""Model State page for the Entropice dashboard."""

import streamlit as st
import xarray as xr

from entropice.dashboard.plots.colors import generate_unified_colormap
from entropice.dashboard.plots.model_state import (
    plot_box_assignment_bars,
    plot_box_assignments,
    plot_common_features,
    plot_embedding_aggregation_summary,
    plot_embedding_heatmap,
    plot_era5_heatmap,
    plot_era5_summary,
    plot_top_features,
)
from entropice.dashboard.utils.data import (
    extract_common_features,
    extract_embedding_features,
    extract_era5_features,
    load_all_training_results,
)
from entropice.dashboard.utils.training import load_model_state


def render_model_state_page():
    """Render the Model State page of the dashboard."""
    st.title("Model State")
    st.markdown("Comprehensive visualization of the best model's internal state and feature importance")

    # Load available training results
    training_results = load_all_training_results()

    if not training_results:
        st.error("No training results found. Please run a training search first.")
        return

    # Result selection
    result_options = {tr.name: tr for tr in training_results}
    selected_name = st.selectbox(
        "Select Training Result",
        options=list(result_options.keys()),
        help="Choose a training result to visualize model state",
    )
    selected_result = result_options[selected_name]

    # Get the model type from settings
    model_type = selected_result.settings.get("model", "espa")

    # Load model state
    with st.spinner("Loading model state..."):
        model_state = load_model_state(selected_result)
        if model_state is None:
            st.error("Could not load model state for this result.")
            return

    # Display basic model state info
    with st.expander("Model State Information", expanded=False):
        st.write(f"**Model Type:** {model_type.upper()}")
        st.write(f"**Variables:** {list(model_state.data_vars)}")
        st.write(f"**Dimensions:** {dict(model_state.sizes)}")
        st.write(f"**Coordinates:** {list(model_state.coords)}")
        st.write(f"**Attributes:** {dict(model_state.attrs)}")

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


def render_espa_model_state(model_state: xr.Dataset, selected_result):
    """Render visualizations for ESPA model."""
    # Scale feature weights by number of features
    n_features = model_state.sizes["feature"]
    model_state["feature_weights"] *= n_features

    # Extract different feature types
    embedding_feature_array = extract_embedding_features(model_state)
    era5_feature_array = extract_era5_features(model_state)
    common_feature_array = extract_common_features(model_state)

    # Generate unified colormaps
    _, _, altair_colors = generate_unified_colormap(selected_result.settings)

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
            st.altair_chart(feature_chart, use_container_width=True)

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
            st.altair_chart(box_assignment_heatmap, use_container_width=True)

        with col2:
            st.markdown("### Box Count by Class")
            box_assignment_bars = plot_box_assignment_bars(model_state, altair_colors)
            st.altair_chart(box_assignment_bars, use_container_width=True)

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

    # ERA5 features analysis (if present)
    if era5_feature_array is not None:
        render_era5_features(era5_feature_array)

    # Common features analysis (if present)
    if common_feature_array is not None:
        render_common_features(common_feature_array)


def render_xgboost_model_state(model_state: xr.Dataset, selected_result):
    """Render visualizations for XGBoost model."""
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
        st.altair_chart(importance_chart, use_container_width=True)

    # Comparison of importance types
    st.subheader("Importance Type Comparison")
    st.markdown("Compare the top features across different importance metrics.")

    with st.spinner("Generating importance comparison..."):
        comparison_chart = plot_xgboost_importance_comparison(model_state, top_n=15)
        st.altair_chart(comparison_chart, use_container_width=True)

    # Statistics
    with st.expander("Model Statistics"):
        st.write("**Overall Statistics:**")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Number of Trees", model_state.attrs.get("n_trees", "N/A"))
        with col2:
            st.metric("Total Features", model_state.sizes.get("feature", "N/A"))


def render_rf_model_state(model_state: xr.Dataset, selected_result):
    """Render visualizations for Random Forest model."""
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
        st.altair_chart(importance_chart, use_container_width=True)

    # Tree statistics (only if available - sklearn RF has them, cuML RF doesn't)
    if not is_cuml and "tree_depths" in model_state:
        from entropice.dashboard.plots.model_state import plot_rf_tree_statistics

        st.subheader("Tree Structure Statistics")
        st.markdown("Distribution of tree properties across the forest.")

        with st.spinner("Generating tree statistics..."):
            chart_depths, chart_leaves, chart_nodes = plot_rf_tree_statistics(model_state)
            col1, col2, col3 = st.columns(3)
            with col1:
                st.altair_chart(chart_depths, use_container_width=True)
            with col2:
                st.altair_chart(chart_leaves, use_container_width=True)
            with col3:
                st.altair_chart(chart_nodes, use_container_width=True)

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


def render_knn_model_state(model_state: xr.Dataset, selected_result):
    """Render visualizations for KNN model."""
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
def render_embedding_features(embedding_feature_array):
    """Render embedding feature visualizations."""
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
                st.altair_chart(chart_agg, use_container_width=True)
            with col2:
                st.altair_chart(chart_band, use_container_width=True)
            with col3:
                st.altair_chart(chart_year, use_container_width=True)

        # Detailed heatmap
        st.markdown("### Detailed Heatmap by Aggregation")
        st.markdown("Shows the weight of each band-year combination for each aggregation type.")
        with st.spinner("Generating heatmap..."):
            heatmap_chart = plot_embedding_heatmap(embedding_feature_array)
            st.altair_chart(heatmap_chart, use_container_width=True)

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


def render_era5_features(era5_feature_array):
    """Render ERA5 feature visualizations."""
    with st.container(border=True):
        st.header("⛅ ERA5 Feature Analysis")
        st.markdown(
            """
            Analysis of ERA5 climate features showing which variables and time periods
            are most important for the model predictions.
            """
        )

        # Summary bar charts
        st.markdown("### Importance by Dimension")
        with st.spinner("Generating ERA5 dimension summaries..."):
            chart_variable, chart_time = plot_era5_summary(era5_feature_array)
            col1, col2 = st.columns(2)
            with col1:
                st.altair_chart(chart_variable, use_container_width=True)
            with col2:
                st.altair_chart(chart_time, use_container_width=True)

        # Detailed heatmap
        st.markdown("### Detailed Heatmap")
        st.markdown("Shows the weight of each variable-time combination.")
        with st.spinner("Generating ERA5 heatmap..."):
            era5_heatmap_chart = plot_era5_heatmap(era5_feature_array)
            st.altair_chart(era5_heatmap_chart, use_container_width=True)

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
            top_era5 = era5_df.nlargest(10, "weight")[["variable", "time", "weight"]]
            st.dataframe(top_era5, width="stretch")


def render_common_features(common_feature_array):
    """Render common feature visualizations."""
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
            st.altair_chart(common_chart, use_container_width=True)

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
