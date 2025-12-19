"""Model State page for the Entropice dashboard."""

import streamlit as st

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

    # Load model state
    with st.spinner("Loading model state..."):
        model_state = load_model_state(selected_result)
        if model_state is None:
            st.error("Could not load model state for this result.")
            return

        # Scale feature weights by number of features
        n_features = model_state.sizes["feature"]
        model_state["feature_weights"] *= n_features

        # Extract different feature types
        embedding_feature_array = extract_embedding_features(model_state)
        era5_feature_array = extract_era5_features(model_state)
        common_feature_array = extract_common_features(model_state)

    # Generate unified colormaps
    _, _, altair_colors = generate_unified_colormap(selected_result.settings)

    # Display basic model state info
    with st.expander("Model State Information", expanded=False):
        st.write(f"**Variables:** {list(model_state.data_vars)}")
        st.write(f"**Dimensions:** {dict(model_state.sizes)}")
        st.write(f"**Coordinates:** {list(model_state.coords)}")

        # Show statistics
        st.write("**Feature Weight Statistics:**")
        feature_weights = model_state["feature_weights"].to_pandas()
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Mean Weight", f"{feature_weights.mean():.4f}")
        with col2:
            st.metric("Max Weight", f"{feature_weights.max():.4f}")
        with col3:
            st.metric("Total Features", len(feature_weights))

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
    else:
        st.info("No embedding features found in this model.")

    # ERA5 features analysis (if present)
    if era5_feature_array is not None:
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
    else:
        st.info("No ERA5 features found in this model.")

    # Common features analysis (if present)
    if common_feature_array is not None:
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
    else:
        st.info("No common features found in this model.")
