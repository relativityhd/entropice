"""Plotting functions for inference result visualizations."""

import geopandas as gpd
import pandas as pd
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st

from entropice.dashboard.utils.colors import get_palette
from entropice.dashboard.utils.geometry import fix_hex_geometry
from entropice.dashboard.utils.loaders import TrainingResult
from entropice.utils.types import Task

# Canonical orderings imported from the ML pipeline
# Binary labels are defined inline in dataset.py: {False: "No RTS", True: "RTS"}
# Count/Density labels are defined in the bin_values function
BINARY_LABELS = ["No RTS", "RTS"]
COUNT_LABELS = ["None", "Very Few", "Few", "Several", "Many", "Very Many"]
DENSITY_LABELS = ["Empty", "Very Sparse", "Sparse", "Moderate", "Dense", "Very Dense"]

CLASS_ORDERINGS: dict[Task | str, list[str]] = {
    "binary": BINARY_LABELS,
    "count_regimes": COUNT_LABELS,
    "density_regimes": DENSITY_LABELS,
    # Legacy aliases (deprecated)
    "count": COUNT_LABELS,
    "density": DENSITY_LABELS,
}


def get_ordered_classes(task: Task | str, available_classes: list[str] | None = None) -> list[str]:
    """Get properly ordered class labels for a given task.

    This uses the same canonical ordering as defined in the ML dataset module,
    ensuring consistency between training and inference visualizations.

    Args:
        task: Task type ('binary', 'count_regimes', 'density_regimes', 'count', 'density').
        available_classes: Optional list of available classes to filter and order.
                          If None, returns all canonical classes for the task.

    Returns:
        List of class labels in proper order.

    Examples:
        >>> get_ordered_classes("binary")
        ['No RTS', 'RTS']
        >>> get_ordered_classes("count_regimes", ["None", "Few", "Several"])
        ['None', 'Few', 'Several']

    """
    canonical_order = CLASS_ORDERINGS[task]

    if available_classes is None:
        return canonical_order

    # Filter canonical order to only include available classes, preserving order
    return [cls for cls in canonical_order if cls in available_classes]


def sort_class_series(series: pd.Series, task: Task | str) -> pd.Series:
    """Sort a pandas Series with class labels according to canonical ordering.

    Args:
        series: Pandas Series with class labels as index.
        task: Task type ('binary', 'count_regimes', 'density_regimes', 'count', 'density').

    Returns:
        Sorted Series with classes in canonical order.

    """
    available_classes = series.index.tolist()
    ordered_classes = get_ordered_classes(task, available_classes)

    # Reindex to get proper order
    return series.reindex(ordered_classes)


def render_inference_statistics(predictions_gdf: gpd.GeoDataFrame, task: str):
    """Render summary statistics about inference results.

    Args:
        predictions_gdf: GeoDataFrame with predictions.
        task: Task type ('binary', 'count', 'density').

    """
    st.subheader("📊 Inference Summary")

    # Get class distribution
    class_counts = predictions_gdf["predicted_class"].value_counts()

    # Create metrics layout
    if task == "binary":
        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Total Predictions", f"{len(predictions_gdf):,}")

        with col2:
            rts_count = class_counts.get("RTS", 0)
            rts_pct = rts_count / len(predictions_gdf) * 100 if len(predictions_gdf) > 0 else 0
            st.metric("RTS Predictions", f"{rts_count:,} ({rts_pct:.1f}%)")

        with col3:
            no_rts_count = class_counts.get("No-RTS", 0)
            no_rts_pct = no_rts_count / len(predictions_gdf) * 100 if len(predictions_gdf) > 0 else 0
            st.metric("No-RTS Predictions", f"{no_rts_count:,} ({no_rts_pct:.1f}%)")
    else:
        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Total Predictions", f"{len(predictions_gdf):,}")

        with col2:
            st.metric("Unique Classes", len(class_counts))

        with col3:
            most_common = class_counts.index[0] if len(class_counts) > 0 else "N/A"
            st.metric("Most Common Class", most_common)


def render_class_distribution_histogram(predictions_gdf: gpd.GeoDataFrame, task: str):
    """Render histogram of predicted class distribution.

    Args:
        predictions_gdf: GeoDataFrame with predictions.
        task: Task type ('binary', 'count_regimes', 'density_regimes', 'count', 'density').

    """
    st.subheader("📊 Predicted Class Distribution")

    # Get class counts and order them properly
    class_counts = predictions_gdf["predicted_class"].value_counts()
    class_counts = sort_class_series(class_counts, task)

    # Get colors based on task
    categories = class_counts.index.tolist()
    colors = get_palette(task, len(categories))

    # Create bar chart
    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=categories,
            y=class_counts.values,
            marker_color=colors,
            opacity=0.9,
            text=class_counts.to_numpy(),
            textposition="outside",
            textfont={"size": 12},
            hovertemplate="<b>%{x}</b><br>Count: %{y:,}<br>Percentage: %{customdata:.1f}%<extra></extra>",
            customdata=class_counts.to_numpy() / len(predictions_gdf) * 100,
        )
    )

    fig.update_layout(
        height=400,
        margin={"l": 20, "r": 20, "t": 40, "b": 20},
        showlegend=False,
        xaxis_title="Predicted Class",
        yaxis_title="Count",
        xaxis={"tickangle": -45 if len(categories) > 3 else 0},
    )

    st.plotly_chart(fig, width="stretch")

    # Show percentages in a table
    with st.expander("📋 Detailed Class Distribution", expanded=False):
        distribution_df = pd.DataFrame(
            {
                "Class": categories,
                "Count": class_counts.to_numpy(),
                "Percentage": (class_counts.to_numpy() / len(predictions_gdf) * 100).round(2),
            }
        )
        st.dataframe(distribution_df, hide_index=True, width="stretch")


def render_spatial_distribution_stats(predictions_gdf: gpd.GeoDataFrame):
    """Render spatial statistics about predictions.

    Args:
        predictions_gdf: GeoDataFrame with predictions.

    """
    st.subheader("🌍 Spatial Coverage")

    # Calculate spatial extent
    bounds = predictions_gdf.to_crs("EPSG:4326").total_bounds

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Min Latitude", f"{bounds[1]:.2f}°")

    with col2:
        st.metric("Max Latitude", f"{bounds[3]:.2f}°")

    with col3:
        st.metric("Min Longitude", f"{bounds[0]:.2f}°")

    with col4:
        st.metric("Max Longitude", f"{bounds[2]:.2f}°")

    # Calculate total area if cell_area is available
    if "cell_area" in predictions_gdf.columns:
        total_area = predictions_gdf["cell_area"].sum()
        st.info(f"📏 **Total Area Covered:** {total_area:,.0f} km²")


def _prepare_geojson_features(display_gdf_wgs84: gpd.GeoDataFrame) -> list:
    """Convert GeoDataFrame to GeoJSON features for pydeck.

    Args:
        display_gdf_wgs84: GeoDataFrame in WGS84 projection with required columns.

    Returns:
        List of GeoJSON feature dictionaries.

    """
    geojson_data = []
    for _, row in display_gdf_wgs84.iterrows():
        feature = {
            "type": "Feature",
            "geometry": row["geometry"].__geo_interface__,
            "properties": {
                "cell_id": str(row["cell_id"]),
                "predicted_class": str(row["predicted_class"]),
                "fill_color": row["fill_color"],
                "elevation": float(row["elevation"]),
            },
        }
        geojson_data.append(feature)
    return geojson_data


@st.fragment
def render_inference_map(result: TrainingResult):
    """Render 3D pydeck map showing inference results with interactive controls.

    This is a Streamlit fragment that reruns independently when users interact with the
    visualization controls (color mode and opacity), without re-running the entire page.

    Args:
        result: TrainingResult object containing prediction data.

    """
    st.subheader("🗺️ Inference Results Map")

    # Load predictions
    preds_gdf = gpd.read_parquet(result.path / "predicted_probabilities.parquet")

    # Get settings
    task = result.settings.task
    grid = result.settings.grid

    # Create controls in columns
    col1, col2, col3 = st.columns([2, 2, 1])

    with col1:
        # Get unique classes for filtering (properly ordered)
        all_classes = get_ordered_classes(task, preds_gdf["predicted_class"].unique().tolist())
        filter_options = ["All Classes", *all_classes]

        selected_filter = st.selectbox(
            "Filter by Predicted Class",
            options=filter_options,
            key="inference_map_filter",
        )

    with col2:
        use_elevation = st.checkbox(
            "Enable 3D Elevation",
            value=True,
            help="Show predictions with elevation (requires count/density for meaningful height)",
            key="inference_map_elevation",
        )

    with col3:
        opacity = st.slider(
            "Opacity",
            min_value=0.1,
            max_value=1.0,
            value=0.7,
            step=0.1,
            key="inference_map_opacity",
        )

    # Filter data if needed
    if selected_filter != "All Classes":
        display_gdf = preds_gdf[preds_gdf["predicted_class"] == selected_filter].copy()
    else:
        display_gdf = preds_gdf.copy()

    if len(display_gdf) == 0:
        st.warning(f"No predictions found for filter: {selected_filter}")
        return

    st.info(f"Displaying {len(display_gdf):,} out of {len(preds_gdf):,} total predictions")

    # Convert to WGS84 for pydeck
    display_gdf_wgs84 = display_gdf.to_crs("EPSG:4326")

    # Fix antimeridian issues for hex grids
    if grid == "hex":
        display_gdf_wgs84["geometry"] = display_gdf_wgs84["geometry"].apply(fix_hex_geometry)

    # Assign colors based on predicted class (using canonical ordering)
    # Get all possible classes for this task to ensure consistent colors
    canonical_classes = get_ordered_classes(task)
    colors_palette = get_palette(task, len(canonical_classes))

    # Create color mapping for canonical classes
    color_map = {cls: colors_palette[i] for i, cls in enumerate(canonical_classes)}

    # Convert hex colors to RGB
    def hex_to_rgb(hex_color):
        hex_color = hex_color.lstrip("#")
        return [int(hex_color[i : i + 2], 16) for i in (0, 2, 4)]

    display_gdf_wgs84["fill_color"] = display_gdf_wgs84["predicted_class"].map(
        {cls: hex_to_rgb(color) for cls, color in color_map.items()}
    )

    # Add elevation based on class encoding (for ordered classes)
    if use_elevation and len(all_classes) > 1:
        # Create a normalized elevation based on class order
        class_to_elevation = {cls: i / (len(all_classes) - 1) for i, cls in enumerate(all_classes)}
        display_gdf_wgs84["elevation"] = display_gdf_wgs84["predicted_class"].map(class_to_elevation)
    else:
        display_gdf_wgs84["elevation"] = 0.0

    # Convert to GeoJSON format
    geojson_data = _prepare_geojson_features(display_gdf_wgs84)

    # Create pydeck layer
    layer = pdk.Layer(
        "GeoJsonLayer",
        geojson_data,
        opacity=opacity,
        stroked=True,
        filled=True,
        extruded=use_elevation,
        wireframe=False,
        get_fill_color="properties.fill_color",
        get_line_color=[80, 80, 80],
        line_width_min_pixels=0.5,
        get_elevation="properties.elevation" if use_elevation else 0,
        elevation_scale=500000,  # Scale to 500km height
        pickable=True,
    )

    # Set initial view state (centered on the Arctic)
    view_state = pdk.ViewState(
        latitude=70,
        longitude=0,
        zoom=2 if not use_elevation else 1.5,
        pitch=0 if not use_elevation else 45,
    )

    # Create deck
    deck = pdk.Deck(
        layers=[layer],
        initial_view_state=view_state,
        tooltip={
            "html": "<b>Cell ID:</b> {cell_id}<br/><b>Predicted Class:</b> {predicted_class}",
            "style": {"backgroundColor": "steelblue", "color": "white"},
        },
        map_style="https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
    )

    # Render the map
    st.pydeck_chart(deck)

    # Show info about 3D visualization
    if use_elevation:
        st.info("💡 3D elevation represents class order. Rotate the map by holding Ctrl/Cmd and dragging.")

    # Add legend
    with st.expander("Legend", expanded=True):
        st.markdown("**Predicted Classes:**")

        for cls in all_classes:
            color_hex = color_map[cls]
            count = len(display_gdf[display_gdf["predicted_class"] == cls])
            total_count = len(preds_gdf[preds_gdf["predicted_class"] == cls])
            percentage = total_count / len(preds_gdf) * 100 if len(preds_gdf) > 0 else 0

            # Show if currently displayed or total count
            if selected_filter == "All Classes":
                count_str = f"{count:,} ({percentage:.1f}%)"
            else:
                count_str = f"{count:,} displayed / {total_count:,} total ({percentage:.1f}%)"

            st.markdown(
                f'<div style="display: flex; align-items: center; margin-bottom: 4px;">'
                f'<div style="width: 20px; height: 20px; background-color: {color_hex}; '
                f'margin-right: 8px; border: 1px solid #ccc; flex-shrink: 0;"></div>'
                f"<span>{cls}: {count_str}</span></div>",
                unsafe_allow_html=True,
            )

        if use_elevation and len(all_classes) > 1:
            st.markdown("---")
            st.markdown("**Elevation (3D):**")
            st.markdown(f"Height represents class order: {all_classes[0]} (low) → {all_classes[-1]} (high)")


def render_class_comparison(predictions_gdf: gpd.GeoDataFrame, task: str):
    """Render comparison plots between different predicted classes.

    Args:
        predictions_gdf: GeoDataFrame with predictions.
        task: Task type ('binary', 'count_regimes', 'density_regimes', 'count', 'density').

    """
    st.subheader("🔍 Class Comparison")

    # Get class distribution and order properly
    class_counts = predictions_gdf["predicted_class"].value_counts()
    class_counts = sort_class_series(class_counts, task)

    if len(class_counts) < 2:
        st.info("Need at least 2 classes for comparison.")
        return

    # Create pie chart
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Class Proportions")

        # Get colors matching canonical order
        canonical_classes = get_ordered_classes(task)
        all_colors = get_palette(task, len(canonical_classes))
        color_map = {cls: all_colors[i] for i, cls in enumerate(canonical_classes)}

        # Extract colors for available classes in proper order
        colors = [color_map[cls] for cls in class_counts.index]

        fig = go.Figure(
            data=[
                go.Pie(
                    labels=class_counts.index,
                    values=class_counts.values,
                    marker_colors=colors,
                    textinfo="label+percent",
                    textposition="auto",
                    hovertemplate="<b>%{label}</b><br>Count: %{value:,}<br>Percentage: %{percent}<extra></extra>",
                )
            ]
        )

        fig.update_layout(
            height=400,
            margin={"l": 20, "r": 20, "t": 20, "b": 20},
            showlegend=True,
        )

        st.plotly_chart(fig, width="stretch")

    with col2:
        st.markdown("**Cumulative Distribution")

        # Create cumulative distribution
        sorted_counts = class_counts.sort_values(ascending=False)
        cumulative = sorted_counts.cumsum()
        cumulative_pct = cumulative / cumulative.iloc[-1] * 100

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=list(range(len(cumulative))),
                y=cumulative_pct.to_numpy(),
                mode="lines+markers",
                line={"color": colors[0], "width": 3},
                marker={"size": 8},
                customdata=sorted_counts.index,
                hovertemplate="<b>%{customdata}</b><br>Cumulative: %{y:.1f}%<extra></extra>",
            )
        )

        fig.update_layout(
            height=400,
            margin={"l": 20, "r": 20, "t": 20, "b": 20},
            xaxis_title="Class Rank",
            yaxis_title="Cumulative Percentage",
            yaxis={"range": [0, 105]},
        )

        st.plotly_chart(fig, width="stretch")
