"""Streamlit dashboard for training analysis results visualization."""

from datetime import datetime
from pathlib import Path

import altair as alt
import geopandas as gpd
import matplotlib.colors as mcolors
import matplotlib.path
import numpy as np
import pandas as pd
import streamlit as st
import streamlit_folium as st_folium
import toml
import ultraplot as uplt
import xarray as xr
import xdggs
from matplotlib.patches import PathPatch

from entropice.paths import RESULTS_DIR
from entropice.training import create_xy_data


def generate_unified_colormap(settings: dict):
    """Generate unified colormaps for all plotting libraries.

    This function creates consistent color schemes across Matplotlib/Ultraplot,
    Folium/Leaflet, and Altair/Vega-Lite by determining the task type and number
    of classes from the settings, then generating appropriate colormaps for each library.

    Args:
        settings: Settings dictionary containing task type, classes, and other configuration.

    Returns:
        Tuple of (matplotlib_cmap, folium_cmap, altair_colors) where:
        - matplotlib_cmap: matplotlib ListedColormap object
        - folium_cmap: matplotlib ListedColormap object (for geopandas.explore)
        - altair_colors: list of hex color strings for Altair

    """
    # Determine task type and number of classes from settings
    task = settings.get("task", "binary")
    n_classes = len(settings.get("classes", []))

    # Check theme
    is_dark_theme = st.context.theme.type == "dark"

    # Define base colormaps for different tasks
    if task == "binary":
        # For binary: use a simple two-color scheme
        if is_dark_theme:
            base_colors = ["#1f77b4", "#ff7f0e"]  # Blue and orange for dark theme
        else:
            base_colors = ["#3498db", "#e74c3c"]  # Brighter blue and red for light theme
    else:
        # For multi-class: use a sequential colormap
        # Use matplotlib's viridis colormap as base (better perceptual uniformity than inferno)
        cmap = uplt.Colormap("viridis")
        # Sample colors evenly across the colormap
        indices = np.linspace(0.1, 0.9, n_classes)  # Avoid extreme ends
        base_colors = [mcolors.rgb2hex(cmap(idx)[:3]) for idx in indices]

    # Create matplotlib colormap (for ultraplot and geopandas)
    matplotlib_cmap = mcolors.ListedColormap(base_colors)

    # Create Folium/Leaflet colormap (geopandas.explore uses matplotlib colormaps)
    folium_cmap = mcolors.ListedColormap(base_colors)

    # Create Altair color list (Altair uses hex color strings in range)
    altair_colors = base_colors

    return matplotlib_cmap, folium_cmap, altair_colors


def format_metric_name(metric: str) -> str:
    """Format metric name for display.

    Args:
        metric: Raw metric name (e.g., 'f1_micro', 'precision_macro').

    Returns:
        Formatted metric name (e.g., 'F1 Micro', 'Precision Macro').

    """
    # Split by underscore and capitalize each part
    parts = metric.split("_")
    # Special handling for F1
    formatted_parts = []
    for part in parts:
        if part.lower() == "f1":
            formatted_parts.append("F1")
        else:
            formatted_parts.append(part.capitalize())
    return " ".join(formatted_parts)


def get_available_result_files() -> list[Path]:
    """Get all available result files from RESULTS_DIR."""
    if not RESULTS_DIR.exists():
        return []

    result_files = []
    for search_dir in RESULTS_DIR.iterdir():
        if not search_dir.is_dir():
            continue

        result_file = search_dir / "search_results.parquet"
        state_file = search_dir / "best_estimator_state.nc"
        preds_file = search_dir / "predicted_probabilities.parquet"
        settings_file = search_dir / "search_settings.toml"
        if result_file.exists() and state_file.exists() and preds_file.exists() and settings_file.exists():
            result_files.append(search_dir)

    def _key_func(path: Path):
        return path.stat().st_mtime

    return sorted(result_files, key=_key_func, reverse=True)  # Most recent first


def load_and_prepare_results(file_path: Path, settings: dict, k_bin_width: int = 40) -> pd.DataFrame:
    """Load results file and prepare binned columns.

    Args:
        file_path: Path to the results parquet file.
        settings: Dictionary of search settings.
        k_bin_width: Width of bins for initial_K parameter.

    Returns:
        DataFrame with added binned columns.

    """
    results = pd.read_parquet(file_path)

    # Automatically determine bin width for initial_K based on data range
    k_min = settings["param_grid"]["initial_K"]["low"]
    k_max = settings["param_grid"]["initial_K"]["high"]
    # Use configurable bin width, adapted to actual data range
    k_bins = np.arange(k_min, k_max + k_bin_width, k_bin_width)
    results["initial_K_binned"] = pd.cut(results["initial_K"], bins=k_bins, right=False)

    # Automatically create logarithmic bins for epsilon parameters based on data range
    # Use 10 bins spanning the actual data range
    eps_cl_min = np.log10(settings["param_grid"]["eps_cl"]["low"])
    eps_cl_max = np.log10(settings["param_grid"]["eps_cl"]["high"])
    eps_cl_bins = np.logspace(eps_cl_min, eps_cl_max, num=int(eps_cl_max - eps_cl_min + 1))

    eps_e_min = np.log10(settings["param_grid"]["eps_e"]["low"])
    eps_e_max = np.log10(settings["param_grid"]["eps_e"]["high"])
    eps_e_bins = np.logspace(eps_e_min, eps_e_max, num=int(eps_e_max - eps_e_min + 1))

    results["eps_cl_binned"] = pd.cut(results["eps_cl"], bins=eps_cl_bins)
    results["eps_e_binned"] = pd.cut(results["eps_e"], bins=eps_e_bins)

    return results


def load_and_prepare_model_state(file_path: Path) -> xr.Dataset:
    """Load a model state from a NetCDF file.

    Args:
        file_path (Path): The path to the NetCDF file.

    Returns:
        xr.Dataset: The model state as an xarray Dataset.

    """
    return xr.open_dataset(file_path, engine="h5netcdf")


def extract_embedding_features(model_state: xr.Dataset) -> xr.DataArray | None:
    """Extract embedding features from the model state.

    Args:
        model_state: The xarray Dataset containing the model state.

    Returns:
        xr.DataArray: The extracted embedding features. This DataArray has dimensions
            ('agg', 'band', 'year') corresponding to the different components of the embedding features.
            Returns None if no embedding features are found.

    """

    def _is_embedding_feature(feature: str) -> bool:
        return feature.startswith("embeddings_")

    embedding_features = [f for f in model_state.feature.to_numpy() if _is_embedding_feature(f)]
    if len(embedding_features) == 0:
        return None

    # Split the single feature dimension of embedding features into separate dimensions (agg, band, year)
    embedding_feature_array = model_state.sel(feature=embedding_features)["feature_weights"]
    embedding_feature_array = embedding_feature_array.assign_coords(
        agg=("feature", [f.split("_")[1] for f in embedding_features]),
        band=("feature", [f.split("_")[2] for f in embedding_features]),
        year=("feature", [f.split("_")[3] for f in embedding_features]),
    )
    embedding_feature_array = embedding_feature_array.set_index(feature=["agg", "band", "year"]).unstack("feature")  # noqa: PD010
    return embedding_feature_array


def extract_era5_features(model_state: xr.Dataset) -> xr.DataArray | None:
    """Extract ERA5 features from the model state.

    Args:
        model_state: The xarray Dataset containing the model state.

    Returns:
        xr.DataArray: The extracted ERA5 features. This DataArray has dimensions
            ('variable', 'time') corresponding to the different components of the ERA5 features.
            Returns None if no ERA5 features are found.

    """

    def _is_era5_feature(feature: str) -> bool:
        return feature.startswith("era5_")

    def _extract_var_name(feature: str) -> str:
        feature = feature.replace("era5_", "")
        if any(season in feature for season in ["summer", "winter", "OND", "JFM", "AMJ", "JAS"]):
            return feature.rsplit("_", 2)[0]
        else:
            return feature.rsplit("_", 1)[0]

    def _extract_time_name(feature: str) -> str:
        feature = feature.replace("era5_", "")
        if any(season in feature for season in ["summer", "winter", "OND", "JFM", "AMJ", "JAS"]):
            return "_".join(feature.rsplit("_", 2)[-2:])
        else:
            return feature.rsplit("_", 1)[-1]

    era5_features = [f for f in model_state.feature.to_numpy() if _is_era5_feature(f)]
    if len(era5_features) == 0:
        return None
    # Split the single feature dimension of era5 features into separate dimensions (variable, time)
    era5_features_array = model_state.sel(feature=era5_features)["feature_weights"]
    era5_features_array = era5_features_array.assign_coords(
        variable=("feature", [_extract_var_name(f) for f in era5_features]),
        time=("feature", [_extract_time_name(f) for f in era5_features]),
    )
    era5_features_array = era5_features_array.set_index(feature=["variable", "time"]).unstack("feature")  # noqa: PD010
    return era5_features_array


def extract_common_features(model_state: xr.Dataset) -> xr.DataArray | None:
    """Extract common features (cell_area, water_area, land_area, land_ratio, lon, lat) from the model state.

    Args:
        model_state: The xarray Dataset containing the model state.

    Returns:
        xr.DataArray: The extracted common features with a single 'feature' dimension.
            Returns None if no common features are found.

    """
    common_feature_names = ["cell_area", "water_area", "land_area", "land_ratio", "lon", "lat"]

    def _is_common_feature(feature: str) -> bool:
        return feature in common_feature_names

    common_features = [f for f in model_state.feature.to_numpy() if _is_common_feature(f)]
    if len(common_features) == 0:
        return None

    # Extract the feature weights for common features
    common_feature_array = model_state.sel(feature=common_features)["feature_weights"]
    return common_feature_array


def _plot_prediction_map_static(preds: gpd.GeoDataFrame, matplotlib_cmap: mcolors.ListedColormap):
    """Create a static map of predictions using ultraplot and cartopy.

    Args:
        preds: GeoDataFrame with predicted classes (intervals as strings).
        matplotlib_cmap: Matplotlib ListedColormap object.

    Returns:
        Matplotlib figure with predictions colored by class.

    """
    # Create a copy to avoid modifying the original data
    preds_plot = preds.copy()

    # Replace the special (-1, 0] interval with "No RTS"
    preds_plot["predicted_class"] = preds_plot["predicted_class"].replace("(-1, 0]", "No RTS")

    # Sort the classes: "No RTS" first, then by the lower bound of intervals
    def sort_key(class_str):
        if class_str == "No RTS":
            return -1  # Put "No RTS" first
        # Parse interval string like "(0, 4]" or "(4, 36]"
        try:
            lower = float(class_str.split(",")[0].strip("([ "))
            return lower
        except (ValueError, IndexError):
            return float("inf")  # Put unparseable values at the end

    # Get unique classes and sort them
    unique_classes = sorted(preds_plot["predicted_class"].unique(), key=sort_key)

    # Create categorical with ordered categories
    preds_plot["predicted_class"] = pd.Categorical(
        preds_plot["predicted_class"], categories=unique_classes, ordered=True
    )

    # Detect theme for styling
    theme = st.context.theme.type
    if theme == "light":
        figcolor = "#f8f9fa"
        axcolor = "#ffffff"
        oceancolor = "#e3f2fd"
        landcolor = "#ecf0f1"
        gridcolor = "#666666"
        fgcolor = "#2c3e50"
        coastcolor = "#34495e"
    else:
        figcolor = "#0e1117"
        axcolor = "#0e1117"
        oceancolor = "#1a1d29"
        landcolor = "#262730"
        gridcolor = "#ffffff"
        fgcolor = "#fafafa"
        coastcolor = "#d0d0d0"

    # Create figure with North Polar Stereographic projection
    # proj = uplt.Proj("npaeqd")
    proj = uplt.Proj("npstere", lon_0=-45)
    fig, ax = uplt.subplots(proj=proj, figsize=(12, 12), facecolor=figcolor)

    # Put a background on the figure.
    bgpatch = PathPatch(matplotlib.path.Path.unit_rectangle(), transform=fig.transFigure, color=figcolor, zorder=-1)
    fig.patches.append(bgpatch)

    # Apply theme-appropriate styling with enhanced aesthetics
    ax.format(
        boundinglat=50,
        coast=True,
        coastcolor=coastcolor,
        coastlinewidth=0.8,
        land=True,
        landcolor=landcolor,
        ocean=True,
        oceancolor=oceancolor,
        title="Predicted RTS Classes",
        titlecolor=fgcolor,
        titleweight="bold",
        titlesize=14,
        color=fgcolor,
        gridcolor=gridcolor,
        gridlinewidth=0.5,
        gridlinestyle="-",
        gridalpha=0.3,
        facecolor=axcolor,
        labels=True,
        labelcolor=fgcolor,
        latlines=10,
        lonlines=30,
    )

    # Plot the predictions using the provided colormap with enhanced styling
    preds_plot.to_crs(proj.proj4_init).plot(
        ax=ax,
        column="predicted_class",
        cmap=matplotlib_cmap,
        legend=True,
        legend_kwds={
            "loc": "lower left",
            "frameon": True,
            "framealpha": 0.95,
            "edgecolor": gridcolor,
            "facecolor": figcolor,
            "fancybox": True,
            "shadow": False,
            "title": "RTS Class",
            "title_fontsize": 11,
            "fontsize": 9,
            "labelspacing": 0.8,
            "borderpad": 1.0,
            "columnspacing": 1.0,
        },
        edgecolor="none",
        linewidth=0,
    )

    # Enhance legend styling after creation
    legend = ax.get_legend()
    if legend:
        legend.set_title("RTS Class", prop={"size": 11, "weight": "bold"})
        legend.get_frame().set_linewidth(0.5)
        legend.get_frame().set_edgecolor(gridcolor)
        legend.get_frame().set_facecolor(figcolor)
        legend.get_frame().set_alpha(0.95)
        # Set text color for legend labels
        for text in legend.get_texts():
            text.set_color(fgcolor)
        # Set title color
        legend.get_title().set_color(fgcolor)

    return fig


def _plot_prediction_map(preds: gpd.GeoDataFrame, folium_cmap: mcolors.ListedColormap):
    """Create an interactive map of predictions with properly sorted classes.

    Args:
        preds: GeoDataFrame with predicted classes (intervals as strings).
        folium_cmap: Matplotlib ListedColormap object (for geopandas.explore).

    Returns:
        Folium map with predictions colored by class.

    """
    # Create a copy to avoid modifying the original data
    preds_plot = preds.copy()

    # Replace the special (-1, 0] interval with "No RTS"
    preds_plot["predicted_class"] = preds_plot["predicted_class"].replace("(-1, 0]", "No RTS")

    # Sort the classes: "No RTS" first, then by the lower bound of intervals
    def sort_key(class_str):
        if class_str == "No RTS":
            return -1  # Put "No RTS" first
        # Parse interval string like "(0, 4]" or "(4, 36]"
        try:
            lower = float(class_str.split(",")[0].strip("([ "))
            return lower
        except (ValueError, IndexError):
            return float("inf")  # Put unparseable values at the end

    # Get unique classes and sort them
    unique_classes = sorted(preds_plot["predicted_class"].unique(), key=sort_key)

    # Create categorical with ordered categories
    preds_plot["predicted_class"] = pd.Categorical(
        preds_plot["predicted_class"], categories=unique_classes, ordered=True
    )

    # Select tiles based on theme
    tiles = "CartoDB dark_matter" if st.context.theme.type == "dark" else "CartoDB positron"
    return preds_plot.explore(column="predicted_class", cmap=folium_cmap, legend=True, tiles=tiles)


def _plot_prediction_class_distribution(preds: gpd.GeoDataFrame, altair_colors: list[str]):
    """Create a bar chart showing the count of each predicted class.

    Args:
        preds: GeoDataFrame with predicted classes.
        altair_colors: List of hex color strings for altair.

    Returns:
        Altair chart showing class distribution.

    """
    # Create a copy and apply the same transformations as the map
    preds_plot = preds.copy()
    preds_plot["predicted_class"] = preds_plot["predicted_class"].replace("(-1, 0]", "No RTS")

    # Sort the classes: "No RTS" first, then by the lower bound of intervals
    def sort_key(class_str):
        if class_str == "No RTS":
            return -1  # Put "No RTS" first
        # Parse interval string like "(0, 4]" or "(4, 36]"
        try:
            lower = float(class_str.split(",")[0].strip("([ "))
            return lower
        except (ValueError, IndexError):
            return float("inf")  # Put unparseable values at the end

    df = pd.DataFrame({"predicted_class": preds_plot["predicted_class"].to_numpy()})
    counts = df["predicted_class"].value_counts().reset_index()
    counts.columns = ["class", "count"]
    counts["percentage"] = (counts["count"] / counts["count"].sum() * 100).round(2)

    # Sort counts by the same key
    counts["sort_key"] = counts["class"].apply(sort_key)
    counts = counts.sort_values("sort_key")

    # Create an ordered list of classes for consistent color mapping
    class_order = counts["class"].tolist()

    chart = (
        alt.Chart(counts)
        .mark_bar()
        .encode(
            x=alt.X("class:N", title="Predicted Class", sort=class_order, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("count:Q", title="Number of Cells"),
            color=alt.Color(
                "class:N",
                title="Class",
                scale=alt.Scale(domain=class_order, range=altair_colors),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("class:N", title="Class"),
                alt.Tooltip("count:Q", title="Count"),
                alt.Tooltip("percentage:Q", format=".2f", title="Percentage (%)"),
            ],
        )
        .properties(
            width=400,
            height=300,
            title="Predicted Class Distribution",
        )
    )

    return chart


def _plot_k_binned(
    results: pd.DataFrame,
    target: str,
    *,
    vmin_percentile: float | None = None,
    vmax_percentile: float | None = None,
):
    """Plot K-binned results with epsilon parameters."""
    assert vmin_percentile is None or vmax_percentile is None, (
        "Only one of vmin_percentile or vmax_percentile can be set."
    )
    assert "initial_K_binned" in results.columns, "initial_K_binned column not found in results."
    assert target in results.columns, f"{target} column not found in results."
    assert "eps_e" in results.columns, "eps_e column not found in results."
    assert "eps_cl" in results.columns, "eps_cl column not found in results."

    # Prepare data
    plot_data = results[["eps_e", "eps_cl", "initial_K_binned", target]].copy()

    # Sort bins by their left value and convert to string with sorted categories
    plot_data = plot_data.sort_values("initial_K_binned")
    plot_data["initial_K_binned"] = plot_data["initial_K_binned"].astype(str)
    bin_order = plot_data["initial_K_binned"].unique().tolist()

    # Determine color scale domain
    if vmin_percentile is not None:
        vmin = np.percentile(results[target], vmin_percentile)
        color_scale = alt.Scale(scheme="viridis", domain=[vmin, plot_data[target].max()])
    elif vmax_percentile is not None:
        vmax = np.percentile(results[target], vmax_percentile)
        color_scale = alt.Scale(scheme="viridis", domain=[plot_data[target].min(), vmax])
    else:
        color_scale = alt.Scale(scheme="viridis")

    # Create the chart
    chart = (
        alt.Chart(plot_data)
        .mark_circle(size=60, opacity=0.7)
        .encode(
            x=alt.X(
                "eps_e:Q",
                scale=alt.Scale(type="log"),
                axis=alt.Axis(title="eps_e", grid=True, gridOpacity=0.5),
            ),
            y=alt.Y(
                "eps_cl:Q",
                scale=alt.Scale(type="log"),
                axis=alt.Axis(title="eps_cl", grid=True, gridOpacity=0.5),
            ),
            color=alt.Color(f"{target}:Q", scale=color_scale, title=target),
            tooltip=["eps_e:Q", "eps_cl:Q", alt.Tooltip(f"{target}:Q", format=".4f"), "initial_K_binned:N"],
        )
        .properties(width=200, height=200)
        .facet(facet=alt.Facet("initial_K_binned:N", title="Initial K", sort=bin_order), columns=5)
    )

    return chart


def _plot_params_binned(results: pd.DataFrame, x: str, hue: str, col: str, metric: str):
    """Plot epsilon-binned results with K parameter."""
    assert metric in results.columns, f"{metric} not found in results."
    assert x in ["eps_cl", "eps_e", "initial_K"]
    assert hue in ["eps_cl", "eps_e", "initial_K"]
    assert col in ["eps_cl_binned", "eps_e_binned", "initial_K_binned"]

    assert x in results.columns, f"{x} column not found in results."
    assert hue in results.columns, f"{hue} column not found in results."
    assert col in results.columns, f"{col} column not found in results."

    # Prepare data
    plot_data = results[[x, metric, hue, col]].copy()

    # Sort bins by their left value and convert to string with sorted categories
    plot_data = plot_data.sort_values(col)
    plot_data[col] = plot_data[col].astype(str)
    bin_order = plot_data[col].unique().tolist()
    xscale = alt.Scale(type="log") if x in ["eps_cl", "eps_e"] else alt.Scale()
    cscheme = "bluepurple" if hue == "eps_e" else "purplered" if hue == "eps_cl" else "greenblue"
    # Create the chart
    chart = (
        alt.Chart(plot_data)
        .mark_circle(size=60, opacity=0.7)
        .encode(
            x=alt.X(f"{x}:Q", title=x, scale=xscale),
            y=alt.Y(f"{metric}:Q", title=metric),
            color=alt.Color(f"{hue}:Q", scale=alt.Scale(type="log", scheme=cscheme), title=hue),
            tooltip=[
                f"{x}:Q",
                alt.Tooltip(f"{metric}:Q", format=".4f"),
                alt.Tooltip(f"{hue}:Q", format=".2e"),
                f"{col}:N",
            ],
        )
        .properties(width=200, height=200)
        .facet(facet=alt.Facet(f"{col}:N", title=col.replace("_binned", ""), sort=bin_order), columns=5)
    )

    return chart


def _parse_results_dir_name(results_dir: Path) -> str:
    gridname, date = results_dir.name.replace("_binary", "").replace("_multi", "").split("_random_search_cv")
    gridname = gridname.lstrip("permafrost_")
    date = datetime.strptime(date, "%Y%m%d-%H%M%S")
    date = date.strftime("%Y-%m-%d %H:%M:%S")

    settings = toml.load(results_dir / "search_settings.toml")["settings"]
    task = settings.get("task", "binary")
    return f"[{task.capitalize()}] {gridname.capitalize()} ({date})"


def _plot_top_features(model_state: xr.Dataset, top_n: int = 10):
    """Plot the top N most important features based on feature weights.

    Args:
        model_state: The xarray Dataset containing the model state.
        top_n: Number of top features to display.

    Returns:
        Altair chart showing the top features by importance.

    """
    # Extract feature weights
    feature_weights = model_state["feature_weights"].to_pandas()

    # Sort by absolute weight and take top N
    top_features = feature_weights.abs().nlargest(top_n).sort_values(ascending=True)

    # Create DataFrame for plotting with original (signed) weights
    plot_data = pd.DataFrame(
        {
            "feature": top_features.index,
            "weight": feature_weights.loc[top_features.index].to_numpy(),
            "abs_weight": top_features.to_numpy(),
        }
    )

    # Create horizontal bar chart
    chart = (
        alt.Chart(plot_data)
        .mark_bar()
        .encode(
            y=alt.Y("feature:N", title="Feature", sort="-x", axis=alt.Axis(labelLimit=300)),
            x=alt.X("weight:Q", title="Feature Weight (scaled by number of features)"),
            color=alt.condition(
                alt.datum.weight > 0,
                alt.value("steelblue"),  # Positive weights
                alt.value("coral"),  # Negative weights
            ),
            tooltip=[
                alt.Tooltip("feature:N", title="Feature"),
                alt.Tooltip("weight:Q", format=".4f", title="Weight"),
                alt.Tooltip("abs_weight:Q", format=".4f", title="Absolute Weight"),
            ],
        )
        .properties(
            width=600,
            height=400,
            title=f"Top {top_n} Most Important Features",
        )
    )

    return chart


def _plot_embedding_heatmap(embedding_array: xr.DataArray):
    """Create a heatmap showing embedding feature weights across bands and years.

    Args:
        embedding_array: DataArray with dimensions (agg, band, year) containing feature weights.

    Returns:
        Altair chart showing the heatmap.

    """
    # Convert to DataFrame for plotting
    df = embedding_array.to_dataframe(name="weight").reset_index()

    # Create faceted heatmap
    chart = (
        alt.Chart(df)
        .mark_rect()
        .encode(
            x=alt.X("year:O", title="Year"),
            y=alt.Y("band:O", title="Band", sort=alt.SortField(field="band", order="ascending")),
            color=alt.Color(
                "weight:Q",
                scale=alt.Scale(scheme="redblue", domainMid=0),
                title="Weight",
            ),
            tooltip=[
                alt.Tooltip("agg:N", title="Aggregation"),
                alt.Tooltip("band:N", title="Band"),
                alt.Tooltip("year:O", title="Year"),
                alt.Tooltip("weight:Q", format=".4f", title="Weight"),
            ],
        )
        .properties(width=200, height=200)
        .facet(facet=alt.Facet("agg:N", title="Aggregation"), columns=11)
    )

    return chart


def _plot_embedding_aggregation_summary(embedding_array: xr.DataArray):
    """Create bar charts summarizing embedding weights by aggregation, band, and year.

    Args:
        embedding_array: DataArray with dimensions (agg, band, year) containing feature weights.

    Returns:
        Tuple of three Altair charts (by_agg, by_band, by_year).

    """
    # Aggregate by different dimensions
    by_agg = embedding_array.mean(dim=["band", "year"]).to_pandas().abs()
    by_band = embedding_array.mean(dim=["agg", "year"]).to_pandas().abs()
    by_year = embedding_array.mean(dim=["agg", "band"]).to_pandas().abs()

    # Create DataFrames
    df_agg = pd.DataFrame({"dimension": by_agg.index, "mean_abs_weight": by_agg.to_numpy()})
    df_band = pd.DataFrame({"dimension": by_band.index, "mean_abs_weight": by_band.to_numpy()})
    df_year = pd.DataFrame({"dimension": by_year.index, "mean_abs_weight": by_year.to_numpy()})

    # Sort by weight
    df_agg = df_agg.sort_values("mean_abs_weight", ascending=True)
    df_band = df_band.sort_values("mean_abs_weight", ascending=True)
    df_year = df_year.sort_values("mean_abs_weight", ascending=True)

    # Create charts with different colors
    chart_agg = (
        alt.Chart(df_agg)
        .mark_bar()
        .encode(
            y=alt.Y("dimension:N", title="Aggregation", sort="-x"),
            x=alt.X("mean_abs_weight:Q", title="Mean Absolute Weight"),
            color=alt.Color(
                "mean_abs_weight:Q",
                scale=alt.Scale(scheme="blues"),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("dimension:N", title="Aggregation"),
                alt.Tooltip("mean_abs_weight:Q", format=".4f", title="Mean Abs Weight"),
            ],
        )
        .properties(width=250, height=200, title="By Aggregation")
    )

    chart_band = (
        alt.Chart(df_band)
        .mark_bar()
        .encode(
            y=alt.Y("dimension:N", title="Band", sort="-x"),
            x=alt.X("mean_abs_weight:Q", title="Mean Absolute Weight"),
            color=alt.Color(
                "mean_abs_weight:Q",
                scale=alt.Scale(scheme="greens"),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("dimension:N", title="Band"),
                alt.Tooltip("mean_abs_weight:Q", format=".4f", title="Mean Abs Weight"),
            ],
        )
        .properties(width=250, height=200, title="By Band")
    )

    chart_year = (
        alt.Chart(df_year)
        .mark_bar()
        .encode(
            y=alt.Y("dimension:O", title="Year", sort="-x"),
            x=alt.X("mean_abs_weight:Q", title="Mean Absolute Weight"),
            color=alt.Color(
                "mean_abs_weight:Q",
                scale=alt.Scale(scheme="oranges"),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("dimension:O", title="Year"),
                alt.Tooltip("mean_abs_weight:Q", format=".4f", title="Mean Abs Weight"),
            ],
        )
        .properties(width=250, height=200, title="By Year")
    )

    return chart_agg, chart_band, chart_year


def _plot_era5_heatmap(era5_array: xr.DataArray):
    """Create a heatmap showing ERA5 feature weights across variables and time.

    Args:
        era5_array: DataArray with dimensions (variable, time) containing feature weights.

    Returns:
        Altair chart showing the heatmap.

    """
    # Convert to DataFrame for plotting
    df = era5_array.to_dataframe(name="weight").reset_index()

    # Create heatmap
    chart = (
        alt.Chart(df)
        .mark_rect()
        .encode(
            x=alt.X("time:N", title="Time", sort=None),
            y=alt.Y("variable:N", title="Variable", sort="-color"),
            color=alt.Color(
                "weight:Q",
                scale=alt.Scale(scheme="redblue", domainMid=0),
                title="Weight",
            ),
            tooltip=[
                alt.Tooltip("variable:N", title="Variable"),
                alt.Tooltip("time:N", title="Time"),
                alt.Tooltip("weight:Q", format=".4f", title="Weight"),
            ],
        )
        .properties(
            height=400,
            title="ERA5 Feature Weights Heatmap",
        )
    )

    return chart


def _plot_era5_summary(era5_array: xr.DataArray):
    """Create bar charts summarizing ERA5 weights by variable and time.

    Args:
        era5_array: DataArray with dimensions (variable, time) containing feature weights.

    Returns:
        Tuple of two Altair charts (by_variable, by_time).

    """
    # Aggregate by different dimensions
    by_variable = era5_array.mean(dim="time").to_pandas().abs()
    by_time = era5_array.mean(dim="variable").to_pandas().abs()

    # Create DataFrames
    df_variable = pd.DataFrame({"dimension": by_variable.index, "mean_abs_weight": by_variable.to_numpy()})
    df_time = pd.DataFrame({"dimension": by_time.index, "mean_abs_weight": by_time.to_numpy()})

    # Sort by weight
    df_variable = df_variable.sort_values("mean_abs_weight", ascending=True)
    df_time = df_time.sort_values("mean_abs_weight", ascending=True)

    # Create charts with different colors
    chart_variable = (
        alt.Chart(df_variable)
        .mark_bar()
        .encode(
            y=alt.Y("dimension:N", title="Variable", sort="-x", axis=alt.Axis(labelLimit=300)),
            x=alt.X("mean_abs_weight:Q", title="Mean Absolute Weight"),
            color=alt.Color(
                "mean_abs_weight:Q",
                scale=alt.Scale(scheme="purples"),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("dimension:N", title="Variable"),
                alt.Tooltip("mean_abs_weight:Q", format=".4f", title="Mean Abs Weight"),
            ],
        )
        .properties(width=400, height=300, title="By Variable")
    )

    chart_time = (
        alt.Chart(df_time)
        .mark_bar()
        .encode(
            y=alt.Y("dimension:N", title="Time", sort="-x", axis=alt.Axis(labelLimit=200)),
            x=alt.X("mean_abs_weight:Q", title="Mean Absolute Weight"),
            color=alt.Color(
                "mean_abs_weight:Q",
                scale=alt.Scale(scheme="teals"),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("dimension:N", title="Time"),
                alt.Tooltip("mean_abs_weight:Q", format=".4f", title="Mean Abs Weight"),
            ],
        )
        .properties(width=400, height=300, title="By Time")
    )

    return chart_variable, chart_time


def _plot_box_assignments(model_state: xr.Dataset):
    """Create a heatmap showing which boxes are assigned to which labels/classes.

    Args:
        model_state: The xarray Dataset containing the model state with box_assignments.

    Returns:
        Altair chart showing the box-to-label assignment heatmap.

    """
    # Extract box assignments
    box_assignments = model_state["box_assignments"]

    # Convert to DataFrame for plotting
    df = box_assignments.to_dataframe(name="assignment").reset_index()

    # Create heatmap
    chart = (
        alt.Chart(df)
        .mark_rect()
        .encode(
            x=alt.X("box:O", title="Box ID", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("class:N", title="Class Label"),
            color=alt.Color(
                "assignment:Q",
                scale=alt.Scale(scheme="viridis"),
                title="Assignment Strength",
            ),
            tooltip=[
                alt.Tooltip("class:N", title="Class"),
                alt.Tooltip("box:O", title="Box"),
                alt.Tooltip("assignment:Q", format=".4f", title="Assignment"),
            ],
        )
        .properties(
            height=150,
            title="Box-to-Label Assignments (Lambda Matrix)",
        )
    )

    return chart


def _plot_box_assignment_bars(model_state: xr.Dataset, altair_colors: list[str]):
    """Create a bar chart showing how many boxes are assigned to each class.

    Args:
        model_state: The xarray Dataset containing the model state with box_assignments.
        altair_colors: List of hex color strings for altair.

    Returns:
        Altair chart showing count of boxes per class.

    """
    # Extract box assignments
    box_assignments = model_state["box_assignments"]

    # Convert to DataFrame
    df = box_assignments.to_dataframe(name="assignment").reset_index()

    # For each box, find which class it's most strongly assigned to
    box_to_class = df.groupby("box")["assignment"].idxmax()
    primary_classes = df.loc[box_to_class, ["box", "class", "assignment"]].reset_index(drop=True)

    # Count boxes per class
    counts = primary_classes.groupby("class").size().reset_index(name="count")

    # Replace the special (-1, 0] interval with "No RTS" if present
    counts["class"] = counts["class"].replace("(-1, 0]", "No RTS")

    # Sort the classes: "No RTS" first, then by the lower bound of intervals
    def sort_key(class_str):
        if class_str == "No RTS":
            return -1  # Put "No RTS" first
        # Parse interval string like "(0, 4]" or "(4, 36]"
        try:
            lower = float(str(class_str).split(",")[0].strip("([ "))
            return lower
        except (ValueError, IndexError):
            return float("inf")  # Put unparseable values at the end

    # Sort counts by the same key
    counts["sort_key"] = counts["class"].apply(sort_key)
    counts = counts.sort_values("sort_key")

    # Create an ordered list of classes for consistent color mapping
    class_order = counts["class"].tolist()

    # Create bar chart
    chart = (
        alt.Chart(counts)
        .mark_bar()
        .encode(
            x=alt.X("class:N", title="Class Label", sort=class_order, axis=alt.Axis(labelAngle=-45)),
            y=alt.Y("count:Q", title="Number of Boxes"),
            color=alt.Color(
                "class:N",
                title="Class",
                scale=alt.Scale(domain=class_order, range=altair_colors),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("class:N", title="Class"),
                alt.Tooltip("count:Q", title="Number of Boxes"),
            ],
        )
        .properties(
            width=600,
            height=300,
            title="Number of Boxes Assigned to Each Class (by Primary Assignment)",
        )
    )

    return chart


def _plot_common_features(common_array: xr.DataArray):
    """Create a bar chart showing the weights of common features.

    Args:
        common_array: DataArray with dimension (feature) containing feature weights.

    Returns:
        Altair chart showing the common feature weights.

    """
    # Convert to DataFrame for plotting
    df = common_array.to_dataframe(name="weight").reset_index()

    # Sort by absolute weight
    df["abs_weight"] = df["weight"].abs()
    df = df.sort_values("abs_weight", ascending=True)

    # Create bar chart
    chart = (
        alt.Chart(df)
        .mark_bar()
        .encode(
            y=alt.Y("feature:N", title="Feature", sort="-x"),
            x=alt.X("weight:Q", title="Feature Weight (scaled by number of features)"),
            color=alt.condition(
                alt.datum.weight > 0,
                alt.value("steelblue"),  # Positive weights
                alt.value("coral"),  # Negative weights
            ),
            tooltip=[
                alt.Tooltip("feature:N", title="Feature"),
                alt.Tooltip("weight:Q", format=".4f", title="Weight"),
                alt.Tooltip("abs_weight:Q", format=".4f", title="Absolute Weight"),
            ],
        )
        .properties(
            width=600,
            height=300,
            title="Common Feature Weights",
        )
    )

    return chart


def _plot_metric_comparison(results: pd.DataFrame, x_metric: str, y_metric: str, color_param: str, refit_metric: str):
    """Create a scatter plot comparing two metrics with parameter-based coloring.

    Args:
        results: DataFrame containing the results with metric columns.
        x_metric: Name of the metric to plot on x-axis (e.g., 'precision', 'accuracy').
        y_metric: Name of the metric to plot on y-axis (e.g., 'recall', 'jaccard').
        color_param: Parameter to use for coloring ('initial_K', 'eps_cl', or 'eps_e').
        refit_metric: The metric used for refitting (e.g., 'f1' or 'f1_macro').

    Returns:
        Altair chart showing the metric comparison.

    """
    # Determine color scale based on parameter
    if color_param in ["eps_cl", "eps_e"]:
        color_scale = alt.Scale(type="log", scheme="viridis")
    else:
        color_scale = alt.Scale(scheme="viridis")

    chart = (
        alt.Chart(results)
        .mark_circle(size=60, opacity=0.7)
        .encode(
            x=alt.X(f"mean_test_{x_metric}:Q", title=format_metric_name(x_metric), scale=alt.Scale(zero=False)),
            y=alt.Y(f"mean_test_{y_metric}:Q", title=format_metric_name(y_metric), scale=alt.Scale(zero=False)),
            color=alt.Color(
                f"{color_param}:Q",
                scale=color_scale,
                title=color_param,
            ),
            tooltip=[
                alt.Tooltip(f"mean_test_{x_metric}:Q", format=".4f", title=format_metric_name(x_metric)),
                alt.Tooltip(f"mean_test_{y_metric}:Q", format=".4f", title=format_metric_name(y_metric)),
                alt.Tooltip(f"mean_test_{refit_metric}:Q", format=".4f", title=format_metric_name(refit_metric)),
                alt.Tooltip("initial_K:Q", format=".0f", title="initial_K"),
                alt.Tooltip("eps_cl:Q", format=".2e", title="eps_cl"),
                alt.Tooltip("eps_e:Q", format=".2e", title="eps_e"),
            ],
        )
        .properties(
            width=400,
            height=400,
        )
        .interactive()
    )

    return chart


def _load_training_data(grid: str, level: int, task: str):
    """Load training data for analysis.

    Args:
        grid: Grid type (hex or healpix).
        level: Grid level.
        task: Classification task type (binary or multi).

    Returns:
        Tuple of (GeoDataFrame with training data, feature DataFrame, labels Series, label names list).

    """
    # Use create_xy_data to get X and y data
    data, x_data, y_data, labels = create_xy_data(grid=grid, level=level, task=task)

    # Convert y_data to string labels for visualization
    if task == "binary":
        y_data_str = y_data.map({False: "No RTS", True: "RTS"})
    else:
        # For multi-class, reconstruct the interval labels from the codes
        y_data_counts = data.loc[x_data.index, "darts_rts_count"]
        n_categories = 5
        bins = pd.qcut(y_data_counts, q=n_categories, duplicates="drop").unique().categories
        bins = pd.IntervalIndex.from_tuples(
            [(-1, 0)] + [(int(interval.left), int(interval.right)) for interval in bins]
        )
        y_data_str = pd.cut(y_data_counts, bins=bins).astype(str)

    # Create a GeoDataFrame with geometry and labels
    training_gdf = data.loc[x_data.index, ["geometry"]].copy()
    training_gdf["target_class"] = y_data_str

    return training_gdf, x_data, y_data_str, labels


def _plot_training_data_map(training_gdf: gpd.GeoDataFrame, folium_cmap: mcolors.ListedColormap):
    """Create an interactive map of training data with properly sorted classes.

    Args:
        training_gdf: GeoDataFrame with target classes (intervals as strings or category names).
        folium_cmap: Matplotlib ListedColormap object (for geopandas.explore).

    Returns:
        Folium map with training data colored by class.

    """
    # Create a copy to avoid modifying the original data
    training_plot = training_gdf.copy()

    # Replace the special (-1, 0] interval with "No RTS" if present
    training_plot["target_class"] = training_plot["target_class"].replace("(-1, 0]", "No RTS")

    # Sort the classes: "No RTS" first, then by the lower bound of intervals
    def sort_key(class_str):
        if class_str == "No RTS":
            return -1  # Put "No RTS" first
        # Parse interval string like "(0, 4]" or "(4, 36]"
        try:
            lower = float(class_str.split(",")[0].strip("([ "))
            return lower
        except (ValueError, IndexError):
            return float("inf")  # Put unparseable values at the end

    # Get unique classes and sort them
    unique_classes = sorted(training_plot["target_class"].unique(), key=sort_key)

    # Create categorical with ordered categories
    training_plot["target_class"] = pd.Categorical(
        training_plot["target_class"], categories=unique_classes, ordered=True
    )

    # Select tiles based on theme
    tiles = "CartoDB dark_matter" if st.context.theme.type == "dark" else "CartoDB positron"
    return training_plot.explore(column="target_class", cmap=folium_cmap, legend=True, tiles=tiles)


def _plot_training_class_distribution(y_data: pd.Series, altair_colors: list[str]):
    """Create a bar chart showing the count of each class in training data.

    Args:
        y_data: Series with target classes.
        altair_colors: List of hex color strings for altair.

    Returns:
        Altair chart showing class distribution.

    """
    # Create a copy and apply the same transformations as the map
    y_data_plot = y_data.copy()
    y_data_plot = y_data_plot.replace("(-1, 0]", "No RTS")

    # Sort the classes: "No RTS" first, then by the lower bound of intervals
    def sort_key(class_str):
        if class_str == "No RTS":
            return -1  # Put "No RTS" first
        # Parse interval string like "(0, 4]" or "(4, 36]"
        try:
            lower = float(class_str.split(",")[0].strip("([ "))
            return lower
        except (ValueError, IndexError):
            return float("inf")  # Put unparseable values at the end

    df = pd.DataFrame({"target_class": y_data_plot.to_numpy()})
    counts = df["target_class"].value_counts().reset_index()
    counts.columns = ["class", "count"]
    counts["percentage"] = (counts["count"] / counts["count"].sum() * 100).round(2)

    # Sort counts by the same key
    counts["sort_key"] = counts["class"].apply(sort_key)
    counts = counts.sort_values("sort_key")

    # Create an ordered list of classes for consistent color mapping
    class_order = counts["class"].tolist()

    chart = (
        alt.Chart(counts)
        .mark_bar()
        .encode(
            x=alt.X("class:N", title="Target Class", sort=class_order, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("count:Q", title="Number of Samples"),
            color=alt.Color(
                "class:N",
                title="Class",
                scale=alt.Scale(domain=class_order, range=altair_colors),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("class:N", title="Class"),
                alt.Tooltip("count:Q", title="Count"),
                alt.Tooltip("percentage:Q", format=".2f", title="Percentage (%)"),
            ],
        )
        .properties(
            width=400,
            height=300,
            title="Training Data Class Distribution",
        )
    )

    return chart


def main():
    """Run Streamlit dashboard application."""
    st.set_page_config(page_title="Training Analysis Dashboard", layout="wide")

    st.title("Training Analysis Dashboard")
    st.markdown("Interactive visualization of RandomizedSearchCV results")

    # Sidebar for file and parameter selection
    st.sidebar.header("Configuration")

    # Get available result files
    result_dirs = get_available_result_files()

    if not result_dirs:
        st.error(f"No result files found in {RESULTS_DIR}")
        st.info("Please run a random CV search first to generate results.")
        return

    # Directory selection
    dir_options = {_parse_results_dir_name(f): f for f in result_dirs}
    selected_dir_name = st.sidebar.selectbox(
        "Select Result Directory",
        options=list(dir_options.keys()),
        help="Choose a search result directory to visualize",
    )
    results_dir = dir_options[selected_dir_name]

    # Load and prepare data with default bin width (will be reloaded with custom width later)
    with st.spinner("Loading results..."):
        settings = toml.load(results_dir / "search_settings.toml")["settings"]
        results = load_and_prepare_results(results_dir / "search_results.parquet", settings, k_bin_width=40)
        model_state = load_and_prepare_model_state(results_dir / "best_estimator_state.nc")
        n_features = model_state.sizes["feature"]
        model_state["feature_weights"] *= n_features
        embedding_feature_array = extract_embedding_features(model_state)
        era5_feature_array = extract_era5_features(model_state)
        common_feature_array = extract_common_features(model_state)
        predictions = gpd.read_parquet(results_dir / "predicted_probabilities.parquet").set_crs("epsg:3413")

    # Determine task type and available metrics
    task = settings.get("task", "binary")
    available_metrics = settings.get("metrics", ["accuracy", "recall", "precision", "f1", "jaccard"])
    refit_metric = "f1" if task == "binary" else "f1_macro"

    # Generate unified colormaps once for all visualizations
    matplotlib_cmap, folium_cmap, altair_colors = generate_unified_colormap(settings)

    st.sidebar.success(f"Loaded {len(results)} results")
    st.sidebar.info(f"Task: {task.capitalize()} Classification")
    # Dump the settings into the sidebar
    with st.sidebar.expander("Search Settings", expanded=True):
        st.json(settings)

    # Display some basic statistics first (lightweight)
    st.header("Parameter-Search Overview")

    # Show total runs and best model info
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Total Runs", len(results))

    with col2:
        # Best model based on refit metric
        best_idx = results[f"mean_test_{refit_metric}"].idxmax()
        st.metric(f"Best Model Index (by {format_metric_name(refit_metric)})", f"#{best_idx}")

    # Show best parameters for the best model
    best_params = results.loc[
        best_idx, ["initial_K", "eps_cl", "eps_e", f"mean_test_{refit_metric}", f"std_test_{refit_metric}"]
    ]

    with st.container(border=True):
        st.subheader(":abacus: Best Model Parameters")
        st.caption(f"Parameters of retrained best model (selected by {format_metric_name(refit_metric)} score)")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("initial_K", f"{best_params['initial_K']:.0f}")
        with col2:
            st.metric("eps_cl", f"{best_params['eps_cl']:.2e}")
        with col3:
            st.metric("eps_e", f"{best_params['eps_e']:.2e}")

        # Show all metrics for the best model in a container
        st.subheader(":bar_chart: Performance Across All Metrics")
        st.caption(
            f"Complete performance profile of the best model (selected by {format_metric_name(refit_metric)} score)"
        )

        cols = st.columns(len(available_metrics))

        for idx, metric in enumerate(available_metrics):
            with cols[idx]:
                best_score = results.loc[best_idx, f"mean_test_{metric}"]
                best_std = results.loc[best_idx, f"std_test_{metric}"]
                # Highlight refit metric since that's what we optimized for
                st.metric(
                    format_metric_name(metric),
                    f"{best_score:.4f}",
                    delta=f"±{best_std:.4f}",
                    help="Mean ± std across cross-validation folds",
                )

    # Create tabs for different visualizations
    tab0, tab1, tab2, tab3 = st.tabs(["Training Data", "Search Results", "Model State", "Inference Analysis"])

    with tab0:
        # Training Data Analysis
        st.header("Training Data Analysis")
        st.markdown("Comprehensive analysis of the training dataset used for model development")

        # Load training data
        with st.spinner("Loading training data..."):
            training_gdf, X_data, y_data, _ = _load_training_data(
                grid=settings["grid"], level=settings["level"], task=task
            )

        # Summary statistics
        st.subheader("Dataset Statistics")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Total Samples", f"{len(training_gdf):,}")

        with col2:
            st.metric("Number of Features", f"{X_data.shape[1]:,}")

        with col3:
            n_classes = y_data.nunique()
            st.metric("Number of Classes", n_classes)

        with col4:
            missing_pct = X_data.isnull().sum().sum() / (X_data.shape[0] * X_data.shape[1]) * 100
            st.metric("Missing Values", f"{missing_pct:.2f}%")

        # Class distribution visualization
        st.subheader("Class Distribution")

        with st.spinner("Generating class distribution..."):
            class_dist_chart = _plot_training_class_distribution(y_data, altair_colors)
            st.altair_chart(class_dist_chart, use_container_width=True)

        st.markdown(
            """
            **Interpretation:**
            - Shows the balance between different classes in the training dataset
            - Class imbalance affects model learning and may require special handling
            - Each bar represents the count of training samples for that class
            """
        )

        # Interactive map
        st.subheader("Interactive Training Data Map")
        st.markdown("Explore the spatial distribution of training samples by class")

        with st.spinner("Generating interactive map..."):
            training_map = _plot_training_data_map(training_gdf, folium_cmap)
            st_folium.st_folium(training_map, width="100%", height=600, returned_objects=[])

        # Additional statistics in expander
        with st.expander("Detailed Training Data Statistics"):
            st.write("**Class Distribution:**")
            class_counts = y_data.value_counts().sort_index()

            # Create columns for better layout
            n_cols = min(5, len(class_counts))
            cols = st.columns(n_cols)

            for idx, (class_label, count) in enumerate(class_counts.items()):
                percentage = count / len(y_data) * 100
                with cols[idx % n_cols]:
                    st.metric(f"Class {class_label}", f"{count:,} ({percentage:.2f}%)")

            # Show detailed table
            st.write("**Detailed Class Breakdown:**")
            class_df = pd.DataFrame(
                {
                    "Class": class_counts.index,
                    "Count": class_counts.to_numpy(),
                    "Percentage": (class_counts.to_numpy() / len(y_data) * 100).round(2),
                }
            )
            st.dataframe(class_df, width="stretch", hide_index=True)

            # Feature statistics
            st.write("**Feature Statistics:**")
            st.markdown(f"- Total number of features: **{X_data.shape[1]}**")
            st.markdown(f"- Features with missing values: **{X_data.isnull().any().sum()}**")

            # Show feature types breakdown
            feature_types = X_data.columns.to_series().apply(lambda x: x.split("_")[0]).value_counts()
            st.write("**Feature Type Distribution:**")
            feature_type_df = pd.DataFrame(
                {
                    "Feature Type": feature_types.index,
                    "Count": feature_types.to_numpy(),
                }
            )
            st.dataframe(feature_type_df, width="stretch", hide_index=True)

    with tab1:
        # Metric selection - only used in this tab
        metric_display_names = {metric: format_metric_name(metric) for metric in available_metrics}
        selected_metric_display = st.selectbox(
            "Select Metric",
            options=[format_metric_name(m) for m in available_metrics],
            help="Choose which metric to visualize",
        )
        # Convert back to raw metric name
        selected_metric = next(k for k, v in metric_display_names.items() if v == selected_metric_display)

        # Show best parameters
        with st.expander("Best Parameters"):
            best_idx = results[f"mean_test_{selected_metric}"].idxmax()
            best_params = results.loc[best_idx, ["initial_K", "eps_cl", "eps_e", f"mean_test_{selected_metric}"]]
            st.dataframe(best_params.to_frame().T, width="content")

        # Main plots
        st.header(f"Visualization for {format_metric_name(selected_metric)}")

        # K-binned plot configuration
        @st.fragment
        def render_k_binned_plots():
            col_toggle, col_slider = st.columns([1, 1])

            with col_toggle:
                # Percentile normalization toggle for K-binned plots
                use_percentile = st.toggle(
                    "Use Percentile Normalization",
                    value=True,
                    help="Apply percentile-based color normalization to K-binned parameter space plots",
                )

            with col_slider:
                # Bin width slider for K-binned plots
                k_min = int(results["initial_K"].min())
                k_max = int(results["initial_K"].max())
                k_range = k_max - k_min

                k_bin_width = st.slider(
                    "Initial K Bin Width",
                    min_value=10,
                    max_value=max(100, k_range // 2),
                    value=40,
                    step=10,
                    help=f"Width of bins for initial_K facets (range: {k_min}-{k_max})",
                )

            # Show estimated number of bins
            estimated_bins = int(np.ceil(k_range / k_bin_width))
            st.caption(f"Creating approximately {estimated_bins} bins for initial_K")

            # Reload data if bin width changed from default
            results_binned = results
            if k_bin_width != 40:
                with st.spinner("Re-binning data..."):
                    results_binned = load_and_prepare_results(
                        results_dir / "search_results.parquet", settings, k_bin_width=k_bin_width
                    )

            # K-binned plots
            col1, col2 = st.columns(2)

            with col1:
                st.subheader("K-Binned Parameter Space (Mean)")
                with st.spinner("Generating mean plot..."):
                    if use_percentile:
                        chart1 = _plot_k_binned(results_binned, f"mean_test_{selected_metric}", vmin_percentile=50)
                    else:
                        chart1 = _plot_k_binned(results_binned, f"mean_test_{selected_metric}")
                    st.altair_chart(chart1, use_container_width=True)

            with col2:
                st.subheader("K-Binned Parameter Space (Std)")
                with st.spinner("Generating std plot..."):
                    if use_percentile:
                        chart2 = _plot_k_binned(results_binned, f"std_test_{selected_metric}", vmax_percentile=50)
                    else:
                        chart2 = _plot_k_binned(results_binned, f"std_test_{selected_metric}")
                    st.altair_chart(chart2, use_container_width=True)

            # Epsilon-binned plots
            col1, col2 = st.columns(2)

            with col1:
                st.subheader(f"K vs {selected_metric} (binned by eps_e)")
                with st.spinner("Generating plot..."):
                    chart3 = _plot_params_binned(
                        results_binned, "initial_K", "eps_cl", "eps_e_binned", f"mean_test_{selected_metric}"
                    )
                    st.altair_chart(chart3, use_container_width=True)

                st.subheader(f"eps_e vs {selected_metric} (binned by K)")
                with st.spinner("Generating plot..."):
                    chart4 = _plot_params_binned(
                        results_binned, "eps_e", "eps_cl", "initial_K_binned", f"mean_test_{selected_metric}"
                    )
                    st.altair_chart(chart4, use_container_width=True)

            with col2:
                st.subheader(f"K vs {selected_metric} (binned by eps_cl)")
                with st.spinner("Generating plot..."):
                    chart5 = _plot_params_binned(
                        results_binned, "initial_K", "eps_e", "eps_cl_binned", f"mean_test_{selected_metric}"
                    )
                    st.altair_chart(chart5, use_container_width=True)

                st.subheader(f"eps_cl vs {selected_metric} (binned by K)")
                with st.spinner("Generating plot..."):
                    chart6 = _plot_params_binned(
                        results_binned, "eps_cl", "eps_e", "initial_K_binned", f"mean_test_{selected_metric}"
                    )
                    st.altair_chart(chart6, use_container_width=True)

        render_k_binned_plots()

        # Metric comparison plots
        st.header("Metric Comparisons")

        @st.fragment
        def render_metric_comparisons():
            # Color parameter selection
            color_param = st.selectbox(
                "Select Color Parameter",
                options=["initial_K", "eps_cl", "eps_e"],
                help="Choose which parameter to use for coloring the scatter plots",
            )

            # Dynamically determine which metrics to compare based on available metrics
            if task == "binary":
                # For binary: show recall vs precision and accuracy vs jaccard
                comparisons = [
                    ("precision", "recall", "Recall vs Precision"),
                    ("accuracy", "jaccard", "Accuracy vs Jaccard"),
                ]
            else:
                # For multiclass: show micro vs macro variants
                comparisons = [
                    ("precision_macro", "recall_macro", "Recall Macro vs Precision Macro"),
                    ("accuracy", "jaccard_macro", "Accuracy vs Jaccard Macro"),
                ]

            col1, col2 = st.columns(2)

            with col1:
                st.subheader(comparisons[0][2])
                with st.spinner(f"Generating {comparisons[0][2]} plot..."):
                    chart1 = _plot_metric_comparison(
                        results, comparisons[0][0], comparisons[0][1], color_param, refit_metric
                    )
                    st.altair_chart(chart1, use_container_width=True)

            with col2:
                st.subheader(comparisons[1][2])
                with st.spinner(f"Generating {comparisons[1][2]} plot..."):
                    chart2 = _plot_metric_comparison(
                        results, comparisons[1][0], comparisons[1][1], color_param, refit_metric
                    )
                    st.altair_chart(chart2, use_container_width=True)

        render_metric_comparisons()

        # Optional: Raw data table
        with st.expander("View Raw Results Data"):
            st.dataframe(results, width="stretch")

    with tab2:
        # Model state visualization
        st.header("Best Estimator Model State")

        # Show basic model state info
        with st.expander("Model State Information"):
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

        # Feature importance plot
        st.subheader("Feature Importance")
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
                feature_chart = _plot_top_features(model_state, top_n=top_n)
                st.altair_chart(feature_chart, use_container_width=True)

            st.markdown(
                """
                **Interpretation:**
                - **Magnitude**: Larger absolute values indicate more important features
                """
            )

        render_feature_importance()

        # Box-to-Label Assignment Visualization
        st.subheader("Box-to-Label Assignments")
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
                box_assignment_heatmap = _plot_box_assignments(model_state)
                st.altair_chart(box_assignment_heatmap, use_container_width=True)

            with col2:
                st.markdown("### Box Count by Class")
                box_assignment_bars = _plot_box_assignment_bars(model_state, altair_colors)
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
                st.header(":artificial_satellite: Embedding Feature Analysis")
                st.markdown(
                    """
                    Analysis of embedding features showing which aggregations, bands, and years
                    are most important for the model predictions.
                    """
                )

                # Summary bar charts
                st.markdown("### Importance by Dimension")
                with st.spinner("Generating dimension summaries..."):
                    chart_agg, chart_band, chart_year = _plot_embedding_aggregation_summary(embedding_feature_array)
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
                    heatmap_chart = _plot_embedding_heatmap(embedding_feature_array)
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
                st.header(":partly_sunny: ERA5 Feature Analysis")
                st.markdown(
                    """
                    Analysis of ERA5 climate features showing which variables and time periods
                    are most important for the model predictions.
                    """
                )

                # Summary bar charts
                st.markdown("### Importance by Dimension")
                with st.spinner("Generating ERA5 dimension summaries..."):
                    chart_variable, chart_time = _plot_era5_summary(era5_feature_array)
                    col1, col2 = st.columns(2)
                    with col1:
                        st.altair_chart(chart_variable, use_container_width=True)
                    with col2:
                        st.altair_chart(chart_time, use_container_width=True)

                # Detailed heatmap
                st.markdown("### Detailed Heatmap")
                st.markdown("Shows the weight of each variable-time combination.")
                with st.spinner("Generating ERA5 heatmap..."):
                    era5_heatmap_chart = _plot_era5_heatmap(era5_feature_array)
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
                st.header(":world_map: Common Feature Analysis")
                st.markdown(
                    """
                    Analysis of common features including cell area, water area, land area, land ratio,
                    longitude, and latitude. These features provide spatial and geographic context.
                    """
                )

                # Bar chart showing all common feature weights
                with st.spinner("Generating common features chart..."):
                    common_chart = _plot_common_features(common_feature_array)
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

    with tab3:
        # Inference analysis
        st.header("Inference Analysis")
        st.markdown("Comprehensive analysis of model predictions on the evaluation dataset")

        # Summary statistics
        st.subheader("Prediction Statistics")
        col1, col2 = st.columns(2)

        with col1:
            total_cells = len(predictions)
            st.metric("Total Cells", f"{total_cells:,}")

        with col2:
            n_classes = predictions["predicted_class"].nunique()
            st.metric("Number of Classes", n_classes)

        # Class distribution and static map side by side
        st.subheader("Prediction Overview")

        col_map, col_dist = st.columns([0.6, 0.4])

        with col_map:
            st.markdown("#### Static Prediction Map")
            st.markdown("High-quality map with North Polar Stereographic projection")

            with st.spinner("Generating static map..."):
                static_fig = _plot_prediction_map_static(predictions, matplotlib_cmap)
                st.pyplot(static_fig, width="stretch")

            st.markdown(
                """
                **Map Features:**
                - North Polar Azimuthal Equidistant projection (optimized for Arctic)
                - Predictions colored by class using inferno colormap
                - Includes coastlines and 50°N latitude boundary
                """
            )

        with col_dist:
            st.markdown("#### Class Distribution")

            with st.spinner("Generating class distribution..."):
                class_dist_chart = _plot_prediction_class_distribution(predictions, altair_colors)
                st.altair_chart(class_dist_chart, use_container_width=True)

            st.markdown(
                """
                **Interpretation:**
                - Balance between predicted classes
                - Class imbalance may indicate regional patterns
                - Each bar shows cell count per class
                """
            )

            # Additional statistics in expander
            with st.expander("Detailed Prediction Statistics"):
                st.write("**Class Distribution:**")
                class_counts = predictions["predicted_class"].value_counts().sort_index()

                # Create columns for better layout
                n_cols = min(5, len(class_counts))
                cols = st.columns(n_cols)

                for idx, (class_label, count) in enumerate(class_counts.items()):
                    percentage = count / len(predictions) * 100
                    with cols[idx % n_cols]:
                        st.metric(f"Class {class_label}", f"{count:,} ({percentage:.2f}%)")

                # Show detailed table
                st.write("**Detailed Class Breakdown:**")
                class_df = pd.DataFrame(
                    {
                        "Class": class_counts.index,
                        "Count": class_counts.to_numpy(),
                        "Percentage": (class_counts.to_numpy() / len(predictions) * 100).round(2),
                    }
                )
                st.dataframe(class_df, width="stretch", hide_index=True)

        # Interactive map
        st.subheader("Interactive Prediction Map")
        st.markdown("Explore predictions spatially with the interactive map below")

        # with st.spinner("Generating interactive map..."):
        #     chart_map = _plot_prediction_map(predictions, folium_colors)
        #     st_folium.st_folium(chart_map, width="100%", height=600, returned_objects=[])
        st.text("Interactive map functionality is currently disabled.")

    st.balloons()


if __name__ == "__main__":
    main()
