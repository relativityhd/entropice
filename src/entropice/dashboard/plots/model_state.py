"""Plotting functions for model state visualization."""

import altair as alt
import pandas as pd
import xarray as xr


def plot_top_features(model_state: xr.Dataset, top_n: int = 10) -> alt.Chart:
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


def plot_embedding_heatmap(embedding_array: xr.DataArray) -> alt.Chart:
    """Create a heatmap showing embedding feature weights across bands and years.

    Args:
        embedding_array: DataArray with dimensions (agg, band, year) containing feature weights.

    Returns:
        Altair chart showing the heatmap.

    """
    # Filter out "count" aggregation if present
    if "agg" in embedding_array.dims:
        agg_values = embedding_array.coords["agg"].values
        non_count_aggs = [agg for agg in agg_values if agg != "count"]
        if non_count_aggs:
            embedding_array = embedding_array.sel(agg=non_count_aggs)

    # Convert to DataFrame for plotting
    df = embedding_array.to_dataframe(name="weight").reset_index()

    # Create faceted heatmap
    chart = (
        alt.Chart(df)
        .mark_rect()
        .encode(
            x=alt.X("year:O", title="Year"),
            y=alt.Y(
                "band:O",
                title="Band",
                sort=alt.SortField(field="band", order="ascending"),
            ),
            color=alt.Color(
                "weight:Q",
                scale=alt.Scale(scheme="blues"),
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


def plot_embedding_aggregation_summary(
    embedding_array: xr.DataArray,
) -> tuple[alt.Chart, alt.Chart, alt.Chart]:
    """Create bar charts summarizing embedding weights by aggregation, band, and year.

    Args:
        embedding_array: DataArray with dimensions (agg, band, year) containing feature weights.

    Returns:
        Tuple of three Altair charts (by_agg, by_band, by_year).

    """
    # Filter out "count" aggregation if present
    if "agg" in embedding_array.dims:
        agg_values = embedding_array.coords["agg"].values
        non_count_aggs = [agg for agg in agg_values if agg != "count"]
        if non_count_aggs:
            embedding_array = embedding_array.sel(agg=non_count_aggs)

    # Aggregate by different dimensions
    by_agg = embedding_array.mean(dim=["band", "year"]).to_pandas().abs()
    by_band = embedding_array.mean(dim=["agg", "year"]).to_pandas().abs()
    by_year = embedding_array.mean(dim=["agg", "band"]).to_pandas().abs()

    # Create DataFrames, handling potential MultiIndex
    df_agg = pd.DataFrame({"dimension": by_agg.index.astype(str), "mean_abs_weight": by_agg.values})
    df_band = pd.DataFrame({"dimension": by_band.index.astype(str), "mean_abs_weight": by_band.values})
    df_year = pd.DataFrame({"dimension": by_year.index.astype(str), "mean_abs_weight": by_year.values})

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


def plot_era5_heatmap(era5_array: xr.DataArray) -> alt.Chart:
    """Create a heatmap showing ERA5 feature weights across variables and time/season.

    Args:
        era5_array: DataArray with dimensions (variable, time) or (variable, season, year) containing feature weights.

    Returns:
        Altair chart showing the heatmap.

    """
    # Convert to DataFrame for plotting
    df = era5_array.to_dataframe(name="weight").reset_index()

    # Determine if this is seasonal/shoulder data (has 'season' dimension)
    has_season = "season" in df.columns

    if has_season:
        # For seasonal/shoulder: create faceted heatmap by season
        chart = (
            alt.Chart(df)
            .mark_rect()
            .encode(
                x=alt.X("year:N", title="Year", sort=None),
                y=alt.Y("variable:N", title="Variable", sort="-color"),
                color=alt.Color(
                    "weight:Q",
                    scale=alt.Scale(scheme="redblue", domainMid=0),
                    title="Weight",
                ),
                tooltip=[
                    alt.Tooltip("variable:N", title="Variable"),
                    alt.Tooltip("season:N", title="Season"),
                    alt.Tooltip("year:N", title="Year"),
                    alt.Tooltip("weight:Q", format=".4f", title="Weight"),
                ],
            )
            .properties(width=200, height=300)
            .facet(facet=alt.Facet("season:N", title="Season"), columns=4)
        )
    else:
        # For yearly: simple heatmap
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


def plot_era5_time_heatmap(era5_array: xr.DataArray) -> alt.Chart | None:
    """Create a heatmap showing ERA5 feature weights by variable and year (averaging over season).

    This is specifically for seasonal/shoulder data to show temporal trends.

    Args:
        era5_array: DataArray with dimensions (variable, season, year, agg) containing feature weights.

    Returns:
        Altair chart showing the variable-year heatmap.

    """
    # Check if this has season dimension
    if "season" not in era5_array.dims:
        return None

    # Average over season and agg to get (variable, year)
    dims_to_avg = [d for d in era5_array.dims if d not in ["variable", "year"]]
    by_time = era5_array.mean(dim=dims_to_avg)

    # Convert to DataFrame for plotting
    df = by_time.to_dataframe(name="weight").reset_index()

    # Create heatmap
    chart = (
        alt.Chart(df)
        .mark_rect()
        .encode(
            x=alt.X("year:N", title="Year", sort=None),
            y=alt.Y("variable:N", title="Variable", sort="-color"),
            color=alt.Color(
                "weight:Q",
                scale=alt.Scale(scheme="redblue", domainMid=0),
                title="Weight",
            ),
            tooltip=[
                alt.Tooltip("variable:N", title="Variable"),
                alt.Tooltip("year:N", title="Year"),
                alt.Tooltip("weight:Q", format=".4f", title="Avg Weight"),
            ],
        )
        .properties(
            height=400,
            title="ERA5 Feature Weights by Time (averaged over seasons)",
        )
    )

    return chart


def plot_era5_summary(era5_array: xr.DataArray) -> tuple[alt.Chart, ...]:
    """Create bar charts summarizing ERA5 weights by variable and time/season.

    Args:
        era5_array: DataArray with dimensions (variable, time) or (variable, season, year, agg) containing feature weights.

    Returns:
        Tuple of Altair charts:
        - For yearly data: (by_variable, by_time)
        - For seasonal/shoulder data: (by_variable, by_season, by_year)

    """
    # Determine which dimensions to average over
    dims_to_avg_for_var = [d for d in era5_array.dims if d != "variable"]

    # Check if this is seasonal/shoulder data
    has_season = "season" in era5_array.dims

    # Aggregate by variable (average over all other dimensions)
    by_variable = era5_array.mean(dim=dims_to_avg_for_var).to_pandas().abs()

    if has_season:
        # For seasonal/shoulder: aggregate by season and year
        dims_to_avg_for_season = [d for d in era5_array.dims if d != "season"]
        by_season = era5_array.mean(dim=dims_to_avg_for_season).to_pandas().abs()

        dims_to_avg_for_year = [d for d in era5_array.dims if d != "year"]
        by_year = era5_array.mean(dim=dims_to_avg_for_year).to_pandas().abs()

        # Create DataFrames
        df_variable = pd.DataFrame(
            {
                "dimension": by_variable.index.astype(str),
                "mean_abs_weight": by_variable.values,
            }
        )
        df_season = pd.DataFrame(
            {
                "dimension": by_season.index.astype(str),
                "mean_abs_weight": by_season.values,
            }
        )
        df_year = pd.DataFrame({"dimension": by_year.index.astype(str), "mean_abs_weight": by_year.values})

        # Sort by weight
        df_variable = df_variable.sort_values("mean_abs_weight", ascending=True)
        df_season = df_season.sort_values("mean_abs_weight", ascending=True)
        df_year = df_year.sort_values("mean_abs_weight", ascending=True)

        chart_variable = (
            alt.Chart(df_variable)
            .mark_bar()
            .encode(
                y=alt.Y(
                    "dimension:N",
                    title="Variable",
                    sort="-x",
                    axis=alt.Axis(labelLimit=300),
                ),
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

        chart_season = (
            alt.Chart(df_season)
            .mark_bar()
            .encode(
                y=alt.Y(
                    "dimension:N",
                    title="Season",
                    sort="-x",
                    axis=alt.Axis(labelLimit=200),
                ),
                x=alt.X("mean_abs_weight:Q", title="Mean Absolute Weight"),
                color=alt.Color(
                    "mean_abs_weight:Q",
                    scale=alt.Scale(scheme="teals"),
                    legend=None,
                ),
                tooltip=[
                    alt.Tooltip("dimension:N", title="Season"),
                    alt.Tooltip("mean_abs_weight:Q", format=".4f", title="Mean Abs Weight"),
                ],
            )
            .properties(width=400, height=300, title="By Season")
        )

        chart_year = (
            alt.Chart(df_year)
            .mark_bar()
            .encode(
                y=alt.Y(
                    "dimension:O",
                    title="Year",
                    sort="-x",
                    axis=alt.Axis(labelLimit=200),
                ),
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
            .properties(width=400, height=300, title="By Time")
        )

        return chart_variable, chart_season, chart_year
    else:
        # For yearly: aggregate by time
        dims_to_avg_for_time = [d for d in era5_array.dims if d != "time"]
        by_time = era5_array.mean(dim=dims_to_avg_for_time).to_pandas().abs()

        # Create DataFrames, handling potential MultiIndex
        df_variable = pd.DataFrame(
            {
                "dimension": by_variable.index.astype(str),
                "mean_abs_weight": by_variable.values,
            }
        )
        df_time = pd.DataFrame({"dimension": by_time.index.astype(str), "mean_abs_weight": by_time.values})

        # Sort by weight
        df_variable = df_variable.sort_values("mean_abs_weight", ascending=True)
        df_time = df_time.sort_values("mean_abs_weight", ascending=True)

        # Create charts with different colors
        chart_variable = (
            alt.Chart(df_variable)
            .mark_bar()
            .encode(
                y=alt.Y(
                    "dimension:N",
                    title="Variable",
                    sort="-x",
                    axis=alt.Axis(labelLimit=300),
                ),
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
                y=alt.Y(
                    "dimension:N",
                    title="Time",
                    sort="-x",
                    axis=alt.Axis(labelLimit=200),
                ),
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


def plot_arcticdem_heatmap(arcticdem_array: xr.DataArray) -> alt.Chart:
    """Create a heatmap showing ArcticDEM feature weights across variables and aggregations.

    Args:
        arcticdem_array: DataArray with dimensions (variable, agg) containing feature weights.

    Returns:
        Altair chart showing the heatmap.

    """
    # Convert to DataFrame for plotting
    df = arcticdem_array.to_dataframe(name="weight").reset_index()

    # Create heatmap
    chart = (
        alt.Chart(df)
        .mark_rect()
        .encode(
            x=alt.X("agg:N", title="Aggregation", sort=None),
            y=alt.Y("variable:N", title="Variable", sort="-color"),
            color=alt.Color(
                "weight:Q",
                scale=alt.Scale(scheme="redblue", domainMid=0),
                title="Weight",
            ),
            tooltip=[
                alt.Tooltip("variable:N", title="Variable"),
                alt.Tooltip("agg:N", title="Aggregation"),
                alt.Tooltip("weight:Q", format=".4f", title="Weight"),
            ],
        )
        .properties(
            width=400,
            height=300,
            title="ArcticDEM Feature Weights Heatmap",
        )
    )

    return chart


def plot_arcticdem_summary(
    arcticdem_array: xr.DataArray,
) -> tuple[alt.Chart, alt.Chart]:
    """Create bar charts summarizing ArcticDEM weights by variable and aggregation.

    Args:
        arcticdem_array: DataArray with dimensions (variable, agg) containing feature weights.

    Returns:
        Tuple of two Altair charts (by_variable, by_agg).

    """
    # Aggregate by different dimensions
    by_variable = arcticdem_array.mean(dim="agg").to_pandas().abs()
    by_agg = arcticdem_array.mean(dim="variable").to_pandas().abs()

    # Create DataFrames, handling potential MultiIndex
    df_variable = pd.DataFrame(
        {
            "dimension": by_variable.index.astype(str),
            "mean_abs_weight": by_variable.values,
        }
    )
    df_agg = pd.DataFrame({"dimension": by_agg.index.astype(str), "mean_abs_weight": by_agg.values})

    # Sort by weight
    df_variable = df_variable.sort_values("mean_abs_weight", ascending=True)
    df_agg = df_agg.sort_values("mean_abs_weight", ascending=True)

    # Create charts with different colors
    chart_variable = (
        alt.Chart(df_variable)
        .mark_bar()
        .encode(
            y=alt.Y(
                "dimension:N",
                title="Variable",
                sort="-x",
                axis=alt.Axis(labelLimit=300),
            ),
            x=alt.X("mean_abs_weight:Q", title="Mean Absolute Weight"),
            color=alt.Color(
                "mean_abs_weight:Q",
                scale=alt.Scale(scheme="browns"),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("dimension:N", title="Variable"),
                alt.Tooltip("mean_abs_weight:Q", format=".4f", title="Mean Abs Weight"),
            ],
        )
        .properties(width=400, height=300, title="By Variable")
    )

    chart_agg = (
        alt.Chart(df_agg)
        .mark_bar()
        .encode(
            y=alt.Y(
                "dimension:N",
                title="Aggregation",
                sort="-x",
                axis=alt.Axis(labelLimit=200),
            ),
            x=alt.X("mean_abs_weight:Q", title="Mean Absolute Weight"),
            color=alt.Color(
                "mean_abs_weight:Q",
                scale=alt.Scale(scheme="reds"),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("dimension:N", title="Aggregation"),
                alt.Tooltip("mean_abs_weight:Q", format=".4f", title="Mean Abs Weight"),
            ],
        )
        .properties(width=400, height=300, title="By Aggregation")
    )

    return chart_variable, chart_agg


def plot_box_assignments(model_state: xr.Dataset) -> alt.Chart:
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


def plot_box_assignment_bars(model_state: xr.Dataset, altair_colors: list[str]) -> alt.Chart:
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
            x=alt.X(
                "class:N",
                title="Class Label",
                sort=class_order,
                axis=alt.Axis(labelAngle=-45),
            ),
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


def plot_common_features(common_array: xr.DataArray) -> alt.Chart:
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


# XGBoost-specific visualizations
def plot_xgboost_feature_importance(
    model_state: xr.Dataset, importance_type: str = "gain", top_n: int = 20
) -> alt.Chart:
    """Plot XGBoost feature importance for a specific importance type.

    Args:
        model_state: The xarray Dataset containing the XGBoost model state.
        importance_type: Type of importance ('weight', 'gain', 'cover', 'total_gain', 'total_cover').
        top_n: Number of top features to display.

    Returns:
        Altair chart showing the top features by importance.

    """
    # Get the importance array
    importance_key = f"feature_importance_{importance_type}"
    if importance_key not in model_state:
        raise ValueError(f"Importance type '{importance_type}' not found in model state")

    importance = model_state[importance_key].to_pandas()

    # Sort and take top N
    top_features = importance.nlargest(top_n).sort_values(ascending=True)

    # Create DataFrame for plotting
    plot_data = pd.DataFrame({"feature": top_features.index, "importance": top_features.to_numpy()})

    # Create bar chart
    chart = (
        alt.Chart(plot_data)
        .mark_bar()
        .encode(
            y=alt.Y("feature:N", title="Feature", sort="-x", axis=alt.Axis(labelLimit=300)),
            x=alt.X(
                "importance:Q",
                title=f"{importance_type.replace('_', ' ').title()} Importance",
            ),
            color=alt.value("steelblue"),
            tooltip=[
                alt.Tooltip("feature:N", title="Feature"),
                alt.Tooltip("importance:Q", format=".4f", title="Importance"),
            ],
        )
        .properties(
            width=600,
            height=400,
            title=f"Top {top_n} Features by {importance_type.replace('_', ' ').title()} Importance (XGBoost)",
        )
    )

    return chart


def plot_xgboost_importance_comparison(model_state: xr.Dataset, top_n: int = 15) -> alt.Chart:
    """Compare different importance types for XGBoost side-by-side.

    Args:
        model_state: The xarray Dataset containing the XGBoost model state.
        top_n: Number of top features to display.

    Returns:
        Altair chart comparing importance types.

    """
    # Collect all importance types
    importance_types = ["weight", "gain", "cover"]
    all_data = []

    for imp_type in importance_types:
        importance_key = f"feature_importance_{imp_type}"
        if importance_key in model_state:
            importance = model_state[importance_key].to_pandas()
            # Get top features by this importance type
            top_features = importance.nlargest(top_n)
            for feature, value in top_features.items():
                all_data.append(
                    {
                        "feature": feature,
                        "importance": value,
                        "type": imp_type.replace("_", " ").title(),
                    }
                )

    df = pd.DataFrame(all_data)

    # Create faceted bar chart
    chart = (
        alt.Chart(df)
        .mark_bar()
        .encode(
            y=alt.Y("feature:N", title="Feature", sort="-x", axis=alt.Axis(labelLimit=200)),
            x=alt.X("importance:Q", title="Importance Value"),
            color=alt.Color("type:N", title="Importance Type", scale=alt.Scale(scheme="category10")),
            tooltip=[
                alt.Tooltip("feature:N", title="Feature"),
                alt.Tooltip("type:N", title="Type"),
                alt.Tooltip("importance:Q", format=".4f", title="Importance"),
            ],
        )
        .properties(width=250, height=300)
        .facet(facet=alt.Facet("type:N", title="Importance Type"), columns=3)
    )

    return chart


# Random Forest-specific visualizations
def plot_rf_feature_importance(model_state: xr.Dataset, top_n: int = 20) -> alt.Chart:
    """Plot Random Forest feature importance (Gini importance).

    Args:
        model_state: The xarray Dataset containing the Random Forest model state.
        top_n: Number of top features to display.

    Returns:
        Altair chart showing the top features by importance.

    """
    importance = model_state["feature_importance"].to_pandas()

    # Sort and take top N
    top_features = importance.nlargest(top_n).sort_values(ascending=True)

    # Create DataFrame for plotting
    plot_data = pd.DataFrame({"feature": top_features.index, "importance": top_features.to_numpy()})

    # Create bar chart
    chart = (
        alt.Chart(plot_data)
        .mark_bar()
        .encode(
            y=alt.Y("feature:N", title="Feature", sort="-x", axis=alt.Axis(labelLimit=300)),
            x=alt.X("importance:Q", title="Gini Importance"),
            color=alt.value("forestgreen"),
            tooltip=[
                alt.Tooltip("feature:N", title="Feature"),
                alt.Tooltip("importance:Q", format=".4f", title="Importance"),
            ],
        )
        .properties(
            width=600,
            height=400,
            title=f"Top {top_n} Features by Gini Importance (Random Forest)",
        )
    )

    return chart


def plot_rf_tree_statistics(
    model_state: xr.Dataset,
) -> tuple[alt.Chart, alt.Chart, alt.Chart]:
    """Plot Random Forest tree statistics.

    Args:
        model_state: The xarray Dataset containing the Random Forest model state.

    Returns:
        Tuple of three Altair charts (depth histogram, leaves histogram, nodes histogram).

    """
    # Extract tree statistics
    depths = model_state["tree_depths"].to_pandas()
    n_leaves = model_state["tree_n_leaves"].to_pandas()
    n_nodes = model_state["tree_n_nodes"].to_pandas()

    # Create DataFrames
    df_depths = pd.DataFrame({"value": depths.to_numpy()})
    df_leaves = pd.DataFrame({"value": n_leaves.to_numpy()})
    df_nodes = pd.DataFrame({"value": n_nodes.to_numpy()})

    # Histogram for tree depths
    chart_depths = (
        alt.Chart(df_depths)
        .mark_bar()
        .encode(
            x=alt.X("value:Q", bin=alt.Bin(maxbins=20), title="Tree Depth"),
            y=alt.Y("count()", title="Number of Trees"),
            color=alt.value("steelblue"),
            tooltip=[
                alt.Tooltip("count()", title="Count"),
                alt.Tooltip("value:Q", bin=True, title="Depth Range"),
            ],
        )
        .properties(width=300, height=200, title="Distribution of Tree Depths")
    )

    # Histogram for number of leaves
    chart_leaves = (
        alt.Chart(df_leaves)
        .mark_bar()
        .encode(
            x=alt.X("value:Q", bin=alt.Bin(maxbins=20), title="Number of Leaves"),
            y=alt.Y("count()", title="Number of Trees"),
            color=alt.value("forestgreen"),
            tooltip=[
                alt.Tooltip("count()", title="Count"),
                alt.Tooltip("value:Q", bin=True, title="Leaves Range"),
            ],
        )
        .properties(width=300, height=200, title="Distribution of Leaf Counts")
    )

    # Histogram for number of nodes
    chart_nodes = (
        alt.Chart(df_nodes)
        .mark_bar()
        .encode(
            x=alt.X("value:Q", bin=alt.Bin(maxbins=20), title="Number of Nodes"),
            y=alt.Y("count()", title="Number of Trees"),
            color=alt.value("darkorange"),
            tooltip=[
                alt.Tooltip("count()", title="Count"),
                alt.Tooltip("value:Q", bin=True, title="Nodes Range"),
            ],
        )
        .properties(width=300, height=200, title="Distribution of Node Counts")
    )

    return chart_depths, chart_leaves, chart_nodes
