"""Hyperparameter analysis plotting functions for RandomizedSearchCV results."""

from pathlib import Path

import altair as alt
import antimeridian
import geopandas as gpd
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st
from shapely.geometry import shape

from entropice.dashboard.utils.colors import get_cmap, get_palette
from entropice.ml.dataset import DatasetEnsemble


def render_performance_summary(results: pd.DataFrame, refit_metric: str):
    """Render summary statistics of model performance.

    Args:
        results: DataFrame with CV results.
        refit_metric: The metric used for refit (e.g., 'f1', 'f1_weighted').

    """
    # Get all test score columns
    score_cols = [col for col in results.columns if col.startswith("mean_test_")]

    if not score_cols:
        st.warning("No test score columns found in results.")
        return

    # Calculate statistics for each metric
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Best Scores")
        best_scores = []
        for col in score_cols:
            metric_name = col.replace("mean_test_", "").replace("_", " ").title()
            best_score = results[col].max()
            best_scores.append({"Metric": metric_name, "Best Score": f"{best_score:.4f}"})

        st.dataframe(pd.DataFrame(best_scores), hide_index=True, width="stretch")

    with col2:
        st.markdown("#### Score Statistics")
        score_stats = []
        for col in score_cols:
            metric_name = col.replace("mean_test_", "").replace("_", " ").title()
            mean_score = results[col].mean()
            std_score = results[col].std()
            score_stats.append(
                {
                    "Metric": metric_name,
                    "Mean ± Std": f"{mean_score:.4f} ± {std_score:.4f}",
                }
            )

        st.dataframe(pd.DataFrame(score_stats), hide_index=True, width="stretch")

    # Show best parameter combination in a cleaner format (similar to old dashboard)
    st.markdown("#### 🏆 Best Parameter Combination")
    refit_col = f"mean_test_{refit_metric}"

    # Check if refit metric exists in results
    if refit_col not in results.columns:
        available_metrics = [col.replace("mean_test_", "") for col in score_cols]
        st.warning(f"Refit metric '{refit_metric}' not found in results. Available metrics: {available_metrics}")
        # Use the first available metric as fallback
        refit_col = score_cols[0]
        refit_metric = refit_col.replace("mean_test_", "")
        st.info(f"Using '{refit_metric}' as fallback metric.")

    best_idx = results[refit_col].idxmax()
    best_row = results.loc[best_idx]

    # Extract parameter columns
    param_cols = [col for col in results.columns if col.startswith("param_") and col != "params"]

    if param_cols:
        best_params = {col.replace("param_", ""): best_row[col] for col in param_cols}

        # Display in a container with metrics (similar to old dashboard style)
        with st.container(border=True):
            st.caption(f"Parameters of the best model (selected by {refit_metric.replace('_', ' ').title()} score)")

            # Display parameters as metrics
            n_params = len(best_params)
            cols = st.columns(n_params)

            for idx, (param_name, param_value) in enumerate(best_params.items()):
                with cols[idx]:
                    # Format value based on type and magnitude
                    if isinstance(param_value, (int, np.integer)):
                        formatted_value = f"{param_value:.0f}"
                    elif isinstance(param_value, (float, np.floating)):
                        # Use scientific notation for very small numbers
                        if abs(param_value) < 0.01:
                            formatted_value = f"{param_value:.2e}"
                        else:
                            formatted_value = f"{param_value:.4f}"
                    else:
                        formatted_value = str(param_value)

                    st.metric(param_name, formatted_value)

            # Show all metrics for the best model
            st.divider()
            st.caption("Performance across all metrics")

            # Get all metrics from score_cols
            all_metrics = [col.replace("mean_test_", "") for col in score_cols]
            metric_cols = st.columns(len(all_metrics))

            for idx, metric in enumerate(all_metrics):
                with metric_cols[idx]:
                    best_score = results.loc[best_idx, f"mean_test_{metric}"]
                    best_std = results.loc[best_idx, f"std_test_{metric}"]
                    st.metric(
                        metric.replace("_", " ").title(),
                        f"{best_score:.4f}",
                        delta=f"±{best_std:.4f}",
                        help="Mean ± std across cross-validation folds",
                    )


def render_parameter_distributions(results: pd.DataFrame, settings: dict | None = None):
    """Render histograms of parameter distributions explored.

    Args:
        results: DataFrame with CV results.
        settings: Optional settings dictionary containing param_grid configuration.

    """
    # Get parameter columns
    param_cols = [col for col in results.columns if col.startswith("param_") and col != "params"]

    if not param_cols:
        st.warning("No parameter columns found in results.")
        return

    # Extract scale information from settings if available
    param_scales = {}
    if settings and "param_grid" in settings:
        param_grid = settings["param_grid"]
        for param_name, param_config in param_grid.items():
            if isinstance(param_config, dict) and "distribution" in param_config:
                # loguniform distribution indicates log scale
                if param_config["distribution"] == "loguniform":
                    param_scales[param_name] = "log"
                else:
                    param_scales[param_name] = "linear"
            else:
                param_scales[param_name] = "linear"

    # Get colormap from colors module
    cmap = get_cmap("parameter_distribution")
    bar_color = mcolors.rgb2hex(cmap(0.5))

    # Create histograms for each parameter
    n_params = len(param_cols)
    n_cols = min(3, n_params)
    n_rows = (n_params + n_cols - 1) // n_cols

    for row in range(n_rows):
        cols = st.columns(n_cols)
        for col_idx in range(n_cols):
            param_idx = row * n_cols + col_idx
            if param_idx >= n_params:
                break

            param_col = param_cols[param_idx]
            param_name = param_col.replace("param_", "")

            with cols[col_idx]:
                # Check if parameter is numeric or categorical
                param_values = results[param_col].dropna()

                if pd.api.types.is_numeric_dtype(param_values):
                    # Check if we have enough unique values for a histogram
                    n_unique = param_values.nunique()

                    if n_unique == 1:
                        # Only one unique value - show as text
                        value = param_values.iloc[0]
                        formatted = f"{value:.2e}" if value < 0.01 else f"{value:.4f}"
                        st.metric(param_name, formatted)
                        st.caption(f"All {len(param_values)} samples have the same value")
                        continue

                    # Numeric parameter - use histogram
                    df_plot = pd.DataFrame({param_name: param_values.to_numpy()})

                    # Use log scale if the range spans multiple orders of magnitude OR values are very small
                    max_val = param_values.max()

                    # Determine number of bins based on unique values
                    n_bins = min(20, max(5, n_unique))

                    # Determine x-axis scale from config or infer from data
                    use_log_scale = param_scales.get(param_name, "linear") == "log"
                    if not use_log_scale:
                        # Fall back to automatic detection if not in config
                        value_range = max_val / (param_values.min() + 1e-10)
                        use_log_scale = value_range > 100 or max_val < 0.01

                    # For very small values or large ranges, use a simple bar chart instead of histogram
                    if n_unique <= 10:
                        # Few unique values - use bar chart
                        value_counts = param_values.value_counts().reset_index()
                        value_counts.columns = [param_name, "count"]
                        value_counts = value_counts.sort_values(param_name)

                        x_scale = alt.Scale(type="log") if use_log_scale else alt.Scale()
                        title_suffix = " (log scale)" if use_log_scale else ""

                        # Format x-axis values
                        if max_val < 0.01:
                            formatted_col = f"{param_name}_formatted"
                            value_counts[formatted_col] = value_counts[param_name].apply(lambda x: f"{x:.2e}")
                            chart = (
                                alt.Chart(value_counts)
                                .mark_bar(color=bar_color)
                                .encode(
                                    alt.X(
                                        f"{formatted_col}:N",
                                        title=param_name,
                                        sort=None,
                                    ),
                                    alt.Y("count:Q", title="Count"),
                                    tooltip=[
                                        alt.Tooltip(param_name, format=".2e"),
                                        alt.Tooltip("count", title="Count"),
                                    ],
                                )
                                .properties(height=250, title=f"{param_name}{title_suffix}")
                            )
                        else:
                            chart = (
                                alt.Chart(value_counts)
                                .mark_bar(color=bar_color)
                                .encode(
                                    alt.X(
                                        f"{param_name}:Q",
                                        title=param_name,
                                        scale=x_scale,
                                    ),
                                    alt.Y("count:Q", title="Count"),
                                    tooltip=[
                                        alt.Tooltip(param_name, format=".3f"),
                                        alt.Tooltip("count", title="Count"),
                                    ],
                                )
                                .properties(height=250, title=f"{param_name}{title_suffix}")
                            )
                    else:
                        # Many unique values - use binned histogram
                        title_suffix = " (log scale)" if use_log_scale else ""

                        if use_log_scale:
                            # For log scale parameters, create bins in log space then transform back
                            # This gives better distribution visualization
                            log_values = np.log10(param_values.to_numpy())
                            log_bins = np.linspace(log_values.min(), log_values.max(), n_bins + 1)
                            bins_linear = 10**log_bins

                            # Manually bin the data
                            binned = pd.cut(param_values, bins=bins_linear)
                            bin_counts = binned.value_counts().sort_index()

                            # Create dataframe for plotting
                            bin_data = []
                            for interval, count in bin_counts.items():
                                bin_mid = (interval.left + interval.right) / 2
                                bin_data.append(
                                    {
                                        param_name: bin_mid,
                                        "count": count,
                                        "bin_label": f"{interval.left:.2e} - {interval.right:.2e}",
                                    }
                                )

                            df_binned = pd.DataFrame(bin_data)

                            chart = (
                                alt.Chart(df_binned)
                                .mark_bar(color=bar_color)
                                .encode(
                                    alt.X(
                                        f"{param_name}:Q",
                                        title=param_name,
                                        scale=alt.Scale(type="log"),
                                        axis=alt.Axis(format=".2e"),
                                    ),
                                    alt.Y("count:Q", title="Count"),
                                    tooltip=[
                                        alt.Tooltip("bin_label:N", title="Range"),
                                        alt.Tooltip("count:Q", title="Count"),
                                    ],
                                )
                                .properties(height=250, title=f"{param_name}{title_suffix}")
                            )
                        else:
                            # Linear scale - use standard binning
                            format_str = ".2e" if max_val < 0.01 else ".3f"
                            chart = (
                                alt.Chart(df_plot)
                                .mark_bar(color=bar_color)
                                .encode(
                                    alt.X(
                                        f"{param_name}:Q",
                                        bin=alt.Bin(maxbins=n_bins),
                                        title=param_name,
                                    ),
                                    alt.Y("count()", title="Count"),
                                    tooltip=[
                                        alt.Tooltip(
                                            f"{param_name}:Q",
                                            format=format_str,
                                            bin=True,
                                        ),
                                        "count()",
                                    ],
                                )
                                .properties(height=250, title=param_name)
                            )

                    st.altair_chart(chart, width="stretch")

                else:
                    # Categorical parameter - use bar chart
                    value_counts = param_values.value_counts().reset_index()
                    value_counts.columns = [param_name, "count"]

                    chart = (
                        alt.Chart(value_counts)
                        .mark_bar(color=bar_color)
                        .encode(
                            alt.X(param_name, title=param_name, sort="-y"),
                            alt.Y("count", title="Count"),
                            tooltip=[param_name, "count"],
                        )
                        .properties(height=250, title=param_name)
                    )

                    st.altair_chart(chart, width="stretch")


def render_score_vs_parameter(results: pd.DataFrame, metric: str):
    """Render scatter plots of score vs each parameter.

    Args:
        results: DataFrame with CV results.
        metric: The metric to plot (e.g., 'f1', 'accuracy').

    """
    st.subheader(f"🎯 {metric.replace('_', ' ').title()} vs Parameters")

    score_col = f"mean_test_{metric}"
    if score_col not in results.columns:
        st.warning(f"Metric {metric} not found in results.")
        return

    # Get parameter columns
    param_cols = [col for col in results.columns if col.startswith("param_") and col != "params"]

    if not param_cols:
        st.warning("No parameter columns found in results.")
        return

    # Create scatter plots for each parameter
    n_params = len(param_cols)
    n_cols = min(2, n_params)
    n_rows = (n_params + n_cols - 1) // n_cols

    for row in range(n_rows):
        cols = st.columns(n_cols)
        for col_idx in range(n_cols):
            param_idx = row * n_cols + col_idx
            if param_idx >= n_params:
                break

            param_col = param_cols[param_idx]
            param_name = param_col.replace("param_", "")

            with cols[col_idx]:
                param_values = results[param_col].dropna()

                if pd.api.types.is_numeric_dtype(param_values):
                    # Numeric parameter - scatter plot
                    df_plot = pd.DataFrame({param_name: results[param_col], metric: results[score_col]})

                    # Use log scale if needed
                    value_range = param_values.max() / (param_values.min() + 1e-10)
                    use_log = value_range > 100

                    if use_log:
                        chart = (
                            alt.Chart(df_plot)
                            .mark_circle(size=60, opacity=0.6)
                            .encode(
                                alt.X(
                                    param_name,
                                    scale=alt.Scale(type="log"),
                                    title=param_name,
                                ),
                                alt.Y(metric, title=metric.replace("_", " ").title()),
                                alt.Color(
                                    metric,
                                    scale=alt.Scale(range=get_palette(metric, n_colors=256)),
                                    legend=None,
                                ),
                                tooltip=[
                                    alt.Tooltip(param_name, format=".2e"),
                                    alt.Tooltip(metric, format=".4f"),
                                ],
                            )
                            .properties(
                                height=300,
                                title=f"{metric} vs {param_name} (log scale)",
                            )
                        )
                    else:
                        chart = (
                            alt.Chart(df_plot)
                            .mark_circle(size=60, opacity=0.6)
                            .encode(
                                alt.X(param_name, title=param_name),
                                alt.Y(metric, title=metric.replace("_", " ").title()),
                                alt.Color(
                                    metric,
                                    scale=alt.Scale(range=get_palette(metric, n_colors=256)),
                                    legend=None,
                                ),
                                tooltip=[
                                    alt.Tooltip(param_name, format=".3f"),
                                    alt.Tooltip(metric, format=".4f"),
                                ],
                            )
                            .properties(height=300, title=f"{metric} vs {param_name}")
                        )

                    st.altair_chart(chart, width="stretch")

                else:
                    # Categorical parameter - box plot
                    df_plot = pd.DataFrame({param_name: results[param_col], metric: results[score_col]})

                    chart = (
                        alt.Chart(df_plot)
                        .mark_boxplot()
                        .encode(
                            alt.X(param_name, title=param_name),
                            alt.Y(metric, title=metric.replace("_", " ").title()),
                            tooltip=[param_name, alt.Tooltip(metric, format=".4f")],
                        )
                        .properties(height=300, title=f"{metric} vs {param_name}")
                    )

                    st.altair_chart(chart, width="stretch")


def render_parameter_correlation(results: pd.DataFrame, metric: str):
    """Render correlation bar chart between parameters and score.

    Args:
        results: DataFrame with CV results.
        metric: The metric to analyze (e.g., 'f1', 'accuracy').

    """
    score_col = f"mean_test_{metric}"
    if score_col not in results.columns:
        st.warning(f"Metric {metric} not found in results.")
        return

    # Get numeric parameter columns
    param_cols = [col for col in results.columns if col.startswith("param_") and col != "params"]
    numeric_params = [col for col in param_cols if pd.api.types.is_numeric_dtype(results[col])]

    if not numeric_params:
        st.warning("No numeric parameters found for correlation analysis.")
        return

    # Calculate correlations
    correlations = []
    for param_col in numeric_params:
        param_name = param_col.replace("param_", "")
        corr = results[[param_col, score_col]].corr().iloc[0, 1]
        correlations.append({"Parameter": param_name, "Correlation": corr})

    corr_df = pd.DataFrame(correlations).sort_values("Correlation", ascending=False)

    # Get colormap from colors module (use diverging colormap for correlation)
    hex_colors = get_palette("correlation", n_colors=256)

    # Create bar chart
    chart = (
        alt.Chart(corr_df)
        .mark_bar()
        .encode(
            alt.X("Correlation", title="Correlation with Score"),
            alt.Y("Parameter", sort="-x", title="Parameter"),
            alt.Color(
                "Correlation",
                scale=alt.Scale(range=hex_colors, domain=[-1, 1]),
                legend=None,
            ),
            tooltip=["Parameter", alt.Tooltip("Correlation", format=".3f")],
        )
        .properties(height=max(200, len(correlations) * 30))
    )

    st.altair_chart(chart, width="stretch")


def render_binned_parameter_space(results: pd.DataFrame, metric: str):
    """Render binned parameter space plots similar to old dashboard.

    This creates plots where parameters are binned and plotted against each other,
    showing the metric value as color. Handles different hyperparameters dynamically.

    Args:
        results: DataFrame with CV results.
        metric: The metric to visualize (e.g., 'f1', 'accuracy').

    """
    score_col = f"mean_test_{metric}"
    if score_col not in results.columns:
        st.warning(f"Metric {metric} not found in results.")
        return

    # Get numeric parameter columns
    param_cols = [col for col in results.columns if col.startswith("param_") and col != "params"]
    numeric_params = [col for col in param_cols if pd.api.types.is_numeric_dtype(results[col])]

    if len(numeric_params) < 2:
        st.info("Need at least 2 numeric parameters for binned parameter space analysis.")
        return

    # Prepare binned data and gather parameter info
    results_binned = results.copy()
    bin_info = {}

    for param_col in numeric_params:
        param_name = param_col.replace("param_", "")
        param_values = results[param_col].dropna()

        if len(param_values) == 0:
            continue

        # Determine if we should use log bins
        min_val = param_values.min()
        max_val = param_values.max()

        if min_val > 0:
            value_range = max_val / min_val
            use_log = value_range > 100 or max_val < 0.01
        else:
            use_log = False

        if use_log and min_val > 0:
            # Logarithmic binning for parameters spanning many orders of magnitude
            log_min = np.log10(min_val)
            log_max = np.log10(max_val)
            n_bins = min(10, max(3, int(log_max - log_min) + 1))
            bins = np.logspace(log_min, log_max, num=n_bins)
        else:
            # Linear binning
            n_bins = min(10, max(3, int(np.sqrt(len(param_values)))))
            bins = np.linspace(min_val, max_val, num=n_bins)

        results_binned[f"{param_name}_binned"] = pd.cut(results[param_col], bins=bins)
        bin_info[param_name] = {
            "use_log": use_log,
            "bins": bins,
            "min": min_val,
            "max": max_val,
            "n_unique": param_values.nunique(),
        }

    # Get colormap from colors module
    hex_colors = get_palette(metric, n_colors=256)

    # Get parameter names sorted by scale type (log parameters first, then linear)
    param_names = [col.replace("param_", "") for col in numeric_params]
    param_names_sorted = sorted(param_names, key=lambda p: (not bin_info[p]["use_log"], p))

    st.caption(f"Parameter space exploration showing {metric.replace('_', ' ').title()} values")

    # Create all pairwise combinations systematically
    if len(param_names) == 2:
        # Simple case: just one pair
        x_param, y_param = param_names_sorted
        _render_2d_param_plot(
            results_binned,
            x_param,
            y_param,
            score_col,
            bin_info,
            hex_colors,
            metric,
            height=500,
        )
    else:
        # Multiple parameters: create structured plots
        st.markdown(f"**Exploring {len(param_names)} parameters:** {', '.join(param_names_sorted)}")

        # Strategy: Show all combinations (including duplicates with swapped axes)
        # Group by first parameter to create organized sections

        for i, x_param in enumerate(param_names_sorted):
            # Get all other parameters to pair with this one
            other_params = [p for p in param_names_sorted if p != x_param]

            if not other_params:
                continue

            # Create expander for each primary parameter
            with st.expander(f"📊 {x_param} vs other parameters", expanded=(i == 0)):
                # Create plots in rows of 2
                n_others = len(other_params)
                for row_idx in range(0, n_others, 2):
                    cols = st.columns(2)

                    for col_idx in range(2):
                        other_idx = row_idx + col_idx
                        if other_idx >= n_others:
                            break

                        y_param = other_params[other_idx]

                        with cols[col_idx]:
                            _render_2d_param_plot(
                                results_binned,
                                x_param,
                                y_param,
                                score_col,
                                bin_info,
                                hex_colors,
                                metric,
                                height=350,
                            )


def _render_2d_param_plot(
    results_binned: pd.DataFrame,
    x_param: str,
    y_param: str,
    score_col: str,
    bin_info: dict,
    hex_colors: list,
    metric: str,
    height: int = 400,
):
    """Render a 2D parameter space plot.

    Args:
        results_binned: DataFrame with binned results.
        x_param: Name of x-axis parameter.
        y_param: Name of y-axis parameter.
        score_col: Column name for the score.
        bin_info: Dictionary with binning information for each parameter.
        hex_colors: List of hex colors for the colormap.
        metric: Name of the metric being visualized.
        height: Height of the plot in pixels.

    """
    plot_data = results_binned[[f"param_{x_param}", f"param_{y_param}", score_col]].dropna()

    if len(plot_data) == 0:
        st.warning(f"No data available for {x_param} vs {y_param}")
        return

    x_scale = alt.Scale(type="log") if bin_info[x_param]["use_log"] else alt.Scale()
    y_scale = alt.Scale(type="log") if bin_info[y_param]["use_log"] else alt.Scale()

    # Determine marker size based on number of points
    n_points = len(plot_data)
    marker_size = 100 if n_points < 50 else 60 if n_points < 200 else 40

    chart = (
        alt.Chart(plot_data)
        .mark_circle(size=marker_size, opacity=0.7)
        .encode(
            x=alt.X(
                f"param_{x_param}:Q",
                title=f"{x_param} {'(log scale)' if bin_info[x_param]['use_log'] else ''}",
                scale=x_scale,
            ),
            y=alt.Y(
                f"param_{y_param}:Q",
                title=f"{y_param} {'(log scale)' if bin_info[y_param]['use_log'] else ''}",
                scale=y_scale,
            ),
            color=alt.Color(
                f"{score_col}:Q",
                scale=alt.Scale(range=hex_colors),
                title=metric.replace("_", " ").title(),
            ),
            tooltip=[
                alt.Tooltip(
                    f"param_{x_param}:Q",
                    title=x_param,
                    format=".2e" if bin_info[x_param]["use_log"] else ".3f",
                ),
                alt.Tooltip(
                    f"param_{y_param}:Q",
                    title=y_param,
                    format=".2e" if bin_info[y_param]["use_log"] else ".3f",
                ),
                alt.Tooltip(f"{score_col}:Q", title=metric, format=".4f"),
            ],
        )
        .properties(
            height=height,
            title=f"{x_param} vs {y_param}",
        )
        .interactive()
    )

    st.altair_chart(chart, width="stretch")


def render_score_evolution(results: pd.DataFrame, metric: str):
    """Render evolution of scores during search.

    Args:
        results: DataFrame with CV results.
        metric: The metric to plot (e.g., 'f1', 'accuracy').

    """
    st.subheader(f"📉 {metric.replace('_', ' ').title()} Evolution")

    score_col = f"mean_test_{metric}"
    if score_col not in results.columns:
        st.warning(f"Metric {metric} not found in results.")
        return

    # Create a copy with iteration number
    df_plot = results[[score_col]].copy()
    df_plot["Iteration"] = range(len(df_plot))
    df_plot["Best So Far"] = df_plot[score_col].cummax()
    df_plot = df_plot.rename(columns={score_col: "Score"})

    # Reshape for Altair
    df_long = df_plot.melt(id_vars=["Iteration"], value_vars=["Score", "Best So Far"], var_name="Type")

    # Get colormap for score evolution
    evolution_cmap = get_cmap("score_evolution")
    evolution_colors = [
        mcolors.rgb2hex(evolution_cmap(0.3)),
        mcolors.rgb2hex(evolution_cmap(0.7)),
    ]

    # Create line chart
    chart = (
        alt.Chart(df_long)
        .mark_line()
        .encode(
            alt.X("Iteration", title="Iteration"),
            alt.Y("value", title=metric.replace("_", " ").title()),
            alt.Color(
                "Type",
                legend=alt.Legend(title=""),
                scale=alt.Scale(range=evolution_colors),
            ),
            strokeDash=alt.StrokeDash(
                "Type",
                legend=None,
                scale=alt.Scale(domain=["Score", "Best So Far"], range=[[1, 0], [5, 5]]),
            ),
            tooltip=[
                "Iteration",
                "Type",
                alt.Tooltip("value", format=".4f", title="Score"),
            ],
        )
        .properties(height=400)
    )

    st.altair_chart(chart, width="stretch")

    # Show statistics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Best Score", f"{df_plot['Best So Far'].iloc[-1]:.4f}")
    with col2:
        st.metric("Mean Score", f"{df_plot['Score'].mean():.4f}")
    with col3:
        st.metric("Std Dev", f"{df_plot['Score'].std():.4f}")
    with col4:
        # Find iteration where best was found
        best_iter = df_plot["Score"].idxmax()
        st.metric("Best at Iteration", best_iter)


@st.fragment
def render_multi_metric_comparison(results: pd.DataFrame):
    """Render comparison of multiple metrics.

    Args:
        results: DataFrame with CV results.

    """
    # Get all test score columns
    score_cols = [col for col in results.columns if col.startswith("mean_test_")]

    if len(score_cols) < 2:
        st.warning("Need at least 2 metrics for comparison.")
        return

    # Get parameter columns for color options
    param_cols = [col for col in results.columns if col.startswith("param_") and col != "params"]
    param_names = [col.replace("param_", "") for col in param_cols]

    if not param_names:
        st.warning("No parameters found for coloring.")
        return

    # Let user select two metrics and color parameter
    col1, col2, col3 = st.columns(3)
    with col1:
        metric1 = st.selectbox(
            "Select First Metric",
            options=[col.replace("mean_test_", "") for col in score_cols],
            index=0,
            key="metric1_select",
        )

    with col2:
        metric2 = st.selectbox(
            "Select Second Metric",
            options=[col.replace("mean_test_", "") for col in score_cols],
            index=min(1, len(score_cols) - 1),
            key="metric2_select",
        )

    with col3:
        color_by = st.selectbox(
            "Color By",
            options=param_names,
            index=0,
            key="color_select",
        )

    if metric1 == metric2:
        st.warning("Please select different metrics.")
        return

    # Create scatter plot data
    df_plot = pd.DataFrame(
        {
            metric1: results[f"mean_test_{metric1}"],
            metric2: results[f"mean_test_{metric2}"],
        }
    )

    # Add color parameter to dataframe
    param_col = f"param_{color_by}"
    df_plot[color_by] = results[param_col]
    color_col = color_by

    # Check if parameter is numeric and should use log scale
    param_values = results[param_col].dropna()
    if pd.api.types.is_numeric_dtype(param_values):
        value_range = param_values.max() / (param_values.min() + 1e-10)
        use_log = value_range > 100

        if use_log:
            color_scale = alt.Scale(type="log", range=get_palette(color_by, n_colors=256))
            color_format = ".2e"
        else:
            color_scale = alt.Scale(range=get_palette(color_by, n_colors=256))
            color_format = ".3f"
    else:
        # Categorical parameter
        color_scale = alt.Scale(scheme="category20")
        color_format = None

    # Build tooltip list
    tooltip_list = [
        alt.Tooltip(metric1, format=".4f"),
        alt.Tooltip(metric2, format=".4f"),
    ]
    if color_format:
        tooltip_list.append(alt.Tooltip(color_col, format=color_format))
    else:
        tooltip_list.append(color_col)

    # Calculate axis domains starting from min values
    x_min = df_plot[metric1].min()
    x_max = df_plot[metric1].max()
    y_min = df_plot[metric2].min()
    y_max = df_plot[metric2].max()

    # Add small padding (2% of range) for better visualization
    x_padding = (x_max - x_min) * 0.02
    y_padding = (y_max - y_min) * 0.02

    chart = (
        alt.Chart(df_plot)
        .mark_circle(size=60, opacity=0.6)
        .encode(
            alt.X(
                metric1,
                title=metric1.replace("_", " ").title(),
                scale=alt.Scale(domain=[x_min - x_padding, x_max + x_padding]),
            ),
            alt.Y(
                metric2,
                title=metric2.replace("_", " ").title(),
                scale=alt.Scale(domain=[y_min - y_padding, y_max + y_padding]),
            ),
            alt.Color(color_col, scale=color_scale, title=color_col.replace("_", " ").title()),
            tooltip=tooltip_list,
        )
        .properties(height=500)
    )

    st.altair_chart(chart, width="stretch")

    # Calculate correlation
    corr = df_plot[[metric1, metric2]].corr().iloc[0, 1]
    st.metric(f"Correlation between {metric1} and {metric2}", f"{corr:.3f}")


def render_espa_binned_parameter_space(results: pd.DataFrame, metric: str, k_bin_width: int = 40):
    """Render ESPA-specific binned parameter space plots.

    Creates faceted plots for all combinations of the three ESPA parameters:
    - eps_cl vs eps_e (binned by initial_K)
    - eps_cl vs initial_K (binned by eps_e)
    - eps_e vs initial_K (binned by eps_cl)

    Args:
        results: DataFrame with CV results.
        metric: The metric to visualize (e.g., 'f1', 'accuracy').
        k_bin_width: Width of bins for initial_K parameter.

    """
    score_col = f"mean_test_{metric}"
    if score_col not in results.columns:
        st.warning(f"Metric {metric} not found in results.")
        return

    # Check if this is an ESPA model with the required parameters
    required_params = ["param_initial_K", "param_eps_cl", "param_eps_e"]
    if not all(param in results.columns for param in required_params):
        st.info("ESPA-specific parameters not found. This visualization is only for ESPA models.")
        return

    # Get colormap from colors module
    hex_colors = get_palette(metric, n_colors=256)

    # Prepare base plot data
    base_data = results[["param_eps_e", "param_eps_cl", "param_initial_K", score_col]].copy()
    base_data = base_data.dropna()

    if len(base_data) == 0:
        st.warning("No data available for ESPA binned parameter space.")
        return

    # Configuration for each plot combination
    plot_configs = [
        {
            "x_param": "param_eps_e",
            "y_param": "param_eps_cl",
            "bin_param": "param_initial_K",
            "x_label": "eps_e",
            "y_label": "eps_cl",
            "bin_label": "initial_K",
            "x_scale": "log",
            "y_scale": "log",
            "bin_type": "linear",
            "bin_width": k_bin_width,
            "title": "eps_cl vs eps_e (binned by initial_K)",
        },
        {
            "x_param": "param_eps_cl",
            "y_param": "param_initial_K",
            "bin_param": "param_eps_e",
            "x_label": "eps_cl",
            "y_label": "initial_K",
            "bin_label": "eps_e",
            "x_scale": "log",
            "y_scale": "linear",
            "bin_type": "log",
            "bin_width": None,  # Will use log bins
            "title": "initial_K vs eps_cl (binned by eps_e)",
        },
        {
            "x_param": "param_eps_e",
            "y_param": "param_initial_K",
            "bin_param": "param_eps_cl",
            "x_label": "eps_e",
            "y_label": "initial_K",
            "bin_label": "eps_cl",
            "x_scale": "log",
            "y_scale": "linear",
            "bin_type": "log",
            "bin_width": None,  # Will use log bins
            "title": "initial_K vs eps_e (binned by eps_cl)",
        },
    ]

    # Create each plot
    for config in plot_configs:
        st.markdown(f"**{config['title']}**")

        plot_data = base_data.copy()

        # Create bins for the binning parameter
        bin_values = plot_data[config["bin_param"]].dropna()
        if len(bin_values) == 0:
            st.warning(f"No {config['bin_label']} values found.")
            continue

        if config["bin_type"] == "log":
            # Logarithmic binning for epsilon parameters
            log_min = np.log10(bin_values.min())
            log_max = np.log10(bin_values.max())
            n_bins = min(10, max(5, int(log_max - log_min) + 1))
            bins = np.logspace(log_min, log_max, num=n_bins)
            # Adjust bins to ensure all values are captured
            bins[0] = bins[0] * 0.999  # Extend first bin to capture minimum
            bins[-1] = bins[-1] * 1.001  # Extend last bin to capture maximum
        else:
            # Linear binning for initial_K
            bin_min = bin_values.min()
            bin_max = bin_values.max()
            bins = np.arange(bin_min, bin_max + config["bin_width"], config["bin_width"])

        # Bin the parameter
        plot_data["binned_param"] = pd.cut(plot_data[config["bin_param"]], bins=bins, right=False)

        # Remove any NaN bins (shouldn't happen, but just in case)
        plot_data = plot_data.dropna(subset=["binned_param"])

        # Sort bins and convert to string for ordering
        plot_data = plot_data.sort_values("binned_param")
        plot_data["binned_param_str"] = plot_data["binned_param"].astype(str)
        bin_order = plot_data["binned_param_str"].unique().tolist()

        # Create faceted scatter plot
        x_scale = alt.Scale(type=config["x_scale"]) if config["x_scale"] == "log" else alt.Scale()
        # For initial_K plots, set domain to start from the minimum value in the search space
        if config["y_label"] == "initial_K":
            y_min = plot_data[config["y_param"]].min()
            y_max = plot_data[config["y_param"]].max()
            y_scale = alt.Scale(domain=[y_min, y_max])
        else:
            y_scale = alt.Scale(type=config["y_scale"]) if config["y_scale"] == "log" else alt.Scale()

        chart = (
            alt.Chart(plot_data)
            .mark_circle(size=60, opacity=0.7)
            .encode(
                x=alt.X(
                    f"{config['x_param']}:Q",
                    scale=x_scale,
                    axis=alt.Axis(title=config["x_label"], grid=True, gridOpacity=0.5),
                ),
                y=alt.Y(
                    f"{config['y_param']}:Q",
                    scale=y_scale,
                    axis=alt.Axis(title=config["y_label"], grid=True, gridOpacity=0.5),
                ),
                color=alt.Color(
                    f"{score_col}:Q",
                    scale=alt.Scale(range=hex_colors),
                    title=metric.replace("_", " ").title(),
                ),
                tooltip=[
                    alt.Tooltip("param_eps_e:Q", title="eps_e", format=".2e"),
                    alt.Tooltip("param_eps_cl:Q", title="eps_cl", format=".2e"),
                    alt.Tooltip("param_initial_K:Q", title="initial_K", format=".0f"),
                    alt.Tooltip(f"{score_col}:Q", title=metric, format=".4f"),
                    alt.Tooltip("binned_param_str:N", title=f"{config['bin_label']} Bin"),
                ],
            )
            .properties(width=200, height=200)
            .facet(
                facet=alt.Facet(
                    "binned_param_str:N",
                    title=f"{config['bin_label']} (binned)",
                    sort=bin_order,
                ),
                columns=5,
            )
        )

        st.altair_chart(chart, width="stretch")

        # Show statistics about the binning
        n_bins = len(bin_order)
        n_total = len(plot_data)
        st.caption(
            f"Showing {n_total} data points across {n_bins} bins of {config['bin_label']}. "
            f"Each facet shows {config['y_label']} vs {config['x_label']} for a range of {config['bin_label']} values."
        )

        st.write("")  # Add some spacing between plots


def render_top_configurations(results: pd.DataFrame, metric: str, top_n: int = 10):
    """Render table of top N configurations.

    Args:
        results: DataFrame with CV results.
        metric: The metric to rank by (e.g., 'f1', 'accuracy').
        top_n: Number of top configurations to show.

    """
    score_col = f"mean_test_{metric}"
    if score_col not in results.columns:
        st.warning(f"Metric {metric} not found in results.")
        return

    # Get parameter columns
    param_cols = [col for col in results.columns if col.startswith("param_") and col != "params"]

    if not param_cols:
        st.warning("No parameter columns found in results.")
        return

    # Get top N configurations
    top_configs = results.nlargest(top_n, score_col)

    # Create display dataframe
    display_cols = ["rank_test_" + metric, score_col, *param_cols]
    display_cols = [col for col in display_cols if col in top_configs.columns]

    display_df = top_configs[display_cols].copy()

    # Rename columns for better display
    display_df = display_df.rename(
        columns={
            "rank_test_" + metric: "Rank",
            score_col: metric.replace("_", " ").title(),
        }
    )

    # Rename parameter columns
    display_df.columns = [col.replace("param_", "") if col.startswith("param_") else col for col in display_df.columns]

    # Format score column
    score_col_display = metric.replace("_", " ").title()
    display_df[score_col_display] = display_df[score_col_display].apply(lambda x: f"{x:.4f}")

    st.dataframe(display_df, hide_index=True, width="stretch")


def _fix_hex_geometry(geom):
    """Fix hexagon geometry crossing the antimeridian."""
    try:
        return shape(antimeridian.fix_shape(geom))
    except ValueError as e:
        st.error(f"Error fixing geometry: {e}")
        return geom


@st.fragment
def render_confusion_matrix_map(result_path: Path, settings: dict):
    """Render 3D pydeck map showing confusion matrix results (TP, FP, TN, FN).

    Args:
        result_path: Path to the training result directory.
        settings: Settings dictionary containing grid, level, task, and target information.

    """
    st.subheader("🗺️ Confusion Matrix Spatial Distribution")

    # Load predicted probabilities
    preds_file = result_path / "predicted_probabilities.parquet"
    if not preds_file.exists():
        st.warning("No predicted probabilities found for this training run.")
        return

    preds_gdf = gpd.read_parquet(preds_file)

    # Get task and target information from settings
    task = settings.get("task", "binary")
    target = settings.get("target", "darts_rts")
    grid = settings.get("grid", "hex")
    level = settings.get("level", 3)

    # Create dataset ensemble to get true labels
    # We need to load the target data to get true labels
    try:
        ensemble = DatasetEnsemble(
            grid=grid,
            level=level,
            target=target,
            members=[],  # We don't need feature data, just target
        )
        training_data = ensemble.create_cat_training_dataset(task=task, device="cpu")
    except Exception as e:
        st.error(f"Error loading training data: {e}")
        return

    # Get the labeled cells (those with true labels)
    labeled_cells = training_data.dataset[training_data.dataset.index.isin(training_data.y.binned.index)]

    # Merge predictions with true labels
    # Reset index to avoid ambiguity between index and column
    labeled_gdf = labeled_cells.copy()
    labeled_gdf = labeled_gdf.reset_index().rename(columns={"index": "cell_id"})
    labeled_gdf["true_class"] = training_data.y.binned.loc[labeled_cells.index].to_numpy()

    # Merge with predictions - ensure we keep GeoDataFrame type
    merged_df = labeled_gdf.merge(preds_gdf[["cell_id", "predicted_class"]], on="cell_id", how="inner")
    merged = gpd.GeoDataFrame(merged_df, geometry="geometry", crs=labeled_gdf.crs)

    if len(merged) == 0:
        st.warning("No matching predictions found for labeled cells.")
        return

    # Determine confusion matrix category
    def get_confusion_category(row):
        true_label = row["true_class"]
        pred_label = row["predicted_class"]

        if task == "binary":
            # For binary classification
            if true_label == "RTS" and pred_label == "RTS":
                return "True Positive"
            elif true_label == "RTS" and pred_label == "No-RTS":
                return "False Negative"
            elif true_label == "No-RTS" and pred_label == "RTS":
                return "False Positive"
            else:  # true_label == "No-RTS" and pred_label == "No-RTS"
                return "True Negative"
        else:
            # For multiclass (count/density)
            if true_label == pred_label:
                return "Correct"
            else:
                return "Incorrect"

    merged["confusion_category"] = merged.apply(get_confusion_category, axis=1)

    # Create controls
    col1, col2 = st.columns([3, 1])

    with col1:
        # Filter by confusion category
        if task == "binary":
            categories = [
                "All",
                "True Positive",
                "False Positive",
                "True Negative",
                "False Negative",
            ]
        else:
            categories = ["All", "Correct", "Incorrect"]

        selected_category = st.selectbox(
            "Filter by Category",
            options=categories,
            key="confusion_map_category",
        )

    with col2:
        opacity = st.slider(
            "Opacity",
            min_value=0.1,
            max_value=1.0,
            value=0.7,
            step=0.1,
            key="confusion_map_opacity",
        )

    # Filter data if needed
    if selected_category != "All":
        display_gdf = merged[merged["confusion_category"] == selected_category].copy()
    else:
        display_gdf = merged.copy()

    if len(display_gdf) == 0:
        st.warning(f"No cells found for category: {selected_category}")
        return

    # Convert to WGS84 for pydeck
    display_gdf_wgs84 = display_gdf.to_crs("EPSG:4326")

    # Fix antimeridian issues for hex grids
    if grid == "hex":
        display_gdf_wgs84["geometry"] = display_gdf_wgs84["geometry"].apply(_fix_hex_geometry)

    # Assign colors based on confusion category
    if task == "binary":
        color_map = {
            "True Positive": [46, 204, 113],  # Green
            "False Positive": [231, 76, 60],  # Red
            "True Negative": [52, 152, 219],  # Blue
            "False Negative": [241, 196, 15],  # Yellow
        }
    else:
        color_map = {
            "Correct": [46, 204, 113],  # Green
            "Incorrect": [231, 76, 60],  # Red
        }

    display_gdf_wgs84["fill_color"] = display_gdf_wgs84["confusion_category"].map(color_map)

    # Add elevation based on confusion category (higher for errors)
    if task == "binary":
        elevation_map = {
            "True Positive": 0.8,
            "False Positive": 1.0,
            "True Negative": 0.3,
            "False Negative": 1.0,
        }
    else:
        elevation_map = {
            "Correct": 0.5,
            "Incorrect": 1.0,
        }

    display_gdf_wgs84["elevation"] = display_gdf_wgs84["confusion_category"].map(elevation_map)

    # Convert to GeoJSON format
    geojson_data = []
    for _, row in display_gdf_wgs84.iterrows():
        feature = {
            "type": "Feature",
            "geometry": row["geometry"].__geo_interface__,
            "properties": {
                "true_class": str(row["true_class"]),
                "predicted_class": str(row["predicted_class"]),
                "confusion_category": str(row["confusion_category"]),
                "fill_color": row["fill_color"],
                "elevation": float(row["elevation"]),
            },
        }
        geojson_data.append(feature)

    # Create pydeck layer
    layer = pdk.Layer(
        "GeoJsonLayer",
        geojson_data,
        opacity=opacity,
        stroked=True,
        filled=True,
        extruded=True,
        wireframe=False,
        get_fill_color="properties.fill_color",
        get_line_color=[80, 80, 80],
        line_width_min_pixels=0.5,
        get_elevation="properties.elevation",
        elevation_scale=500000,
        pickable=True,
    )

    # Set initial view state (centered on the Arctic)
    view_state = pdk.ViewState(latitude=70, longitude=0, zoom=2, pitch=45, bearing=0)

    # Create deck
    deck = pdk.Deck(
        layers=[layer],
        initial_view_state=view_state,
        tooltip={
            "html": "<b>True Label:</b> {true_class}<br/>"
            "<b>Predicted Label:</b> {predicted_class}<br/>"
            "<b>Category:</b> {confusion_category}",
            "style": {"backgroundColor": "steelblue", "color": "white"},
        },
        map_style="https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
    )

    # Render the map
    st.pydeck_chart(deck)

    # Show statistics
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Labeled Cells", len(merged))

    if task == "binary":
        with col2:
            tp = len(merged[merged["confusion_category"] == "True Positive"])
            fp = len(merged[merged["confusion_category"] == "False Positive"])
            tn = len(merged[merged["confusion_category"] == "True Negative"])
            fn = len(merged[merged["confusion_category"] == "False Negative"])

            accuracy = (tp + tn) / len(merged) if len(merged) > 0 else 0
            st.metric("Accuracy", f"{accuracy:.2%}")

        with col3:
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            st.metric("F1 Score", f"{f1:.3f}")

        # Show confusion matrix counts
        st.caption(f"TP: {tp} | FP: {fp} | TN: {tn} | FN: {fn}")
    else:
        with col2:
            correct = len(merged[merged["confusion_category"] == "Correct"])
            accuracy = correct / len(merged) if len(merged) > 0 else 0
            st.metric("Accuracy", f"{accuracy:.2%}")

        with col3:
            incorrect = len(merged[merged["confusion_category"] == "Incorrect"])
            st.metric("Incorrect", incorrect)

    # Add legend
    with st.expander("Legend", expanded=True):
        st.markdown("**Confusion Matrix Categories:**")

        for category, color in color_map.items():
            count = len(merged[merged["confusion_category"] == category])
            percentage = count / len(merged) * 100 if len(merged) > 0 else 0

            st.markdown(
                f'<div style="display: flex; align-items: center; margin-bottom: 4px;">'
                f'<div style="width: 20px; height: 20px; background-color: rgb({color[0]}, {color[1]}, {color[2]}); '
                f'margin-right: 8px; border: 1px solid #ccc; flex-shrink: 0;"></div>'
                f"<span>{category}: {count} ({percentage:.1f}%)</span></div>",
                unsafe_allow_html=True,
            )

        st.markdown("---")
        st.markdown("**Elevation (3D):**")
        st.markdown("Height represents prediction confidence: Errors are elevated higher than correct predictions.")
        st.info("💡 Rotate the map by holding Ctrl/Cmd and dragging.")
