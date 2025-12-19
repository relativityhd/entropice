"""Hyperparameter analysis plotting functions for RandomizedSearchCV results."""

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from entropice.dashboard.plots.colors import get_cmap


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

        st.dataframe(pd.DataFrame(best_scores), hide_index=True, use_container_width=True)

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

        st.dataframe(pd.DataFrame(score_stats), hide_index=True, use_container_width=True)

    # Show best parameter combination in a cleaner format (similar to old dashboard)
    st.markdown("#### 🏆 Best Parameter Combination")
    refit_col = f"mean_test_{refit_metric}"

    # Check if refit metric exists in results
    if refit_col not in results.columns:
        st.warning(
            f"Refit metric '{refit_metric}' not found in results. Available metrics: {[col.replace('mean_test_', '') for col in score_cols]}"
        )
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


def render_parameter_distributions(results: pd.DataFrame):
    """Render histograms of parameter distributions explored.

    Args:
        results: DataFrame with CV results.

    """
    # Get parameter columns
    param_cols = [col for col in results.columns if col.startswith("param_") and col != "params"]

    if not param_cols:
        st.warning("No parameter columns found in results.")
        return

    # Get colormap from colors module
    cmap = get_cmap("parameter_distribution")
    import matplotlib.colors as mcolors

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
                    # Numeric parameter - use histogram
                    df_plot = pd.DataFrame({param_name: param_values})

                    # Use log scale if the range spans multiple orders of magnitude
                    value_range = param_values.max() / (param_values.min() + 1e-10)
                    use_log = value_range > 100

                    if use_log:
                        chart = (
                            alt.Chart(df_plot)
                            .mark_bar(color=bar_color)
                            .encode(
                                alt.X(
                                    param_name,
                                    bin=alt.Bin(maxbins=20),
                                    scale=alt.Scale(type="log"),
                                    title=param_name,
                                ),
                                alt.Y("count()", title="Count"),
                                tooltip=[alt.Tooltip(param_name, format=".2e"), "count()"],
                            )
                            .properties(height=250, title=param_name)
                        )
                    else:
                        chart = (
                            alt.Chart(df_plot)
                            .mark_bar(color=bar_color)
                            .encode(
                                alt.X(param_name, bin=alt.Bin(maxbins=20), title=param_name),
                                alt.Y("count()", title="Count"),
                                tooltip=[alt.Tooltip(param_name, format=".3f"), "count()"],
                            )
                            .properties(height=250, title=param_name)
                        )

                    st.altair_chart(chart, use_container_width=True)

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

                    st.altair_chart(chart, use_container_width=True)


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
                                    scale=alt.Scale(scheme="viridis"),
                                    legend=None,
                                ),
                                tooltip=[alt.Tooltip(param_name, format=".2e"), alt.Tooltip(metric, format=".4f")],
                            )
                            .properties(height=300, title=f"{metric} vs {param_name} (log scale)")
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
                                    scale=alt.Scale(scheme="viridis"),
                                    legend=None,
                                ),
                                tooltip=[alt.Tooltip(param_name, format=".3f"), alt.Tooltip(metric, format=".4f")],
                            )
                            .properties(height=300, title=f"{metric} vs {param_name}")
                        )

                    st.altair_chart(chart, use_container_width=True)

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

                    st.altair_chart(chart, use_container_width=True)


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

    # Get colormap from colors module
    cmap = get_cmap("correlation")
    # Sample colors for red-blue diverging scheme
    colors = [cmap(i / (cmap.N - 1)) for i in range(cmap.N)]
    import matplotlib.colors as mcolors

    hex_colors = [mcolors.rgb2hex(c) for c in colors]

    # Create bar chart
    chart = (
        alt.Chart(corr_df)
        .mark_bar()
        .encode(
            alt.X("Correlation", title="Correlation with Score"),
            alt.Y("Parameter", sort="-x", title="Parameter"),
            alt.Color(
                "Correlation",
                scale=alt.Scale(scheme="redblue", domain=[-1, 1]),
                legend=None,
            ),
            tooltip=["Parameter", alt.Tooltip("Correlation", format=".3f")],
        )
        .properties(height=max(200, len(correlations) * 30))
    )

    st.altair_chart(chart, use_container_width=True)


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

    # Prepare binned data
    results_binned = results.copy()
    bin_info = {}

    for param_col in numeric_params:
        param_name = param_col.replace("param_", "")
        param_values = results[param_col].dropna()

        if len(param_values) == 0:
            continue

        # Determine if we should use log bins
        value_range = param_values.max() / (param_values.min() + 1e-10)
        use_log = value_range > 100 or param_values.max() < 1.0

        if use_log:
            # Logarithmic binning for parameters spanning many orders of magnitude
            log_min = np.log10(param_values.min())
            log_max = np.log10(param_values.max())
            n_bins = min(10, int(log_max - log_min) + 1)
            bins = np.logspace(log_min, log_max, num=n_bins)
        else:
            # Linear binning
            n_bins = min(10, int(np.sqrt(len(param_values))))
            bins = np.linspace(param_values.min(), param_values.max(), num=n_bins)

        results_binned[f"{param_name}_binned"] = pd.cut(results[param_col], bins=bins)
        bin_info[param_name] = {"use_log": use_log, "bins": bins}

    # Get colormap from colors module
    cmap = get_cmap(metric)

    # Create binned plots for pairs of parameters
    # Show the most meaningful combinations
    param_names = [col.replace("param_", "") for col in numeric_params]

    # If we have 3+ parameters, create multiple plots
    if len(param_names) >= 3:
        st.caption(f"Parameter space exploration showing {metric.replace('_', ' ').title()} values")

        # Plot first parameter vs others, binned by third
        for i in range(1, min(3, len(param_names))):
            x_param = param_names[0]
            y_param = param_names[i]

            # Find a third parameter for faceting
            facet_param = None
            for p in param_names:
                if p != x_param and p != y_param:
                    facet_param = p
                    break

            if facet_param and f"{facet_param}_binned" in results_binned.columns:
                # Create faceted plot
                plot_data = results_binned[
                    [f"param_{x_param}", f"param_{y_param}", f"{facet_param}_binned", score_col]
                ].dropna()

                # Convert binned column to string with sorted categories
                plot_data = plot_data.sort_values(f"{facet_param}_binned")
                plot_data[f"{facet_param}_binned"] = plot_data[f"{facet_param}_binned"].astype(str)
                bin_order = plot_data[f"{facet_param}_binned"].unique().tolist()

                x_scale = alt.Scale(type="log") if bin_info[x_param]["use_log"] else alt.Scale()
                y_scale = alt.Scale(type="log") if bin_info[y_param]["use_log"] else alt.Scale()

                # Get colormap colors
                cmap_colors = get_cmap(metric)
                import matplotlib.colors as mcolors

                # Sample colors from colormap
                hex_colors = [mcolors.rgb2hex(cmap_colors(i / (cmap_colors.N - 1))) for i in range(cmap_colors.N)]

                chart = (
                    alt.Chart(plot_data)
                    .mark_circle(size=60, opacity=0.7)
                    .encode(
                        x=alt.X(f"param_{x_param}:Q", title=x_param, scale=x_scale),
                        y=alt.Y(f"param_{y_param}:Q", title=y_param, scale=y_scale),
                        color=alt.Color(
                            f"{score_col}:Q", scale=alt.Scale(scheme="viridis"), title=metric.replace("_", " ").title()
                        ),
                        tooltip=[
                            alt.Tooltip(f"param_{x_param}:Q", format=".2e" if bin_info[x_param]["use_log"] else ".3f"),
                            alt.Tooltip(f"param_{y_param}:Q", format=".2e" if bin_info[y_param]["use_log"] else ".3f"),
                            alt.Tooltip(f"{score_col}:Q", format=".4f"),
                            f"{facet_param}_binned:N",
                        ],
                    )
                    .properties(width=200, height=200, title=f"{x_param} vs {y_param} (faceted by {facet_param})")
                    .facet(
                        facet=alt.Facet(f"{facet_param}_binned:N", title=facet_param, sort=bin_order),
                        columns=4,
                    )
                )
                st.altair_chart(chart, use_container_width=True)

            # Also create a simple 2D plot without faceting
            plot_data = results_binned[[f"param_{x_param}", f"param_{y_param}", score_col]].dropna()

            x_scale = alt.Scale(type="log") if bin_info[x_param]["use_log"] else alt.Scale()
            y_scale = alt.Scale(type="log") if bin_info[y_param]["use_log"] else alt.Scale()

            chart = (
                alt.Chart(plot_data)
                .mark_circle(size=80, opacity=0.6)
                .encode(
                    x=alt.X(f"param_{x_param}:Q", title=x_param, scale=x_scale),
                    y=alt.Y(f"param_{y_param}:Q", title=y_param, scale=y_scale),
                    color=alt.Color(
                        f"{score_col}:Q", scale=alt.Scale(scheme="viridis"), title=metric.replace("_", " ").title()
                    ),
                    tooltip=[
                        alt.Tooltip(f"param_{x_param}:Q", format=".2e" if bin_info[x_param]["use_log"] else ".3f"),
                        alt.Tooltip(f"param_{y_param}:Q", format=".2e" if bin_info[y_param]["use_log"] else ".3f"),
                        alt.Tooltip(f"{score_col}:Q", format=".4f"),
                    ],
                )
                .properties(height=400, title=f"{x_param} vs {y_param}")
            )
            st.altair_chart(chart, use_container_width=True)

    elif len(param_names) == 2:
        # Simple 2-parameter plot
        st.caption(f"Parameter space exploration showing {metric.replace('_', ' ').title()} values")

        x_param = param_names[0]
        y_param = param_names[1]

        plot_data = results_binned[[f"param_{x_param}", f"param_{y_param}", score_col]].dropna()

        x_scale = alt.Scale(type="log") if bin_info[x_param]["use_log"] else alt.Scale()
        y_scale = alt.Scale(type="log") if bin_info[y_param]["use_log"] else alt.Scale()

        chart = (
            alt.Chart(plot_data)
            .mark_circle(size=100, opacity=0.6)
            .encode(
                x=alt.X(f"param_{x_param}:Q", title=x_param, scale=x_scale),
                y=alt.Y(f"param_{y_param}:Q", title=y_param, scale=y_scale),
                color=alt.Color(
                    f"{score_col}:Q", scale=alt.Scale(scheme="viridis"), title=metric.replace("_", " ").title()
                ),
                tooltip=[
                    alt.Tooltip(f"param_{x_param}:Q", format=".2e" if bin_info[x_param]["use_log"] else ".3f"),
                    alt.Tooltip(f"param_{y_param}:Q", format=".2e" if bin_info[y_param]["use_log"] else ".3f"),
                    alt.Tooltip(f"{score_col}:Q", format=".4f"),
                ],
            )
            .properties(height=500, title=f"{x_param} vs {y_param}")
        )
        st.altair_chart(chart, use_container_width=True)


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

    # Create line chart
    chart = (
        alt.Chart(df_long)
        .mark_line()
        .encode(
            alt.X("Iteration", title="Iteration"),
            alt.Y("value", title=metric.replace("_", " ").title()),
            alt.Color("Type", legend=alt.Legend(title=""), scale=alt.Scale(scheme="category10")),
            strokeDash=alt.StrokeDash(
                "Type",
                legend=None,
                scale=alt.Scale(domain=["Score", "Best So Far"], range=[[1, 0], [5, 5]]),
            ),
            tooltip=["Iteration", "Type", alt.Tooltip("value", format=".4f", title="Score")],
        )
        .properties(height=400)
    )

    st.altair_chart(chart, use_container_width=True)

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

    # Let user select two metrics to compare
    col1, col2 = st.columns(2)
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

    if metric1 == metric2:
        st.warning("Please select different metrics.")
        return

    # Create scatter plot
    df_plot = pd.DataFrame(
        {
            metric1: results[f"mean_test_{metric1}"],
            metric2: results[f"mean_test_{metric2}"],
            "Iteration": range(len(results)),
        }
    )

    # Get colormap from colors module
    cmap = get_cmap("iteration")

    chart = (
        alt.Chart(df_plot)
        .mark_circle(size=60, opacity=0.6)
        .encode(
            alt.X(metric1, title=metric1.replace("_", " ").title()),
            alt.Y(metric2, title=metric2.replace("_", " ").title()),
            alt.Color("Iteration", scale=alt.Scale(scheme="viridis")),
            tooltip=[
                alt.Tooltip(metric1, format=".4f"),
                alt.Tooltip(metric2, format=".4f"),
                "Iteration",
            ],
        )
        .properties(height=500)
    )

    st.altair_chart(chart, use_container_width=True)

    # Calculate correlation
    corr = df_plot[[metric1, metric2]].corr().iloc[0, 1]
    st.metric(f"Correlation between {metric1} and {metric2}", f"{corr:.3f}")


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

    st.dataframe(display_df, hide_index=True, use_container_width=True)
