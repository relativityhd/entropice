"""Hyperparameter analysis plotting functions for RandomizedSearchCV results."""

import altair as alt
import pandas as pd
import streamlit as st


def render_performance_summary(results: pd.DataFrame, refit_metric: str):
    """Render summary statistics of model performance.

    Args:
        results: DataFrame with CV results.
        refit_metric: The metric used for refit (e.g., 'f1', 'f1_weighted').

    """
    st.subheader("📊 Performance Summary")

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

    # Show best parameter combination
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

        # Display in a nice formatted way
        param_df = pd.DataFrame([best_params]).T
        param_df.columns = ["Value"]
        param_df.index.name = "Parameter"

        col1, col2 = st.columns([1, 1])
        with col1:
            st.dataframe(param_df, use_container_width=True)

        with col2:
            st.metric(f"Best {refit_metric.replace('_', ' ').title()}", f"{best_row[refit_col]:.4f}")
            rank_col = "rank_test_" + refit_metric
            if rank_col in best_row.index:
                try:
                    # Handle potential Series or scalar values
                    rank_val = best_row[rank_col]
                    if hasattr(rank_val, "item"):
                        rank_val = rank_val.item()
                    rank_display = str(int(float(rank_val)))
                except (ValueError, TypeError, AttributeError):
                    rank_display = "N/A"
            else:
                rank_display = "N/A"
            st.metric("Rank", rank_display)


def render_parameter_distributions(results: pd.DataFrame):
    """Render histograms of parameter distributions explored.

    Args:
        results: DataFrame with CV results.

    """
    st.subheader("📈 Parameter Space Exploration")

    # Get parameter columns
    param_cols = [col for col in results.columns if col.startswith("param_") and col != "params"]

    if not param_cols:
        st.warning("No parameter columns found in results.")
        return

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
                            .mark_bar()
                            .encode(
                                alt.X(
                                    param_name,
                                    bin=alt.Bin(maxbins=30),
                                    scale=alt.Scale(type="log"),
                                    title=param_name,
                                ),
                                alt.Y("count()", title="Count"),
                                tooltip=[alt.Tooltip(param_name, format=".2e"), "count()"],
                            )
                            .properties(height=250, title=f"{param_name} (log scale)")
                        )
                    else:
                        chart = (
                            alt.Chart(df_plot)
                            .mark_bar()
                            .encode(
                                alt.X(param_name, bin=alt.Bin(maxbins=30), title=param_name),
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
                        .mark_bar()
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
    """Render correlation heatmap between parameters and score.

    Args:
        results: DataFrame with CV results.
        metric: The metric to analyze (e.g., 'f1', 'accuracy').

    """
    st.subheader(f"🔗 Parameter Correlations with {metric.replace('_', ' ').title()}")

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

    # Show correlation table
    with st.expander("📋 Correlation Table"):
        st.dataframe(
            corr_df.style.background_gradient(cmap="RdBu_r", vmin=-1, vmax=1, subset=["Correlation"]),
            hide_index=True,
            use_container_width=True,
        )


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
    st.subheader("📊 Multi-Metric Comparison")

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
    st.subheader(f"🏆 Top {top_n} Configurations by {metric.replace('_', ' ').title()}")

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
