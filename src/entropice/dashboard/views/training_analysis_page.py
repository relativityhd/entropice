"""Training Results Analysis page: Analysis of training results and model performance."""

import streamlit as st

from entropice.dashboard.plots.hyperparameter_analysis import (
    render_binned_parameter_space,
    render_confusion_matrix_map,
    render_espa_binned_parameter_space,
    render_multi_metric_comparison,
    render_parameter_correlation,
    render_parameter_distributions,
    render_performance_summary,
    render_top_configurations,
)
from entropice.dashboard.utils.data import load_all_training_results
from entropice.dashboard.utils.training import (
    format_metric_name,
    get_available_metrics,
    get_cv_statistics,
    get_parameter_space_summary,
)


def render_training_analysis_page():
    """Render the Training Results Analysis page of the dashboard."""
    st.title("🦾 Training Results Analysis")

    # Load all available training results
    training_results = load_all_training_results()

    if not training_results:
        st.warning("No training results found. Please run some training experiments first.")
        st.info("Run training using: `pixi run python -m entropice.training`")
        return

    # Sidebar: Training run selection
    with st.sidebar:
        st.header("Select Training Run")

        # Create selection options with task-first naming
        training_options = {tr.get_display_name("task_first"): tr for tr in training_results}

        selected_name = st.selectbox(
            "Training Run",
            options=list(training_options.keys()),
            index=0,
            help="Select a training run to analyze",
        )

        selected_result = training_options[selected_name]

        st.divider()

        # Metric selection for detailed analysis
        st.subheader("Analysis Settings")

        available_metrics = get_available_metrics(selected_result.results)

        # Try to get refit metric from settings
        refit_metric = selected_result.settings.get("refit_metric")

        if not refit_metric or refit_metric not in available_metrics:
            # Infer from task or use first available metric
            task = selected_result.settings.get("task", "binary")
            if task == "binary" and "f1" in available_metrics:
                refit_metric = "f1"
            elif "f1_weighted" in available_metrics:
                refit_metric = "f1_weighted"
            elif "accuracy" in available_metrics:
                refit_metric = "accuracy"
            elif available_metrics:
                refit_metric = available_metrics[0]
            else:
                st.error("No metrics found in results.")
                return

        if refit_metric in available_metrics:
            default_metric_idx = available_metrics.index(refit_metric)
        else:
            default_metric_idx = 0

        selected_metric = st.selectbox(
            "Primary Metric for Analysis",
            options=available_metrics,
            index=default_metric_idx,
            format_func=format_metric_name,
            help="Select the metric to focus on for detailed analysis",
        )

        # Top N configurations
        top_n = st.slider(
            "Top N Configurations",
            min_value=5,
            max_value=50,
            value=10,
            step=5,
            help="Number of top configurations to display",
        )

    # Main content area - Run Information at the top
    st.header("📋 Run Information")

    col1, col2, col3, col4, col5, col6 = st.columns(6)
    with col1:
        st.metric("Task", selected_result.settings.get("task", "Unknown").capitalize())
    with col2:
        st.metric("Grid", selected_result.settings.get("grid", "Unknown").capitalize())
    with col3:
        st.metric("Level", selected_result.settings.get("level", "Unknown"))
    with col4:
        st.metric("Model", selected_result.settings.get("model", "Unknown").upper())
    with col5:
        st.metric("Trials", len(selected_result.results))
    with col6:
        st.metric("CV Splits", selected_result.settings.get("cv_splits", "Unknown"))

    st.caption(f"**Refit Metric:** {format_metric_name(refit_metric)}")

    st.divider()

    # Main content area
    results = selected_result.results
    settings = selected_result.settings

    # Performance Summary Section
    st.header("📊 Performance Overview")

    render_performance_summary(results, refit_metric)

    st.divider()

    # Confusion Matrix Map Section
    st.header("🗺️ Prediction Results Map")

    render_confusion_matrix_map(selected_result.path, settings)

    st.divider()

    # Quick Statistics
    st.header("📈 Cross-Validation Statistics")

    cv_stats = get_cv_statistics(results, selected_metric)

    if cv_stats:
        col1, col2, col3, col4, col5 = st.columns(5)

        with col1:
            st.metric("Best Score", f"{cv_stats['best_score']:.4f}")

        with col2:
            st.metric("Mean Score", f"{cv_stats['mean_score']:.4f}")

        with col3:
            st.metric("Std Dev", f"{cv_stats['std_score']:.4f}")

        with col4:
            st.metric("Worst Score", f"{cv_stats['worst_score']:.4f}")

        with col5:
            st.metric("Median Score", f"{cv_stats['median_score']:.4f}")

        if "mean_cv_std" in cv_stats:
            st.info(f"**Mean CV Std:** {cv_stats['mean_cv_std']:.4f} - Average standard deviation across CV folds")

    st.divider()

    # Parameter Space Analysis
    st.header("🔍 Parameter Space Analysis")

    # Show parameter space summary
    with st.expander("📋 Parameter Space Summary", expanded=False):
        param_summary = get_parameter_space_summary(results)
        if not param_summary.empty:
            st.dataframe(param_summary, hide_index=True, width="stretch")
        else:
            st.info("No parameter information available.")

    # Parameter distributions
    st.subheader("📈 Parameter Distributions")
    render_parameter_distributions(results, settings)

    # Binned parameter space plots
    st.subheader("🎨 Binned Parameter Space")

    # Check if this is an ESPA model and show ESPA-specific plots
    model_type = settings.get("model", "espa")
    if model_type == "espa":
        # Show ESPA-specific binned plots (eps_cl vs eps_e binned by K)
        render_espa_binned_parameter_space(results, selected_metric)

        # Optionally show the generic binned plots in an expander
        with st.expander("📊 All Parameter Combinations", expanded=False):
            st.caption("Generic parameter space exploration (all pairwise combinations)")
            render_binned_parameter_space(results, selected_metric)
    else:
        # For non-ESPA models, show the generic binned plots
        render_binned_parameter_space(results, selected_metric)

    st.divider()

    # Parameter Correlation
    st.header("🔗 Parameter Correlation")

    render_parameter_correlation(results, selected_metric)

    st.divider()

    # Multi-Metric Comparison
    if len(available_metrics) >= 2:
        st.header("📊 Multi-Metric Comparison")

        render_multi_metric_comparison(results)

        st.divider()

    # Top Configurations
    st.header("🏆 Top Performing Configurations")

    render_top_configurations(results, selected_metric, top_n)

    st.divider()

    # Raw Data Export
    with st.expander("💾 Export Data", expanded=False):
        st.subheader("Download Results")

        col1, col2 = st.columns(2)

        with col1:
            # Download full results as CSV
            csv_data = results.to_csv(index=False)
            st.download_button(
                label="📥 Download Full Results (CSV)",
                data=csv_data,
                file_name=f"{selected_result.path.name}_results.csv",
                mime="text/csv",
                width="stretch",
            )

        with col2:
            # Download settings as text
            import json

            settings_json = json.dumps(settings, indent=2)
            st.download_button(
                label="⚙️ Download Settings (JSON)",
                data=settings_json,
                file_name=f"{selected_result.path.name}_settings.json",
                mime="application/json",
                width="stretch",
            )

        # Show raw data preview
        st.subheader("Raw Data Preview")
        st.dataframe(results.head(100), width="stretch")
