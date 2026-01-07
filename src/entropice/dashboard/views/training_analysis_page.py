"""Training Results Analysis page: Analysis of training results and model performance."""

from typing import cast

import streamlit as st
from stopuhr import stopwatch

from entropice.dashboard.plots.hyperparameter_analysis import (
    render_binned_parameter_space,
    render_confusion_matrix_heatmap,
    render_confusion_matrix_map,
    render_espa_binned_parameter_space,
    render_multi_metric_comparison,
    render_parameter_correlation,
    render_parameter_distributions,
    render_performance_summary,
    render_top_configurations,
)
from entropice.dashboard.utils.formatters import format_metric_name
from entropice.dashboard.utils.loaders import TrainingResult, load_all_training_results
from entropice.dashboard.utils.stats import CVResultsStatistics
from entropice.utils.types import GridConfig


def render_analysis_settings_sidebar(training_results: list[TrainingResult]) -> tuple[TrainingResult, str, str, int]:
    """Render sidebar for training run and analysis settings selection.

    Args:
        training_results: List of available TrainingResult objects.

    Returns:
        Tuple of (selected_result, selected_metric, refit_metric, top_n).

    """
    st.header("Select Training Run")

    # Create selection options with task-first naming
    training_options = {tr.display_info.get_display_name("task_first"): tr for tr in training_results}

    selected_name = st.selectbox(
        "Training Run",
        options=list(training_options.keys()),
        index=0,
        help="Select a training run to analyze",
        key="training_run_select",
    )

    selected_result = cast(TrainingResult, training_options[selected_name])

    st.divider()

    # Metric selection for detailed analysis
    st.subheader("Analysis Settings")

    available_metrics = selected_result.available_metrics

    # Try to get refit metric from settings
    refit_metric = "f1" if selected_result.settings.task == "binary" else "f1_weighted"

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
        key="metric_select",
    )

    # Top N configurations
    top_n = st.slider(
        "Top N Configurations",
        min_value=5,
        max_value=50,
        value=10,
        step=5,
        help="Number of top configurations to display",
        key="top_n_slider",
    )

    return selected_result, selected_metric, refit_metric, top_n


def render_run_information(selected_result: TrainingResult, refit_metric):
    """Render training run configuration overview.

    Args:
        selected_result: The selected TrainingResult object.
        refit_metric: The refit metric used for model selection.

    """
    st.header("📋 Run Information")

    grid_config = GridConfig.from_grid_level(f"{selected_result.settings.grid}{selected_result.settings.level}")  # ty:ignore[invalid-argument-type]

    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("Task", selected_result.settings.task.capitalize())
    with col2:
        st.metric("Target", selected_result.settings.target.capitalize())
    with col3:
        st.metric("Grid", grid_config.display_name)
    with col4:
        st.metric("Model", selected_result.settings.model.upper())
    with col5:
        st.metric("Trials", len(selected_result.results))

    st.caption(f"**Refit Metric:** {format_metric_name(refit_metric)}")


def render_test_metrics_section(selected_result: TrainingResult):
    """Render test metrics overview showing final model performance.

    Args:
        selected_result: The selected TrainingResult object.

    """
    st.header("🎯 Test Set Performance")
    st.caption("Performance metrics on the held-out test set (best model from hyperparameter search)")

    test_metrics = selected_result.metrics

    if not test_metrics:
        st.warning("No test metrics available for this training run.")
        return

    # Display metrics in columns based on task type
    task = selected_result.settings.task

    if task == "binary":
        # Binary classification metrics
        col1, col2, col3, col4, col5 = st.columns(5)

        with col1:
            st.metric("Accuracy", f"{test_metrics.get('accuracy', 0):.4f}")
        with col2:
            st.metric("F1 Score", f"{test_metrics.get('f1', 0):.4f}")
        with col3:
            st.metric("Precision", f"{test_metrics.get('precision', 0):.4f}")
        with col4:
            st.metric("Recall", f"{test_metrics.get('recall', 0):.4f}")
        with col5:
            st.metric("Jaccard", f"{test_metrics.get('jaccard', 0):.4f}")
    else:
        # Multiclass metrics
        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Accuracy", f"{test_metrics.get('accuracy', 0):.4f}")
        with col2:
            st.metric("F1 (Macro)", f"{test_metrics.get('f1_macro', 0):.4f}")
        with col3:
            st.metric("F1 (Weighted)", f"{test_metrics.get('f1_weighted', 0):.4f}")

        col4, col5, col6 = st.columns(3)

        with col4:
            st.metric("Precision (Macro)", f"{test_metrics.get('precision_macro', 0):.4f}")
        with col5:
            st.metric("Precision (Weighted)", f"{test_metrics.get('precision_weighted', 0):.4f}")
        with col6:
            st.metric("Recall (Macro)", f"{test_metrics.get('recall_macro', 0):.4f}")

        col7, col8, col9 = st.columns(3)

        with col7:
            st.metric("Jaccard (Micro)", f"{test_metrics.get('jaccard_micro', 0):.4f}")
        with col8:
            st.metric("Jaccard (Macro)", f"{test_metrics.get('jaccard_macro', 0):.4f}")
        with col9:
            st.metric("Jaccard (Weighted)", f"{test_metrics.get('jaccard_weighted', 0):.4f}")


def render_cv_statistics_section(selected_result, selected_metric):
    """Render cross-validation statistics for selected metric.

    Args:
        selected_result: The selected TrainingResult object.
        selected_metric: The metric to display statistics for.

    """
    st.header("📈 Cross-Validation Statistics")
    st.caption("Performance during hyperparameter search (averaged across CV folds)")

    from entropice.dashboard.utils.stats import CVMetricStatistics

    cv_stats = CVMetricStatistics.compute(selected_result, selected_metric)

    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.metric("Best Score", f"{cv_stats.best_score:.4f}")

    with col2:
        st.metric("Mean Score", f"{cv_stats.mean_score:.4f}")

    with col3:
        st.metric("Std Dev", f"{cv_stats.std_score:.4f}")

    with col4:
        st.metric("Worst Score", f"{cv_stats.worst_score:.4f}")

    with col5:
        st.metric("Median Score", f"{cv_stats.median_score:.4f}")

    if cv_stats.mean_cv_std is not None:
        st.info(f"**Mean CV Std:** {cv_stats.mean_cv_std:.4f} - Average standard deviation across CV folds")

    # Compare with test metric if available
    if selected_metric in selected_result.metrics:
        test_score = selected_result.metrics[selected_metric]
        st.divider()
        st.subheader("CV vs Test Performance")

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Best CV Score", f"{cv_stats.best_score:.4f}")
        with col2:
            st.metric("Test Score", f"{test_score:.4f}")
        with col3:
            delta = test_score - cv_stats.best_score
            delta_pct = (delta / cv_stats.best_score * 100) if cv_stats.best_score != 0 else 0
            st.metric("Difference", f"{delta:+.4f}", delta=f"{delta_pct:+.2f}%")

        if abs(delta) > cv_stats.std_score:
            st.warning(
                "⚠️ Test performance differs significantly from CV performance. "
                "This may indicate overfitting or data distribution mismatch."
            )


def render_confusion_matrix_section(selected_result: TrainingResult):
    """Render confusion matrix visualization and analysis.

    Args:
        selected_result: The selected TrainingResult object.

    """
    st.header("🎲 Confusion Matrix")
    st.caption("Detailed breakdown of predictions on the test set")

    if selected_result.confusion_matrix is None:
        st.warning("No confusion matrix available for this training run.")
        return

    render_confusion_matrix_heatmap(selected_result.confusion_matrix, selected_result.settings.task)


def render_parameter_space_section(selected_result, selected_metric):
    """Render parameter space analysis section.

    Args:
        selected_result: The selected TrainingResult object.
        selected_metric: The metric to analyze parameters against.

    """
    st.header("🔍 Parameter Space Analysis")

    # Compute CV results statistics
    cv_results_stats = CVResultsStatistics.compute(selected_result)

    # Show parameter space summary
    with st.expander("📋 Parameter Space Summary", expanded=False):
        param_summary_df = cv_results_stats.parameters_to_dataframe()
        if not param_summary_df.empty:
            st.dataframe(param_summary_df, hide_index=True, width="stretch")
        else:
            st.info("No parameter information available.")

    results = selected_result.results
    settings = selected_result.settings

    # Parameter distributions
    st.subheader("📈 Parameter Distributions")
    render_parameter_distributions(results, settings)

    # Binned parameter space plots
    st.subheader("🎨 Binned Parameter Space")

    # Check if this is an ESPA model and show ESPA-specific plots
    model_type = settings.model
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


def render_data_export_section(results, selected_result):
    """Render data export section with download buttons.

    Args:
        results: DataFrame with CV results.
        selected_result: The selected TrainingResult object.

    """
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
            )

        with col2:
            # Download settings as JSON
            import json

            settings_dict = {
                "task": selected_result.settings.task,
                "grid": selected_result.settings.grid,
                "level": selected_result.settings.level,
                "model": selected_result.settings.model,
                "cv_splits": selected_result.settings.cv_splits,
                "classes": selected_result.settings.classes,
            }
            settings_json = json.dumps(settings_dict, indent=2)
            st.download_button(
                label="⚙️ Download Settings (JSON)",
                data=settings_json,
                file_name=f"{selected_result.path.name}_settings.json",
                mime="application/json",
            )

        # Show raw data preview
        st.subheader("Raw Data Preview")
        st.dataframe(results.head(100), width="stretch")


def render_training_analysis_page():
    """Render the Training Results Analysis page of the dashboard."""
    st.title("🦾 Training Results Analysis")

    st.markdown(
        """
        Analyze training results, hyperparameter search performance, and model configurations.
        Select a training run from the sidebar to explore detailed metrics and parameter analysis.
        """
    )

    # Load all available training results
    training_results = load_all_training_results()

    if not training_results:
        st.warning("No training results found. Please run some training experiments first.")
        st.info("Run training using: `pixi run python -m entropice.ml.training`")
        return

    st.success(f"Found **{len(training_results)}** training result(s)")

    st.divider()

    # Sidebar: Training run selection
    with st.sidebar:
        selection_result = render_analysis_settings_sidebar(training_results)
        if selection_result[0] is None:
            return
        selected_result, selected_metric, refit_metric, top_n = selection_result

    # Main content area
    results = selected_result.results
    settings = selected_result.settings

    # Run Information
    render_run_information(selected_result, refit_metric)

    st.divider()

    # Test Metrics Section
    render_test_metrics_section(selected_result)

    st.divider()

    # Confusion Matrix Section
    render_confusion_matrix_section(selected_result)

    st.divider()

    # Performance Summary Section
    st.header("📊 CV Performance Overview")
    st.caption("Summary of hyperparameter search results across all configurations")
    render_performance_summary(results, refit_metric)

    st.divider()

    # Confusion Matrix Map Section
    st.header("🗺️ Prediction Results Map")
    render_confusion_matrix_map(selected_result.path, settings)

    st.divider()

    # Cross-Validation Statistics
    render_cv_statistics_section(selected_result, selected_metric)

    st.divider()

    # Parameter Space Analysis
    render_parameter_space_section(selected_result, selected_metric)

    st.divider()

    # Parameter Correlation
    st.header("🔗 Parameter Correlation")
    render_parameter_correlation(results, selected_metric)

    st.divider()

    # Multi-Metric Comparison
    if len(selected_result.available_metrics) >= 2:
        st.header("📊 Multi-Metric Comparison")
        render_multi_metric_comparison(results)
        st.divider()

    # Top Configurations
    st.header("🏆 Top Performing Configurations")
    render_top_configurations(results, selected_metric, top_n)

    st.divider()

    # Raw Data Export
    render_data_export_section(results, selected_result)

    st.balloons()
    stopwatch.summary()
