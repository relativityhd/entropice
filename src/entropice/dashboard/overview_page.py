"""Overview page: List of available result directories with some summary statistics."""

from datetime import datetime

import pandas as pd
import streamlit as st

from entropice.dashboard.utils.data import load_all_training_results


def render_overview_page():
    """Render the Overview page of the dashboard."""
    st.title("🏡 Training Results Overview")

    training_results = load_all_training_results()

    if not training_results:
        st.warning("No training results found. Please run some training experiments first.")
        return

    st.write(f"Found **{len(training_results)}** training result(s)")

    # Summary statistics at the top
    st.subheader("Summary Statistics")
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        tasks = {tr.settings.get("task", "Unknown") for tr in training_results}
        st.metric("Tasks", len(tasks))

    with col2:
        grids = {tr.settings.get("grid", "Unknown") for tr in training_results}
        st.metric("Grid Types", len(grids))

    with col3:
        models = {tr.settings.get("model", "Unknown") for tr in training_results}
        st.metric("Model Types", len(models))

    with col4:
        latest = training_results[0]  # Already sorted by creation time
        latest_date = datetime.fromtimestamp(latest.created_at).strftime("%Y-%m-%d")
        st.metric("Latest Run", latest_date)

    st.divider()

    # Detailed results table
    st.subheader("Training Results")

    # Build a summary dataframe
    summary_data = []
    for tr in training_results:
        # Extract best scores from the results dataframe
        score_cols = [col for col in tr.results.columns if col.startswith("mean_test_")]

        best_scores = {}
        for col in score_cols:
            metric_name = col.replace("mean_test_", "")
            best_score = tr.results[col].max()
            best_scores[metric_name] = best_score

        # Get primary metric (usually the first one or accuracy)
        primary_metric = (
            "accuracy"
            if "mean_test_accuracy" in tr.results.columns
            else score_cols[0].replace("mean_test_", "")
            if score_cols
            else "N/A"
        )
        primary_score = best_scores.get(primary_metric, 0.0)

        summary_data.append(
            {
                "Date": datetime.fromtimestamp(tr.created_at).strftime("%Y-%m-%d %H:%M"),
                "Task": tr.settings.get("task", "Unknown"),
                "Grid": tr.settings.get("grid", "Unknown"),
                "Level": tr.settings.get("level", "Unknown"),
                "Model": tr.settings.get("model", "Unknown"),
                f"Best {primary_metric.title()}": f"{primary_score:.4f}",
                "Trials": len(tr.results),
                "Path": str(tr.path.name),
            }
        )

    summary_df = pd.DataFrame(summary_data)

    # Display with color coding for best scores
    st.dataframe(
        summary_df,
        width="stretch",
        hide_index=True,
    )

    st.divider()

    # Expandable details for each result
    st.subheader("Detailed Results")

    for tr in training_results:
        with st.expander(tr.get_display_name("task_first")):
            col1, col2 = st.columns([1, 2])

            with col1:
                st.write("**Configuration:**")
                st.write(f"- **Task:** {tr.settings.get('task', 'Unknown')}")
                st.write(f"- **Grid:** {tr.settings.get('grid', 'Unknown')}")
                st.write(f"- **Level:** {tr.settings.get('level', 'Unknown')}")
                st.write(f"- **Model:** {tr.settings.get('model', 'Unknown')}")
                st.write(f"- **CV Splits:** {tr.settings.get('cv_splits', 'Unknown')}")
                st.write(f"- **Classes:** {tr.settings.get('classes', 'Unknown')}")

                st.write("\n**Files:**")
                st.write("- 📊 search_results.parquet")
                st.write("- 🧮 best_estimator_state.nc")
                st.write("- 🎯 predicted_probabilities.parquet")
                st.write("- ⚙️ search_settings.toml")

            with col2:
                st.write("**Best Scores:**")

                # Extract all test scores
                score_cols = [col for col in tr.results.columns if col.startswith("mean_test_")]

                if score_cols:
                    metric_data = []
                    for col in score_cols:
                        metric_name = col.replace("mean_test_", "").title()
                        best_score = tr.results[col].max()
                        mean_score = tr.results[col].mean()
                        std_score = tr.results[col].std()

                        metric_data.append(
                            {
                                "Metric": metric_name,
                                "Best": f"{best_score:.4f}",
                                "Mean": f"{mean_score:.4f}",
                                "Std": f"{std_score:.4f}",
                            }
                        )

                    metric_df = pd.DataFrame(metric_data)
                    st.dataframe(metric_df, width="stretch", hide_index=True)
                else:
                    st.write("No test scores found in results.")

                # Show parameter space explored
                if "initial_K" in tr.results.columns:  # Common parameter
                    st.write("\n**Parameter Ranges Explored:**")
                    for param in ["initial_K", "eps_cl", "eps_e"]:
                        if param in tr.results.columns:
                            min_val = tr.results[param].min()
                            max_val = tr.results[param].max()
                            unique_vals = tr.results[param].nunique()
                            st.write(f"- **{param}:** {unique_vals} values ({min_val:.2e} to {max_val:.2e})")

            st.write(f"\n**Path:** `{tr.path}`")
