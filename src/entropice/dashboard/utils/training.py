"""Training utilities for dashboard."""

import pickle

import numpy as np
import pandas as pd
import streamlit as st
import xarray as xr

from entropice.dashboard.utils.data import TrainingResult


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


def get_available_metrics(results: pd.DataFrame) -> list[str]:
    """Get list of available metrics from results.

    Args:
        results: DataFrame with CV results.

    Returns:
        List of metric names (without 'mean_test_' prefix).

    """
    score_cols = [col for col in results.columns if col.startswith("mean_test_")]
    return [col.replace("mean_test_", "") for col in score_cols]


def load_best_model(result: TrainingResult):
    """Load the best model from a training result.

    Args:
        result: TrainingResult object.

    Returns:
        The loaded model object, or None if loading fails.

    """
    model_file = result.path / "best_estimator_model.pkl"
    if not model_file.exists():
        return None

    try:
        with open(model_file, "rb") as f:
            model = pickle.load(f)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None


def load_model_state(result: TrainingResult) -> xr.Dataset | None:
    """Load the model state from a training result.

    Args:
        result: TrainingResult object.

    Returns:
        xarray Dataset with model state, or None if not available.

    """
    state_file = result.path / "best_estimator_state.nc"
    if not state_file.exists():
        return None

    try:
        state = xr.open_dataset(state_file, engine="h5netcdf")
        return state
    except Exception as e:
        st.error(f"Error loading model state: {e}")
        return None


def load_predictions(result: TrainingResult) -> pd.DataFrame | None:
    """Load predictions from a training result.

    Args:
        result: TrainingResult object.

    Returns:
        DataFrame with predictions, or None if not available.

    """
    preds_file = result.path / "predicted_probabilities.parquet"
    if not preds_file.exists():
        return None

    try:
        preds = pd.read_parquet(preds_file)
        return preds
    except Exception as e:
        st.error(f"Error loading predictions: {e}")
        return None


def get_parameter_space_summary(results: pd.DataFrame) -> pd.DataFrame:
    """Get summary of parameter space explored.

    Args:
        results: DataFrame with CV results.

    Returns:
        DataFrame with parameter ranges and statistics.

    """
    param_cols = [col for col in results.columns if col.startswith("param_") and col != "params"]

    summary_data = []
    for param_col in param_cols:
        param_name = param_col.replace("param_", "")
        param_values = results[param_col].dropna()

        if pd.api.types.is_numeric_dtype(param_values):
            summary_data.append(
                {
                    "Parameter": param_name,
                    "Type": "Numeric",
                    "Min": f"{param_values.min():.2e}",
                    "Max": f"{param_values.max():.2e}",
                    "Mean": f"{param_values.mean():.2e}",
                    "Unique Values": param_values.nunique(),
                }
            )
        else:
            unique_vals = param_values.unique()
            summary_data.append(
                {
                    "Parameter": param_name,
                    "Type": "Categorical",
                    "Min": "-",
                    "Max": "-",
                    "Mean": "-",
                    "Unique Values": len(unique_vals),
                }
            )

    return pd.DataFrame(summary_data)


def get_cv_statistics(results: pd.DataFrame, metric: str) -> dict:
    """Get cross-validation statistics for a metric.

    Args:
        results: DataFrame with CV results.
        metric: Metric name (without 'mean_test_' prefix).

    Returns:
        Dictionary with CV statistics.

    """
    score_col = f"mean_test_{metric}"
    std_col = f"std_test_{metric}"

    if score_col not in results.columns:
        return {}

    stats = {
        "best_score": results[score_col].max(),
        "mean_score": results[score_col].mean(),
        "std_score": results[score_col].std(),
        "worst_score": results[score_col].min(),
        "median_score": results[score_col].median(),
    }

    if std_col in results.columns:
        stats["mean_cv_std"] = results[std_col].mean()

    return stats


def prepare_results_for_plotting(results: pd.DataFrame, k_bin_width: int = 40) -> pd.DataFrame:
    """Prepare results dataframe with binned columns for plotting.

    Args:
        results: DataFrame with CV results.
        k_bin_width: Width of bins for initial_K parameter.

    Returns:
        DataFrame with added binned columns.

    """
    results_copy = results.copy()

    # Check if we have the parameters
    if "param_initial_K" in results.columns:
        # Bin initial_K
        k_values = results["param_initial_K"].dropna()
        if len(k_values) > 0:
            k_min = k_values.min()
            k_max = k_values.max()
            k_bins = range(int(k_min), int(k_max) + k_bin_width, k_bin_width)
            results_copy["initial_K_binned"] = pd.cut(results["param_initial_K"], bins=k_bins, right=False)

    if "param_eps_cl" in results.columns:
        # Create logarithmic bins for eps_cl
        eps_cl_values = results["param_eps_cl"].dropna()
        if len(eps_cl_values) > 0 and eps_cl_values.min() > 0:
            eps_cl_min = eps_cl_values.min()
            eps_cl_max = eps_cl_values.max()
            eps_cl_bins = np.logspace(np.log10(eps_cl_min), np.log10(eps_cl_max), num=10)
            results_copy["eps_cl_binned"] = pd.cut(results["param_eps_cl"], bins=eps_cl_bins)

    if "param_eps_e" in results.columns:
        # Create logarithmic bins for eps_e
        eps_e_values = results["param_eps_e"].dropna()
        if len(eps_e_values) > 0 and eps_e_values.min() > 0:
            eps_e_min = eps_e_values.min()
            eps_e_max = eps_e_values.max()
            eps_e_bins = np.logspace(np.log10(eps_e_min), np.log10(eps_e_max), num=10)
            results_copy["eps_e_binned"] = pd.cut(results["param_eps_e"], bins=eps_e_bins)

    return results_copy
