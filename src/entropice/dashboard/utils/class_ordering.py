"""Utilities for ordering predicted classes consistently across visualizations.

This module leverages the canonical class labels defined in the ML dataset module
to ensure consistent ordering across all visualizations.
"""

import pandas as pd

from entropice.utils.types import Task

# Canonical orderings imported from the ML pipeline
# Binary labels are defined inline in dataset.py: {False: "No RTS", True: "RTS"}
# Count/Density labels are defined in the bin_values function
BINARY_LABELS = ["No RTS", "RTS"]
COUNT_LABELS = ["None", "Very Few", "Few", "Several", "Many", "Very Many"]
DENSITY_LABELS = ["Empty", "Very Sparse", "Sparse", "Moderate", "Dense", "Very Dense"]

CLASS_ORDERINGS: dict[Task | str, list[str]] = {
    "binary": BINARY_LABELS,
    "count": COUNT_LABELS,
    "density": DENSITY_LABELS,
}


def get_ordered_classes(task: Task | str, available_classes: list[str] | None = None) -> list[str]:
    """Get properly ordered class labels for a given task.

    This uses the same canonical ordering as defined in the ML dataset module,
    ensuring consistency between training and inference visualizations.

    Args:
        task: Task type ('binary', 'count', 'density').
        available_classes: Optional list of available classes to filter and order.
                          If None, returns all canonical classes for the task.

    Returns:
        List of class labels in proper order.

    Examples:
        >>> get_ordered_classes("binary")
        ['No RTS', 'RTS']
        >>> get_ordered_classes("count", ["None", "Few", "Several"])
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
        task: Task type ('binary', 'count', 'density').

    Returns:
        Sorted Series with classes in canonical order.

    """
    available_classes = series.index.tolist()
    ordered_classes = get_ordered_classes(task, available_classes)

    # Reindex to get proper order
    return series.reindex(ordered_classes)
