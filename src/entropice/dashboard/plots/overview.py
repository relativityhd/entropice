"""Visualization functions for the overview page.

This module contains reusable plotting functions for dataset analysis visualizations,
including sample counts, feature counts, and dataset statistics.
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def create_sample_count_heatmap(
    pivot_df: pd.DataFrame,
    target: str,
    colorscale: list[str] | None = None,
) -> go.Figure:
    """Create heatmap showing sample counts by grid and task.

    Args:
        pivot_df: Pivoted dataframe with Grid as index, Task as columns, and sample counts as values.
        target: Target dataset name for the title.
        colorscale: Optional color palette for the heatmap. If None, uses default Plotly colors.

    Returns:
        Plotly Figure object containing the heatmap visualization.

    """
    fig = px.imshow(
        pivot_df,
        labels={
            "x": "Task",
            "y": "Grid Configuration",
            "color": "Sample Count",
        },
        x=pivot_df.columns,
        y=pivot_df.index,
        color_continuous_scale=colorscale,
        aspect="auto",
        title=f"Target: {target}",
    )

    # Add text annotations
    fig.update_traces(text=pivot_df.values, texttemplate="%{text:,}", textfont_size=10)
    fig.update_layout(height=400)

    return fig


def create_sample_count_bar_chart(
    sample_df: pd.DataFrame,
    target_color_maps: dict[str, list[str]] | None = None,
) -> go.Figure:
    """Create bar chart showing sample counts by grid, target, and task.

    Args:
        sample_df: DataFrame with columns: Grid, Target, Task, Samples (Coverage).
        target_color_maps: Optional dictionary mapping target names ("rts", "mllabels") to color palettes.
            If None, uses default Plotly colors.

    Returns:
        Plotly Figure object containing the bar chart visualization.

    """
    # Create subplots manually to have better control over colors
    from plotly.subplots import make_subplots

    targets = sorted(sample_df["Target"].unique())
    tasks = sorted(sample_df["Task"].unique())

    fig = make_subplots(
        rows=1,
        cols=len(targets),
        subplot_titles=[f"Target: {target}" for target in targets],
        shared_yaxes=True,
    )

    for col_idx, target in enumerate(targets, 1):
        target_data = sample_df[sample_df["Target"] == target]
        # Get color palette for this target
        colors = target_color_maps.get(target, None) if target_color_maps else None

        for task_idx, task in enumerate(tasks):
            task_data = target_data[target_data["Task"] == task]
            color = colors[task_idx] if colors and task_idx < len(colors) else None

            # Create a unique legendgroup per task so colors are consistent
            fig.add_trace(
                go.Bar(
                    x=task_data["Grid"],
                    y=task_data["Samples (Coverage)"],
                    name=task,
                    marker_color=color,
                    legendgroup=task,  # Group by task name
                    showlegend=(col_idx == 1),  # Only show legend for first subplot
                ),
                row=1,
                col=col_idx,
            )

    fig.update_layout(
        title_text="Training Sample Counts by Grid Configuration and Target Dataset",
        barmode="group",
        height=500,
        showlegend=True,
    )

    fig.update_xaxes(tickangle=-45)
    fig.update_yaxes(title_text="Number of Samples", row=1, col=1)

    return fig


def create_feature_count_stacked_bar(
    breakdown_df: pd.DataFrame,
    source_color_map: dict[str, str] | None = None,
) -> go.Figure:
    """Create stacked bar chart showing feature counts by data source.

    Args:
        breakdown_df: DataFrame with columns: Grid, Data Source, Number of Features.
        source_color_map: Optional dictionary mapping data source names to specific colors.
            If None, uses default Plotly colors.

    Returns:
        Plotly Figure object containing the stacked bar chart visualization.

    """
    fig = px.bar(
        breakdown_df,
        x="Grid",
        y="Number of Features",
        color="Data Source",
        barmode="stack",
        title="Input Features by Data Source Across Grid Configurations",
        labels={
            "Grid": "Grid Configuration",
            "Number of Features": "Number of Features",
        },
        color_discrete_map=source_color_map,
        text_auto=False,
    )

    fig.update_layout(height=500, xaxis_tickangle=-45)

    return fig


def create_inference_cells_bar(
    comparison_df: pd.DataFrame,
    grid_colors: list[str] | None = None,
) -> go.Figure:
    """Create bar chart for inference cells by grid configuration.

    Args:
        comparison_df: DataFrame with columns: Grid, Inference Cells.
        grid_colors: Optional color palette for grid configurations. If None, uses default Plotly colors.

    Returns:
        Plotly Figure object containing the bar chart visualization.

    """
    fig = px.bar(
        comparison_df,
        x="Grid",
        y="Inference Cells",
        color="Grid",
        title="Spatial Coverage (Grid Cells with Complete Data)",
        labels={
            "Grid": "Grid Configuration",
            "Inference Cells": "Number of Cells",
        },
        color_discrete_sequence=grid_colors,
        text="Inference Cells",
    )

    fig.update_traces(texttemplate="%{text:,}", textposition="outside")
    fig.update_layout(xaxis_tickangle=-45, showlegend=False)

    return fig


def create_total_samples_bar(
    comparison_df: pd.DataFrame,
    grid_colors: list[str] | None = None,
) -> go.Figure:
    """Create bar chart for total samples by grid configuration.

    Args:
        comparison_df: DataFrame with columns: Grid, Total Samples.
        grid_colors: Optional color palette for grid configurations. If None, uses default Plotly colors.

    Returns:
        Plotly Figure object containing the bar chart visualization.

    """
    fig = px.bar(
        comparison_df,
        x="Grid",
        y="Total Samples",
        color="Grid",
        title="Training Samples (Binary Task)",
        labels={
            "Grid": "Grid Configuration",
            "Total Samples": "Number of Samples",
        },
        color_discrete_sequence=grid_colors,
        text="Total Samples",
    )

    fig.update_traces(texttemplate="%{text:,}", textposition="outside")
    fig.update_layout(xaxis_tickangle=-45, showlegend=False)

    return fig


def create_feature_breakdown_donut(
    grid_data: pd.DataFrame,
    grid_config: str,
    source_color_map: dict[str, str] | None = None,
) -> go.Figure:
    """Create donut chart for feature breakdown by data source for a specific grid.

    Args:
        grid_data: DataFrame with columns: Data Source, Number of Features.
        grid_config: Grid configuration name for the title.
        source_color_map: Optional dictionary mapping data source names to specific colors.
            If None, uses default Plotly colors.

    Returns:
        Plotly Figure object containing the donut chart visualization.

    """
    fig = px.pie(
        grid_data,
        names="Data Source",
        values="Number of Features",
        title=grid_config,
        hole=0.4,
        color_discrete_map=source_color_map,
        color="Data Source",
    )

    fig.update_traces(textposition="inside", textinfo="percent")
    fig.update_layout(showlegend=True, height=350)

    return fig


def create_feature_distribution_pie(
    breakdown_df: pd.DataFrame,
    source_color_map: dict[str, str] | None = None,
) -> go.Figure:
    """Create pie chart for feature distribution by data source.

    Args:
        breakdown_df: DataFrame with columns: Data Source, Number of Features.
        source_color_map: Optional dictionary mapping data source names to specific colors.
            If None, uses default Plotly colors.

    Returns:
        Plotly Figure object containing the pie chart visualization.

    """
    fig = px.pie(
        breakdown_df,
        names="Data Source",
        values="Number of Features",
        title="Feature Distribution by Data Source",
        hole=0.4,
        color_discrete_map=source_color_map,
        color="Data Source",
    )

    fig.update_traces(textposition="inside", textinfo="percent+label")

    return fig
