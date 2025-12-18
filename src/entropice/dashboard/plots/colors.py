"""Color related utilities for dashboard plots.

Color palettes from https://python-graph-gallery.com/color-palette-finder/

Material palettes:
- amber_material
- blue_grey_material
- blue_material
- brown_material
- cyan_material
- deep_orange_material
- deep_purple_material
- green_material
- grey_material
- indigo_material
- light_blue_material
- light_green_material
- lime_material
- orange_material
- pink_material
- purple_material
- red_material
- teal_material
- yellow_material
"""

import matplotlib.colors as mcolors
from pypalettes import load_cmap


def get_cmap(variable: str) -> mcolors.Colormap:
    """Get a color palette by a "data" variable.

    Each variable (meaning of the data) should be associated with another color palette when plotting.
    This function should help to standardize the color palettes used for each variable type.

    The variable can be any string, descriptive names are recommended.

    Args:
        variable: The variable to load a palette for.

    Returns:
        A list of hex color strings.

    """
    material_palettes = [
        "amber_material",
        "blue_grey_material",
        "blue_material",
        "brown_material",
        "cyan_material",
        "deep_orange_material",
        "deep_purple_material",
        "green_material",
        "grey_material",
        "indigo_material",
        "light_blue_material",
        "light_green_material",
        "lime_material",
        "orange_material",
        "pink_material",
        "purple_material",
        "red_material",
        "teal_material",
        "yellow_material",
    ]
    # Fuzzy map from variable type to palette name
    material_idx = sum(ord(c) for c in variable) % len(material_palettes)
    palette_name = material_palettes[material_idx]
    cmap = load_cmap(name=palette_name)
    return cmap


def get_palette(variable: str, n_colors: int) -> list[str]:
    """Get a color palette by a "data" variable.

    Each variable (meaning of the data) should be associated with another color palette when plotting.
    This function should help to standardize the color palettes used for each variable type.

    The variable can be any string, descriptive names are recommended.

    Args:
        variable: The variable to load a palette for.
        n_colors: The number of colors to return.

    Returns:
        A list of hex color strings.

    """
    cmap = get_cmap(variable).resampled(n_colors)
    colors = [mcolors.to_hex(cmap(i)) for i in range(cmap.N)]
    return colors
