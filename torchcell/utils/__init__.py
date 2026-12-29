"""General-purpose utility helpers for torchcell."""

# torchcell/utils/__init__.py
from .file_lock import FileLockHelper
from .paths import asset_images_dir, experiment_results_dir, experiment_root, repo_root
from .utils import (
    MAX_HEIGHT_MM,
    PANEL_WIDTHS_MM,
    PAPER_RC,
    PLOT_PALETTE,
    PLOT_PALETTE_FILL,
    PLOT_PALETTE_NAMES,
    REPRESENTATION_DISPLAY_NAMES,
    TEXT_CLEARANCE_MM,
    apply_paper_style,
    assert_text_clearance,
    display_label,
    format_scientific_notation,
    mm_to_in,
    panel_label,
    savefig_true_size_svg,
    text_clearance_findings,
)

__all__ = [
    "FileLockHelper",
    "repo_root",
    "experiment_root",
    "experiment_results_dir",
    "asset_images_dir",
    "format_scientific_notation",
    "savefig_true_size_svg",
    "mm_to_in",
    "PANEL_WIDTHS_MM",
    "MAX_HEIGHT_MM",
    "PLOT_PALETTE",
    "PLOT_PALETTE_NAMES",
    "PLOT_PALETTE_FILL",
    "REPRESENTATION_DISPLAY_NAMES",
    "PAPER_RC",
    "apply_paper_style",
    "display_label",
    "panel_label",
    "TEXT_CLEARANCE_MM",
    "text_clearance_findings",
    "assert_text_clearance",
]
