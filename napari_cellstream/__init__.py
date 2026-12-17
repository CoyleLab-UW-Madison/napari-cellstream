"""
napari_cellstream

Interactive napari plugin for pixel-level, single-cell, 3D volumetric, and
phase-field spectral analysis powered by `cellstream`.

Uses PEP 562 lazy attribute loading (`__getattr__`) so importing
`napari_cellstream` does not eagerly initialize Qt or GPU libraries before
napari opens the widget.
"""

from typing import Any

__version__ = "0.2.0"


def __getattr__(name: str) -> Any:
    """Lazily import Qt and GPU-backed plugin entry points on first attribute access."""
    if name == "SpectralWidget":
        from .spectral_analyzer import SpectralWidget

        return SpectralWidget
    if name == "make_spectral_widget":
        from ._plugin import make_spectral_widget

        return make_spectral_widget
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


__all__ = ["__version__", "SpectralWidget", "make_spectral_widget"]
