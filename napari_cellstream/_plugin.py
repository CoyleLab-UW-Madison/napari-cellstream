"""
napari_cellstream._plugin

npe2 widget entry point (`napari.yaml` -> `make_spectral_widget`).
Auto-detects CUDA or Apple Silicon (`mps`) acceleration, applies the PyTorch-to-NumPy
napari layer adapter (`patch_napari_for_torch`), and mounts `SpectralWidget`.
"""

import logging
import os
from typing import Any, Optional

from napari import current_viewer

logger = logging.getLogger(__name__)

_USE_GPU: Optional[bool] = None


def make_spectral_widget(viewer: Optional[Any] = None) -> Any:
    """Instantiate and return the dockable `SpectralWidget` for the active napari viewer."""
    global _USE_GPU

    # Resolve the active napari viewer when npe2 does not inject one directly
    logger.info("make_spectral_widget called. viewer passed? %s", viewer is not None)
    if viewer is None:
        viewer = current_viewer()
        if viewer is None:
            raise RuntimeError("No active viewer found via napari.current_viewer()")

    # Auto-enable GPU acceleration whenever CUDA or Apple Silicon MPS is available
    if _USE_GPU is None:
        try:
            from cellstream.utils import get_compute_device

            _USE_GPU = get_compute_device(use_gpu=True).type != "cpu"
        except Exception:
            import torch

            _USE_GPU = bool(
                torch.cuda.is_available()
                or (hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
            )

    # Display a lightweight splash image while loading heavy PyTorch and matplotlib modules
    from qtpy.QtCore import Qt
    from qtpy.QtGui import QPixmap
    from qtpy.QtWidgets import QApplication, QSplashScreen

    splash = None
    splash_path = os.path.join(os.path.dirname(__file__), "splash.png")
    if os.path.exists(splash_path):
        pixmap = QPixmap(splash_path)

        # Scale splash banner to half the primary monitor width
        app = QApplication.instance()
        if app:
            screen_geom = app.primaryScreen().availableGeometry()
            target_width = int(screen_geom.width() * 0.5)
            if target_width > 100:
                pixmap = pixmap.scaledToWidth(target_width, Qt.SmoothTransformation)

        splash = QSplashScreen(pixmap, Qt.WindowStaysOnTopHint)
        splash.show()
        splash.repaint()

        if app:
            app.processEvents()
        else:
            QApplication.processEvents()

    # Register the PyTorch-to-NumPy layer adapter so napari can display Tensor outputs directly
    try:
        from cellstream.viz import patch_napari_for_torch

        patch_napari_for_torch()
        logger.info("Applied cellstream.viz.patch_napari_for_torch()")
    except ImportError:
        logger.warning("Could not import cellstream.viz.patch_napari_for_torch()")
    except Exception as exc:
        logger.error("Failed to apply torch patch: %s", exc)

    from .spectral_analyzer import SpectralWidget

    widget = SpectralWidget(viewer, use_gpu=_USE_GPU)

    if splash:
        splash.finish(widget)

    return widget
