"""LipSync 2D — Krita 5.x native lip-sync Docker plugin."""

from __future__ import annotations

try:
    from krita import DockWidgetFactory, DockWidgetFactoryBase, Krita

    from .docker import LipSync2DDocker

    _dock_pos = getattr(getattr(DockWidgetFactoryBase, "DockPosition", DockWidgetFactoryBase), "DockRight")
    Krita.instance().addDockWidgetFactory(
        DockWidgetFactory("krita_lipsync_2d", _dock_pos, LipSync2DDocker)
    )
except ImportError:
    pass
