"""loomcloth - procedural cloth, silk and banner physics renderer."""

from __future__ import annotations

from loomcloth.physics import PIN_MODES, Cloth, ClothParams, Collider, pin_mask
from loomcloth.scene import PRESET_NAMES, PRESETS, RenderSpec, Scene, iter_animation, render_still

__version__ = "1.0.0"

__all__ = [
    "PIN_MODES",
    "PRESETS",
    "PRESET_NAMES",
    "Cloth",
    "ClothParams",
    "Collider",
    "RenderSpec",
    "Scene",
    "__version__",
    "iter_animation",
    "pin_mask",
    "render_still",
]
