import numpy as np
import pytest

from loomcloth import fabrics
from loomcloth.props import background, cylinder_mesh, sphere_mesh
from loomcloth.render import Camera, Material, rasterize, shade, vertex_ao, vertex_normals
from loomcloth.scene import PRESET_NAMES, PRESETS, RenderSpec, Scene, get_preset, pennant_active, render_still


def test_six_presets():
    assert len(PRESET_NAMES) == 6
    assert set(PRESET_NAMES) == {
        "royal-banner", "silk-curtain", "linen-sail", "velvet-stage", "war-pennant", "indigo-noren"
    }


def test_unknown_preset():
    with pytest.raises(ValueError):
        get_preset("denim")


@pytest.mark.parametrize("name", PRESET_NAMES)
def test_textures_valid(name):
    tex = PRESETS[name].texture()
    assert tex.ndim == 3 and tex.shape[2] == 3
    assert tex.min() >= 0 and tex.max() <= 1


def test_fabric_helpers():
    assert fabrics.royal_banner(64, 96).shape == (96, 64, 3)
    mask = fabrics._fleur_mask(64)
    assert mask.size == (64, 64)


@pytest.mark.parametrize("kind", ["hall", "window", "sea", "theatre", "dusk", "shop", "other"])
def test_backgrounds(kind):
    bg = background(kind, 40, 30)
    assert bg.shape == (30, 40, 3)
    assert bg.min() >= 0 and bg.max() <= 1


def test_prop_meshes():
    p, n, t = cylinder_mesh((0, 0, 0), (1, 0, 0), 0.1)
    assert len(p) == len(n) and t.max() < len(p)
    p, n, t = sphere_mesh((0, 0, 0), 0.2)
    assert np.allclose(np.linalg.norm(n, axis=1), 1.0)


def test_pennant_mask_is_swallowtail():
    m = pennant_active(40, 21)
    assert m[:, 0].all()
    assert m[-1, -1] and m[0, -1]
    assert not m[10, -1]


def test_rasterize_quad_and_depth():
    pos = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], float)
    tris = np.array([[0, 1, 2], [0, 2, 3]])
    attrs = np.concatenate([np.tile([0, 0, 1.0], (4, 1)), pos], 1)
    cam = Camera(eye=(0, 0, 4), target=(0, 0, 0), fov=40)
    img, cov, zb = rasterize(pos, tris, attrs, cam, 64, 64)
    assert cov[32, 32] and not cov[0, 0]
    assert np.isfinite(zb[32, 32])
    assert img.shape == (64, 64, 6)


def test_shade_outputs_range():
    pos = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], float)
    tris = np.array([[0, 1, 2], [0, 2, 3]])
    n = vertex_normals(pos, tris)
    ao = vertex_ao(pos, n, 2, 2, np.ones(4, bool))
    uv = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], float)
    attrs = np.concatenate([n, uv, ao[:, None], pos], 1)
    cam = Camera(eye=(0, 0, 4), target=(0, 0, 0))
    img, cov, _ = rasterize(pos, tris, attrs, cam, 48, 48)
    from loomcloth.render import Lighting

    col = shade(img, cov, cam, Material(sheen=0.3, translucency=0.3), Lighting(), None, 1.0)
    assert col.shape == (48, 48, 3)
    assert np.isfinite(col).all() and col.min() >= 0 and col.max() <= 1


@pytest.mark.parametrize("name", PRESET_NAMES)
def test_preset_still_renders(name):
    spec = RenderSpec(preset=name, width=160, height=120, supersample=1, quality="preview")
    img = render_still(spec, at=1.0)
    assert img.shape == (120, 160, 3)
    assert np.isfinite(img).all()
    assert img.std() > 0.02


def test_render_is_deterministic():
    spec = RenderSpec(preset="royal-banner", width=120, height=90, supersample=1, quality="preview")
    a = render_still(spec, at=0.8)
    b = render_still(spec, at=0.8)
    assert np.array_equal(a, b)


def test_scene_panels_and_overrides():
    sc = Scene(RenderSpec(preset="indigo-noren", quality="preview", wind_speed=1.5, stiffness=0.8))
    assert len(sc.panels) == 3
    assert sc.panels[0].cloth.params.wind_speed == 1.5
    sc2 = Scene(RenderSpec(preset="royal-banner", pin="drape-arch", quality="preview"))
    c = sc2.panels[0].cloth
    assert c.pinned.sum() == 2 and len(c.colliders) == 1


def test_frames_property():
    assert RenderSpec(duration=2.0, fps=24).frames == 48
