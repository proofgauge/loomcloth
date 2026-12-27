"""Transfer a cloth sequence to a self-contained Blender file with absolute shape keys."""

import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sequence import Track


def zup(p):
    return np.ascontiguousarray(p[:, [0, 2, 1]] * [1, -1, 1], dtype="f")


def add_part(t, j):
    item = t.layout[j]
    p, faces, uv = t.part(item["name"])
    _, _, dye, mat = t.static[j]
    data = bpy.data.meshes.new(item["name"])
    data.from_pydata(zup(p[0]).tolist(), [], faces.tolist(), shade_flat=False)
    data.update()
    obj = bpy.data.objects.new(item["name"], data)
    bpy.context.collection.objects.link(obj)
    tex = data.uv_layers.new(name="MaterialUV")
    tex.data.foreach_set("uv", np.ascontiguousarray(uv[faces.ravel(), :2]).ravel())
    attr = data.color_attributes.new(name="Fibre", type="FLOAT_COLOR", domain="POINT")
    attr.data.foreach_set("color", np.column_stack((dye, np.ones(len(dye), "f"))).ravel())
    types = data.attributes.new("Region", "INT", "FACE")
    types.data.foreach_set("value", mat)
    shade = bpy.data.materials.new(item["name"])
    shade.use_nodes = True
    tree = shade.node_tree
    bs = tree.nodes.get("Principled BSDF")
    source = tree.nodes.new("ShaderNodeVertexColor")
    source.layer_name = "Fibre"
    tree.links.new(source.outputs["Color"], bs.inputs["Base Color"])
    bs.inputs["Roughness"].default_value = 0.89
    bs.inputs["Sheen Weight"].default_value = 0.18 if item["cloth"] else 0.02
    data.materials.append(shade)
    if np.all(p == p[0]):
        return obj
    basis = obj.shape_key_add(name="Frame 000", from_mix=False)
    keys = data.shape_keys
    keys.use_relative = False
    basis.interpolation = "KEY_LINEAR"
    for k in range(1, len(p)):
        key = obj.shape_key_add(name=f"Frame {k:03d}", from_mix=False)
        key.interpolation = "KEY_LINEAR"
        key.data.foreach_set("co", zup(p[k]).ravel())
    for k, key in enumerate(keys.key_blocks):
        keys.eval_time = key.frame
        keys.keyframe_insert("eval_time", frame=k + 1)
    return obj


def validate(track, ids):
    src = bpy.context.scene
    worst = 0.0
    for i in (0, len(track) // 3, len(track) // 2, len(track) - 1):
        src.frame_set(i + 1)
        deps = bpy.context.evaluated_depsgraph_get()
        for name in ids:
            p, tri, _uv = track.part(name)
            after = bpy.data.objects[name].evaluated_get(deps).data
            v = np.empty_like(p[i])
            after.vertices.foreach_get("co", v.ravel())
            diff = np.max(np.abs(v - zup(p[i])))
            worst = max(worst, float(diff))
            if not (diff <= 0.00001 and len(after.polygons) == len(tri)):
                raise ValueError((name, i, diff))
    src.frame_set(1)
    print("Readback error in metres", worst, flush=True)


def build(path, out, whole=False):
    t = Track(path)
    if out.exists():
        raise FileExistsError(out)
    if out.suffix != ".blend":
        raise ValueError("expected .blend")
    out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    src = bpy.context.scene
    src.unit_settings.system = "METRIC"
    src.render.fps = 24
    src.frame_start = 1
    src.frame_end = len(t)
    names = []
    for j, item in enumerate(t.layout):
        if item["cloth"] or whole:
            names.append(add_part(t, j).name)
    validate(t, names)
    bpy.ops.wm.save_as_mainfile(filepath=str(out.resolve()))
    bpy.ops.wm.open_mainfile(filepath=str(out.resolve()))
    validate(t, names)


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1 :]
    build(Path(args[0]), Path(args[1]), "--whole" in args)
