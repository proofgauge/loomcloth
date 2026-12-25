# Loomcloth delivery — V16 appearance, exact V4 144-frame geometry
- `preview-v16.mp4`: 6 seconds, 24 fps; `data/frames_*.npz`: complete actual raw and explicit body/fray meshes (ordered parts, each <50 MB), `data/manifest.json`: hashes and format.
- Units metres: X right, Y up (hanging Y negative), Z depth; nominal 18 m drop × 9 m width, 0.09 m authored world-Z shell.
- NPZ body face region 0 = front, 1 = back, 2 = edge cap; body/fray UVs and separate actual fibre triangles included, frame-local indices and offsets.
- `python delivery.py verify` verifies all 144; `python delivery.py join whole.npz` reconstructs one complete NPZ; `python delivery.py frame 72 frame072.npz` extracts a frame.
- `blender -b --offline-mode --python render_delivery.py -- --frame 72 --out frame072.png --blend frame072.blend` opens actual meshes using unchanged V16 appearance.
- `python delivery.py raw poses.npz` restores exact raw V4 source; `python regenerate.py --output rebuilt` regenerates offline from included inputs.
- Requires Python 3.12 + NumPy 2.3.5 for generation/verification, Blender 4.3.2 for offline display/render; no paid service, downloads or secrets required at runtime.
- Material: original authored procedural colour/roughness, no third-party texture or photos; code MIT (LICENSE).
