# Heavy curtain, visual-first V1 – preview, not adopted

A new research-only authored movement pass combines the S5D unequal fold field with a visible top-down opening. The approximately 18 m-high, gathered 9.76 m-wide (10.8 m material width) curtain uses a nominal 90 mm world-Z shell. This is not measured historical cloth, measured tear force or physical normal thickness. No main/runtime changes. Existing mathematical experiments remain separate and unchanged.

## Actual V1 images

![Own V1 midpoint](actual-v1/mid_072.png)

![Initial](render-visual/actual-v1-shell-3stills/frame_000.png) ![Midpoint](render-visual/actual-v1-shell-3stills/frame_072.png) ![Final](render-visual/actual-v1-shell-3stills/frame_143.png)

- Actual 144 samples, 24 fps / 6 s display; all 144 exported GLBs totaling 164,780,856 bytes. Pose generation 1.94 seconds, GLB generation 43.69 seconds (CPU-only; not render speed). Fully split final shape. Mid-surface is a monotone projected graph, compatible row-level seam; positive projected faces and nonnegative seam gaps in binary64 and float32. Independent scanline readback of 51,840 intersections per precision found zero interior overlap. Finite shell is an extrusion of the graph, not arbitrary 3D collision under dynamics. Yarn model and render-only stage are separate; continuous physical motion/cloth law not claimed. Full raw poses/GLB sequence held outside repository, SHA manifests included.
- Independent preview score 5.5/10, visual HOLD. Biggest defects: repetitive full-height folds/boardlike sections; smooth symmetric V with little local tear-tip curl; straight/identical free hem and dim noisy stage. New shape improves over old V3 but no final approval.
- Input hashes and exact output receipts: [poses](actual-v1/poses-evidence.json), [GLB manifest](actual-v1/glb/manifest.json), [CPU stills](render-visual/actual-v1-shell-3stills/evidence.json). Reproduction needs archived S5D `actual.npz` and S5C static `actual.npz` with exact hashes; not embedded in public repo. `heavy_tear.py poses --s5d PATH --static PATH --output NEW_DIRECTORY` then `heavy_tear.py export --poses NEW_DIRECTORY/poses.npz --output NEW_GLB_DIRECTORY`. Renderer `render-visual/render_heavy_v4.py`, requiring already available Blender Python for actual PBR stills.

## Separate exploratory images

Existing V3 final tear edge before/after short yarns, not V1:

![Yarn study](fray-preview/comparison.jpg)

V1 geometry with fixed material-row count yarn study, not the old V1 export; V1 uses old `fray.py`, and the stable candidate prevents two observed count changes:

![Stable yarn study](fray-preview/v1-stable-fray-comparison.jpg)

Independent renderer material V2 on earlier S5D pose, not new V1 motion:

![Matte material study](render-visual/actual-s5d-t4-preview-v2/frame_096.png)

Reference observations from Tüchler Deutsche Oper Berlin and Gerriets Royal Opera House (modern theatre curtain photographs, not medieval evidence); irregular vertical principal and secondary folds, matte varied shading, limited hem variation. No reference image copied. Cloth, yarn, stage and lighting are authored.
