# S5B/C/D fixed lower-close camera diagnostic — actual nine renders

2026-12-25. The [S5D composed 2s far excerpt](controlled-curtain-s5d-motion-20261225.md) restored local movement numerically, but at the wide camera the visible gain was weak. This one bounded comparison changes **only** camera in the original renderer while passing the full same stored meshes/normals/UV and preserving lighting/material/background. B is the exact stored C0 PL subdivision of the original S5B geometry (common tessellation with C/D). C is prior S5C moving fine reconstruction; D is S5D transport. No geometry reconstruction, deformation, material or wind change. Each full thin source has 6141 vertices /12000 faces. No near-plane triangle omission: minimum camera depth1.906m across all9. Fixed 35° azimuth, eye(2.867882,-16.15,4.095760), target(0,-16.15,0), vertical FOV42°, 320×352 actual raster, nominal target-plane91.699px/m, view plane3.49×3.84m. Same exact input shape hashes, no digital crop, enlargement or added shadow. One run, no retry.

[Comparison sheet](qa/controlled-curtain-s5d-close-comparison.jpg): columns B/C/D, rows t4, 5.333333, 5.958333s. Each original render kept 320×352, merely concatenated; public sheet is JPEG presentation, source PNG/actual raw SHA recorded independently. C and D t4 images exactly match bytes. Actual9 images wall11.194s, CPU11.139s, RSS119192KiB.

| actual t4→5.333s | B | C | D |
|---|---:|---:|---:|
| fixed material-screen landmark p95 motion (px, visible in viewport geometrically) | 28.382 | 21.233 | 26.952 |
| landmark screen mean (px) | 20.435 | 16.843 | 20.011 |
| screen mask IoU | .9711 | .9843 | .9818 |
| shared covered-pixel MAE (0..255) | 7.210 | 10.420 | 10.815 |
| common depth-change p95 (m) | 1.133 | .699 | .814 |
| common pixel max channel difference>4 fraction | .514 | .905 | .910 |

Landmark figures are projections of fixed material IDs lying in both image frustums, not occlusion-tested optical flow. Different arms have differing counts (81/77/76); metric is diagnostic, not a strict all-correspondence flow comparison. Same-pixel depth measures compare visible surface at the *pixel*, not the same material point. At peak C vs D pixel MAE2.802/255; 28.67% shared pixels differ by >4 in at least one channel, p95 absolute channel difference8. At t5.958s C vs D MAE.458/255. t4 C/D exact. Changes are sufficient to see near-field displacement; D recovers projected variation relative to C in this camera, but no dramatic visual advantage.

Directly inspected actual 3×3 comparison: finer fold rhythm is apparent in C and D, across all selected times. Some depth-dependent displacement and hem motion read more clearly than the distant view; D/C difference remains small. Most pronounced defects: (1) long straight repeated vertical gradients/board-like folds, (2) flat thin edge, no visible bulk or material weight, (3) overly smooth highlights and no convincing real textile texture. Root independently viewed same images and agreed. Visual HOLD. Three still time instants do not prove temporal continuity, physically sourced motion, or real textile material. Compact actual evidence JSON records exact per-image SHA and pixel metrics. No new video, no repeated render, no new candidate, no main or production integration.

Source SHA256 40683ee5fb4d7a305bf197754dd0a79f7190f7ce76a75ebc7237589d2cfc1859; actual evidence raw SHA256 f9ebb08ab06e14a798248ae5c17324ee2377aeb634c9b3b55f2de2176e31cfae; original comparison PNG SHA256 cf801f14be0ebf1bab1decbfa4ad4b26eccc06e80da6c542569836eba9729c5f; saved presentation JPG SHA256 ed6fcb9373ba6fab2e221c3462be63c606dfa144450d59b107ff6712f3cdfeaa. [Numerical actual readback](qa/controlled-curtain-s5d-close-20261225.json).
