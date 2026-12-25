# Irregular initial transverse folds, one static comparator (2026-12-25)

**Small visual improvement only; art 4/10 and dynamics HOLD.** No new motion candidate, no 144-frame rerun, no material parameter change. This is a static geometry-only experiment on the otherwise unchanged V4 material and shell contract.

![Actual same-camera 640px comparison](qa/controlled-curtain-initial-fold.jpg)

Reference observations: Tüchler Deutsche Oper Berlin (https://www.tuchler.net/en/blog/references/concerthalls/185/, real photo viewed 2026-12-25) shows unequal strong/narrow shadows roughly 4–6% of height, subtle subordinate folds, minor hem variation; Gerriets Royal Opera House (https://www.gerriets.com/my/references/royal-opera-house-london-united-kingdom/, real photo viewed 2026-12-25) shows broad curved light, minor folds and thickness shadow. Modern examples only, no ancient material calibration or source-image copying.

One declared original pattern: ten nonuniform transverse groups with 3/5/3/4/6/3/5/3/4/3 material intervals, distinct principal amplitudes, subordinate angular modulation only in larger resolvable groups. The transverse material angles are integrated to consume the same 10.8 m material width and a single monotone bisection gives 9 m projected width. Original piecewise-affine central seam strip, complementary two material grids, 18 m height, 194.4 m² area, 486 kg invented mass, 90 mm Z thickness, same lighting/camera/color, same closed surface topology and exact welded coincident points. New initial hanging anchor arrangement follows the new folds, not an unchanged old per-node support position. The bending targets would need recomputation if explicitly adopted as a different pre-creased reference; no old dynamics modified. 1862 of 3836 bend targets differ (max .1846m). Unknown crease memory stays ours.

Actual:
- Projected width 9.000000000000002m, rest edge ratio .9999999999999986–1.0000000000000024, face .9999999999999987–1.0000000000000022, total .9999999999999997. Shell χ2, 8032 triangles, positive projected gaps, volume14.58m³.
- Groups' projected widths .589–1.733m, depth ranges .148–.409m versus old group depths .227–.335m. Whole fold depth .38867→.41332m; minimum normal component of the 90mm Z thickness .04910→.05177m. Same color/lighting and two native 640×720 cameras; four actual renders. Wall 14.43s. No physical/settled or dynamic claim.
- Independent visual comparison: principal widths/depths read more distinctly in the oblique view and broad versus narrow valleys, small clear relative width gain. However a broad center becomes flat; all rows remain nearly identical from suspension to hem, so uniform vertical waveboard appearance still dominates. Fixed five-part artist score 1/1/0/1/1 =4/10 for both. No meaningful artist-level breakthrough; do not run full dynamics for this change.

Worst three faults: (1) vertical profiles remain exactly repeated along height; no natural load redistribution or varying sag, (2) too smooth, regular geometric-looking shading and no real cloth depth/fibre behavior, (3) thick torn edge and true fracture still not reproduced. Technical initial metric useful, but this candidate is not adopted. Source and compact actual static evidence only; no old preset or main change.

Reproduce:
```sh
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python tools/probe_initial_fold_variation.py --output fold-static-new
```
