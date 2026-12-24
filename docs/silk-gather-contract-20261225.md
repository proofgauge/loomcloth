# Silk curtain: conserve material width when pinning a gathered heading (2026-12-25 JST)

**Narrow geometry/attachment candidate PASS on the declared small comparisons; whole cloth physics and visual realism remain HOLD.** Changes only the existing civilian silk-curtain's initial geometry for the default or explicit `top-edge` pin mode. Same flat rest material, topology, pins, width ratio, number of folds, physics (including accepted substep clock/alpha preflight), color/light/rod, scene/state/render API, other pin modes, other presets, Studio export budget, CLI, dependencies and workflow. No extra cost or production/Morphstage integration. Preserve separate branch pending review.

The [earlier source audit](https://github.com/proofgauge/morphstage/blob/cf471b017a05f011def846ce0841902be617bf6f/docs/loomcloth-asset-audit-20261225.md) found a concrete incompatibility in this useful existing asset: [original silk builder](https://github.com/proofgauge/loomcloth/blob/d1f25c5a78f393d4da83f779344475adae922efd/src/loomcloth/scene.py#L126-L139) creates a flat rest then independently contracts x by .72 and adds a sinusoid to z. The entire top is pinned at the resulting positions. Its immutable hard structural edges no longer have their true rest lengths; 43/43 such edges in preview (63/63 high) cannot satisfy the original material lengths because both endpoints are pinned. More solver iterations cannot alter this boundary contradiction. Fix the *initial geometry*, not stiffness, the rest metric or solver tolerances.

The experiment read the accepted clock main `8623f1b6772808634964056b372ac1b46167c596`; while it ran, the independently reviewed Studio budget was merged. The new branch is based on latest main `d1f25c5a78f393d4da83f779344475adae922efd`. Its scene.py original blob `00a99eed7dbed271359dc2d916ebd20a4bccf088`, physical solver blob `b53626c48916892ac1e4e824d09d5ef33b216280` and existing render test blob `8b8e2432738aeeb82b09d38b1c18f86e6c4c5ce8` were identical to the actual tested baseline; verified 8623→d1f diff contains only Studio and its tests/docs. The new branch does not overwrite that work.

## Research principle, actual source scope

Primary material/geometry research, read 2026-12-25 JST:
- Oded Stein, Eitan Grinspun and Keenan Crane (2018), [Developability of Triangle Meshes](https://www.cs.cmu.edu/~kmcrane/Projects/DiscreteDevelopable/paper.pdf), DOI [10.1145/3197517.3201303](https://doi.org/10.1145/3197517.3201303), sections 1–2: flattenable surfaces and ruling lines, including planar quadrilateral strips that can flatten isometrically. The useful principle here is to build one ruled strip with unchanged intrinsic triangle metric; no variational algorithm, paper text, code or figures copied.
- Grinspun, Hirani, Desbrun and Schröder (2003), [Discrete Shells, membrane and flexure](https://www.multires.caltech.edu/pubs/ds.pdf), section covering intrinsic stretch/shear versus extrinsic bending: bend shape can change while membrane lengths remain nearly unchanged. This distinction is why an existing two-hop **bend chord** residual is not the same thing as a violated material edge; this numerical solver is not upgraded to a physically calibrated hinge in this step.
- Goldenthal et al. (2007), [Efficient Simulation of Inextensible Cloth](https://www.cs.columbia.edu/cg/pdfs/131-article.pdf), sections 1–2: material extension along warp/weft is important to appearance; their constraint method is a research precedent for separating material lengths from shape. No solver copied, no numerical textile coefficients inferred from the paper.
- [Michigan State University Extension, curtain construction guide E1170](https://archive.lib.msu.edu/DMC/extension_publications/e1170/e1170.pdf#page=20), printed pp18–20 (width and pleat allowance / sewing / fixtures): the pleated heading consumes existing measured cloth width in folds and attaches to hardware; one example distinguishes total unpleated 90-inch cloth from a 45-inch pleated heading. The source is a construction reference, not a measured dynamic silk sample or a sizing target for our curtain. Text and construction descriptions were read; direct screenshot retrieval of the archived photos was unavailable; no external image copied. The preset's 2.3 m flat width, 1.9 m length, 7 folds and projected width 0.72× remain the user's existing values, **not** inferred industry/silk coefficients.

## Independent exact finite geometry construction

For original row coordinates with strictly positive transverse spacing dx_j and a vertical ruling coordinate y_i, start from the true flat rectangle. For a selected wave with seven cycles, define signed tangent angles θ_j = A sin(2π·7·t_j), where t_j is each transverse edge's midpoint fraction of the original material width. Choose angle amplitude A by a bounded monotone bisection on [0, π/2] until the sum of dx_j cos θ_j gives the requested projected width (0.72× old width). Reject an infeasible/nonmonotone request rather than distort the material. Construct the next transverse point by the vector (dx_j cos θ_j, 0, dx_j sin θ_j), centre the profile in x and z, carry it unchanged along y_i. No final x-rescaling, no substitute rest pattern. Flat ordered XY rectangular input only; 48 bisection iterations, independent of render/physics frames (deterministic numerical construction). The fully flat fraction 1 returns an exact copy. A requested fold count/gather is an authored shape, not measured physical material.

Every transverse edge now has length dx_j by construction, every vertical edge retains dy_i, and they are perpendicular. A triangle diagonal therefore retains sqrt(dx_j²+dy_i²) and area dx_j·dy_i/2 regardless of the grid's alternate diagonal orientation. The two triangles in each quadrilateral are congruent to the original flat material triangles; thus structural distance and both shear diagonals are compatible with the unchanged flat rest and the fixed top row. This is a *piecewise* developable strip, not a fabricated physical wrinkle force or seam. Since x strictly increases, the **initial** sheet is a single-valued graph z(x), with straight vertical rulings and no overlap of distinct x intervals; this rules out initial self-crossing of its connected grid apart from intended shared material connectivity. Both start/terminal z and finite transverse profiles are computed from edge vectors. The existing length-based bend chords span multiple edges and generally shorten under the intended turning; their nonzero residual remains explicit. No original rest metric was changed to hide it.

## Actual before/after proof

[Complete metrics/test evidence](qa/silk-gather-20261225.json). Original scene and actual candidate, verified exact source dependencies (same accepted clock and alpha code), Python 3.12.16 / NumPy 2.3.5 / Pillow 13.0.0 / existing pytest 9.2.0, one BLAS/OpenMP thread, CPU only. Candidate scene blob `85a51fc9b81e91f4c5c1f4327aa88b88fd0c892c`; source and candidate evaluated in memory using read-only authorized local modules. No new package, download, raw user data or other preset execution. One baseline and one candidate preview scene, matched existing material, camera, initialization time, 30-Hz outer calls from 0 to 1 s, same existing physical substeps, snapshots at 0, 10, 20, 30; actual high-quality grid recorded at initialization. At t=1 s both original and candidate rendered actual same state 480×360, supersample1; the unchanged existing preview silk-render test was also separately executed. Total elapsed **49.40 s**, shared CPU timing not used to claim performance. Five new test cases (one parametrized for preview/high) and existing safe silk render PASS. The direct test functions were called, not a claim of pytest collection or full preset suite. Original regression file remains untouched.

| Initial actual state | Original preview (44 pins) | Candidate preview | Original high (64 pins) | Candidate high |
|---|---:|---:|---:|---:|
| Material width (flat rest, mm) | 2300 | 2300 | 2300 | 2300 |
| Pinned heading projected x width (mm) | 1656 | 1656 | 1656 | 1656 |
| Pinned heading actual polyline length (mm) | 2698.356 | **2300.000** | 2736.928 | **2300.000** |
| Fixed structural edges with absolute log strain >10⁻⁵ | 43/43 | **0/43** | 63/63 | **0/63** |
| Max structural absolute log ratio | .438182 | 1.45×10⁻¹⁵ | .456773 | 1.89×10⁻¹⁵ |
| Max shear absolute log ratio | .294156 | 8.89×10⁻¹⁶ | .304814 | 1.12×10⁻¹⁵ |
| Max actual face area absolute log ratio | .438182 | 1.56×10⁻¹⁵ | .456773 | 2.00×10⁻¹⁵ |
| Heading depth range (mm) | 149.900 | 105.527 | 147.721 | 99.084 |
| Fixed two-hop bend-chord residual >10⁻⁵ | 42/42 | 42/42 | 62/62 | 62/62 |

High and preview retain **exact intrinsic material lengths and area to floating arithmetic tolerance** at initialization while matching the previous projected width. The old initial heading was actually 17.32% / 19.0% too long, despite visually narrower x projection. The new heading has a lower depth range because its unchanged rest width and desired projected width constrain fold geometry; the old independent sinusoid amplitude is not retained at the expense of cloth stretch. Future curvature/seam design remains separate.

### Dynamic sampled nonregression (preview)

The structural/true triangle-edge, shear and face-area absolute-log p95 and maxima are non-worse against the matched old state at every sampled time 0,10,20,30 (predeclared +10⁻⁵ numerical comparison allowance, no empirical textile tolerance). The actual upper pinned material edges keep the initial log metric <1.45×10⁻¹⁵; pinned coordinates byte-exact versus the respective initialization in both versions. All positions/velocities finite. At one second:

| Whole preview mesh metric | Old | New |
|---|---:|---:|
| Structural ratio min / max | .705977 / 1.549887 | .819504 / 1.272249 |
| Structural abs log p95 / max | .105020 / .438182 | **.078685 / .240786** |
| Shear abs log p95 / max | .074366 / .302210 | **.066020 / .171811** |
| True triangle edge abs log p95 / max | .096992 / .438182 | **.075752 / .240786** |
| Face area ratio min / max | .631183 / 1.621405 | .826290 / 1.411256 |
| Face area abs log p95 / max | .145734 / .483293 | **.125762 / .344480** |
| Two-hop bend chord abs log max | .332195 | .151420 |

**The dynamic metric residuals remain large and inadmissible as evidence of physically inextensible silk.** The fixed heading contradiction is removed, not the entire solver strain. No claim of maintaining all original-rest edge/area constraints across time or Morphstage's stricter material/continuous body gates. No second parameter fit or lowering of solver checks.

An existing independent finite strict crossing test from [Morphstage skin_crossing_diagnostic.py, fixed source](https://github.com/proofgauge/morphstage/blob/ea376cb346b2c20949462996462a7499c18d5333/tools/skin_crossing_diagnostic.py) (verified blob `7529de1a5f8e489862b666e0d9a498a06292e091`, read-only) found 0 strict nonadjacent face crossings in both old and candidate at all four sampled states. This detects open-interior segment/triangle hits, not coplanar/shared-vertex contact, clearance thickness or CCD. The visible rod has bottom y=.008 m; all cloth vertices stayed at y≤0 at these samples, hence the complete triangles stayed at least 8 mm below that rod by y separation. This is a sampled sufficient geometric separation, *not* a sewn/hooked physical attachment; collider count is zero in both versions. The previous rod interior counterexample and general collision limitations are unchanged.

### Same actual rendering, observed directly

Original (left/first) and new (right/second), both same one-second preview state and actual 480×360 renderer. No external image used, no rendering parameter changed.

![Original curtain at one second](qa/silk-gather-old-20261225.jpg)

![Metric-preserving heading curtain at one second](qa/silk-gather-new-20261225.jpg)

Old had broad repeated vertical folds and a hanging sheet, but the material path through the heading was in fact longer than the original cloth. Candidate looks at least comparable at this camera, with visually coherent, somewhat shallower upper-to-lower vertical folds and a slightly broader lower silhouette. It is a modest improvement in geometry and physical plausibility, not a measured cloth photograph or independent 7/10 art judgement. Both remain a smooth, softly lit stylised sheet with no modelled rod fastening or realistic fine fabric structure. The source visual guide's physical sewn/hook arrangement is **not** reproduced by nominal top-edge pins.

## Reproduction and remaining faults

With already authorized local checkout and existing development dependencies:
```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest tests/test_silk_gather.py
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest tests/test_render.py -k 'test_preset_still_renders and silk-curtain'
```
For before/after, construct actual `Scene(RenderSpec(preset="silk-curtain", quality="preview", width=480,height=360,supersample=1))` using each fixed source in its own checked-out environment, `sc.step(1/30)` 30 times. At 0/10/20/30 read unchanged original `cloth.rest`, `cloth.pos`, `cloth.tris`, `cloth.constraints` and pins; measure each actual edge length / rest length, actual triangle cross area / rest cross area and absolute log ratio; count nonadjacent strict face pairs via the pinned reference diagnostic above. Preserve original material arrays, not an updated pose used as rest. The supplied aggregate evidence already includes all sampled metrics and gate flags. Existing all-render suite includes other presets; only this safe civilian render was executed.

Worst three limitations: (1) dynamic material edge/area residuals remain far too large for real inextensible silk and no identified directional constitutive/seam model; (2) full physical sewn heading/rod contact/friction, triangle clearance, self/interlayer and continuous time collision are absent; (3) visual fabric and attachment details still stylised/simplified, no real cloth measurement. Improvement is solely removing the impossible fixed membrane constraint by construction, not claiming complete cloth dynamics. No main update or extra cost.
