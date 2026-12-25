# Heavy controlled curtain: corrected fixed/moving heading comparisons (2026-12-25)

**Research HOLD.** The request is for a single ancient-world-inspired curtain, not a claim that a true material fracture experiment, historical equipment or real textile calibration has been reproduced. See the first negative experiment and actual photographs/primary textile references in [controlled-curtain-v2-hold-20261225.md](controlled-curtain-v2-hold-20261225.md). No image asset from those sources was copied. The original six presets, Studio, and existing API/source are untouched.

![Same camera at 0, 3, and 5.958 seconds](qa/controlled-curtain-v2-v3-front.jpg)

![Same oblique camera, final frame](qa/controlled-curtain-v2-v3-oblique.jpg)

The contact sheets are generated from real 640×720 CPU renders (no pasted seam, fake shadows, frame blending or photo texture). Art reviewer: 4/10 in both conditions, improved readability of the slit with V3 but toy/flat-like smooth regular fold surfaces, unsupported cloth weight redistribution, no clear fibre/frayed edge or normal cross-section thickness. 144 **geometry** frames per condition were exported and independently read; four selected image renders per condition; no complete 144-frame video, no ffprobe claim.

## Reproducible numerical contract

- Main fixed at `0e5e02cac3a74d7b98b14cede33902e79ee8fc90`; actual source `src/loomcloth/tear.py` SHA-256 `d3668848de5ab4dca773a6ec57398ac62b45ad8e2f8e8730ebae08c0bab4bf3a`. CPU Python 3.12, NumPy 2.3.5, Pillow 13.0.0, one BLAS thread, no GPU or new package. Exact previously owned physics/render files read from main. Six new direct pytest controls pass (7.84 s), including exact arithmetic parity for logged XPBD vs original, non-point-only release, malformed state rejection, OBJ/GLB binary roundtrip. Existing unrelated baseline 91/98 safe cases independently pass; seven write/socket fixtures were not run in readonly independent QA, not described as pass.
- Fixed 9 m projected heading ×18 m nominal height, actual material width 10.8 m, area 194.4 m², invented areal mass 2.5 kg/m²/486 kg; flat in-plane rest and initial crease-memory bend references separately pinned. Initial projected curve consumes material arclength, not stretched pixels. The actual 90 mm Z-extruded shell is a reduced graph, not true normal thickness of a measured woven material. Initial minimum normal component 49.1 mm; V3 fell to 4.279 mm at tick 573. Source/photo distinctions and alternatives recorded in prior notes.
- One row's Y coordinate is common across both panels even after split. All strip X coordinates strictly ordered, row Y gaps positive, left seam X ≤ right seam X, open material nodes kept distinct. Linear chords preserve these affine inequalities; graph slab Z thickness yields **no interior volume overlap** in the represented model. Coincident cap surfaces are intentional boundary contact when the tear opens or sides stay touching; strict surface-disjointness and z-fighting are not proved. V2 independent cap area contact 90/144 frames (141 segments, max 0.10187555m²); V3 48/144 (48 segments, max 0.03546731m²), including release instants. No arbitrary 3-D contact solver or physical friction/force guarantee.
- Fixed integer time 144Hz, 6 substeps per display frame, 0..143 / 24Hz, actual 6-second playback convention, last display time 5.9583s, internal terminal tick 864. 49 ordered seam node-pair releases at ticks 72 onward, final **two** node pairs simultaneous at 648. A first all-frame V2 replay revealed an invalid single remaining welded vertex represented by a four-incident vertical shell edge; the selected 11 checkpoints had missed it. The corrected shared last-strip event removes that nonmanifold condition without changing before/after positions or velocities; all 48 grouped actual pre/post release snapshots were saved locally, byte-equivalent. Both corrected conditions use the identical clock. All 144 shell frames preserve connected 1→2, Euler 2→4, material IDs, opposing winding, index/edge incidence and positive faces. Independent full-format re-read of all 288 files per run and all 865 states confirmed geometry and topology; seek is file-read order, not proof of arbitrary solver state reconstruction at interpolated times.
- glTF binary container, little endian, aligned chunks and accessors, position bounds and index types follow official Khronos specification (https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html, read 2026-12-25). OBJ decimal roundtrip, GLB float32 coordinate representation; `_SIM_ID` denotes stable shell index (source simulation index modulo 2058, back shell offset 2058), `_MATERIAL_ID` complementary stable rest IDs, texture chart, no animation advertised for changing topology. Per-face stable IDs recover from the source and manifest hashes, not a GLB attribute. No external resources or network.

## Results (corrected shared clock)
| Result | V2: fixed heading | V3: moving heading, cinematic trajectory |
|---|---:|---:|
| Geometry exports each (OBJ and GLB) | 144 | 144 |
| Internal states / releases | 865 / 49 | 865 / 49 |
| Closed oriented / reduced volume-interior graph failures | 0 | 0 |
| Material bound HOLD ticks (.92–1.08 local edge/face; .98–1.02 total endpoint) | 0 | 384 (374 independent endpoint fails) |
| Continuous chord edge ratio | .990104–1.007009 | .938303–1.529513 |
| Continuous chord face area ratio | .992770–1.007491 | .947752–1.528117 |
| Maximum seam gap | .019018m | 2.178906m |
| Last display gap | .015525m | 1.666483m |
| Largest vertex substep displacement | .003826m | .157415m at tick649 |
| Total observed wall (actual 144 exports, 4 reference stills, 865 states) | 161.210s | 166.467s |
| OBJ file bytes / GLB file bytes | 149902028 / 38021616 | 149488042 / 38021500 |
| Independent static artist mark | 4/10, slit not evident | 4/10, slit clearly visible |

V3 was one fixed experiment: each side's upper support trajectory moves 0.75 m horizontally, cubic smoothstep during the tear interval (no rail geometry, no claim of historic mechanism). Full final heading projected span becomes 10.5 m rather than fixed 9 m. The applied body force work, estimated support reaction work and per-iteration row correction are diagnostics, not measured real forces or conserved energy. Independent recalculation agrees with outward force work 106.148918 J and gravity work 88.868816 J; the solver-estimated support contribution is 4011.498 J, normal aerodynamic −199.066 J and damping equivalent −990.636 J. No general energy balance asserted for the reduced row constraint. Worst seam edge IDs 2016→2017 and material face 3761 at tick648: horizontal strip elongation >52%, localized rather than global area. The next tick (649) moved node 2016 by 157.415 mm, ~22.67 m/s at discrete internal rate, after an exactly invariant release instant. Independent display-frame maximum motion 0.47108m and jerk 10975m/s³, compared to V2 0.02156m and 233m/s³; high recoil, not natural motion. Hence V3 fails material and motion despite clearly visible opening. A fixed heading remains the safe material control, not a successful dramatic animation.

## Material-space horizontal contraction prerequisite
A separate numerical-only probe `tools/probe_material_contraction.py`: fixed existing source and support, actual horizontal material arc segments preserved by changing the existing fold angles behind released rows (target 0.75m contraction each, smoothstep 1.5 s release history and 4.5 m heading transition). No physical solver, force or new rest. Actual 865 ticks, all domain-clear, horizontal-edge maximum relative error 3.44e−15, end gap 1.500001m, face area chord .999996–1.044416. But diagonal/vertical material edge chord .887618–1.175020, 572 HOLD ticks, first 293, worst tick752 edge 985–1007; final heading transition 1.125278. **HOLD**; preservation of horizontal arclength alone is not the two-dimensional woven metric. No mesh render of this candidate, no further coefficient sweep.

## Reproduce
```sh
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tools/probe_tear_curtain.py --source src/loomcloth/tear.py --output fixed-research
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tools/probe_tear_curtain.py --source src/loomcloth/tear.py --output moved-research --moving-heading
PYTHONPATH=src python tools/probe_material_contraction.py
```
The probe yields a local directory per run, including actual 144 OBJ/GLB, 865 state arrays and release instants, selected PNGs and an evidence manifest; no giant raw arrays or all frame files committed. Optional public research CLI `python -m loomcloth.tear --output ... --fixed-heading --mesh both`. Moving-heading output fails closed at the material gate unless the explicit research-HOLD export switch is requested. Current outputs not adopted. All production/main unchanged. Each output uses a new directory; no user files overwritten, no online service.

Worst faults in order: (1) V3 seam strain and sudden local rebound (material failure), (2) both visual cloth depictions remain rigid/too uniform, not heavy naturally hanging woven fabric, (3) thickness/true fracture fibers, dynamic contact/friction and independent 3-D drape are not established. Actual measured time for two corrected shape runs ~327.7s, contraction probe 10.69s; earlier failed trials and independent tests separate. Exact scalar/manifest evidence in [qa/controlled-curtain-v2-v3-20261225.json](qa/controlled-curtain-v2-v3-20261225.json).
