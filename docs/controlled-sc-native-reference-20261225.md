# Native Blender SC1 reference — one controlled pair, HOLD

## Frozen experiment

Native Blender 4.3.2, existing installation, offline/background, one requested
thread, no new dependencies, images, repository changes or retry. The same
SC1 file and fixed driver supplied the 39 vertices, 48 triangles, 86 edges,
flat material rest, initial isometric U, 27 pins and all 73 144-Hz knots.
A proper coordinate rotation maps Loom (x,y,z) to Blender (x,-z,y).
An inactive, distinct flat rest shape key is not an animated base mesh.
The material rest and source positions are independently retained.

Native settings: quality 1, time_scale 1/6, 144fps/base1, input gravity
-17.03125 (calibrated effective -9.81 m/s²), one integration step per saved
integer frame. Vertex mass 0.96153846 g uniformly, total 37.5 g. The former
SC1 area-lumped free mass is 10.9375 g; native 12-free mass is 11.53846 g
(+5.49%), distinct material model. Retain S1 native tension 3000, compression
1000, shear 1500, angular bend .2, respective dampings 5/5/5/.5. Air damping
0.005231914078455097 follows the stated free-decay mapping only; SC1
nonlinear quadratic drag and XPBD stiffness/area-mass equivalence are not
claimed. Both arms have identical read-back settings except self-collision.
Self friction/cap zero, object collisions off, collision_quality3,
self_distance_min=1.265625 mm (source approximate response 2.25 mm,
detection 2.53125 mm), unchanged independent clearance 2.001 mm.
These are engineering assumptions, not measured wool or historic veil data.

Primary source reviewed 2026-12-25:
[Blender v4.3.2 cloth.cc](https://github.com/blender/blender/blob/v4.3.2/source/blender/blenkernel/intern/cloth.cc),
[collision.cc](https://github.com/blender/blender/blob/v4.3.2/source/blender/blenkernel/intern/collision.cc),
[SIM_mass_spring.cc](https://github.com/blender/blender/blob/v4.3.2/source/blender/simulation/intern/SIM_mass_spring.cc),
[implicit_eigen.cc](https://github.com/blender/blender/blob/v4.3.2/source/blender/simulation/intern/implicit_eigen.cc),
[rna_cloth.cc](https://github.com/blender/blender/blob/v4.3.2/source/blender/makesrna/intern/rna_cloth.cc).
Native collision checks finite triangle proximity at trial states, excludes
shared-vertex and wholly pinned pair classes, and uses impulse rather than
a certified unilateral path constraint. No native source copied into code.

## Actual preflight and one trial

A shell-only missing time executable prevented the first wrapper from
launching Blender (setup-no-execution.log); unchanged scripts then executed
exactly once. Native preflight actual:
- free translation scale 0.57610185/0.57599788/0.57600762; max relative
  scale error 0.00017682, compensated acceleration
  (-0.00027547,-0.00000037,-9.81016892) m/s², max error 0.00027547 m/s².
- free shape drift 20.543 micrometres, less than 0.1 mm.
- both material rest key error 11.93 nanometres, input knot pin error
  4.44 nm, midpoint input error 9.49 nm, actual output pin error 4.44 nm
  max over all 73 samples. Clock and topology checked. All native solver
  statuses after initialization SUCCESS.
- OFF and ON each produced 73 RAW states. They are not certificates.
  Exact identical represented position bytes through tick 19; divergence
  first at tick20, max native ON/OFF displacement at that tick 1.87181 mm.
- Reused unchanged SC1 controls, finite-triangle and exact dyadic
  VF/EE chord gates, and continuous chord material bound. No threshold
  adjustment.

## Independent hard failure (t20, 0.138889 s)

| Metric | OFF | ON |
|---|---:|---:|
| Finite strict crossing pairs at t20 | 7 | 0 |
| Material edge chord ratio | .999765–1.000018 | .994127–1.001913 |
| Face chord ratio | .999062–1.000017 | .992001–1.002363 |
| Total area ratio | 1.00000385 | .99989910 |
| Max tick displacement | 4.33156 mm | 4.33156 mm |
| Exact concrete thickness violation upper bound | .00069912 mm | .75494105 mm |

OFF negative control exact EE[2,5,35,38] witness upper distance
6.991199433791168e-7 m, 7 finite strict crossings. ON t0–19 all
original gates pass, min conservative certified gap 3.132203847 mm.
At t20 ON static finite test passes but independent exact chord test
fails VF[0,33,36,37] (first unresolved normalized chord interval
[.47509765625,.475341796875]). Crucially not just a proof uncertainty:
read-back of this same represented t20 endpoint gives a convex-weight
rational upper-distance witness 0.0007549410502832731 m < 0.002 m.
Thus self-contact prevents strict crossing in this frame but really
violates thickness by at least 1.2450589497 mm. t20 is rejected; only
20 samples t0..19 and 19 intervals are certified, not later raw t21..72.
Common raw t0..20 secant jerk max/p95 OFF 1476.931/193.192 vs ON
5586.398/241.800 m/s³, not physical internal velocity measurements.
No claim of continuous physical trajectories or accepted native trial
paths beyond represented chords. No subsequent run or tuning.

Wall 52.113 s; native application CPU 5.1167 s, independent audit
46.4654 s, native peak RSS 225188 KiB, audit 33040 KiB, external cap113 s.
No render and no production change. Native contact is an informative
separate benchmark, but fails the same clearance/temporal requirement as
SC1 and is not a replacement for the SC3 research.

## Evidence identity (SHA-256)

- run_native_reference.py 1e2f0fb42c638eeedda77560eff49a61c7204b4c85bf015fb345a3d01beaf447
- audit_native_reference.py 83957187dd21f60802695222e9b86e75982698aeb0173768e7cccc50caf8ecba
- actual-native/evidence.json 026b69d1a131f38f675477171582ad07d41756bf73d05c3e01cfb2b6fab95735
- actual-native/native-manifest.json 03ad1182a974369634483ed5180bce5b86dc4d56ce08724b5cf8ddde976331ad
- actual-native/calibration.json e5339894ffd4beed3ec9bd617e4a6d745979a406a9d1bd28bd0f53395010d5c9
- actual-native/OFF-raw.npz 887d756356ef17591f0939f2a2222db2fb26730828428c462a3e9c727b30ff94
- actual-native/ON-raw.npz 123247bb2735a54d57cf2b3cdf6ceca449fdec1e7812270512b3fc7b61edacb1
- one-run.log fd07ca3323ab5a3efc37973a562d5f62a850ba58436be6985711ec2c2c4a5171

## Independent read-only audit and archive
Independent exact dyadic VF/EE/L1 chord re-evaluation confirms ON states0..19 and 19 chords pass strict guard, lowest independent lower2.016358mm; at t20 actual VF[0,33,36,37] endpoint gap0.754941050mm, chord midpoint1.940762mm, true thickness violation independently proven. OFF endpoint EE[2,5,35,38] exact gap .000699120mm and 7 strict nonadjacent triangle crossings. ON finite crossing0 but not actual required thickness. Both raw arrays73 states and 72 native SUCCESS metadata are not acceptance; later 51 frames unaccepted. Native uniform mass and material law differ from SC1; no cross-solver equal calibration or full motion claim. Repository archival action did not simulate or change source. Lossless gzip stored raw arrays, evidence and calibration in docs/qa/sc-native, decompress in disposable scratch only, never overwrite retained evidence. No copied Blender source (only the original license-linked API script), no new dependencies. 
