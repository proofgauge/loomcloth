# Scaled compliance preflight — independent QA correction (2026-12-25 JST)

This follow-up on the [first timing candidate c621a9a0b1ef149378ad0015dd38f4c4318ac9b4](https://github.com/proofgauge/loomcloth/tree/c621a9a0b1ef149378ad0015dd38f4c4318ac9b4) closes an independently reproduced timestep-validation hole without changing its physical clock or distance-constraint solve. The first candidate checked dt, h² and clock advancement, but a representable positive subnormal h² can still make the **actual XPBD time-scaled compliance** overflow. No main adoption pending independent recheck. No material/geometry/collision/renderer, other preset, dependency, workflow or Morphstage integration change. No extra cost.

## Exact defect and narrowly scoped correction

Independent QA observed a pinned 4×4 civilian cloth grid, gravity=0, wind=(.4,.1,3), turbulence=.6, substeps=1, at time=0, with dt=h=1e−160. h²=1e−320 is positive, subnormal and finite in the executing binary64 arithmetic. The structural compliance at the default hard value is 0, but default shear/bending's real `compliance(stiffness)/h²` overflows (about 8.57e313 and 3.8e315, beyond binary64 range). In the first candidate, it is allowed through validation and reaches `_solve`, where an infinite scaled coefficient times an initial zero multiplier produces invalid arithmetic. **Reproduced actual NaN state and six invalid-multiply warnings**, with clock advanced by 1e−160. This was a pre-existing solver failure on the extreme input, not evidence that the earlier valid physical-clock tests were wrong.

Add one preflight directly after h² and initial clock validation, before any solver call or state/clock assignment. Use the exact current compliance function for all three actual iteration groups, and the same h² denominator, check that each scaled result is finite and nonnegative. Also return a clear ValueError for a numeric/type conversion overflow encountered during that computation. Do not clamp alpha, shorten dt, substitute stiffness, change its constitutive slider, alter the solver iteration, or change the clock schedule. The synchronous step assumes its parameters are not externally mutated between validation and substeps; thread-safe mutation and arbitrary hostile callbacks are not new guarantees. This prevents the demonstrated nonfinite coefficient path; it is **not** a proof that an arbitrary finite dt, force, geometry or parameter state is stable or physically accurate.

## Actual evidence

Read-only source inputs: first candidate physics blob `dc970e2ebe0d55c0c7e19f70de90ceaa10a2309c`, exact new physics blob `b53626c48916892ac1e4e824d09d5ef33b216280`, tests blob `aa8ead5475c65e61a7eef8b17595026d6174348a`. Same authorized reviewed source bytes executed in memory; Python 3.12.16, NumPy 2.3.5, Pillow 13.0.0 and preinstalled pytest 9.2.0, CPU one BLAS/OpenMP thread. No clone/write/install in read-only environment. [Aggregate execution evidence](substep-alpha-evidence-20261225.json), 36.36 s total.

| Actual control | Structural / shear / bend scaled values | Result |
|---|---|---|
| First candidate, h=1e−160 default stiffness | 0 / nonfinite / nonfinite | clock advanced, pos and vel nonfinite, six warnings |
| Corrected, same h=1e−160 default stiffness, initial state | 0 / nonfinite / nonfinite | **ValueError before change**. pos, prev, vel and clock exact original; finite |
| Corrected, same h=1e−160 after a normal step and genuine nonzero velocity | same nonfinite coefficients | **ValueError before change**. existing nontrivial pos, prev, vel and clock preserved |
| Corrected, h=1e−155 default stiffness, h²=1e−310 | 0 / 8.57143e303 / 3.8e305 | valid step, exact representable time advance; all arrays finite |
| Corrected, h=1e−160, structural/shear/bending all hard | 0 / 0 / 0 | valid step, exact representable time advance; all arrays finite |
| Corrected, one NaN stiffness at a time in structural/shear/bending, ordinary dt after a normal step | nonfinite alpha in selected group | ValueError and initial moving state preserved for all three |

The last two positive controls deliberately keep h² subnormal: **no blanket subnormal rejection and no silent numerical stiffness change.** Finite state at these tiny steps is only a representability boundary control, not a meaningful numerical garment timestep, accuracy criterion or stability guarantee. The h²/clock guards from the first candidate remain unchanged. The state-preservation assertions cover pos, prev, vel and time exactly.

The first candidate's previously validated ordinary dt=1/30 gust over ten consecutive 4×4 grid steps was compared directly to this follow-up: **pos/prev/vel/time all exactly equal**. All previous 24 test functions and three added input boundary functions passed (27/27); the existing civilian silk-curtain render test also passed. Tests were invoked directly from the unchanged source functions and appended tests, no pytest collection or complete repository CI asserted. This source tree has no enabled tracked CI workflow; no new workflows or packages. Standard reproduction in a local authorized checkout with preinstalled dev tools:
```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest tests/test_physics.py
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest tests/test_render.py -k 'test_preset_still_renders and silk-curtain'
```
Only checked numerical representability of the actual scaled coefficients; no added network, file access, arbitrary CPU/input limit, or full-solver speed claim. The prior clock-only timing data belongs to c621a9a0; the extra three compliance checks here are not included in that microbenchmark.

The separate [original source audit](https://github.com/proofgauge/morphstage/blob/cf471b017a05f011def846ce0841902be617bf6f/docs/loomcloth-asset-audit-20261225.md) still applies. Worst remaining faults: finite surface/self/contact and CCD not established; fixed garment/seam/rest metric conflicts and no measured material model; general timestep/resource bounds, global replay and natural human garment motion unproven. This is a second small commit on the separate timing quality branch, not a main merge or a physically validated cloth solver.
