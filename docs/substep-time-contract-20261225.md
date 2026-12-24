# Physical substep clock: scoped corrective candidate (2026-12-25 JST)

> Follow-up independent QA found that a finite, positive subnormal h² alone does not guarantee finite XPBD scaled compliance. The [alpha preflight correction and new evidence](substep-alpha-preflight-20261225.md) supersedes that incomplete input boundary. The original timing evidence below remains the historical test of the first candidate.

Original fixed source [e5ef9ea53d57106ec90fda76b560c4fb88263f38](https://github.com/proofgauge/loomcloth/tree/e5ef9ea53d57106ec90fda76b560c4fb88263f38), MIT. This change addresses exactly one defect discovered in the [read-only cross-repository audit](https://github.com/proofgauge/morphstage/blob/cf471b017a05f011def846ce0841902be617bf6f/docs/loomcloth-asset-audit-20261225.md): the integrator used the outer-frame start timestamp for all its internal wind evaluations. It does **not** change the wind formula, damping, constraints, materials, collision resolver, topology, presets, shading, CLI interface, studio, exports, dependencies or workflow; no Morphstage import or production merge.

## Clock contract and input boundary

- `Cloth.step(dt)` divides the positive duration into the documented integer number of internal substeps (retaining the existing clamp of nonpositive *integer* substeps to one). For a substep of duration h, wind samples `Cloth.time` at the **start** of that actual integration substep and the clock is advanced by h after the successful substep. No extra authored phase or interpolation. Cloth position, previous position and velocity remain the existing solver state.
- Two callers providing precisely the same ordered sequence of representable h values, initial state, forces, params and seed get the same start timestamps and numerical trajectory in this execution environment, independently of how they group those substeps into outer calls. This is not an assertion of identical results for different physical step sizes, different floating representations/sequences, parameter/force changes, or different hardware. Clock values are ordinary cumulative floating-point sums, not exact rational time. The existing outer Scene/render/studio time bookkeeping is unchanged; the physical cloth clock is now authoritative for its own wind integrator. Their floating rounding at long durations may differ by ulps; no claim of an exact global timeline/seek system.
- Validate positive finite numeric dt and finite positive squared h before solving (the existing XPBD uses compliance/h²); integer substep count only, preserve the existing minimum-one integer fallback. Reject boolean/non-numeric dt/count, nonfinite/zero/negative dt and unrepresentable division/squared durations. Validate the entire successive clock sequence before changing position/previous/velocity/time, including a later h that rounds away at an absolute timestamp even when the first h advances. No partial step is made for these invalid inputs. This is time-domain validation, not a general solver stability or untrusted resource quota. Existing programmatic substep counts remain unconstrained in size; a preflight loop of the same count adds no new allocation or external execution facility. A numerical exception *inside* the actual solver is a different case; no transactional rollback of previously successful substeps is promised.
- Relevant source-only change is `physics.py` import of the Python standard-library `math` plus `Cloth.step` clock/validation. This deliberately preserves the exact current XPBD mathematics; the original [Small Steps in Physics Simulation, Macklin et al. 2019](https://mmacklin.com/smallsteps.pdf) (consulted in prior audit, 2026-12-25 JST) motivates physical substepping, not changing sampling time secretly to match a render fps. No new dependencies, no file/network action in the changed method, no private assets, no changes to non-civilian presets.

## Actual CPU evidence

Source original Git blob `cefd08bcd47a06e57036f45b2e9526a9f471fde5` was verified before execution. Candidate physics blob `dc970e2ebe0d55c0c7e19f70de90ceaa10a2309c` and tests blob `93b0dbf57c4d01e783cb03dc08ff912d8a66bad5` are the exact executed text. Existing physics source and tests were loaded from verified connector data; local read-only candidate files were evaluated directly in memory with the existing Python 3.12.16 / NumPy 2.3.5 / Pillow 13.0.0 / pytest 9.2.0 installation, one BLAS/OpenMP thread. This invoked test functions unmodified rather than claiming pytest collection or whole-repository CI. No download/install/write on the execution environment; no new workflow. The fixed source recursive tree contained no GitHub Actions workflow. The complete tests and aggregate evidence were preserved in this branch.

**17/17 original physics tests remain pass; 7/7 new tests pass; total 24/24**, plus the unchanged existing civilian `test_preset_still_renders("silk-curtain")` preview test (shape/range/variation), none of the other presets or studio server run. The old implementation was also explicitly exercised using the new start-time and equal-internal-step regression tests: both fail with AssertionError as expected, while the unchanged-wind partition control already passes in the old implementation and still passes in the candidate. New input tests include ordinary and extended integer/numeric types, an initial moving state, invalid durations and substeps, squared-h underflow/overflow and a representable first but nonadvancing second tick at time 2⁵³−1. All seven are integrated into the existing test file; no existing assertion removed or weakened.

The independent prior-audit 12×16 civilian hanging grid was repeated against old and candidate: same starting cloth, same elapsed 1/30 s, same six internal physical steps h=1/180 s, compare one outer 1/30 with two outer 1/60 (6 versus 3 substeps per outer call). The physically changing gust is the only intended clock-dependent stimulus. This is separate from the regression test's 8×10 chart over four repeated outer intervals.

| Trace and state | Original | Candidate |
|---|---|---|
| 1 outer call, 6 wind sample times (s) | [0,0,0,0,0,0] | [0,1/180,2/180,3/180,4/180,5/180] |
| 2 outer calls, 3+3 sample times | [0,0,0,1/60,1/60,1/60] | exactly the same as 1 outer call |
| Final wind-integrator clock | 1/30, 1/30 | exactly equal, 1/30 within float representation |
| Maximum position difference | 0.228888820646 mm | **0 mm** |
| pos / prev / vel equality | no / no / no | **byte-equal / byte-equal / byte-equal** |

Constant wind (turbulence zero) remains an independent control: same h sequence yields byte-exact coordinates and velocities in old and candidate. CPU actual paired constant-wind comparison (12 outer calls each × three alternating-order runs, 12×16 chart) produced the same positions and velocities across versions in every round. The shared CPU process timings ranged 0.656–0.886 s old and 0.885–1.307 s candidate; wall and CPU values were variable, so **no full-solver speedup or nonregression claim** is made from these three small runs. To distinguish clock overhead, the same old/new `step` methods were called on a stub that only counts `_substep` calls (no cloth/math work), 100,000 outer calls yielding 600,000 internal calls per run, five alternating pairs: median 1.54 µs/outer old, 4.03 µs/outer candidate, paired median added cost 2.48 µs/outer for validation + physical clock. This is a bounded mechanism overhead observation, not performance of the full solver or another machine. No GPU, new package, payment or dependency changes.

Full test/repro aggregate [substep-time-evidence-20261225.json](substep-time-evidence-20261225.json); primary run elapsed 51.35 s (including old counter-tests, candidate tests, actual 12×16 test, CPU comparisons, safe render). Separate isolated timing saved in same record. To repeat with the already authorized pinned checkout and existing dev tools:

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest tests/test_physics.py
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest tests/test_render.py -k 'test_preset_still_renders and silk-curtain'
```

These are proposed standard collection commands, not a claim those commands rather than the above direct calls were used. No unrelated tests requiring unsafe/publishing workflows are invoked.

## Acceptance boundary and remaining worst faults

This is a demonstrated correction of physical clock semantics, **not** validation of physical material behavior. Preserve separate branch pending review; do not adopt directly in Morphstage or change its gates:

1. Finite body/rod surface penetration, continuous collision, self/interlayer contacts and friction are still absent; the earlier actual vertex-exterior / face-interior rod counterexample is unaffected.
2. The existing gathered silk pins have contradictory rest lengths, and arbitrary mesh/periodic/sewn, directional measured material compliance, bending and area constraints remain absent. No actual cloth fit or valid whole-garment material invariant established.
3. Integer tick/global replay/physical time across other engines, physically calibrated wind/damping and commercial render quality remain unproven. The change fixes equal internal sample sequences only, not motion across arbitrary step sizes, loops or rendering fps.

No main merge, no additional expenditure; genuine one-scope corrective branch.
