# S7 constrained variational midpoint, short reference — HOLD

2026-12-25. One predeclared comparison of two fixed timesteps on the existing moment-anchored metric-weighted hinge coupon. **No complete successful reference, no full curtain, no retry**, no change to material or production code. The original XPBD and two convergence probes were documented at [S7](controlled-curtain-s7-coupon-20261225.md) and [S7 convergence](controlled-curtain-s7-convergence-20261225.md). The only reason to test this method was to seek a less dissipative numerical reference, not to claim measured fabric physics.

Primary method: [Marsden & West 2001, Eq.3.5.2a–d](https://www.cds.caltech.edu/~marsden/bib/2001/09-MaWe2001/MaWe2001.pdf#page=90), read 2026-12-25. For Ld=ΔqᵀMΔq/(2h)−h U((q0+q1)/2) and hard squared length g, with fixed pin DOFs eliminated, use scaled multiplier μ=−h² λ0 and solve
`Δq − h v0 − (h²/2) M⁻¹ F_mid − M⁻¹ G0ᵀ μ = 0, g(q1)=0.`
Then p1*=MΔq/h+hF_mid/2 and solve G1 M⁻¹ G1ᵀ ν=−G1 M⁻¹ p1*, so p1=p1*+G1ᵀ ν, ν=−h λ1. The latter is the endpoint momentum equation of the variational method, not an energy rescale. v1=M⁻¹p1, NOT secant v=Δq/h. Midpoint need not lie exactly on the endpoint constraint manifold; its g residual is recorded, and the original finite shear/hinge potential is defined off that manifold. No posthoc compensation or special damping. Symplectic variational equations do not promise exact energy. This is separate from Gonzalez/GGL discrete-gradient energy-momentum integration, which was considered but not implemented.

Same material NPZ and positive-compliance shear/metric hinge coefficients; exact source hash and moment 141.41365764 N·m calibration read back, same initial +15° center crease, 21v/24tri, mass9.72kg, pins fixed, v0=0, zero air/gravity/damping. Structural constraints made explicit hard squared-length equations, not XPBD finite sweeps. 54 free coordinate DOFs, 30 independent live hard constraints, two pinned-only structural edges retained in validation. Actual initial g8.33e−17m², rank30, singular min .142119, Gram condition132.234, hard Jacobian central FD error8.04e−11m, finite force FD error7.99e−8N. Initial accounted physical comparator energy9.255502249J, no unknown hard elastic energy.

Predeclared SciPy hybr root, maxfev option600, fixed predictor/projected initial guess, xtol1e−10 and eps1e−12. Every accepted endpoint must pass root success, actual position eq residual≤1e−10m, full g≤1e−10m², tangent≤1e−9m²/s, full rank, original material and exact represented thin projected graph chord gates, fixed .1mm pin threshold. Broad energy guard [.8,1.05], stricter reference goal ±1% across sampled times (ours); common phase goal max 2mm nodal difference and .5° signed crease discrepancy (ours). 30s external cap per arm with safe 25s internal stop. No hardening/relaxing constraints after failure.

| actual | h=1/144s | h=1/288s |
|---|---:|---:|
| requested steps (same .083333s horizon) | 12 | 24 |
| accepted solved steps | 3 | 24 |
| actual duration s | .0208333 | .0833333 |
| broad energy range | 1–1.0208815 | 1–1.0390380 |
| final E / initial | 1.0208815 | 1.0288231 |
| same observed endpoint original XPBD E/E0 | .7402087 | .4192754 |
| actual hard g max (m²) | 1.53e−15 | 4.16e−16 |
| actual tangent max (m²/s) | 6.35e−15 | 5.73e−15 |
| actual position residual max (m) | 9.10e−13 | 4.86e−13 |
| actual force-equation residual max (N) | 3.03e−9 | 4.35e−8 |
| actual max Gram condition | 151.42 | 153.76 |
| accepted-step function evals total | 848 | 5240 |
| exact graph/material/pin hold ticks (accepted prefix) | 0/0/0 | 0/0/0 |
| wall incl preflight/audit s | .675 | 2.456 |
| peak RSS KiB | 65,660 | 65,668 |

Coarse arm's fourth root solve returned status2 (maxfev option600; SciPy actually reported618 evaluations), unaccepted guess q equation residual .006214m, g2.38175e−4m², force residual42.123N. The rank remained30, so this is a failed nonlinear convergence attempt, not a detected rank drop. No failed state was added. The coarse saved prefix already exceeds ±1% reference energy. Half step successfully reached 24/24 with broad energy, all represented geometry gates (edge .999879–1.000187, face .999612–1.000000, area .999999984–1), every pin exact. Nevertheless energy reaches +3.90%, final+2.88%, above predeclared ±1%. This is a considerable difference from original numerical loss, not a qualified energetic reference. This does not establish small-step time convergence.

Matched comparison on only 4 common accepted states (through .0208333s): max position delta1.977814mm (within 2mm threshold), RMS .470789mm, signed two-crease phase maximum .663444° (fails .5°), velocity maximum discrepancy .910990m/s. Velocity versus secant on accepted transitions differs by up to .624004 and 1.310584m/s, so substituting secant energy would erroneously change the reference. No full-horizon convergence comparison possible. No h=1/576s (h4) because both strict-goal/phase/root conditions did not pass. The smaller timestep has high endpoint acceleration/jerk and no calibrated textile material; do not transfer the result to full 6s curtain.

All actual valid states, endpoint velocities, multipliers, and full diagnostics locally. [Compact actual evidence](qa/controlled-curtain-s7-midpoint-20261225.json) records all accepted state scalars, rejected attempt, raw array hashes, preflight, common-phase comparison. Source SHA256 a3d5e896606981433a9e26c3ff3f30500a9c738a12525cfee7574033236db9f7. Reproduce only if explicitly requested with existing NumPy/SciPy (already installed, no dependency added): `PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 timeout 30s python tools/probe_s7_midpoint.py --baseline ORIGINAL_S7_DIR --hz 144 --output NEW_DIR` and 288 separately. No mesh-art output, no new CI/fees/main change. Three worst faults: (1) coarse nonlinear root failure and insufficient phase convergence, (2) strict reference energy target missed even when complete, (3) no general contact/thickness/material fidelity, only mathematical thin projected chord guards.
