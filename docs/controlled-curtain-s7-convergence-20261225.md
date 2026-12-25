# S7 convergence-only ablations: finite iterations vs timestep

2026-12-25. Two predeclared small tests, once each, on the only numerically admissible [prior metric-weighted coupon](controlled-curtain-s7-coupon-20261225.md), not a full curtain. **Both HOLD.** No material/solver-parameter re-fitting. Same exact original 21v/24tri flat rest, area lump9.72 kg, +15° held center crease initial positions, left-column fixed, same calibrated angular coefficients and structural/shear/flat bending targets, zero gravity/air/physical damping, same prediction and constraint order. Only A increases solver iterations 8→32 at 144Hz; B halves time step 1/144→1/288 at 8 iterations. Baseline source fixed at [08a9d38](https://github.com/proofgauge/loomcloth/commit/08a9d38a50d01f969f9f8a8f18155c2adb2f368e). Actual original NPZ hashes were verified. Before each test a single original-h/8-iteration step on the constant-array-cached instrumentation reproduced the already-stored baseline first-step position/velocity **byte exactly**. No additional comparison trajectory or recalibration. Both seek a requested one-second physical interval, cap30s maximum, internal safe stop25s with exact partial states if necessary. No CPU-time extrapolation as completion.

Research context: [XPBD](https://mmacklin.com/xpbd.pdf) discusses finite iteration error, while [Small Steps in Physics Simulation](https://mmacklin.com/smallsteps.pdf) motivates distinguishing smaller steps from more iterations. These are numerical methods, not a source of measured cloth properties. Independent prior audit verified the old no-damping coupon energy budget, including the omission of a finite elastic energy for the hard zero-compliance structural constraint; this is not a hidden missing energy term. We preserve all prior geometry/contact and upper energy1.05 gates and predeclare final one-second lower retention ≥.8 of initial (ours diagnostic, not a material acceptance threshold). Exact projected thin chord certificate only, not thickness or a general self-contact solver.

| actual | Baseline A0 | A: 32 sweeps | B: 288Hz |
|---|---:|---:|---:|
| saved states including t0 | 145 | 137 | 289 |
| observed end (seconds) | 1 | .944444 (cap) | 1 |
| same-time baseline energy ratio | .165995 | .170809 | .165995 |
| candidate retention at observed end | .165995 | .172033 | .224420 |
| max E ratio | 1.017342 | 1.0 | 1.0 |
| max original material hard residual (m) | .0009382 | .0005455 | .0007747 |
| material edge range | .998237–1.001398 | .999057–1.001010 | .998565–1.001365 |
| material face range | .996987–1.002074 | .997958–1.001418 | .997512–1.001977 |
| total area ratio | .999900–1.000126 | .999990–1.000048 | .999949–1.000086 |
| material / graph / pin fail states | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| actual wall incl. new audit | prior16.103s dynamic, not same instrumentation | 25.029s cap | 17.154s |
| actual CPU incl. new audit | not separately timed previously | 24.969s | 16.768s |

A did not reach one second, so its one-second endpoint lower criterion is **unverified**, not assigned a fabricated endpoint value. All recorded states pass unchanged geometry and upper energy bounds, at its last actual time the energy retention is only +.001224 above matched baseline. Greater iteration count reduced numerical hard residual and removed early energy overshoot but did not materially solve loss in the observed prefix. B completed but at one second retains only 22.44% (baseline16.60%; +5.84 percentage points). It failed the new deliberately explicit lower endpoint target .8. No run beyond allowed pair.

B at common 144Hz sampling compared with A0, max displacement12.284→14.525mm and max/p95 jerk10933/952→11661/1898 m/s³. At 24fps max jerk734.84→1184.71 m/s³. Never compare raw h1/288 speed/jerk directly to h1/144 displacements as if same duration. A at 144Hz prefix had jitter modestly reduced in common sampling, but residual motion/energy loss remained. Both no physical force/cloth calibration; result does not justify adoption.

## Actual numerical accounting
For free vertices, discrete identity with finite shear and hinge potential evaluated at the end:
`ΔE=(ΔU+F_finite,end·Δx)−½||Δv||²_M+Δx·(M Δv/h−F_finite,end)`.
No finite-energy term for hard zero-compliance structural constraint. Identity agreement max residual2.06e−15 J (A),2.67e−15 J (B). Actual final cumulative multipliers saved for every recorded tick, with endpoint `C+αscaled λ` residuals. Hard gradient × accumulated structural λ/h² at final configuration is only an endpoint force proxy, not the integrated reaction during colored projections. The remaining budget includes constraint reaction/path/iteration effects; cannot label it a physical force or damping.

| actual budget over observed prefix, J | A | B |
|---|---:|---:|
| potential defect | −3.400007 | −3.903859 |
| velocity defect | −3.532394 | −3.500653 |
| residual work | −.730850 | +.226125 |
| total ΔE | −7.663251 | −7.178386 |
| final-gradient hard endpoint λ work proxy (within residual) | −.245110 | −.317810 |
| residual minus that proxy | −.485739 | +.543935 |

The independent original baseline 1-second decomposition was potential−5.79805, velocity−3.51684, residual+1.59576 = −7.71914 J. A and B cannot be compared as identical horizons; exact common sample comparisons are included. The changes did not meet retention; against strong implied numerical damping, do not just increase resolution/iterations. Better numerical energy preservation requires a different integration investigation, not a claim of physical convergence.

## Reproduction and remaining faults

[Source](../tools/probe_s7_convergence.py), SHA256 c77a442723b5056964210e87919c3d9aa69eb0bbb44bdedf63e8ba9c5434cbf4. Use same existing environment, `PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 timeout 30s python tools/probe_s7_convergence.py --baseline PREVIOUS_S7_OUTPUT --case A --output NEW_A_DIR` and B separately if explicitly requested. Raw local states/lambdas not published; compact actual [A evidence](qa/controlled-curtain-s7-convergence-A-20261225.json) and [B evidence](qa/controlled-curtain-s7-convergence-B-20261225.json) preserve exact raw SHA, per-tick energies, diagnostics/lambda statistics and selected complete records, with no generated fill-in. Peak RSS32860KiB/34400KiB. No new dependencies, art, full curtain or main changes. Three worst remaining faults: (1) ~78–83% numerical energy loss in no-force comparator; (2) high CPU for 32 iterations, B worsened jerk; (3) general finite contact, thickness, material fidelity and full drape art remain unproven. No further tuning without a new independently justified method.
