# Distinct true-Hessian trust region static comparator
2026-12-25. Prior N10 GN descent held, all exact geometry passes but
residual1→893, 593 attempts, 60 force-nonconverged λ=.25. GN Hessian
J^T W J neglects c∇²c geometric terms, especially tension-induced
transverse stiffness; no evidence of actual contact obstruction.
Do not tune damping, source material, caps or DC. Compare a different
solver: true numeric Hessian of the same analytic gradient, symmetric
approximation and audited central differences at fixed scaled step
1e-6*rest h. Quadratic subproblem spectral trust-region method,
source Moré & Sorensen1983 https://doi.org/10.1137/0904038 (concept only,
not reproduced code). Explicit positive/indefinite/hard-case unit
controls, KKT and predicted model reduction. Verify Hessian symmetry
and independent directional H@v vs central difference at half step
before actual. Full objective and old exact geometry/energy descent
guards, no force/integration changes. Trust radius initial RMS half
rest mesh spacing, max RMS .0125m with old per-vertex step cap separate.
Standard model ratio .1 accept/.25 shrink/.75 grow, fixed before run,
not physical parameters. Invalid geometry/model/domain -> shrink radius,
bounded attempts; no pressure projection. First actual N5 coarse static
λ=.25 stage only, same physical F4 surrogate, no score or drape claim.
N10 same initial seed and 4-stage contract only if N5 converges with
old stage residual≤.02 and all proofs; one actual N10, same 85/90s,
60 accepted stage cap. N5 only calibration of numerical method, not
change physical criteria. No historical/production adoption.
