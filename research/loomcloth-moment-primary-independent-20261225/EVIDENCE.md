# Moment-primary frozen residual independent audit, 2026-12-25
CPU1, 4.60 s. No producer import or original IVP/BVP/runner, no geometry generation, render or source change. All original raw receipts preserved, old and new overall HOLD unchanged. Exact moment-primary chart uses immutable old mu and exact-law theta IVP: with ell > 0, theta_u=mu/ell², physical moment B ell² theta_u/L=B mu/L. Its strong equilibrium residual is an independent nontrivial equation, normalized −(mu_u+beta(1-u)ell cos(theta))/beta. The full all-domain bound is a valid numerical certificate of the mathematically defined new chart, not of arbitrary numeric interpolation of theta. Exact old cubic coefficients, cumulative integrated moment, all value/derivative joins independently verified by Bernstein controls. Positive F_ell and bounds guarantee local branch and unique angle IVP on the domain. Conservative implicit derivative bounds for ell and theta, and for f'' where f=beta(1-u)ell cos(theta), follow by chain rule. Exact Taylor enclosure at all endpoints, dyadic outward rounding, interval partition covers 0..1 and all spline knots, quadratic Bernstein of mu' plus degree-elevated linear f endpoint enclosure plus f''*du²/8. Independently reproduced all 4171 exact ratios and display numbers. Same gate 1e-7, worst 1.0117228187486773e-8. The true physical reference law is the existing F4 small-strain surrogate (not measured tangent/compression/historical heavy curtain).

Stored numerical DOP/RK states and Picard comparisons verify the exact-law representation, but actual derivative arrays are analytical from the constructed rate law. Independent finite-difference physical moment comparison stopped because all 326 source-midpoint positions are interior at both h values; empty endpoint masks passed to dense interpolation by unguarded angular_fd. No dense IVP polynomial coefficients stored. Hence no new independent FD result; no final root receipt, geometry finite-thickness/weak/modal stage or full physical acceptance. Do not infer missing tests or replace old failure. Source-level fix if separately approved is to guard each empty mask without altering any actual nonempty computation, preflight all three mask occupancy patterns using synthetic known function and preserve original HOLD. This audit did not make that fix or rerun numerical IVPs.
## Exact stdout
```json
{
  "scope": "frozen moment exact all-domain residual certificate PASS; entire original run HOLD, independent FD/geometry/weak/modal absent",
  "hashes": {
    "mu": "26ffef286371e2e2f1d0325dba0f1a126ff0b882733391c7839336149171ed0c",
    "strong": "44762698882ce0b8b1421dc3e3535c9c8b5aacbda29f76061394f26c2536afa7",
    "angle-ivp": "93bd50aef0ff479018a35b6a3f03311f1a7e93a64046ad55ac915e663a3445af",
    "angle-comparison": "31d69b293ff49b94cdb5ff4ad6be69bf302ffd486012894f558f540557f7b6d8",
    "picard": "8d872d58bef84edd39ba61cbddf73ee41f79ea4d42cf36ddfc037c4820585958",
    "root-prefix": "e17dfb09e2bd67be3d45c5061e80fff4f0af9541ca98745a11e2f3c18733070b"
  },
  "array_receipt_checks": 36,
  "interval_count": 4171,
  "exact_bounds_reproduced": true,
  "worst_rational": "12230978378785675/1208925819614629174706176",
  "worst": 1.0117228187486773e-08,
  "worst_interval": [
    "1/1024",
    "5/4096"
  ],
  "min_upper": 9.0184664031063e-10,
  "mu_minmax": [
    0.0,
    0.5595175003057684
  ],
  "mu_deriv_bound": 1.1277884725433287,
  "mu_second_bound": 1.152862704769818,
  "ell_range": [
    0.9999999053689113,
    1.0000000642380646
  ],
  "theta_upper": 0.18575142258294672,
  "Fell_lower": 0.999999716957455,
  "Mf2": 0.823752796682495,
  "Klip": 3.8034224068327194e-07,
  "picard_theory_bound": 1.3371204191542501e-14,
  "picard_numeric_difference": 1.1379786002407855e-14,
  "picard_q_8_16_vs_32_max": 2.7755575615628914e-17,
  "angle_DOP_RK_max": 1.0796918914479647e-14,
  "actual_Rtheta_relative_563_sample": 7.793765632868599e-14,
  "actual_Rtheta_relative_257_sample": 2.1675965054330598e-14,
  "stretch_actual_range": [
    0.9999999056524941,
    1.0000000219575704
  ],
  "old_shoot_position_diff_m": 1.3287981825982342e-15,
  "two_actual_position_diff_m": 2.1076890233118206e-16,
  "actual_arc_m": 0.06000000000801673,
  "clamp_moment_Nm": 3.5436108352698665e-07,
  "gravity_moment_Nm": 3.5436108352699893e-07,
  "tip_moment_Nm": 0.0,
  "FD_empty_masks": [
    [
      326,
      0,
      0
    ],
    [
      326,
      0,
      0
    ]
  ],
  "elapsed_s": 4.601414548000321
}

```
