# SM1 same-increment affine contact/material results — NO-GO
2026-12-25. SC9 physically completed 6/6 short coupon, natural-motion HOLD.
Root analytic teaching fixtures 12 expected (11 PASS, contradictory hard
contact HOLD), deterministic, 1–2 mass active/inactive/moving, A nonclosing
and B gap-aware, explicit hard initial residual work, fixed pin work,
closure dissipation. Original v1 erroneous expected active fixture retained,
corrected by analytic construction not changing threshold, no actual
solver at that point. Independent v1 exact Fraction audit all nine matches,
stationarity ≤1.61e−15; additional roots tests energy error ≤1.16e−14J.

Four frozen actual-state proposals: t14/t15 each A/B from SC9 exact saved
start positions/velocities, same pin driver and external-only B0 gravity/drag,
no old material prediction or actual state advancement. Original material
compliance states and fixed-only kinematic constraints retained; full same-
increment affine QP with 20 free hard structural rows, 16 shear, 16 bend,
contact start rows9/6, original hard/soft thresholds. Wall7.078s.
All numerical QP candidates solved, old and exact edge/face/total/adjacent/
finite/VF-EE component gates pass, but ALL step, motion and work gates fail.
Step t14 A/B 12.7191841mm, t15 A15.7513164/B15.7894626mm >12.5mm.
Hard initial residual artificial work t14 A/B1.5990242483J,
t15 A1.190196274J/B1.196680774J. Full work closure <=1.40e−13J independent,
which means the numerical solution is consistent, not the constitutive
model physical. T14 no contact force at all, A/B identical; t15 one active.
Old shear energy 119.07759J(t14)/66.63106J(t15) from alpha=6.185567e−8
m/N (nominal k16.17MN/m interpreted as energy), after same-increment
solve ~.0106/.0118J; bend energy .22019/.32589J. Huge old residual energy
release dwarfs actual kinetic energy. Full soft ΔU−119.273/−66.934J,
implicit diss120.848/68.097J, tiny free ΔK~.009/.013J. This is not a
physically measured textile model, and exact linear hard equilibrium
is not the same as original finite XPBD sweeps.
T14 free jerk p95 50,152 vs SC9 24,638; t15 A/B ~42,366/42,159 vs
SC9 11,090 (SC1 8,068). No geometry, energy or motion approval.
In particular switching soft shell policy A→B is not the root fix.
No new actual steps, no old flag changed, no production adoption.

Next source-first calibrate finite orthotropic membrane and bending
material in standalone measured modern textile samples at actual
units, not replacing the old density/initial state to obtain a pass.
Source e25f56b0ee6d90d07629759afc357b0120628356824f404bb04d3641c1ee4b74,
frozen-evidence.json SHA0e6d36f16784a19ae6e754aa326ac82f820483d9b6dacf4ab5c5b9a58514dc7d.
