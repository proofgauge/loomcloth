# SM1 same-increment material–contact method comparison, 2026-12-25
Research stage after SC9 completed 6/6 strict physical coupon, no natural
motion acceptance. Earlier SC8 exact reconstruction shows free-vertex
late p95/RMS worse; gravity/drag direct increments .071–.078m/s, material
prediction .53–1.28m/s, opposing contact about 1m/s (dot cos ~−.99).
Re-running split predictor/contact or adding arbitrary damping is not a
new principled method.

Source comparison before code: (A) persistent-contact nonclosing within
old response shell; (B) gap-aware unilateral contact over the same
increment, permitting closure only up to fixed hard guard; both coupled
with the same compliant material objective, not a post-hoc velocity
kick. (C) nonlinear C-IPC barrier/CCD line search is an independent
reference with greater CPU complexity, not the first small implementation.
Original SC7/SC9 strict full-chord Euclidean VF/EE guard 2.001mm, old/new
edge/area/total/shared incidence/clock/pin/energy gates remain independent
and unchanged. No broader claim of physical contact force equivalence.

h=1/144; B0 external-only w=(v+a h)exp(-damping h), material
C'_i=c_i+h J_i u (all pin velocity offsets explicit), compliant
alpha original compliance(s), hard structural alpha=0. Objective
1/2||u-w||_M^2 + sum(C'_i^2/(2alpha_i)), hard affine C'=0.
Contact G u>=b (A b=-G_pin u_pin, B b=-(g_start-guard)/h-G_pin u_pin
for a certified safe starting separation; threshold itself unchanged).
No friction or invented extra weight. This is a prospective affine
linearized increment, not exact nonlinear cloth or reproduction of cited
algorithms. Source: Macklin et al. XPBD 2016 eq 5–9
https://mmacklin.com/xpbd.pdf#page=3 ; Stewart–Trinkle incremental
unilateral constraints https://www.cse.lehigh.edu/~trink/Papers/STijnme96.pdf ;
Bridson et al cloth contact https://www.cs.ubc.ca/~rbridson/docs/cloth2002.pdf .
Read 2026-12-25.

Analytic first stage only: 1-D one/two free masses, teaching m=1/2kg not
cloth physical mass calibration, a=.01m/s, original shear .97 compliance,
hard exact. Test no contact, active wall, separation, moving wall,
coupled two-body against wall, mutual contact, and contradictory hard
constraint. Compare both persistent/gap-bound algebra, analytical
minimizer/positive multipliers, all equation residuals, momentum,
KKT, passivity, external pin work, hard residual work. Infeasible must
return HOLD; no tolerance changes. Fixed controls include deterministic
rerun and no-contact recovery. Also a geometry-algebra control real
gap2.10mm and .01m/s approach so gap-aware permits closure while the
nonclosing policy stops; physical remaining gap>2.001 only for this
analytic geometry. Active gap-bound fixture deliberately approaches
hard guard; exact proof must never infer > from rounded equality.
Prototype selects neither policy from looks; frozen t14/t15 actual
one-step evidence only after controls, if hard geometry/energy/linearity
unresolved HOLD. No production, no full-curve or motion claim.

Risk: actual 20 free structural edges deviations max1.713/1.627mm,
42 fixed-only; enforcing exact affine hard equality is not equivalent
to finite original 8 XPBD sweeps. Work of initial constraint residual
must be explicit and measured, not called physical external work.
Separate fixture uses zero residual. Actual state may be infeasible,
which is a real rejection, not a reason to relax thresholds.

Unit v1 stopped at the final analytic contact-bound fixture: the proposed
w=-.05 was not sufficiently closing after the actual compliance (k≈780),
so the hand expectation of an active bound was wrong. No simulation.
Retain v1. Replace the teaching input using direct analytic construction
w=(1+k)*bound-a, guaranteeing positive constraint multiplier a by the
fixture equations, not by changing the method/thresholds. This is an
artificial regression input, not a measured cloth velocity.
