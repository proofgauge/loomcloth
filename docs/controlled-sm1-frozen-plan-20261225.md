# SM1 frozen affine comparison — predeclared, no trajectory advance
2026-12-25. All 12 analytic fixtures expected (11 PASS, contradiction HOLD),
including explicit hard initial residual vs pin work and moving-wall
gap-depletion accounting. Independent v1 read-only Fraction audit all 9
old controls exact to binary error; v2 extra analytic work splits tested.
Frozen t14/t15 start from exact SC9 accepted previous outer state and
actual source driver, external-only w from original B0 fields (no predictor
material sweep, no call to S.advance/c._solve). Free hard struct 20 full
row rank, 42 prescribed fixed-only rows, no affine equality imposed on
fixed-only rotations: directly check actual fixed edge chord and report
their affine residual and soft fixed-only energy separately.

For each of two states and A/B policy, exactly one complete convex
affine QP with all original source struct/shear/bend rows; free hard
equalities, compliant alpha original. Candidate finite contact rows
selected by exact old broad/near within response+old ALMOST. A:
nonclosing persistent normal. B: allow closing only with start-safe
conservative separating-axis gap bound (rational dot and upper-rounded
axis norm); closest feature linearization still not sufficient for
actual finite collision, so exact original whole-chord oracle required.
B bound conservatively round up. No added friction or tuning. Enumerate
bounded<=12 unique active row subsets using direct KKT solves (only
bit-identical row+rhs dedup, all original rows audited after). On
singular/infeasible/undefined/hard-guard or time cap HOLD, no repair.
One CPU, 30s global internal deadline, 60s external. Full candidate
velocity/positions saved only as frozen diagnostic, not a physical advance.

Check full affine KKT, nonnegative contact multipliers, complementarity,
hard residual/linear work, explicit soft/hard/contact pin work, hard
residual work, B closure dissipative work; nonlinear residual and exact
old actual chord clearance+finite+adjacency/edge/area/total, pin/integral/
step. Strict geometry no tolerance changes. Compare late free RMS/p95/max
jerk/accel against same SC9 and SC1 ON previous accepted history; compute
mass weighted material/contact impulse oppose and unexplained residual
work. Mixed or increased motion cannot pass. Candidate is supported only
if all gates pass and critical motion and artificial work are not worse;
geometry may reject despite analytic QP. No action after the candidate,
no new accepted flag in any old evidence, no six-tick claim.
