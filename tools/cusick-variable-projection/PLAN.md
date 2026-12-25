# Frozen in-plane relaxation / variable projection feasibility
2026-12-25. Prior N10 Gauss-Newton and N5 full-Hessian trust-region both
failed static stationarity in first λ=.25, despite fully certified
contact-free geometry and energy descent. N5 final sag48.532mm, residual
43.743, source tests unchanged. Third concept is not retuning stiffness:
minimize SAME full potential in-plane x/y at fixed saved z, so vertical
search uses the relaxed-energy Schur complement if in-plane truly
stationary. Full DOF residual still required. First only a frozen
N5 saved final state diagnostic, not a new actual cloth trajectory.
Proof: exact prior N5 data, same material/geometry/support/gravity λ=.25.
On x/y block, finite-difference true Hessian of exact analytic gradient,
spectral trust-region from prior unit-tested code, no new damping,
full candidate energy decrease and all prior exact chord/pin/step/area/
finite/graph proofs. z array exact bytes at every proposed/accepted
state, no vertical movement or old acceptance change. Numeric Hessian
symmetry check and source-defined material domain. ≤8 accepted steps,
≤16 trust attempts each, 30s cap, one CPU. Residual normalized by λg
split x/y and z, report both, full force/reaction. In-plane support
requires normalized xy residual≤.02 and full residual strictly reduced,
all geometry proved; unchanged z residual may remain significant,
shows not equilibrium. If support yes, full Hessian Schur complement
of actual relaxed state (verify positive-definite in-plane block);
no vertical solve yet. If not, HOLD and do not rerun/tune. A later
nested reduced solver would require actual full residual≤.02 and exact
proof, not an in-plane pass. Unknown garment physical material unchanged.
