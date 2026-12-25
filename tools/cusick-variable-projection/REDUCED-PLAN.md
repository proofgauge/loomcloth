# Targeted static reduced vertical continuation from best frozen N5 state
2026-12-25. Prior true-Hessian trust N5 residual43.743 after60; frozen
in-plane x/y relaxation succeeded without changing any z bits:
xy30.5388→.0171263, z31.3183→1.61108, total43.743→1.61117; energy
decreased and exact geometry passes, Hxx SPD, reduced Hessian min
−.0128865. This supports static variable projection, NOT equilibrium.
One targeted continuation only from that exact frozen relaxed state
at λ=.25, not a restart, no previous flag changes or speed claim from
initial state.

Same source F4 surrogate, support, geometry, material, objective.
Full Hessian numerical audited, eliminate x/y quadratic block:
gred=gz−Hzx Hxx^-1 gx, Hred=Hzz−Hzx Hxx^-1 Hxz. Solve spectral
trust subproblem (including negative modes) for dz; predictor
dx=−Hxx^-1(gx+Hxz dz). Then actual nonlinear x/y stationarity at fixed
trial z by bounded existing true-Hessian block trust, all internal
candidate paths and entire accepted outer chord exact proof. Only
accepted new z state requires in-plane residual≤.02 and true energy
decrease/model ratio≥.1; every component rest/pin/area/finite gap/step
guard unchanged. Actual full residual≤.02 plus Hxx SPD and reduced
near-PSD check (finite derivative tolerance relative 1e−8) required
for static stage completion. If saddle, do not call equilibrium pass;
try no arbitrary damping, no new body force or material coefficient.
Fixed ≤12 vertical accepts (≤16 attempts each), nested ≤8 x/y accepts,
75s internal/80s external CPU1. No stage λ increase. Pretest analytic
quadratic Schur elimination matches full model energy/gradient. If
targeted study fails, HOLD/no further retry of this algorithm.
A static solution at λ=.25 is still not full-gravity drape, commercial
cloth or historical curtain. Existing N10 and N5 failures remain.
