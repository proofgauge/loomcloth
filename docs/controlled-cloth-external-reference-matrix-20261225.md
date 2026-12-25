# External reference matrix — 2026-12-25

Purpose: compare approaches before choosing, not blindly add dependencies.
All URLs read 2026-12-25. No upstream files copied, no package installed,
no network call added to runtime, no paid services. License and dependency
review on exact pinned version required before integration; artifact rights
are separate from software license.

| Candidate | Primary source / license | Role and caveat |
|---|---|---|
| PositionBasedDynamics | https://github.com/InteractiveComputerGraphics/PositionBasedDynamics and https://github.com/InteractiveComputerGraphics/PositionBasedDynamics/blob/master/LICENSE (MIT) | CPU/OpenMP XPBD stretch/bend reference. Current DistanceFieldCollisionDetection.cpp dispatches collision targets to rigid/tet; triangle-cloth self contact is not established by the example. https://github.com/InteractiveComputerGraphics/PositionBasedDynamics/blob/master/Simulation/DistanceFieldCollisionDetection.cpp and issue https://github.com/InteractiveComputerGraphics/PositionBasedDynamics/issues/82. |
| ClothDD | https://github.com/colingalbraith/ClothDD (MIT) | CPU threads/domain partitioning and GPU graph coloring. Advertises floor/sphere geometric contact, not a guarantee of finite VF/EE cloth self contact. Performance reference only. |
| Codim-IPC | https://github.com/ipc-sim/Codim-IPC and https://github.com/ipc-sim/Codim-IPC/blob/main/LICENSE (Apache-2.0), original https://ipc-sim.github.io/C-IPC/ and https://arxiv.org/abs/2012.04457 | Most relevant independent physical thickness/strain and continuous contact reference. Requires feasible initial geometry, converged certified trajectory; significant CPU C++ dependency and solver cost. Original paper's cloth example is not an actual runtime benchmark on this machine. |
| libuipc | https://github.com/spiriMirror/libuipc (Apache-2.0) | CUDA backend; GPU machine reference, not CPU primary. Blender integration has a separate license boundary. |
| Mitsuba 3 | https://github.com/mitsuba-renderer/mitsuba3 and https://github.com/mitsuba-renderer/mitsuba3/blob/master/LICENSE | LLVM CPU and CUDA rendering. BSD-3-style terms include additional enhancement licensing language; review before redistribution. Not a physics solver. |
| Blender / Cycles | https://www.blender.org/about/license/ | Existing renderer; Blender GPL, Cycles available Apache-2.0. Authored artwork/output can be commercially used; imported asset rights are independent. |

Suggested comparison: retain XPBD small-coupon currently tested; use C-IPC as
independent algorithm reference for physically thick surfaces; ClothDD as
parallel performance inspiration after strict contact. If the primary method
cannot resolve a real hard-contact case, consider gap-aware timestep-wide
finite-axis constraints from Stewart–Trinkle (2000)
https://www.cse.lehigh.edu/~trink/Papers/STicra00.pdf and Otaduy (2009)
https://cgl.ethz.ch/Downloads/Publications/Papers/2009/Ota09/Ota09.pdf,
with analytical unit constraints and fresh independent continuous clearance,
not a claim of reproducing those solvers. Full implicit C-IPC remains
independent comparison, not installed.

Simulation and visual mesh are distinct: midsurface physics must account for
real physical spacing where desired thick shell is used; Solidify is not
collision proof. Weave, sheen, anisotropy and microdetail are shading;
add after validated ordinary cloth motion. Tear seam/frayed yarn and export
are later phases. No third-party model, texture or code copying.
