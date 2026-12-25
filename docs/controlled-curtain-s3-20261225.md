# S3 formation ablation: exact isometric preform, temporary release — HOLD

2026-12-25. Single comparison on [S2 B0](controlled-curtain-b0-s2-20261225.md), no retry and no default changes. **Do not adopt.** This is an ordinary uncut thin curtain. Same flat material coordinates, masses, all material target lengths (including bending), coefficients, 144 Hz clock, 144 display frames and external acceleration. S3 changes formation as one package (isometric starting geometry and temporary x/z guides at the final 9 m supports from t0; B0 gathered from flat across 0–2 s). It is not a same-initial-condition solver comparison; the isolated causal contribution of each component is not claimed.

Sources read 2026-12-25: [Disney SIGGRAPH 2021 wrapped clothing](https://media.disneyanimation.com/technology/publications/2021/wrapped-clothing-on-disneys-raya-and-the-last-dragon.pdf), temporary constraints to shape drape separate from UV-rest pattern; [Blender rest shape documentation](https://docs.blender.org/manual/uk/4.3/physics/cloth/settings/shape.html), separation of rest from initial placement; [SideFX draping](https://www.sidefx.com/docs/houdini/vellum/paneling_draping.html), gradual constraints. Only design ideas used, not copied code or assets. Unlike workflows resetting rest for a shaped drape, here the original flat bend targets remain byte-identical and no new sewn heading is invented.

Each of six spans between the existing seven final supports has a known rest arc length, 1.62 or 2.16 m, unchanged endpoints, equal material segment lengths and monotonic X. Symmetric cosine angle profiles with alternating phase, rotated into the endpoint chord basis, use one monotonic bisection root for the total chord length; extruded vertically for initial orientation. Initial edge .999999999999999–1.0000000000000033 and face .9999999999999988–1.0000000000000033. Mass and material constraints are byte-equal to S2. **Initial geometric isometry does not imply zero bend energy with flat targets.** During 0–2 s only, temporary individual x/z point position XPBD constraints on free nodes follow the base compliance convention, with smoothstep stiffness 1→0. No y constraint, row lock, pose resetting or guide after time 2 s; guide-off explicitly skips the constraint rather than flooring zero stiffness to a nonzero force. Exact no-guide one-step parity with B0 obtained. No guide at 2–4 s settling or 4–5 s pulse. Guide spring coefficients, material mass and optical assumptions are ours; correction work is not measured real energy.

| actual | S2 | S3 |
|---|---:|---:|
| all internal states / control and pulse | 865 each | 865 each |
| represented chord projected graph, material, pin failures | 0 | 0 |
| edge bounds | .980599–1.034684 | .989229–1.041284 |
| face bounds | .979459–1.058987 | .988773–1.071418 |
| total area bounds | .999822–1.001456 | 1–1.003201 |
| max tick displacement (mm) | 79.75 | 42.49 |
| peak display jerk (m/s³) | 6430 | 3058 |
| p95 display jerk, full | 167.48 | 314.21 |
| p95 display jerk, formation 0–2 | 342.75 | 108.93 |
| p95 display jerk, hold 2–4 | 48.59 | **569.09** |
| peak actual K during 2s ±12 ticks (J) | 17.983 | **1468.869** |
| 3.5–4 s mass-weighted RMS speed (m/s) | .03591 | .21752 |
| t=4 s free mass-weighted RMS speed (m/s) | .03375 | .17342 |
| t=4 s depth ranges at 20/50/80% height (m) | 1.026/.862/.533 | 1.049/.882/.607 |
| t=5.958 s pulse-control hem depth (m) | .445 | .422 |
| independent static art at 4s | 4/10 | 4/10 |

Peak S3 step at first guide-off tick289, node650 lower hem, 6.118 m/s. Guide end is state tick288; previous guide strength ~3.61e−5, max actual tick288 displacement 40.12mm, tick289 42.49mm. The stiffness-decay schedule appears gradual but the nonlinear compliance convention and original curved-state/flat-bend conflict store and release numerical tension. 2304 guided solver passes, maximum provisional projection 43.25mm, cumulative mass-weighted position corrections 3610.48 kg·m, sum of provisional iterate kinetic changes −409926 J. The latter is explicitly not a physical energy balance. Actual 2s release K and residual free motion are much worse than S2. Top 2s vertical broad folds during guides are not proof of the unassisted drape. At 4s the independently viewed central shadow is a little deeper, upper-left angular crumple worse, lower portion still flat; no overall improvement. [Actual small A/B sheet](qa/controlled-curtain-s2-s3.jpg), unaltered downsampled render pixels and labels, same camera/light. Thin/no-thickness/projected graph certificate only, not general self-collision nor independent physical material calibration. No full 144 rendered/extracted outputs or movie, no retry.

Source SHA256 0397ba3bb6d12aa68f25ac8339e9298c7fe7c3259827b8152a606a984bcc2677. The executable imports the unchanged B0 research source and original Loomcloth. Use `PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tools/probe_s3_predrape.py --b0-material previous-B0-output/material.npz --b0-data previous-B0-output/pulse-actual.npz --output new-output-dir`. Both trajectories ran once, wall75.013 s, 7 renders22.246 s, other combined52.767 s (not separately timed), peak404840 KiB. [Actual selected and full-run aggregate evidence](qa/controlled-curtain-s3-20261225.json) has source/rest/constraint/raw NPZ hashes and per-window records; raw arrays remain local.

Three worst retained defects: (1) delayed violent release and high residual velocity, (2) nearly unchanged lower flat cloth and geometry that still reads too thin rather than heavy fabric, (3) no physical contact/thickness/material calibration. Do not retry guide tuning or adopt this preform. Existing S2 is only the provisional visual research comparator.
