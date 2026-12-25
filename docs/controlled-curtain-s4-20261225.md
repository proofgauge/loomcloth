# S4: sewn-heading inspired boundary, single B0 comparison — HOLD

2026-12-25. Same flat undeformed material start, 10.8×18 m/194.4 m²/486 kg nominal area-lumped mass, 651 nodes/1200 faces, identical flat bend/structural/shear targets and solver, 144 Hz and original pulse clock, initial conditions except the changed support condition. [B0 S2](controlled-curtain-b0-s2-20261225.md) was the comparator; [S3](controlled-curtain-s3-20261225.md) was rejected and neither the preform nor its guides are used here.

Sources (read 2026-12-25): [ShowTex curtain pleats](https://www.showtex.com/en/knowledge-hub/curtain-pleats-and-fullness) describes different fullness/heading styles and rolling folds from rippled headings; [Theatrequip](https://www.theatrequip.com.au/products/curtains/main-curtains/) describes a modern sewn-in heading attached to heavy webbing; [Rose Brand](https://www.rosebrand.com/custom-curtain-services/curtain-fullness) describes curtain fullness and pleats; [SideFX Vellum tips](https://www.sidefx.com/docs/houdini/vellum/vellumtips.html) cautions about interactions between pins and stiffness. None establishes this ancient curtain or numerical material. The 20% fullness is the frozen comparator (ours), not the 80–100% theatre main curtain typical of Theatrequip. No modeled tape or actual gathered layers, no hidden extra material, no claim of installed mechanical movement.

The narrow candidate is a continuous curved, prescribed top-row boundary: all 21 existing top vertices rather than seven are pinned. The same seven B0 final locations are recovered to roundoff. Six spans with 3/4 equal material-length edges are solved for their final endpoint chord using one deterministic symmetric cosine-angle family; scaling those edge angles by the same smoothstep over 0–2 s, then integrating the lengths and centring X, preserves every material edge and gives the 10.8→9 m projected width. Intermediate trajectories differ from B0. No guide, no forced lower rows, no full-height preformed drape. Heading preflight: 289 endpoints; edge ratio .9999999999999981–1.0000000000000018; represented linear chord edge min .999997869; min X step .379 m; final original seven error 1.78e−15 m. Max support speed .88524 m/s; first .003107 and last .008942 discrete m/s followed by still heading. Fixed-boundary mass changes from 2.16 to 8.10 kg, peak kinematic heading energy .202→1.216 J. Prescribed support work/reaction not measured. Top sag is zero by definition, **not** measured improvement in cloth weight.

| actual | S2 | S4 |
|---|---:|---:|
| control and pulse internal states | 865 each | 865 each |
| exact graph/material/pin failures | 0 | 0 |
| full edge ratios | .980599–1.034684 | .970352–1.026727 |
| face bounds | .979459–1.058987 | .976299–1.033522 |
| total area ratio | .999822–1.001456 | 1–1.001333 |
| peak tick displacement (mm) | 79.75 | 12.32 |
| peak display displacement (mm) | 313.89 | 70.58 |
| display jerk peak | 6430 | 1062 |
| full display p95 jerk | 167.48 | 99.81 |
| 0–2 s p95 jerk | 342.75 | 168.00 |
| 2–4 s p95 jerk | 48.59 | 60.97 |
| postpulse max jerk | 68.44 | 145.15 |
| t4 depth ranges at 20/50/80% (m) | 1.026/.862/.533 | 1.048/.940/.595 |
| release-window common-free K peak (J) | 17.969 | 28.433 |
| 3.5–4 s common-free mass RMS speed (m/s) | .03613 | .04519 |
| t4 common-free end RMS speed (m/s) | .03396 | .03326 |
| t5.958 pulse-control mean hem depth (m) | .445 | .334 |
| independent static art | 4/10 | 4/10 |

This shows an **85% decrease in peak internal displacement and 83% decrease in peak frame jerk**, but the hold/window jerk and postpulse peak are worse. Independent actual t4 front/oblique/final image review: stronger central shade persists farther down, upper-left crumple increased and most lower fabric remains flat, no overall gain in static artistry. No mature heavy cloth. S4 is useful evidence for formation boundary design; **not accepted** or combined into S2 or a fracture solver. No clearance/thickness/contact guarantee beyond exact projected graph on the represented thin chords. No comparable measured material parameters.

Seven actual small 640×720 renders, same camera and shader, [selected A/B sheet](qa/controlled-curtain-s2-s4.jpg), labels only. Full source SHA256 55fdef3a813a52aa95fc4cd1d7f672eb81329c2d04bd33d6f660419d0440ccae. Re-run only by explicit choice with `PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tools/probe_s4_heading.py --b0-material previous-B0-output/material.npz --b0-data previous-B0-output/pulse-actual.npz --output new-output-dir`. The S3 script is imported only for numerical statistics helpers, not the preform/guides. Original setup and base remain unchanged. Actual wall 51.883 s, seven renders12.912 s, other combined38.971 s (not separately measured); peak 410292 KiB. [Actual compact evidence](qa/controlled-curtain-s4-20261225.json) retains immutable raw evidence/array hashes and selected internal records; no full 144-frame visual output or mesh export. No additional dependency, fees, or network in simulator. Worst faults: (1) broad flat lower section and thin weight appearance, (2) residual/hold/postpulse motion worsening despite improved initial movement, (3) artificial heading reaction/contact/weight and uncalibrated constituent material. Do not tune this same approach repeatedly.
