# SC5C actual joint contact/material response — HOLD, 2026-12-25

Scope: 39 vertices / 48 triangles U coupon, starts from unchanged saved SC1 tick 11.
Same six-tick window (12–17), 2 mm nonincident separation; 2.001 mm guard,
edge .92–1.08, projected face .92–1.08, total area .98–1.02; no weakened gate.
No tear, thick surface, render, export or production adoption.

Actual run 21.014 s wall, 20.919 s CPU; 1/6 completed outer ticks, five accepted
subchords; tick 12 exactly matches SC3B/SC2B. At tick 13 joint contact and material
Dykstra events took 317 and 28 cycles. Contact path and edge bounds pass on the
rejected remainder, but the old projected face rule fails. It is not accepted.

Independent exact read-only recheck:
- All 210 nonincident VF/EE pairs on the rejected remainder have certified
  minimum 2.001525 mm, and zero strict crossings. Accepted fifth segment
  independently certified at least 2.018515 mm.
- All 86 edge ratios on the rejected remainder within .931471329–1.065487567
  (both decimal and binary old bounds); total area .9958506.
- Two projected B2 face ratios .919054738292764 and .9195786156265773 fail
  old .92 threshold on faces 41,42. Actual rotational-invariant continuous
  true area lower bound across all 48 faces .931184388219093; face 42
  .931725622175730, i.e. projection is additionally an orientation proxy.
  The original flag remains HOLD; this does not authorize a relaxed gate.
- Joint events: max mass KKT residual 7.42e-18, complementary residual
  9.427e-13, dual gap error -9.777e-13, energy defect <=1.69e-19 J,
  reaction momentum <=4.38e-19 Ns. Numerical normal response uses the
  original velocity tolerance, not exact interior; geometric clearance
  is independently certified on represented chords.
- Edge 81 material impulse .000240728 Ns; upstream edge 74 .000032436 Ns;
  vertex 34 velocity change .200129 m/s, vertex 31 .015569 m/s.
  Previous SC3B genuine material edge .847179 and projected face .830429;
  the material load now propagates, but the whole run is not accepted.

Worst remaining problems: old projected-face failure stops tick 13;
only 1/6 complete; simplified coupon is not the final curtain and thick-shell,
adjacent incidence, production performance and visual quality remain unproven.

Source SHA256 56d47160fb27bb2fa1963cd2152c5dcceaad5b2219b9b9a794ee0102de3697ae.
Evidence SHA256:
- actual.npz d6c04bdb23e3caede940d01edd8672cb5b2d67a05c389a9fd918538b8da0696a
- evidence.json 7956ffd3413a4d99b86a0a0377ca7a7dcc08a8a5118fa0afaea8a4240a67cef6
- evidence.json.gz 96b1493a2448a78e4923cfcfb4309e63b10ebc7031c378d689b31e7c87a1765a
- tick-13-event-00-dykstra.jsonl 1b3b6f00254af7015b28e7b2b4ae55e0ff04fed9ab103cdc119e917e7a870585
- concatenated trace00.gz.part00…12 ae5c7993ad9fe908783ed7c24ab89c8ffad05e0fc411ea47053f51211f22ec48
- tick-13-event-02-dykstra.jsonl 530122d068a0bf6f629a46b63220728a8f032892f9c1f5d1aa5dd6a68dffc640
- tick-13-event-02-dykstra.jsonl.gz f45f5dce0c982ac3582e84ecdb378a6f7e4d8d750843cdb8b2f31415d83cd88f

To reconstruct trace 00: concatenate part00 through part12 in lexical order
using cat, verify SHA256, then decompress with gzip. Evidence is actual
saved data; no simulation is needed for read-only analysis.
