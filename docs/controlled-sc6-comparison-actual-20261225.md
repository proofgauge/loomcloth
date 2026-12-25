# SC6 prospective true-area comparison — HOLD (2026-12-25)

One actual run, 27.400 s wall / 27.055 s CPU, unchanged SC5C solver and
strict old contact/edge/upper face/total/pin/motion/clock thresholds.
Exact true 3D face area and new independent continuous shared-simplex
checks additionally applied. Scope, controls and isolated comparison
declared before execution in PLAN.md. Old projected material gate is still
logged and failed on t13; neither old nor new overall acceptance passed.

- Root pytest: six face-area tests passed (0.36s); 10 adjacent positive and
  negative controls passed. Independently checked frozen SC5C eight chords,
  1696/1696 adjacent face pairs CLEAR (root replay 0.371s), SC3B actual area
  failure retained. Finite input, topology, SHA and exact rational bounds.
- Outer tick12 is byte identical to SC2B, SC3B and SC5C. Before tick13
  first disagreement, every previous accepted segment, fraction, event
  position/velocity, contact impulses, dyadic choices and both old
  Dykstra trace hashes matched SC5C.
- New comparison completes ticks12 and13, i.e. 2/6; old projected flags
  recorded true/false. Tick13 true-area comparison passes, not old gate.
  Tick14: three additional represented subchords certified to fraction
  .2424389326479286, but four real TOI impulses exhaust fixed cap.
  No remaining clock consumed or fourth outer endpoint accepted.
- Tick14 event fractions 0, .001953125, .006095409393310547,
  .2424389326479286. Contact impulse counts 2,1,2,2; material impulses
  1,0,0,0. Actual first event joint response, next three pure-contact
  fastpath. No retuning, no new attempt or increased cap.
- Accepted outer motion on prefix through t13: secant jerk maximum
  25,280.7340 m/s³. Full window, natural cloth, 6-second tear, thick
  shell, artistic quality and production frame rate unproven.

Worst faults: still incomplete contact integration (cap at t14); short
coupon, not curtain; no production-quality motion/appearance verification.
Technical research progress; no main changes or production pass.

Source probe_sc6_comparator.py SHA256
665c100ac8c54432e60a1acf5731fbecf674b5d6047013c6d85a60702082be3d.
Raw exact proof files:
- actual.npz 9caaa563487e90adc1a107958fd2f4d6ab91778afcccebc03232eda4c98b85b1
- evidence.json dd077c03511ec94b84fea63fee1370b29796028fffb8111e34c2b00c80c40264
- evidence.json.gz 943cdc8f0610ac2efdbdb60168614b5238ae92672981867ba23a71058a3c27b6
- tick-14-event-00-dykstra.jsonl 85e722df52c3ae11aeaa56160d447e4661e145d35a703d3423c6e0043cb98d21
- concatenated trace14.gz.part00 + part01 210807a0dbea526d27ec787cba59655cea9ecb69b9a4004cb5724cf306d13d21
- tick13 event00 and02 trace bytes exactly those already preserved in
  SC5C actual archive (commit f679dbc41ecba5c532edf95cd179e08a19719439);
  do not duplicate. Trace SHA256 1b3b6f00254af7015b28e7b2b4ae55e0ff04fed9ab103cdc119e917e7a870585
  and 530122d068a0bf6f629a46b63220728a8f032892f9c1f5d1aa5dd6a68dffc640.

Next investigation: actual contact events at tick14; distinguish response
shell from hard guard and sequential/chattering contact vs persistent
manifold. No cap increase as a workaround. Separate staged algorithm
comparison with small pre-tests first.
Independent actual verification after execution: all newly accepted t13 final
subchord and outer path, and three t14 partial chords independently verified.
T13 all 210 eligible VF/EE pairs exact clearance lower 2.001524833 and
2.004009030 mm, respectively; adjacent 212+212 clear, true face
.931184388–1.065543689, edge .931471329–1.065487567, total .995850636.
T14 three new subchords: each 159 eligible nonincident pairs, clearance lower
2.180127305 / 2.174736169 / 2.001114340 mm, all 636 adjacent pairs clear,
strict nonincident intersection 0, true face minima .931184388 / .931278248 /
.931477312, max <=1.065544; edge minima .931471329 / .931564580 / .931762353,
max <=1.065488; total .99585–.99601, all legacy projected per-subchord pass,
pin exact and integral <=7.33e-18 m. The stop is a fixed event budget,
not an observed physical clearance or material violation on saved chords.
