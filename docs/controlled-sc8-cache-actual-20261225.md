# SC8 exact diagnostic memoization — HOLD, 2026-12-25
Root v1 cache pretest preserved exact rows but slower 5.002→5.480s CPU.
V2 one narrow change (scalar immutable primitive dict copy, no redundant
FAST-validated input array scan): five distinct stored endpoint full rows,
binary distance hex and all non-time summary counts exactly equal;
3.747→2.847s CPU (1.316x). 288 hits/892 misses; identical endpoint hit,
one-bit changed endpoint miss, bounded eviction correct. Independent
first lean adapter bench 6.401→4.191s (1.527x), CPU only. Actual speeds
are measured for these small fixtures, not full production acceleration.

One SC8 actual run of unchanged SC7 solver with strict diagnostic cache:
5/6 outer steps 12–16 completed (SC7 4/6), tick17 partial fraction
.6941958665847778 then fixed 56s internal cap (wall56.046s, CPU54.519s,
max RSS146420KiB). Identical preserved SC7 prefix all recorded outer
positions/velocities/ticks and 15 prior subchord arrays plus 3 Dykstra trace
hashes. No altered threshold, solver, cap, event policy, independent
continuous checks or extra impulse. Pair cache 1816 hits, 4084 misses,
0 evictions, max4096. Complete static endpoint cache 8 hits/25 misses,
max32, source and lookup timing separately recorded. No new traces.

Root observed new t16 full accepted under separate comparator incl old
projected and strict guard; t17 not accepted. Max same-window acceleration
207.158→179.037, jerk31510.522→25280.734; all p95 jerk7435.144→12273.412
worse. No full comparator acceptance or quality pass. Numerical stop is
runtime budget, not proof the remaining path is safe. Independent later
chord audit separate. Next optimize duplicate full outer proofs or consider
verified native collision candidates only if worth actual speed and exact
equivalence; do not increase cap or erase motion fail.

Source wrapper SHA256 0a326fa81e28fd60af9703c40dc673e028f5d7519cb6fe121d7281e10582607d.
SC7 original solver SHA2c03a84e19d7245748a977159ec9836dd643ce63874678487410fcb8f34d3747.
Actual:
- actual.npz bfab012e7c0a35d3db4dd742848af85d4a9eda3502fafe39e5e59ec9a6baabe0
- evidence.json f69596825b173fcee9768af76149e5e1735ec569e6df652f75cb1d4601e9d0b2
- cache-report.json 2cccd6bb05e9655bc8bb9b506f48b4a48897acdb5bb03a27b21f68406075fd07
- concatenate evidence.gz.part00…02 0e9e0e092888df0d659f2ac5c268f7b43473d930265bcafcad10f07be8efc03d
- all previous traces exactly same as SC7 archive, no duplicate.
Independent actual audit: SC7 t9–15 outer arrays, 15 prior segments,
3 raw trace SHA, old event arrays and static non-time diagnostics equal.
New five subchords plus outer16: exact eligible VF/EE counts 210/210/210/
210/190/292; conservative clearance lower mm 2.0727744 / 2.00715844 /
2.00231004 / 2.00171927 / 2.00194657 / 2.00142509; strict crossings 0,
1272/1272 thin adjacent pairs clear. True face .985083738–1.078913734,
edge .984361811–1.078837206, old projected all new intervals PASS
(outer16 minimum .982691026), total 1.00731–1.010494, pins exact,
subchord integral <=9.80e-18m and outer16 1.863e-17m. T16 tail 2 soft alerts,
zero extra impulse. T17 not complete. Motion free p95 secant jerk improves
26281.20→24551.33 but stored free p95 25429.51→26445.68 worsens; no global pass.
Cache QA scoped GO only for exact FAST valid finite f64 + integer shared
calls; not general public API (malformed fractional shared could alias).
No overall runtime ratio claimed because the compared runs do not cover
identical numbers of actual completed ticks.
