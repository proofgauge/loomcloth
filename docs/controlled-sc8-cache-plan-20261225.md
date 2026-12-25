# SC8 exact runtime-reuse comparison — 2026-12-25
Independent SC7 bounded run completed 4/6 in 57.108 s, not accepted.
25 sampled static finite checks consumed 29.396s of wall (51.5%).
Independent read-only five distinct saved endpoints: fully identical all
pair rows/distance bits/counts, CPU 6.401→4.191s (1.527x). 
SC8 keeps SC7 unmodified, same physical conditions/source/cap and full
proofs. Only run-local bounded exact byte memoization of pure scalar
classifier (LRU4096) and complete identical static endpoint/face proof
(LRU32). Source+runtime constants and ordered full bytes, no rounding or
cross-run cache. All other continuous chord tests remain unchanged and
are recomputed. No changes to Dykstra, trace, event policy, pin, integral,
time caps or thresholds. Cache hits record real lookup cost and source
timing separately. No exception caching. First benchmark old/new full
rows/counts and exact distance bits on five saved different endpoints;
whole endpoint identical key, one-bit difference and LRU eviction tests.
One actual run only from exact SC1 tick11, 60s/56s internal one CPU.
Recorded SC7 accepted prefix and all old Dykstra traces must match bytes;
if shorter run or mismatch HOLD. A complete physical comparator is not
an old projected-gate, artistic, thick-shell or production pass.

Initial root strict cache pretest: equivalent, but CPU5.002→5.480s
(.913x), not GO for actual; source overhead differs from independent
lean dict benchmark. Preserve v1. One narrower implementation change:
only scalar immutable primitive row values are shallow-copied; FAST
already validates arrays, and an invalid byte key cannot hit a valid
one. Miss still invokes exact original validation; exceptions not cached.
Re-test same frozen endpoints. If not measurably improved, hold rather
than retry actual solver.
