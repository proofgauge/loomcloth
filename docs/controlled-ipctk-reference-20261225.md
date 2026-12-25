# IPC Toolkit 1.6.2 native CCD reference-only — NO-GO for direct replacement
2026-12-25. User suggested IPC Toolkit; independent source/license audit
confirmed MIT, CPU wheel, native raw minimum-separation CCD API. Sources:
https://github.com/ipc-sim/ipc-toolkit/tree/v1.6.2
https://github.com/ipc-sim/ipc-toolkit/blob/v1.6.2/python/src/ccd/tight_inclusion_ccd.cpp
https://continuous-collision-detection.github.io/tight_inclusion/
https://pypi.org/project/ipctk/1.6.2/#files
Read 2026-12-25. PyPI provenance source commit 078cc9fd07852a2809880f064e8b61179080aaf5.
Downloaded pinned official Linux CPython3.12 x86_64 wheel (not source build):
SHA256 7b443bd93824a13b1164855e7c2e02589da3baffe445d430558b4e4371a69181.
Verified wheel byte hash, RECORD entries and MIT license; only isolated local
target with --no-index --no-deps (existing NumPy/SciPy, no upgrades). No
production dependency, no external data copied into repo, no runtime network.
Actual import 1.6.2. No wheel binary is committed.

One pure diagnostic experiment: seven analytic positive/negative controls
match expected classification. Frozen SC8 saved accepted 20 subchords + five
outers, SC1 OFF t11→12 true known endpoint deficit; same old broad candidate IDs
and old exact independent dyadic oracle. Fixed minimum 2.001mm, tmax1,
tolerance1e-6, bounded 100000 iterations, no_zero_toi=False, default BFS.
No changed simulator, guard, pair partition, thin adjacency or acceptance.

Actual 26 represented chords, 5303 eligible pairs. Exact old oracle all
expected, native detected known negative exact endpoint witness. On the
old-certified safe represented chords, native returned **448 conservative
alerts** (including zero-TOI). In this comparison they do not prove a physical
failure; exact guard proof remains authoritative. Runtime old oracle CPU
0.730826 s (includes broad-phase); native per-pair calls 1.961837 s (excluding
broad-phase), total benchmark wall3.210s. No claimed false negatives from these
limited tests, no general timing ratio or all-cases proof. Direct substitution
would both add conservative alerts and cost more in this tiny-coupon path.
Batched native broad/candidate API or other native math could behave differently,
but do not change original exact guard to obtain a pass. Existing static
classifier, material exact proofs and repeated contact coupling are larger
bottlenecks.

Source SHA256 1803fd0766f54d55ad34ac419b01833ec26e8bd97fb5220a15d35e6da477b520
Evidence SHA256 4ad346089ae477fb12e6a0fe97a0b072a5c0b01edc92a9dd80a9a8e2732962bc
HOLD for full Loomcloth; no runtime/production adoption.
