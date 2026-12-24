# Studio physics-query and pin validation (2026-12-25 JST)

**Scope: local Studio GET request inputs only**, based on [latest accepted main 3dc3dcf2ecae1ed7c0b46b8bfec6b4e9483214a5](https://github.com/proofgauge/loomcloth/tree/3dc3dcf2ecae1ed7c0b46b8bfec6b4e9483214a5). Initial source investigation was on 6877aec7 (same Studio output-budget source d1f25c5a). The independent [one-slot guard](studio-render-slot-20261225.md) was merged during investigation; apply the exact disjoint parser/UI changes on that new base before testing, not an overwrite or reimplementation of the semaphore. Keep previous output pixel-frame budget and current simulation clock, alpha safety, fixed silk gather/metrics, renderer, CLI, direct Python APIs, presets and workflows. No new package, paid service, public server, audio or non-civilian preset execution.

## Request contract

The original Studio controls define meaningful user-facing bounds. For local `/api/frame` and `/api/export`, validate optional numerical values **before** any cache evaluation, Scene, iterator/temp directory/encoder, or heavy render slot. A provided numeric control must occur exactly once and be a valid finite number. Missing control stays missing (so the existing preset's own physics applies), not forcibly set to a UI slider's initial visible number. Explicit blank, duplicate, malformed, NaN, ±Inf and out-of-policy values return HTTP 400. Retain blank query values for these two routes so malformed numeric values do not silently become omission.

| Query field | Studio UI range, retained by API | Meaning on omission |
|---|---|---|
| wind | 0–2.5 inclusive | None → preset config (UI sends 1 initially) |
| turb | 0–1.5 inclusive | None → preset |
| stiff | 0–1 inclusive | None → preset |
| grav | 0–15 inclusive | None → preset |
| light | 0.3–2 inclusive | None → default light (UI sends 1 initially) |
| t | UI 0–6; existing wider finite API clamp **0–30** remains intact | current preset warmup |

For time, a finite supplied value, even outside [0,30], is still clamped by the old bounded API rule. This is intentional backwards compatibility, not a claim that a 30-second preview is inexpensive. Nonfinite time is no longer turned into 30 seconds (Inf) or propagated as NaN. No change to the actual physical integration, clock or preview cache. Values outside the slider ranges are not clamped or replaced by guesses. Genuine user APIs for direct `RenderSpec`/CLI and advanced experimental physics outside the Studio UI remain separate and unchanged.

`preset` must be known and occur once (default royal-banner when absent). `pin` must occur once when present; omitted/empty/`preset` remain the established default sentinel. Preserve all general `PIN_MODES` (top-edge, left-edge, two-corner, drape-arch, free). `corners4` is implemented specially by the preset whose own pin metadata is corners4 (linen-sail); it was never supported by the other ordinary grid builders. Reject unsupported combinations before construction; don't change the cloth or synthesize new corner modes. Studio dropdown preserves the general options and shows four-corner mode only as selectable for a compatible preset; switching to a noncompatible preset while four-corner is selected resets to the preset default rather than generating an invalid request. Tests inspect the actual returned UI markup/script; no browser or user device opened. All other numeric/format/output budget and concurrency policies remain unchanged.

## Actual evidence

[Complete aggregate evidence](studio-query-limits-evidence-20261225.json). Reviewed exact latest local checkout blobs, including the accepted render-slot code and tests; actual read-only source-dependency hashes preserved in the JSON. Candidate Studio blob `ccdd3df86d870b58cc084b0525a28567de809678`; added test blob `73ecd1a1ec8bf8ff4a6bc237cf5aab4987cba1ed`. Python 3.12.16, NumPy 2.3.5, Pillow 13.0.0, existing pytest 9.2.0, CPU one BLAS/OpenMP thread. No new software/dependency, network server/socket, temporary files, real invalid/extreme render, unsafe control generation or paid services.

The accepted preceding Studio source was exercised through the actual handler with cache/Scene mocks. These mock old responses are proof that invalid data crossed the resource boundary, **not** a claim that running actual invalid physics would succeed:

| Old query | Data reaching fake work |
|---|---|
| Preview `t=NaN` / `t=inf` | actual NaN time / clamped 30 |
| Preview `wind=inf` / `wind=1e300` | infinite / huge finite velocity setting |
| Preview `pin=corners4` for silk / `pin=unknown` | original incompatible / unknown pin passed to cache |
| Preview `wind=1&wind=NaN` | duplicate silently reduced to first value 1 |
| Preview `t=` / `light=bad` | omitted warmup / silently omitted light |
| Preview `grav=-1` | out-of-UI negative gravity |
| PNG export `wind=NaN` | NaN wind received by Scene |

All eleven mocked old examples reached work, ten preview and one PNG Scene, no real invalid cache/solver was invoked. The candidate's eight new test functions exercise **154 explicit invalid-query cases**, all HTTP 400 before actual cache/Scene/temp/iterator/encoder mock calls; no invalid query performs heavy work. Test categories cover numeric omission vs explicit blanks/duplicates, malformed/nonfinite values, low/high slider boundaries, unknown/duplicate presets and pins, invalid four-corner combinations in the civilian presets, valid UI endpoints and finite time clamp, valid sentinel/general/four-corner pins and forwarding of valid controls to ordinary preview/PNG mocks. A separately acquired heavy slot proves malformed controls still get 400 rather than 503, leave the winner's slot occupied, and a valid busy request gets 503+Retry-After without work. After release, a valid preview succeeds, a deliberate rendering ValueError produces the old 400, and the next valid preview succeeds (guard release verified).

**8/8 new tests; all 8/8 previous single-export budget tests and all 5/5 previous concurrent-slot tests pass.** In addition, 5/5 unmodified selected safe existing tests pass, including actual small civilian fixed-size previews and PNG in the in-memory response adapter; no sockets, output media/encoding or actual external requests. All pure new+prior budget+prior slot tests ran in ~0.14 s, total 13.19 s with real safe preview/PNG. Existing physics/gather, other tests and predicates untouched. These were direct test-function calls, not a claim of whole-repository pytest collection/CI. Standard collection from an authorized checkout using prior dependencies:

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest tests/test_studio_query_limits.py tests/test_studio_export_limits.py tests/test_studio_render_slot.py
```

The finite time cap and slider policy are **Studio-level input constraints, not physical material bounds or complete resource/security isolation**. Direct CLI/Python APIs and more general request/thread/time/RSS limits, cross-process quotas, user authentication and the actual finite cloth physics remain independent. The accepted time, resource and material fixes are preserved. No main update or extra expense.
