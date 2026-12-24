# One local Studio render slot (2026-12-25 JST)

**Narrow concurrent-resource safety candidate**, based on latest accepted main [6877aec799a03ace7fb30f82dea3760108835df1](https://github.com/proofgauge/loomcloth/tree/6877aec799a03ace7fb30f82dea3760108835df1). The previous [single-export input budget](studio-export-budget-20261225.md) correctly bounds one HTTP job, but cannot prevent two individually acceptable exports from running at once in the threaded local Studio server. The accepted silk gather and physical clock remain exactly unchanged. Studio baseline blob `95cd714813384c6bbbc340e3a16eaad565941858` is identical to the prior Studio acceptance d1f25c5a; actual test dependencies include the **latest** gathered-scene source, not the earlier geometry. Separate branch pending review; no new packages, GPU, payment, public service, external calls, audio or non-civilian preset execution.

## Policy and narrow scope

One **process-local** `threading.BoundedSemaphore(1)` is shared by the actual heavy `/api/frame` preview and `/api/export` (PNG/GIF/MP4) work paths. This complements the existing preview cache's internal lock rather than removing it. Preserve all existing output validation, time/physics controls, preview size, normal export sizes and frame budget (180,000,000 pixel-frames including loop fade), encoders, response types, UI selections and CLI/reusable direct Python APIs.

- Route and validate the shape/preset/format of an incoming request before attempting the heavy slot. In particular a malformed/over-budget export still receives its existing **400** while another job holds the slot. Index, presets and missing-route responses use no slot, so they still respond during a render.
- An otherwise valid heavy request tries to acquire without blocking. If already occupied, return HTTP **503 Service Unavailable**, `text/plain` with a clear busy message, `Retry-After: 1` as an advisory retry hint (not a guarantee the ongoing export will finish within one second). No queued Scene, iterator, preview, temporary directory or encoder work for losing requests. This is deliberately preferable to stacking memory-heavy work on the user's CPU and prevents a queue of waiting render-job threads inside this guard.
- The winning slot covers preview evaluation/resizing/response write, or the complete export Scene/warm/render, loop iterator, encoding, temporary-tree cleanup, file bytes read and response send. Context-manager `finally` releases after success, early PNG return, validation/value exceptions inside the work path, encoder exceptions and disconnected sender exceptions. A busy request never owns/discharges the winning slot. Preserve existing exception handling (ValueError=400; existing RuntimeError/BrokenPipeError propagation is not redesigned). No new background thread, sleep or retry loop.
- Lock ordering is slot then existing preview cache lock; export does not enter the cache. The slot covers active local HTTP work only; it is not an authenticated global quota, memory/disk accounting, real-time computation limit or cross-process lock. Existing cached Scene may still reside in memory; a slow client can intentionally hold the slot while the response writes; thread/request-line/socket limits, timeouts, other slider/material inputs, simultaneous direct CLI calls and separate Studio processes are independent concerns. No change to the default loopback host, no remote service exposed.

## Actual deterministic concurrent evidence (without HTTP sockets)

[Aggregate execution evidence](studio-render-slot-evidence-20261225.json) records the exact source blob IDs and all cases. CPU Python 3.12.16, NumPy 2.3.5, Pillow 13.0.0 and preinstalled pytest 9.2.0; one BLAS/OpenMP thread. Latest authorized local source modules and prior tests were blob-verified before execution. Exact candidate Studio blob `6fe22fc07b5df7d951f65e6e84e6ab1b16493cbf`, new tests blob `9464f4ba5c210318b310a21352a90af5844e37e4`. No new dependencies, file output, temporary directories or encoder process in the tests, no actual server or external service. Existing safe preview/PNG render tests below use in-memory request/response adapter and genuine small civilian image rendering.

First reproduce the old overlap with real Python threads and a mocked writer blocked at an Event while the first valid export is active. Call actual old `StudioHandler.do_GET` in that state for a second valid preview and a second valid GIF:
 
| Old event-controlled counterexample | Result |
|---|---|
| Initial export still awaiting first encoder | active |
| Concurrent preview | HTTP 200, extra preview call=1 |
| Concurrent second animation export | HTTP 200, total writer=2 / iterator=2 / temporary directory=2 |
| Release the first mocked writer | first export HTTP 200 |

This demonstrates actual request overlap in the previous routing without generating large images or media. Each encoder/temp/preview operation was a small mocked counter; no resource amplification performed.

Candidate new test cases (all five execute real routing and real thread coordination with Events where simultaneous timing matters):

| Case | Verified outcome |
|---|---|
| First export blocks in writer; submit preview, PNG, GIF and additional preview requests | All heavy losing requests get 503 + retry header, no second preview/Scene/iterator/temp/encoder work. A losing disconnected sender does not release the winner. Invalid duplicate width=0 still 400; index and presets return 200, unknown route 404. Release writer, first MP4 returns 200, next preview returns 200. |
| First preview blocks in cache frame | Concurrent preview/PNG/MP4 all 503 and no added heavy calls. Release preview, first returns 200 and next PNG succeeds. |
| First PNG blocked only in `_send` after its render | Preview 503; no extra render while send active. Release send; PNG and later preview both succeed. |
| Scene raises ValueError, preview raises ValueError, PNG sender raises BrokenPipeError | Existing render bad-request response or exception behavior preserved. Next valid request succeeds after each failed request, proving release. |
| Actual mocked encoding path throws RuntimeError | Temporary context cleanup executes, original exception propagates, next preview succeeds. |

The new tests bound waits with ten-second event/future timeouts, use fresh bounded semaphores per case, release blocking events in `finally`, and cannot open any listening socket. They call the original routing and response method on a socketless handler, with controlled heavy operations. Explicit busy responses are inspected as status, message and Retry-After header, not inferred from lock state alone.

**5/5 new guard test functions pass**, **8/8 existing single-export-budget test cases pass** (including all 64 previously invalid query cases and normal valid mocked GIF/MP4/PNG paths), **5/5 unmodified chosen existing safe test functions pass** (query/infer format/index/errors and the real civilian fixed-size preview twice + small PNG from the existing test body through a socketless urllib adapter). Total 16.06 s; new guard and existing budget tests finished together in <0.08 s before the small real render. This was direct invocation of reviewed test functions, not claiming complete pytest collection or network HTTP fixture execution. Existing test files, solver, rendering, material presets and Studio export budget are unchanged.

Reproduce with already authorized checkout/dependencies, no real server or large render needed:
```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest tests/test_studio_render_slot.py tests/test_studio_export_limits.py
```
The previous unmodified tests may be collected independently in a suitable local environment; only safe selected preview and PNG paths were invoked here. No tracked CI workflow or package added.

Worst remaining faults: (1) aggregate quotas across processes/repeated slow clients and total RSS/disk/time remain unsupported; (2) other request parameters and direct CLI/Python require separate validation and authenticated/nonpublic deployment design remains outside this local UI; (3) finite contact and real garment material/art quality remain separate research. No main merge, no Morphstage import, no extra cost.
