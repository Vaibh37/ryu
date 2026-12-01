# TenseiCode integration: staged migration

Ryū is intended to replace the **execution transport**, not TenseiCode's
problem contracts, private test fixtures, numerical comparators, authentication,
billing or persisted submission records. This document proposes an adapter;
the TenseiCode repository has not been changed.

```
Browser -> TenseiCode API -> existing trusted judge orchestration
                       |
                       +-> Ryū loopback REST API
                              |
                              +-> fresh restricted Python container
                       |
                       +-> existing comparator -> verdict -> submission DB
```

## Adapter contract

POST JSON to http://127.0.0.1:8090/v1/execute:

- code: a trusted judge harness containing the submitted program, in the
  execution format supported by the existing judge
- stdin: serialized input for the harness
- timeout_ms: 100–15000
- memory_mib: 32–512 in the default profile; 32–2048 in the opt-in ML profile.
  ML callers explicitly request 1024 MiB for the warm path.

The execution response contains verdict, stdout, stderr, elapsed_ms, queue_ms,
exit_code, output_truncated and id. Judge expected output **outside** the
container. Treat stdout as untrusted, never trust a student's claimed verdict,
and do not include expected answers, secrets or privileged credentials in code
or input. An untrusted program can inspect its own in-container code and input.
Send one private test at a time and avoid exposing private fixtures in responses.

| Ryū result | Suggested judge handling |
| --- | --- |
| success | Parse output; call existing comparator |
| runtime_error | Runtime error |
| time_limit_exceeded | Time limit exceeded |
| memory_limit_exceeded | Memory limit exceeded |
| output_limit_exceeded | Output limit exceeded |
| HTTP 429/503 | Infrastructure busy/error; not a student failure |

## Before enabling for actual submissions

1. Confirm Docker execution and CI tests succeed on a dedicated Linux execution host.
2. Verify the optional v0.4.0 CPU NumPy/PyTorch image and run its ML integration
   tests, workload benchmarks and image scan. The default runtime remains standard
   library only. Measure memory and latency before choosing a profile; do not
   raise limits further without review.
3. Audit the current TenseiCode judge harness and private-case boundaries.
4. Compare outputs and latency against a representative full problem catalog,
   including numerical precision, large integers, malformed output, timeouts,
   crashes and imports. Keep the current judge active during shadow testing.
5. Validate v0.7 service authentication and stronger isolation on a dedicated
   Linux host. Add deployment-level identity and network isolation before placing
   Ryū on another machine, and run independent adversarial tests.
6. Switch via feature flag only after parity, reliability and security gates pass.
   Keep a rollback path.

Ryū launches a fresh container per execution. v0.2 can prestart unused
single-use containers at the default memory profile. It never reuses a
container that has run student code. Container startup and cleanup can still
be slower than the existing worker; measure cold and warm performance and
compare the actual TenseiCode harness before enabling the adapter.


## Runtime lanes (v0.6 local development preview)

In RYU_PROFILE=multi, a trusted future judge adapter may select a fixed lane
based on the problem's runtime requirement:

- /v1/execute/python: 256 MiB warm, at most 512 MiB.
- /v1/execute/numpy: 512 MiB warm, at most 1024 MiB; NumPy preloaded.
- /v1/execute/torch: 1024 MiB warm, at most 2048 MiB; NumPy and CPU Torch preloaded.

The response includes `runtime`, `ml_preloaded` and `execution_mode`.
Do not accept arbitrary runtime values from the submission or parse imports
to choose an image. The lane is a resource/performance choice, not a
package policy. The existing TenseiCode judge remains authoritative; no
TenseiCode files have been modified. Run local shadow tests with public
fixtures before any production integration. Keep the comparator outside
the execution container and keep private expected answers out of user code.

## v0.7 authenticated API

Every Ryū HTTP endpoint now requires `Authorization: Bearer <RYU_API_TOKEN>`.
The v0.6 local preview adapter needs an authenticated update before it can use
v0.7. Keep the token in trusted judge-side configuration only; never include
it in generated harnesses, private tests, logs or browser code. Missing/invalid
credentials are infrastructure failures (401), not incorrect submissions.
The current WASI judge remains authoritative. The new `sandbox_runtime`
response field reflects the operator-selected runtime; it does not establish
security parity with WASI. The `cleanup_uncertain` stats flag and unavailable
health status must prevent routing new jobs to an unhealthy service.

## v0.7.1 bounded input transport

The execution API keeps its 512 KiB HTTP body limit and 64 KiB code field
limit; the decoded stdin field now permits at most 128 KiB UTF-8. The
local v5 preview uses the existing code field for the trusted driver, and
sends UTF-8 student source as base64 inside a JSON stdin record with
functionName and args. This avoids source escaping inflation without
compression or decompression risk. The 64,000-byte student source limit
is unchanged; excessive combined input is a judge infrastructure error.
The private answers and catalog remain outside the guest. Body and decoded
field limits are independent. No production judge is enabled by this change.

## v0.7.2 ingress

HTTP 429 may indicate either the body-read gate or engine admission.
HTTP 408 means an execution request body was not received within five
seconds. Both are infrastructure conditions, not student verdicts.
Keep the current WASI production judge unchanged during local evaluation.
