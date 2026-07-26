# Worklog: vLLM AFD Plugin on AMD MI300 ROCm GPUs

## Current Status

Complete. The final five-file repository patch reconstructs cleanly from
baseline commit `ea7c56add16ec9ef7fb7e03ad592d3be942a88d6`. All 20 applicable
GPU E2E tests pass (features 8/8, models 10/10, accuracy 2/2), the full unit
suite passes with only 29 intentional NPU dependency skips, and Ruff/format/
whitespace checks pass. Full GSM8K strict exact match is 0.3715 eager and
0.37680060652009095 FULL_DECODE_ONLY graph with
`VLLM_ROCM_USE_AITER=1` applied to both modes. A clean AITER eager 1A1F
deployment returns three consecutive 128-token completions and then `/health`
HTTP 200. `RESULT.md` contains the final root cause, fix, reproduction, and
remaining risks.

Baseline capture is complete. The host is confirmed as an eight-GPU AMD
Instinct MI300X OAM node with full one-hop XGMI connectivity. The requested
vLLM ROCm image has been pulled and inspected, and the immutable
DeepSeek-V2-Lite snapshot is present in the requested cache. The first
standalone launch attempt reached model path validation and failed because the
snapshot-only bind mount broke its relative blob symlinks. The corrected
full-cache mount then started standalone vLLM successfully and returned a
32-token completion on MI300X. No AFD baseline reproduction, source change, or
E2E run has been performed. The first plugin-container provisioning attempt
failed because editable installation requires build metadata writes and the
repository was intentionally mounted read-only.
The corrected disposable-copy provisioning succeeded. The unchanged 1A1F
baseline then reproduced a deterministic configuration failure in both roles:
AFD automatic worker selection rejects ROCm even though vLLM uses
`device_type='cuda'` and `vllm.v1.worker.gpu_worker.Worker`.
A minimal candidate fix now treats `current_platform.is_rocm()` as part of the
standard GPU-worker family. Focused CUDA, ROCm, NPU, and unsupported-platform
unit cases pass; Ruff lint and format checks pass.
The identical patched 1A1F eager command now initializes both role-specific
workers, forms NCCL-facing process groups through RCCL, loads split model
weights, serves an eight-token completion, and exits with status 0. GPUs return
to their idle 283 MB state after cleanup.
The eight applicable GPU feature tests have now run on GPUs 0-3. All five
eager cases pass: profiler eager, three serving cases, and TP=2 eager. All
three graph-enabled cases time out during startup: graph output comparison,
profiler graph, and TP=2 graph. The common earliest signal is vLLM reporting
that `TritonMLABackend` never supports `FULL_DECODE_ONLY`, falling back to
piecewise compilation, and remaining at the first mixed prefill/decode graph
capture. The TP graph case additionally emits repeated 60-second shared-memory
broadcast waits. Cleanup returned all devices to the idle 283 MB state.
A configuration-only follow-up set `VLLM_ROCM_USE_AITER=1` and reran the
previously failing 1A1F graph output test unchanged. vLLM then selected its
graph-capable ROCm AITER MLA path, and the complete eager-reference plus graph
comparison passed in 229.19 seconds. No additional source edit was needed for
this result.
The complete feature rerun with the AITER master enabled passed six of eight:
graph correctness, both profiler modes, and all serving tests. Both TP=2 cases
failed during metadata-builder initialization because the upstream AITER
kernel asserts that the per-rank query-head count is divisible by 16.
DeepSeek-V2-Lite has 16 query heads, so TP=2 supplies only 8 per rank. This
explains why the same TP eager test passed with Triton MLA but fails when the
AITER master switch changes its backend.
Inspection also disproved the hybrid backend alternative:
`AiterTritonMLABackend` subclasses `AiterMLABackend` and changes only the
implementation class used for its Triton prefill operation. It inherits
`AiterMLAMetadataBuilder`, including the same `get_mla_metadata_info_v1` call
that rejects 8 query heads per rank. The pinned image exposes no remaining MLA
backend that is both TP=2-compatible for this model and full-decode-graph
capable.
The user supplied merged vLLM PR #35850. Its upstream design repeats 4- or
8-head queries to 16 before AITER decode and contracts the output afterward.
The exact ROCm v0.19.1 image already contains that merged implementation in
`AiterMLAImpl`, despite the base version label. The packaging mismatch is
narrower: the bundled AITER metadata functions still reject 8 heads, and
vLLM passes the unexpanded per-rank head count to those functions before the
already-backported repeat logic runs.
The AFD-scoped metadata bridge is implemented and passes registration, focused
unit, lint, and format checks. The focused TP=2 AITER graph test now passes
engine initialization, loads the qh16 AITER decode kernel, captures the FULL
decode graph in approximately two seconds, starts the API, and returns two
identical HTTP-200 completions. Pytest still reports failure solely because
the test hard-codes a backend-specific expected continuation: AITER generated
`" city of neighborhoods, and the Castro"` while the assertion expects the
default Triton continuation ending in `"and each one"`.
A same-backend TP=2 eager control succeeded and returned the original expected
continuation `" city of neighborhoods, and each one"` twice. The first control
does not yet isolate graph replay because the E2E runner also constrains graph
runs to `max_num_seqs=8` and `max_num_batched_tokens=8`, while eager used the
default 8192-token scheduler limit. A second eager control with the graph
scheduler limits is required.
That matched-limit eager control also returned
`" city of neighborhoods, and each one"` twice. Scheduler capacity is
therefore disproven as the cause; the deterministic token change occurs only
when graph execution is enabled.
The role-isolation run kept Attention in TP=2 FULL_DECODE_ONLY AITER graph mode
and forced FFN eager. Both completions returned the correct eager text
`" city of neighborhoods, and each one"`. Therefore the Attention/AITER graph
path is correct, and the output divergence appears only when AFD's plugin-owned
FFN graph cache is enabled. The intentionally mismatched role modes emitted
FFN teardown errors after successful serving; those are not present in normal
matched-mode runs.
The first FFN replay hypothesis is disproven. Applying the fresh DP metadata
payload to the FFN connector immediately before cached graph replay did not
restore eager parity. Startup, graph capture, serving, and two requests
remained healthy, but both outputs changed deterministically to
`" city of contrasts. The city is"`. The experiment was reverted. This
narrows the next inspection to TP=2 expert-parallel/MoE execution captured by
the plugin-owned FFN graph rather than stale connector control-plane state.
A selective backend run kept AITER MLA enabled but disabled AITER MoE. It also
initialized and served successfully, yet produced a third deterministic wrong
continuation (`" city of thesaurus.\n夹"`). The fault is therefore not specific
to the AITER fused-MoE kernel; it persists across the alternate MoE path and
lies in the FFN graph's TP2 distributed/EP contract or graph context.
The attempted EP discriminator appended `--no-enable-expert-parallel` while
retaining TP=2. Both engine configs confirmed EP was disabled, but AITER's
unquantized fused-MoE warmup failed before graph replay with an unsupported
`device_gemm` problem. This run is inconclusive for EP versus TP and was
cleaned up after the fatal FFN worker error.
The requested fully no-AITER graph run confirmed the default-image boundary.
FFN loaded Triton MoE and registered 27 graph addresses per TP rank, while
Attention selected Triton MLA. vLLM declared FULL_DECODE_ONLY unsupported,
downgraded Attention to PIECEWISE, and hung at 0% mixed prefill/decode capture
until the bounded API startup timeout. No-AITER therefore cannot reach an
end-to-end graph replay for this model/image; AITER MLA is currently required
as the graph-capable Attention backend.
The custom-all-reduce discriminator passed. With AITER restored and
`--disable-custom-all-reduce` applied to both roles, TP2 FULL graph capture and
two requests returned the exact eager reference. This locates the deterministic
graph corruption in vLLM's custom all-reduce graph path on MI300X/ROCm; the
standard RCCL path is correct. Since the Attention-graph/FFN-eager isolation
already passed with custom all-reduce enabled, the next run will apply the
fallback only to FFN to keep the fix minimal.
The FFN-only fallback also passed. FFN confirmed
`disable_custom_all_reduce=True`, Attention retained the default and registered
28 graph addresses, and both requests matched eager exactly. The source fix
can therefore be scoped to ROCm AFD FFN graph configurations with TP>1,
preserving Attention custom all-reduce and all eager/TP1/non-ROCm paths.
The scoped config compatibility change is implemented. It applies the RCCL
fallback before pinned upstream `VllmConfig` validation only for active ROCm
AFD FFN graph configs with TP>1. Focused coverage proves Attention, eager,
TP1, non-ROCm, and non-AFD paths remain unchanged. Twenty-two unit tests,
Ruff, format verification, and `git diff --check` pass.
The repository's unmodified TP2 graph E2E test now passes in 155.37 seconds
with no explicit custom-all-reduce flag. Only
`VLLM_ROCM_USE_AITER=1` was supplied, proving the plugin applies the FFN RCCL
fallback early enough and preserves the existing E2E contract.
The final eight-test feature matrix passed seven cases, including profiler
graph mode and both TP2 modes. The 1A1F graph/eager text comparison failed once
even though both servers were healthy and all three graph requests returned
HTTP 200. A fresh isolated run of that exact test then passed. Together with
two prior passes, this establishes an intermittent cross-process greedy-token
comparison risk in the pinned ROCm/AITER stack, not a deterministic graph
startup or replay failure. The model and accuracy matrices remain to run.
All ten GPU model tests now pass without skips. This includes every 2A2F eager
and graph combination of TP2, DBO, and profiler coverage. Per user direction,
GSM8K eager and graph accuracy are the remaining correctness discriminator for
whether the intermittent graph/eager token mismatch matters.

Repository facts established while drafting:

- `/home/ubuntu/afd-plugin/pyproject.toml` pins the optional vLLM runtime extra
  to `vllm==0.19.1`.
- `/home/ubuntu/afd-plugin/uv.lock` resolves vLLM `0.19.1`.
- GPU E2E tests use the `gpu` marker and `AFD_GPU_E2E_MODEL`.
- The current E2E skill detects NVIDIA GPUs with `nvidia-smi`; it does not yet
  define an AMD/ROCm hardware probe.
- Existing GPU launch paths use `P2pNcclAFDConnector` and CUDA-oriented naming,
  which must be tested through the ROCm/PyTorch/RCCL compatibility layer.
- Repository state is clean at commit
  `ea7c56add16ec9ef7fb7e03ad592d3be942a88d6` on `main`.
- Host OS is Ubuntu 22.04.5 with kernel `5.15.0-124-generic`; Docker is
  `27.4.1`.
- Host ROCm userspace is `6.2.0-66`, and the loaded `amdgpu` module is `6.8.5`.
- The user has `video`, `render`, and `docker` group access. `/dev/kfd` and DRM
  render devices are present.
- All eight devices report `gfx942`, approximately 196,592 MB VRAM each, and
  are unthrottled and nearly idle.
- Image digest:
  `vllm/vllm-openai-rocm@sha256:c3457ab4702a5bd665b06d7ba57e6105fe98adc4f5b3d4afcf98ec45551988e0`.
- The image contains Python `3.12.13`, vLLM `0.19.1+rocm721`, ROCm `7.2.1`,
  HIP `7.2.53211`, PyTorch `2.10.0+git8514f05`, and Triton `3.6.0`.
- In the unchanged image, vLLM selects `RocmPlatform`, reports
  `AMD_Instinct_MI300X`, PyTorch sees all eight `gfx942` devices, and a real
  tensor allocation/reduction succeeds on GPU 0. `librccl.so.1` is available.
- Model revision:
  `604d5664dddd88a0433dbae533b7fe9472482de0`, 30 GB, BF16, unquantized,
  four safetensors shards.

## Plan

See `GOAL.md`. The first execution action is a read-only environment and
repository capture before pulling images, downloading model data, or changing
the runtime.

## Hypotheses

1. Proven: this host has eight healthy, visible MI300X devices, enough for the
   full four-device E2E tier.
2. Proven for the low-level gate: the pinned container can identify and execute
   a PyTorch tensor on MI300X. Standalone model serving remains to be tested.
3. Disproven setup attempt: mounting only the Hugging Face snapshot at
   `/model` breaks its relative symlinks to `../../blobs`. vLLM rejected the
   path before model loading. The next run will mount the complete model cache
   root read-only; no runtime flags or code will change.
4. Proven: with only the bind mount corrected, standalone vLLM loads the BF16
   model using ROCm Triton MLA and MoE backends, serves a completion, and
   remains healthy. This separates any subsequent failure from base
   image/model/MI300X incompatibility.
5. Disproven provisioning attempt: `pip install -e` cannot build directly from
   a read-only bind mount because setuptools creates
   `vllm_afd_plugin.egg-info`. Copying the tree to disposable container storage
   will preserve the host repository while permitting editable installation.
6. Proven root cause for the earliest AFD failure: `RocmPlatform.is_cuda()` is
   false and `RocmPlatform.is_rocm()` is true, while AFD's selector gates the
   standard GPU worker only on `is_cuda`. Both Attention and FFN fail in
   `_select_afd_worker_for_auto` before engine construction, model loading, or
   connector initialization.
7. Candidate fix: pass `is_cuda() or is_rocm()` as an explicit GPU-platform
   predicate to the existing worker selector. This changes only AFD automatic
   worker selection; unknown platforms remain rejected, and no connector,
   kernel, graph, or model path is modified.
8. Proven: the worker-selection fix is sufficient for the minimal 1A1F eager
   runtime. vLLM's `PyNcclCommunicator` reports NCCL API version 2.27.7 and
   successfully communicates over the image's RCCL library. No transport code
   change is currently justified.
9. Proven feature boundary: all eager serving, profiling, and TP feature cases
   pass, while every graph-enabled variant times out in startup. The shared
   precursor is vLLM's `TritonMLABackend` rejecting full-decode-only graph
   support and entering piecewise mixed prefill/decode capture. This is not yet
   proven to require an AFD source change; backend availability and graph
   policy must be inspected first.
10. Proven configuration remedy for 1A1F graph correctness: the image contains
    AITER but defaults `VLLM_ROCM_USE_AITER` to false. Setting it to `1` makes
    vLLM prefer `ROCM_AITER_MLA`, whose metadata declares
    `AttentionCGSupport.UNIFORM_BATCH`. With that sole runtime change, the
    formerly timing-out graph output test passes. The full feature suite must
    still confirm profiler and TP graph behavior.
11. Proven AITER TP=2 limitation for this model: both eager and graph startup
    fail in upstream `aiter/ops/attention.py:get_mla_metadata_info_v1` at
    `assert num_head_qo % 16 == 0`. DeepSeek-V2-Lite's 16 query heads become 8
    heads per rank under TP=2. AITER therefore cannot be enabled globally for
    this exact feature matrix, while Triton MLA cannot provide the requested
    full-decode graph. The hybrid `ROCM_AITER_TRITON_MLA` backend is the next
    configuration-only hypothesis.
12. Disproven hybrid-backend alternative: `ROCM_AITER_TRITON_MLA` inherits
    `AiterMLAMetadataBuilder` unchanged, so it cannot bypass the TP=2
    per-rank-head assertion. Its override occurs later, in the attention
    implementation. The smallest upstream remedy is for the ROCm AITER MLA
    backend/kernel to support 8 query heads per rank (or for vLLM to provide a
    graph-capable TP-compatible ROCm MLA backend).
13. Refined by upstream PR #35850: no decode-kernel backport is needed because
    the image's `AiterMLAImpl` already contains the merged 4/8-head validation,
    repeat-to-16, and output-contraction code. The minimal pinned-image bridge
    is to make AFD's AITER metadata builder describe the repeated 16-head
    kernel shape when the AFD local head count is 4 or 8.
14. Proven runtime effect of the metadata bridge: DeepSeek-V2-Lite TP=2 AITER
    graph startup, kernel loading, graph capture, serving, and repeated output
    all succeed. The remaining pytest failure is a text-oracle mismatch, not a
    server, kernel, graph, RCCL, or AFD failure. A same-backend eager control is
    required before changing the test expectation.
15. The first eager control disproves a general AITER backend-token variance:
    patched TP=2 AITER eager returns the test's expected text, while patched
    TP=2 AITER graph returns a different deterministic final phrase. Graph
    mode also changes scheduler limits, so those limits must be controlled
    before concluding that replay itself diverges.
16. The matched-limit eager control proves graph-specific divergence: with the
    same TP=2 AITER backend, `max_num_seqs=8`, and
    `max_num_batched_tokens=8`, eager still matches the expected continuation.
    The next discriminator is Attention graph with FFN forced eager.
17. Proven location: Attention graph plus FFN eager matches the eager reference,
    so the head-repeat AITER graph is not the source of the token change. The
    remaining defect is in AFD FFN graph capture/replay under TP=2.
18. Disproven replay-state hypothesis: refreshing the FFN connector from the
    current DP metadata immediately before graph replay produces another
    deterministic wrong result instead of eager parity. The change was
    reverted. Inspect expert-parallel/MoE graph-capture state next.
19. Disproven AITER-MoE hypothesis: setting
    `VLLM_ROCM_USE_AITER_MOE=0` while retaining AITER MLA does not restore TP2
    graph parity. The alternate MoE path is also wrong only under the
    plugin-owned FFN graph.
20. Blocked discriminator: disabling EP while keeping TP=2 and AITER MoE fails
    during FFN warmup in an unsupported AITER `device_gemm`, before graph
    replay. This does not establish whether the divergence is EP-specific.
21. Proven no-AITER graph boundary: Triton MLA reports
    `AttentionCGSupport.NEVER`, converts FULL_DECODE_ONLY to PIECEWISE, and
    hangs in mixed capture under AFD. The Triton FFN side initializes, but the
    paired runtime never reaches API serving or replay.
22. Proven custom-all-reduce root cause/remedy: disabling vLLM custom
    all-reduce for TP2 graph execution restores exact eager output. The
    standard RCCL collective path is correct on the same model, graph, and
    topology.
23. Proven minimal scope: disabling custom all-reduce only for the FFN role is
   sufficient. Attention custom all-reduce remains enabled and correct.
24. Proven intermittent TP1 oracle risk: the separately initialized eager and
   graph servers can select different greedy continuations once, while the same
   graph test passes on a clean immediate repeat. Both graph profiling and TP2
   graph pass in the failing matrix. Treat this as a repeatability risk in the
   pinned AITER numerical path rather than weakening the test or broadening the
   plugin patch without a deterministic reproducer.
25. Proven full model-matrix compatibility: all ten four-device DeepSeek-V2-Lite
   tests pass, including 2A2F TP2 + DBO + profiler under FULL decode graphs.
26. Proven full-task accuracy: eager and FULL_DECODE_ONLY graph each completed
   all 1319 GSM8K samples at client concurrency eight. Strict exact match was
   0.3715 eager and 0.37680060652009095 graph, both above the 0.15 effective
   minimum. Per user direction, this supersedes the intermittent single-prompt
   graph/eager exact-text comparison.
27. Proven scheduler/capture distinction: the stock graph accuracy launcher
   couples capture size eight to `max_num_batched_tokens=8`, limiting long
   GSM8K prefills to 130-160 tokens/s and projecting a four-hour run. Keeping
   graph capture and `max_num_seqs` at eight while setting the independent
   scheduler budget to 8192 completed the graph run in about four minutes
   without changing FULL_DECODE_ONLY execution or evaluation semantics.
28. Proven clean aggregate result under matched backends: with
   `VLLM_ROCM_USE_AITER=1` applied to both eager and graph processes, the final
   feature rerun passed 8/8. Together with models 10/10 and accuracy 2/2, all
   20 applicable GPU E2E tests pass. The full unit suite also exits zero with
   only 29 intentional NPU dependency skips.
29. Proven fresh repeated serving: a new 1A1F eager deployment on disjoint GPUs
   completed three sequential `max_tokens=128` requests and kept both roles
   alive through the final response.
30. Proven explicit post-request health: a second fresh AITER-enabled eager
   1A1F deployment completed the same three validated requests, then returned
   HTTP 200 from `/health` before clean harness shutdown.
31. Proven clean reconstruction: the tracked diff plus the new ROCm AITER
   metadata patch applies without whitespace errors to detached baseline
   `ea7c56add16ec9ef7fb7e03ad592d3be942a88d6`. From that source, the full unit
   suite and static checks pass, and a fresh AITER eager 1A1F deployment again
   returns three 128-token HTTP 200 completions followed by `/health` HTTP 200.
   The initial detached-copy install needed the documented setuptools-scm
   pretend version because its host worktree pointer is unavailable inside the
   container; no source or runtime behavior changed.
32. Final artifact validated: `final.patch` contains exactly the five intended
   repository files, reverse-applies cleanly to the verified source state, and
   has SHA-256
   `30c5898759a47d339c3a5f1abce91cce8c70bd3abb27dff8d8dca4fdb5c0b053`.
   All containers and vLLM processes are gone, all eight GPUs are idle, and
   temporary verification directories were removed.

Initial hypotheses to discriminate, in order:

1. The image and standalone vLLM `0.19.1` support the detected MI300 SKU and
   DeepSeek-V2-Lite unchanged.
2. The AFD plugin loads unchanged and its NCCL-facing transport works through
   RCCL.
3. Any first failure is caused by a narrow CUDA-only platform assumption in
   plugin selection, transport, graph capture, profiling, or E2E provisioning.

These are investigation prompts, not conclusions.

## Evidence

- `logs/001-host-repository-baseline.log`: repository, host, driver, access,
  and image-cache baseline.
- `logs/002-mi300x-topology.log`: device identity and XGMI/NUMA topology.
- `logs/003-container-runtime.log`: image digest, runtime versions, vLLM
  platform selection, device properties, and tensor smoke test.
- `logs/004-model-snapshot.log`: model download result, immutable revision,
  manifest, dtype, and architecture metadata.
- `logs/005-standalone-broken-snapshot-mount.log`: first standalone launch and
  its pre-load model-path failure.
- `logs/006-standalone-vllm-success.log`: corrected launch, model-loading
  milestones, successful completion, and post-request health.
- `logs/007-readonly-editable-install-failure.log`: provisioning failure before
  plugin import or AFD launch.
- `logs/008-afd-baseline-rocm-worker-selection.log`: unchanged 1A1F command,
  both role failures, earliest failing stage, and cleanup evidence.
- `logs/009-rocm-worker-selection-unit-checks.log`: focused unit, lint, format,
  and diff checks for the candidate fix.
- `logs/010-patched-1a1f-eager-success.log`: patched 1A1F startup, RCCL-facing
  initialization, completion, exit status, and cleanup state.
- `logs/011-gpu-features-graph-failures.log`: eight-test feature run, five
  eager passes, three graph startup timeouts, common backend warning, TP
  shared-memory waits, and cleanup evidence.
- `logs/012-aiter-graph-control-pass.log`: installed backend inspection and the
  controlled passing 1A1F graph test with `VLLM_ROCM_USE_AITER=1`.
- `logs/013-aiter-feature-matrix-tp-limit.log`: full feature rerun, six passes,
  and the common upstream AITER per-rank head-count assertion for both TP=2
  modes.
- `logs/014-hybrid-mla-inheritance.log`: pinned vLLM source relationship
  proving the hybrid backend inherits the same failing AITER metadata builder.
- `logs/015-upstream-pr-35850-gap-analysis.log`: merged upstream patch,
  installed-image comparison, and the remaining older-AITER metadata gap.
- `logs/016-tp2-graph-runtime-success-oracle-mismatch.log`: successful TP=2
  AITER graph capture and repeated serving, followed by the hard-coded token
  assertion mismatch.
- `logs/017-tp2-aiter-eager-control.log`: patched TP=2 eager startup and two
  identical completions matching the original expected text.
- `logs/018-tp2-aiter-eager-matched-limits.log`: eager control with graph-mode
  scheduler limits, also matching the expected text.
- `logs/019-attention-graph-ffn-eager-isolation.log`: mixed-role graph
  discriminator proving correct output with Attention graph and FFN eager.
- `logs/020-ffn-replay-state-refresh-disproved.log`: focused unit and TP=2
  graph experiment disproving a missing connector-state refresh on replay.
- `logs/021-non-aiter-moe-graph-disproved.log`: selective backend experiment
  showing the TP2 FFN graph divergence is not specific to AITER MoE.
- `logs/022-tp2-no-expert-parallel-blocked.log`: attempted TP-without-EP
  discriminator blocked by an AITER fused-MoE GEMM limitation before replay.
- `logs/023-no-aiter-tp2-graph-timeout.log`: requested no-AITER graph
  reproducer and the precise Triton MLA PIECEWISE-capture timeout boundary.
- `logs/024-disable-custom-allreduce-pass.log`: passing TP2 FULL graph
  discriminator locating corruption in vLLM custom all-reduce and proving the
  RCCL fallback.
- `logs/025-ffn-only-rccl-graph-pass.log`: passing role-specific run proving
  only ROCm AFD FFN graph TP>1 needs the fallback.
- `logs/026-rocm-ffn-allreduce-fallback-unit.log`: scoped implementation and
  focused unit/lint/format/diff verification.
- `logs/027-auto-ffn-rccl-tp2-graph-pass.log`: unchanged TP2 graph E2E test
  passing through the automatic plugin fallback.
- `logs/028-feature-matrix-and-tp1-repeat.log`: seven-of-eight full feature
  result, the isolated TP1 graph/eager mismatch, and the clean immediate pass
  proving that comparison is intermittent.
- `logs/029-gpu-model-matrix-pass.log`: complete ten-case 2A2F model matrix
  passing in eager and graph modes with TP2, DBO, and profiler combinations.
- `logs/030-gsm8k-eager-graph-pass.log`: full 1319-sample eager and graph
  accuracy results, the graph scheduler-budget discriminator, and the
  user-approved graph/eager acceptance decision.
- `logs/031-final-aggregate-verification.log`: matched-AITER feature rerun,
  full unit-suite result, three-request fresh smoke result, and aggregate
  20/20 GPU E2E accounting.
- `logs/032-explicit-post-request-health.log`: fresh three-request completion
  assertions followed by an explicit successful `/health` probe.
- `logs/033-clean-worktree-verification.log`: clean baseline-plus-patch
  reconstruction, upstream signature review, full unit/static replay, and
  clean three-request/post-health runtime replay.
- `logs/034-final-artifact-and-cleanup.log`: final patch checksum, represented
  files, repository status, GPU/process cleanup, and temporary-worktree
  removal.

## Next Action

Complete. No further action is required for the pinned MI300X/image/model
objective.
