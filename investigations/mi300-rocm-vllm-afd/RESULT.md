# Result: vLLM AFD Plugin on AMD MI300 ROCm GPUs

Status: Complete

## Outcome

The AFD plugin now runs DeepSeek-V2-Lite on the eight-GPU AMD Instinct MI300X
host in `vllm/vllm-openai-rocm:v0.19.1`, in eager and
`FULL_DECODE_ONLY` CUDA-graph modes, including TP=2, 2A2F, DBO, profiler, and
full GSM8K accuracy coverage.

All 20 applicable GPU E2E tests pass:

- features: 8/8
- model/topology matrix: 10/10
- full GSM8K accuracy: 2/2

The full unit suite and static checks also pass. From a clean start, three
consecutive 128-token requests return generated text and a subsequent
`/health` request returns HTTP 200.

## Grounded Environment

- Repository baseline:
  `ea7c56add16ec9ef7fb7e03ad592d3be942a88d6`
- Host: Ubuntu 22.04.5, kernel `5.15.0-124-generic`
- Hardware: 8 x AMD Instinct MI300X OAM, `gfx942`, 196592 MiB each
- Topology: one-hop full XGMI between all eight GPUs; GPUs 0-3 NUMA 0 and
  GPUs 4-7 NUMA 1
- Host ROCm: 6.2.0; amdgpu 6.8.5
- Image:
  `vllm/vllm-openai-rocm@sha256:c3457ab4702a5bd665b06d7ba57e6105fe98adc4f5b3d4afcf98ec45551988e0`
- Image ID:
  `sha256:b599932816fe09f9ea2541655f5388457ac2494b87b551cefdbf2a207b0ed3a9`
- Image runtime: vLLM `0.19.1+rocm721`, ROCm 7.2.1,
  HIP 7.2.53211, PyTorch `2.10.0+git8514f05`, Triton 3.6.0,
  Python 3.12.13
- Model:
  `deepseek-ai/DeepSeek-V2-Lite@604d5664dddd88a0433dbae533b7fe9472482de0`
- Model cache:
  `/mnt/vdb/hf-hub-cache/models--deepseek-ai--DeepSeek-V2-Lite`
- Precision: BF16, unquantized

The exact image is compatible with MI300X: vLLM detects
`AMD_Instinct_MI300X`, PyTorch sees all eight devices, a GPU tensor smoke test
passes, standalone vLLM serves the pinned model, and AFD passes the full
applicable matrix.

## Root Cause

Three independent compatibility defects were proven.

### 1. ROCm was rejected during automatic AFD worker selection

The unchanged plugin recognized the standard vLLM GPU worker only when
`current_platform.is_cuda()` was true. vLLM's ROCm platform uses the same
`vllm.v1.worker.gpu_worker.Worker` and exposes `device_type="cuda"`, but
`is_cuda()` is false. Both AFD roles therefore failed during configuration,
before model load or transport initialization.

### 2. The image has a vLLM/AITER packaging gap around PR #35850

The image contains the vLLM query-repeat implementation from
`vllm-project/vllm#35850`: local query-head counts 4 or 8 are repeated to 16
for AITER MLA decode and contracted afterward. Its bundled older AITER
metadata API still validates the unrepeated local count before reaching that
logic, so DeepSeek-V2-Lite TP=2 fails because each rank has eight query heads.

This is not an MI300X hardware limitation and not a missing vLLM model change;
it is a narrow mismatch between the image's vLLM code and bundled AITER
metadata interface.

### 3. vLLM custom all-reduce corrupts TP2 FFN graph output on this stack

TP2 eager output was correct. Attention graph plus FFN eager was correct.
Changing AITER MoE did not help. Disabling vLLM custom all-reduce only for the
AFD FFN graph role restored exact eager output; leaving Attention custom
all-reduce enabled remained correct. Standard RCCL collectives therefore
provide the narrow working path.

## Fix

The final repository change is limited to five files:

1. Treat CUDA and ROCm as the same standard GPU-worker family for automatic
   AFD worker selection.
2. Register an ROCm-only AITER MLA metadata builder that:
   - delegates unchanged for non-AFD configs and unaffected head counts;
   - reports the effective 16-head repeated query shape to the bundled AITER
     metadata functions for AFD local head counts 4 or 8;
   - preserves the pinned vLLM 0.19.1 method signatures and marks every
     AFD-specific difference with patch markers.
3. For ROCm AFD FFN configs only, select standard RCCL all-reduce when all of
   these are true: graph execution, tensor parallelism greater than one, and
   custom all-reduce was not already disabled.
4. Add focused unit coverage for ROCm worker selection and every boundary of
   the FFN graph fallback.

The fallback does not affect eager execution, TP=1, Attention roles, non-AFD
vLLM, CUDA, NPU, or configurations already using standard collectives.

## Reproduction

Use the immutable image and model snapshot. Preserve the image's ROCm vLLM;
install the plugin without dependencies:

```bash
python -m pip install -e . --no-deps
```

For both eager and graph comparisons, enable AITER identically:

```bash
export VLLM_ROCM_USE_AITER=1
export AFD_GPU_E2E_MODEL=/mnt/vdb/hf-hub-cache/models--deepseek-ai--DeepSeek-V2-Lite/snapshots/604d5664dddd88a0433dbae533b7fe9472482de0
export AFD_GPU_E2E_GPUS=0,1,2,3
```

Do not compare an AITER graph run against a non-AITER eager run.

Run the applicable matrices:

```bash
python -m pytest -m gpu tests/e2e/features -q -ra
python -m pytest -m gpu tests/e2e/models -q -ra
python -m pytest -m gpu tests/e2e/accuracy -q -ra
```

The full accuracy harness is
`/home/ubuntu/afd-plugin/investigations/mi300-rocm-vllm-afd/run_gsm8k_concurrent.py`.
It keeps graph capture and max sequences at eight while using an independent
8192-token scheduler budget; the stock short-test launcher otherwise couples
`max_num_batched_tokens` to eight and makes 5-shot GSM8K prefills
pathologically slow.

The explicit repeated-request and health harness is
`/home/ubuntu/afd-plugin/investigations/mi300-rocm-vllm-afd/run_final_health.py`.

## Verification

- Unchanged standalone vLLM: pass
- Unchanged AFD baseline: deterministic pre-load ROCm worker-selection failure
- Patched minimal eager 1A1F: pass
- Final features with matched AITER eager/graph: 8/8 pass
- Final model/topology matrix: 10/10 pass
- Full GSM8K eager, 1319/1319:
  strict exact match `0.3715`, pass versus effective minimum `0.15`
- Full GSM8K graph, 1319/1319:
  strict exact match `0.37680060652009095`, pass versus effective minimum
  `0.15`
- Full unit suite: pass; 29 intentional NPU dependency skips
- Ruff 0.15.7: pass
- Ruff format: pass
- `git diff --check`: pass
- Clean detached baseline plus final patch: pass
- Clean three-request replay:
  three HTTP 200 completions, each 128 generated tokens
- Explicit post-request `/health`: HTTP 200
- Kernel faults, NaNs, OOMs, RCCL errors, worker crashes, and API errors in
  accepted final runs: none
- Remaining AFD/vLLM containers or server processes after cleanup: none

Raw evidence is indexed in `WORKLOG.md`; the clean reconstruction and final
runtime replay are in `logs/033-clean-worktree-verification.log`.

## No-AITER CUDA-Graph Result

The requested no-AITER graph discriminator was run. Triton MLA reports that
`FULL_DECODE_ONLY` is never supported, vLLM downgrades Attention to PIECEWISE,
and the paired AFD server stalls at the first mixed prefill/decode capture
until the bounded startup timeout. The Triton FFN side initializes, but the
server never reaches end-to-end graph replay.

Therefore AITER is required for CUDA-graph execution with this exact model and
image. Eager can run without it, but all final eager/graph comparisons used
`VLLM_ROCM_USE_AITER=1` on both sides.

## Remaining Risks and Removal Plan

- The AITER metadata bridge is pinned-image compatibility code. Remove it once
  the required ROCm image bundles an AITER metadata API that accepts the same
  repeated 4/8-to-16 query-head contract as its vLLM code.
- The FFN graph RCCL fallback may be slower than vLLM custom all-reduce.
  Retest and remove it after the upstream ROCm custom collective graph path is
  proven correct on MI300X.
- The stock graph accuracy helper's eight-token scheduler budget is correct
  for short probes but unsuitable for full GSM8K. Keep capture size and
  scheduler token budget independently configurable for long-prompt accuracy
  runs.
- AITER emits the host NUMA-balancing recommendation. It caused no observed
  correctness or stability failure, but production hosts should follow AMD's
  MI300X tuning guidance.
- The investigation targets the exact pinned image, model revision, and MI300X
  stack above; future vLLM, AITER, ROCm, or model upgrades require the same
  eager/graph backend matching and regression matrix.
