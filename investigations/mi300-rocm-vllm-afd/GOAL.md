# Draft Goal: vLLM AFD Plugin on AMD MI300 ROCm GPUs

Status: Complete

## Objective

Investigate, fix, and reproducibly verify the `vllm-afd-plugin` on the AMD
MI300-family ROCm host available for this work, using the
`vllm/vllm-openai-rocm:v0.19.1` container and the repository's pinned
`vllm==0.19.1` compatibility target.

Use `deepseek-ai/DeepSeek-V2-Lite` as the validation model. Download it into
the Hugging Face cache rooted at `/mnt/vdb/hf-hub-cache`, pin and record the
resolved model revision, and reuse that immutable snapshot for all comparison
runs.

Do not assume the exact MI300 SKU, device count, interconnect topology, or
container compatibility. Establish those facts from evidence before changing
configuration or code.

## Grounded Baseline

- Repository: `/home/ubuntu/afd-plugin`
- Supported runtime: vLLM `0.19.1`, pinned in `pyproject.toml` and `uv.lock`
- Required container image:
  `vllm/vllm-openai-rocm:v0.19.1`
- Validation model: `deepseek-ai/DeepSeek-V2-Lite`
- Model cache root: `/mnt/vdb/hf-hub-cache`
- AFD E2E suite: `tests/e2e`, selected with `pytest -m gpu`
- E2E model variable: `AFD_GPU_E2E_MODEL`
- E2E device variable: `AFD_GPU_E2E_GPUS`
- Minimum topology: two visible GPUs for 1A1F; four for TP and 2A2F coverage
- Current GPU transport: `P2pNcclAFDConnector`; on ROCm, determine whether its
  NCCL-facing interfaces work unchanged through RCCL
- Current E2E skill preflight is NVIDIA-centric. It probes `nvidia-smi` and
  describes CUDA hardware, so AMD detection must be handled explicitly rather
  than misclassifying the host as having no GPU.

## Investigation Artifacts

Maintain the following under
`/home/ubuntu/afd-plugin/investigations/mi300-rocm-vllm-afd/`:

- `GOAL.md`: objective, baseline, constraints, success criteria, and blocker
  standard
- `WORKLOG.md`: current status, plan, hypotheses, exact commands, experiments,
  evidence, decisions, and next action
- `RESULT.md`: root cause, final fix, clean reproduction, verification, and
  remaining risks
- `logs/NNN-description.log`: unedited output from every meaningful probe,
  reproduction, build, server run, and test run
- `final.patch`: the final repository diff, generated only after the verified
  solution is selected

Update `WORKLOG.md` after every meaningful attempt. Number logs monotonically,
and link each experiment to its raw log. Never record access tokens, registry
credentials, private model credentials, or unrelated environment secrets.

## Required Environment Capture

Before changing the repository, container, launch flags, or runtime:

1. Record the repository commit, branch, submodules, remotes, and pre-existing
   working-tree changes. Preserve all pre-existing changes.
2. Record the exact host GPU names, count, PCI addresses, NUMA placement,
   XGMI/PCIe topology, memory, firmware, and health using the available
   `amd-smi`, `rocm-smi`, `rocminfo`, `lspci`, and sysfs tools.
3. Record host kernel, OS, Docker/runtime versions, `/dev/kfd` and `/dev/dri`
   access, groups, container device mappings, IPC/shm configuration, ulimits,
   and relevant cgroup limits.
4. Pull the required image, record its immutable repo digest and image ID, and
   verify that it supports the detected MI300 target rather than inferring
   compatibility from the tag.
5. Inside the unchanged container, record ROCm, HIP, driver-visible runtime,
   PyTorch, `torch.version.hip`, vLLM, Triton, RCCL/NCCL-facing library, Python,
   compiler, and installed package versions. Record the vLLM build or commit
   metadata when available.
6. Record GPU-related environment variables after redacting secret values,
   including `HIP_VISIBLE_DEVICES`, `ROCR_VISIBLE_DEVICES`,
   `CUDA_VISIBLE_DEVICES`, `HSA_OVERRIDE_GFX_VERSION`, RCCL/NCCL variables,
   vLLM variables, and AFD variables.
7. Download or resolve the model in `/mnt/vdb/hf-hub-cache`; record the model
   snapshot/revision, file manifest, configuration, dtype, quantization, and
   tokenizer metadata.

## Constraints

- First reproduce the failure unchanged in the required image. Capture the
  complete launch command, mounts, environment, logs, stack trace, process exit
  codes, and earliest failing stage.
- Do not install a generic PyPI/CUDA vLLM wheel over the image's ROCm build.
  Install the AFD plugin editable with `--no-deps`, or use an equivalent method
  that preserves the container's vLLM `0.19.1` and ROCm PyTorch stack.
- Use the repository's `.agents/skills/run-e2e/SKILL.md` for E2E test
  selection, topology expectations, reporting, and cleanup. Its current
  `nvidia-smi`-only detection and `uv run` assumptions are not evidence that an
  AMD host is unsupported. Adapt the invocation safely for ROCm while keeping
  the `-m gpu` test contract.
- The skill's tests-only phase may inspect source and run tests but must not
  edit `afd_plugin/`. If reproduction proves a source fix is necessary, end
  that test phase, document the evidence, implement the minimal reviewed fix
  under the repository's `AGENTS.md`, then re-enter the tests-only workflow for
  verification.
- Test one hypothesis at a time. Restore a known baseline between experiments
  and distinguish host, image, dependency, model, launch, transport, graph,
  kernel, and plugin failures.
- Prefer configuration or packaging corrections when code is not the cause.
  Avoid speculative compatibility shims, broad refactors, and unrelated
  cleanup.
- New compatibility patches must target the correct pinned upstream component,
  match upstream signatures, explain the patch reason and behavior immediately
  above each patched function, and mark every AFD-specific difference with
  `# ### PATCH START: ...` and `# ### PATCH END: ...`.
- Preserve pre-existing changes. Do not overwrite user work, mutate the model
  snapshot, or log secrets.

## Plan

1. Capture the clean host, repository, image, ROCm, topology, and model
   baseline.
2. Verify standalone vLLM `0.19.1` can load and serve the pinned
   DeepSeek-V2-Lite snapshot on MI300 without AFD. This separates base
   vLLM/model/image compatibility from plugin behavior.
3. Install the current AFD plugin into the unchanged ROCm image without
   replacing runtime dependencies. Confirm plugin discovery and version guards.
4. Reproduce the simplest AFD topology first: two GPUs, 1A1F, TP=1, eager
   execution, one request. Identify the earliest failing stage.
5. Inspect the relevant AFD and pinned vLLM source for that stage. Compare the
   CUDA/NCCL assumptions with the actual ROCm/PyTorch/RCCL contracts in the
   installed image.
6. Test one evidence-backed configuration or code hypothesis at a time.
   Record command, expected discriminator, output, conclusion, and next action.
7. Once 1A1F eager is stable, expand in this order: repeated serving requests,
   graph mode, profiler, TP=2, 2A2F, DBO, combined modes, then accuracy.
8. Run the repository's applicable ROCm GPU E2E matrix with
   `AFD_GPU_E2E_MODEL` set to the immutable local snapshot and
   `AFD_GPU_E2E_GPUS` set to the verified device list. Install `lm-eval`
   standalone if accuracy testing needs it; never add it to `pyproject.toml` or
   `uv.lock`.
9. Rebuild from a clean checkout/worktree plus the final patch, recreate the
   container from the recorded image digest, and repeat final verification.
10. Write `RESULT.md` and generate `final.patch` from the verified minimal
    change.

## Success Criteria

The goal is complete only when all of the following are true:

1. The exact MI300 hardware, host/runtime stack, image digest, ROCm/PyTorch/vLLM
   versions, repository commit, model revision, and launch environment are
   recorded.
2. The required ROCm image is proven compatible with the detected MI300 SKU,
   or any image-level incompatibility is isolated with direct evidence.
3. Standalone vLLM and AFD results are separately documented so the fix is
   attributable to the correct layer.
4. A clean two-GPU 1A1F eager AFD deployment starts successfully with
   DeepSeek-V2-Lite, returns generated tokens, and remains healthy.
5. The Attention API successfully completes three consecutive requests from a
   clean start, for example:

   ```bash
   curl --fail-with-body http://127.0.0.1:18000/v1/completions \
     -H 'Content-Type: application/json' \
     -d '{"model":"deepseek-v2-lite-afd-attention","prompt":"hello","max_tokens":128,"temperature":0.0}'
   ```

6. There are no kernel faults, GPU hangs, NaNs, OOMs, RCCL/distributed-runtime
   failures, worker crashes, API errors, or leaked AFD/vLLM server processes
   during repeated requests.
7. All GPU E2E tests applicable to the available device tier pass under
   `pytest -m gpu`. Every skip is enumerated and justified by an intentional
   topology or optional prerequisite constraint; AMD detection itself is not
   an acceptable skip reason.
8. On a host with four or more usable GPUs, TP and 2A2F coverage also passes.
   Graph, profiler, DBO, and accuracy results are explicitly recorded, including
   any independently proven upstream limitation.
9. The final patch is minimal, focused, style-compliant, architecturally
   reviewed against the pinned upstream component, and verified from a clean
   state.
10. `WORKLOG.md`, `RESULT.md`, numbered raw logs, and `final.patch` contain
    enough information for another engineer to reproduce the result without
    relying on unstated local state.

## Blocker Standard

Do not declare the goal blocked merely because the work is difficult, slow, or
requires rebuilding. A blocker is acceptable only when the same concrete
external condition has prevented progress across at least three consecutive
goal turns and all safe in-scope diagnostics and alternatives are exhausted.

A blocker report must include:

- the exact failing command and earliest failing stage
- raw logs and minimal reproduction
- evidence locating the failure outside the repository or available host
- alternatives attempted and why they do not resolve it
- the owner or external dependency
- the smallest specific next action that would unblock verification

Examples include inaccessible required model weights after credentialed access
is requested, unavailable or unhealthy MI300 devices, an immutable
driver/firmware defect, or a reproducible defect in the pinned ROCm vLLM image
that cannot be patched or rebuilt within the available environment.
