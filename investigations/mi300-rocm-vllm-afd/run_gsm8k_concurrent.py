"""Run full GSM8K eager and graph evaluations with concurrent API requests."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from tests.e2e.conftest import _launch_afd_server

MODEL = "/model-root/snapshots/604d5664dddd88a0433dbae533b7fe9472482de0"
EFFECTIVE_THRESHOLD = 0.15
NUM_CONCURRENT_REQUESTS = 8


def evaluate(mode: str, api_port: int, afd_port: int, graph: bool) -> None:
    server = None
    output = Path(f"/tmp/lm-eval-{mode}")
    try:
        common_vllm_args = ["--trust-remote-code"]
        if graph:
            # Keep the graph capture batch at 8 while allowing normal-sized
            # GSM8K prefills. The e2e launcher otherwise couples both limits.
            common_vllm_args.extend(["--max-num-batched-tokens", "8192"])

        launch_kwargs: dict[str, object] = {
            "backend": "gpu",
            "model": MODEL,
            "attention_devices": ["0"],
            "ffn_devices": ["1"],
            "api_port_base": api_port,
            "afd_port": afd_port,
            "common_vllm_args": common_vllm_args,
        }
        if graph:
            launch_kwargs.update(
                cuda_graph_full_decode_only=True,
                cudagraph_capture_size=8,
            )
        server = _launch_afd_server(**launch_kwargs)
        model_args = (
            f"model={server.served_model},"
            f"base_url={server.base_url}/v1/completions,"
            "max_tokens=512,tokenized_requests=False,"
            f"tokenizer={MODEL},num_concurrent={NUM_CONCURRENT_REQUESTS}"
        )
        command = [
            sys.executable,
            "-m",
            "lm_eval",
            "--model",
            "local-completions",
            "--model_args",
            model_args,
            "--tasks",
            "gsm8k",
            "--output_path",
            str(output),
            "--log_samples",
        ]
        print(
            f"[accuracy] mode={mode} command={' '.join(command)}",
            flush=True,
        )
        subprocess.run(command, check=True)
        candidates = list(output.rglob("results*.json"))
        if not candidates:
            raise RuntimeError(f"No results JSON under {output}")
        result = json.loads(candidates[0].read_text())
        score = float(
            result["results"]["gsm8k"]["exact_match,strict-match"],
        )
        print(
            f"[accuracy-result] mode={mode} strict_exact_match={score}",
            flush=True,
        )
        if score < EFFECTIVE_THRESHOLD:
            raise RuntimeError(
                f"{mode} accuracy {score} is below {EFFECTIVE_THRESHOLD}",
            )
    finally:
        if server is not None:
            server.shutdown()


evaluate("graph", 19610, 6402, True)
