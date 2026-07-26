"""Verify three clean AFD completions and explicit post-request health."""

from __future__ import annotations

import json
import urllib.request

from tests.e2e.conftest import _launch_afd_server

MODEL = "/model-root/snapshots/604d5664dddd88a0433dbae533b7fe9472482de0"
REQUEST_COUNT = 3
MAX_TOKENS = 128

server = None
try:
    server = _launch_afd_server(
        backend="gpu",
        model=MODEL,
        attention_devices=["6"],
        ffn_devices=["7"],
        api_port_base=18100,
        afd_port=12490,
        common_vllm_args=["--trust-remote-code"],
    )
    completion_url = f"{server.base_url}/v1/completions"
    payload = json.dumps(
        {
            "model": server.served_model,
            "prompt": "hello",
            "max_tokens": MAX_TOKENS,
            "temperature": 0.0,
        }
    ).encode()
    for request_number in range(1, REQUEST_COUNT + 1):
        request = urllib.request.Request(
            completion_url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=300) as response:
            body = json.load(response)
            assert response.status == 200
            assert body.get("choices")
            assert body["choices"][0].get("text")
            print(
                f"[request] {request_number}/{REQUEST_COUNT} "
                f"status={response.status} "
                f"finish_reason={body['choices'][0].get('finish_reason')}",
                flush=True,
            )

    with urllib.request.urlopen(
        f"{server.base_url}/health",
        timeout=30,
    ) as response:
        assert response.status == 200
        print(f"[health] post_requests_status={response.status}", flush=True)
finally:
    if server is not None:
        server.shutdown()
