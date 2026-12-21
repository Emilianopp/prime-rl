import math

import numpy as np
import pytest
from renderers.client import _parse_completion_logprobs

from prime_rl.inference.sglang.server import (
    LOGPROB_SENTINEL,
    GenerateRequestError,
    build_generate_response,
    pack_logprobs,
    translate_sampling_params,
)


def test_translate_renames_and_keeps_vllm_keys():
    out = translate_sampling_params(
        {
            "temperature": 0.7,
            "top_p": 0.9,
            "min_p": 0.0,
            "max_tokens": 128,
            "min_tokens": 1,
            "seed": 7,
            "stop_token_ids": [2],
            "skip_special_tokens": False,
            "repetition_penalty": 1.1,
        }
    )
    assert out == {
        "temperature": 0.7,
        "top_p": 0.9,
        "min_p": 0.0,
        "max_new_tokens": 128,
        "min_new_tokens": 1,
        "sampling_seed": 7,
        "stop_token_ids": [2],
        "skip_special_tokens": False,
        "repetition_penalty": 1.1,
    }


@pytest.mark.parametrize("top_k, expected", [(-1, -1), (0, -1), (20, 20)])
def test_translate_top_k_disable_sentinels(top_k, expected):
    assert translate_sampling_params({"top_k": top_k}) == {"top_k": expected}


def test_translate_drops_response_shaping_keys_and_nones():
    params = {"logprobs": 1, "return_token_ids": True, "reasoning_effort": "low", "temperature": None}
    assert translate_sampling_params(params) == {}


@pytest.mark.parametrize("params", [{"logit_bias": {"1": 2.0}}, {"n": 2}, {"guided_json": "{}"}])
def test_translate_refuses_unsupported_keys(params):
    with pytest.raises(GenerateRequestError):
        translate_sampling_params(params)


def test_pack_logprobs_clamps_missing_and_infinite():
    packed = pack_logprobs([(-0.5, 1, None), (None, 2, None), (-math.inf, 3, None)])
    assert packed.dtype == np.float32
    assert packed.tolist() == [-0.5, LOGPROB_SENTINEL, LOGPROB_SENTINEL]


def _sglang_result(output_ids, logprobs, finish="stop"):
    return {
        "output_ids": output_ids,
        "meta_info": {
            "id": "rid-1",
            "finish_reason": {"type": finish},
            "prompt_tokens": 3,
            "completion_tokens": len(output_ids),
            "cached_tokens": 2,
            "output_token_logprobs": [(lp, t, None) for lp, t in zip(logprobs, output_ids)],
        },
    }


def test_response_matches_the_renderers_parser():
    response = build_generate_response(_sglang_result([5, 6], [-0.25, -1.5]), [1, 2, 3])
    assert response["prompt_token_ids"] == [1, 2, 3]
    choice = response["choices"][0]
    assert choice["token_ids"] == [5, 6]
    assert choice["finish_reason"] == "stop"
    # The renderer client decodes exactly this packed payload on the vLLM path.
    assert _parse_completion_logprobs(choice, choice["token_ids"]) == pytest.approx([-0.25, -1.5])
    assert response["usage"] == {
        "prompt_tokens": 3,
        "completion_tokens": 2,
        "total_tokens": 5,
        "prompt_tokens_details": {"cached_tokens": 2},
    }


def test_response_rejects_logprob_count_mismatch():
    result = _sglang_result([5, 6], [-0.25, -1.5])
    result["meta_info"]["output_token_logprobs"] = result["meta_info"]["output_token_logprobs"][:1]
    with pytest.raises(RuntimeError):
        build_generate_response(result, [1, 2, 3])


def test_load_metrics_parse_as_the_controller_reads_them():
    from types import SimpleNamespace

    from prime_rl.inference.sglang.server import render_load_metrics
    from prime_rl.orchestrator.inference_metrics import parse_prometheus_text

    load = SimpleNamespace(dp_rank=0, token_usage=0.25, num_running_reqs=7, num_waiting_reqs=2, max_total_num_tokens=652322)
    [(engine, snapshot)] = parse_prometheus_text(render_load_metrics([load])).items()
    assert engine == "0"
    assert snapshot.gauges["kv_cache_usage_perc"] == 0.25
    assert snapshot.gauges["num_requests_running"] == 7
    assert snapshot.gauges["num_requests_waiting"] == 2
    assert snapshot.cache_config["kv_cache_size_tokens"] == "652322"


def test_prompt_logprobs_sglang_full_and_tail_start():
    import asyncio
    import json
    from vllm.entrypoints.scale_out.token_in_token_out.protocol import GenerateResponse
    from prime_rl.inference.sglang.server import generate_sglang

    seen_calls: list[dict] = []

    class FakeEngine:
        async def generate(self, input_ids, sampling_params, **kwargs):
            seen_calls.append({"input_ids": list(input_ids), "sampling_params": dict(sampling_params), **kwargs})
            start = kwargs.get("logprob_start_len", -1)
            in_lps = [(None, input_ids[start], None)] + [
                (-0.25 * i, tok, None) for i, tok in enumerate(input_ids[start + 1 :], start=start + 1)
            ]
            return {
                "output_ids": [99],
                "meta_info": {
                    "id": "rid-plp",
                    "finish_reason": {"type": "length"},
                    "prompt_tokens": len(input_ids),
                    "completion_tokens": 1,
                    "cached_tokens": 0,
                    "output_token_logprobs": [(-0.1, 99, None)],
                    "input_token_logprobs": in_lps if start >= 0 else [],
                },
            }

    async def _run():
        # Full prompt logprobs (logprob_start_len defaults to 0)
        resp_full = await generate_sglang(
            FakeEngine(), [10, 20, 30, 40, 50], {"max_tokens": 1, "temperature": 1.0, "prompt_logprobs": 1}
        )
        # Tail prompt logprobs starting at index 2 (predicting tokens 3 and 4)
        resp_tail = await generate_sglang(
            FakeEngine(),
            [10, 20, 30, 40, 50],
            {"max_tokens": 1, "temperature": 1.0, "prompt_logprobs": 1},
            logprob_start_len=2,
        )
        return resp_full, resp_tail

    resp_full, resp_tail = asyncio.run(_run())
    assert seen_calls[0]["logprob_start_len"] == 0
    assert seen_calls[1]["logprob_start_len"] == 2
    assert "prompt_logprobs" not in seen_calls[0]["sampling_params"]

    parsed_full = GenerateResponse.model_validate_json(json.dumps(resp_full))
    assert parsed_full.prompt_logprobs is not None and len(parsed_full.prompt_logprobs) == 5
    assert parsed_full.prompt_logprobs[0] is None
    assert parsed_full.prompt_logprobs[4][50].logprob == pytest.approx(-1.0)

    parsed_tail = GenerateResponse.model_validate_json(json.dumps(resp_tail))
    assert parsed_tail.prompt_logprobs is not None and len(parsed_tail.prompt_logprobs) == 5
    assert parsed_tail.prompt_logprobs[:3] == [None, None, None]
    assert parsed_tail.prompt_logprobs[3][40].logprob == pytest.approx(-0.75)
    assert parsed_tail.prompt_logprobs[4][50].logprob == pytest.approx(-1.0)

    # Unsupported prompt_logprobs > 1 rejected cleanly
    with pytest.raises(GenerateRequestError):
        asyncio.run(generate_sglang(FakeEngine(), [10, 20], {"max_tokens": 1, "prompt_logprobs": 5}))
