"""
Usage example:

model_path:
    [opt-1.3b]  "/mnt/Data/austin/hf_models/opt-1.3b"
    [Llama-2-7b-chat-hf]  "/mnt/Data/austin/hf_models/Llama-2-7b-chat-hf"
    [Meta-Llama-3-8B-Instruct]  "/mnt/Data/austin/hf_models/Meta-Llama-3-8B-Instruct"

python -m adaptsplit.api_server.adaptsplit_api_server \
    --host localhost \
    --port 32313 \
    --model /mnt/Data/austin/hf_models/opt-1.3b \
    --global-schedule-policy default \
    --auto-batchsize
"""

import argparse
import json
from typing import AsyncGenerator, List, Tuple
import asyncio
import time
import traceback
import sys, os
import signal

from fastapi import BackgroundTasks, FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
import uvicorn

import adaptsplit
import adaptsplit.engine
from adaptsplit.llm import AsyncLLM
from adaptsplit.baselines import UnroutablePrompt
from adaptsplit.request import SamplingParams
from adaptsplit.utils import random_uuid, set_random_seed
from adaptsplit.logger import init_logger
from adaptsplit.single_stage_engine import StepOutput
from adaptsplit.config import (
    ModelConfig,
    DisaggParallelConfig,
    ParallelConfig,
    CacheConfig,
    PrefillStageSchedConfig,
    DecodingStageSchedConfig
)
from adaptsplit.lifetime import json_encode_lifetime_events

import ray

logger = init_logger(__name__)

TIMEOUT_KEEP_ALIVE = 300  # seconds.
app = FastAPI()


@app.exception_handler(UnroutablePrompt)
async def unroutable(request, exc):
    return JSONResponse({"error": str(exc)}, status_code=422)


@app.post("/generate")
async def generate(request: Request) -> Response:
    """Generate completion for the request.

    The request should be a JSON object with the following fields:
    - prompt: the prompt to use for the generation.
    - stream: whether to stream the results or not.
    - other fields: the sampling parameters (See `SamplingParams` for details).
    """
    logger.info("Received a request.")
    if not getattr(engine, "ready", False):
        return JSONResponse({"error": "Engine warmup in progress"}, status_code=503)
    try:
        request_dict = await request.json()
        if not isinstance(request_dict, dict) or not isinstance(request_dict.get("prompt"), str):
            raise ValueError("Provide a prompt string in the request JSON.")
        prompt = request_dict.pop("prompt")
        stream = request_dict.pop("stream", False)
        sampling_params = SamplingParams(**request_dict)
        sampling_params.verify_routing(engine.engine.global_scheduler.global_schedule_policy)
    except (TypeError, ValueError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=422)
    request_id = random_uuid()
    results_generator = engine.generate(
        request_id, prompt=prompt, sampling_params=sampling_params
    )

    if stream == "tsc":
        # Send each token immediately. Return diagnostic metadata after the last token.
        async def timed_stream():
            try:
                async for step in results_generator:
                    frame = {"timestamp": time.time(), "token": step.new_token}
                    yield (json.dumps(frame) + "\n").encode()
            except UnroutablePrompt as exc:
                # StreamingResponse has already sent the HTTP headers.
                yield (json.dumps({"request_id": request_id, "error": str(exc)}) + "\n").encode()
                return
            meta = {"request_id": request_id, "input_tokens": step.request.original_input_len}
            meta.update(route=str(step.request.policy), routing=step.request.routing)
            events = engine.get_and_pop_request_lifetime_events(request_id)
            meta["lifetime_events"] = json_encode_lifetime_events(events)
            yield (json.dumps(meta) + "\n").encode()

        return StreamingResponse(timed_stream(), media_type="application/x-ndjson")

    if stream:
        # Streaming case
        async def stream_results() -> AsyncGenerator[bytes, None]:
            async for step_output in results_generator:
                text_output = step_output.request.get_response()
                ret = {"text": text_output}
                yield (json.dumps(ret)).encode("utf-8")

        async def abort_request() -> None:
            await engine.abort(request_id)

        background_tasks = BackgroundTasks()
        # Abort the request if the client disconnects.
        # Currently we do not support request abortion, so we comment this line.
        # TODO implement request abortion.
        # background_tasks.add_task(abort_request)
        return StreamingResponse(stream_results(), background=background_tasks)
    else:
        # Non-streaming case
        final_outputs: List[Tuple[StepOutput, float]] = []   # (step_output, timestamp)
        async for step_output in results_generator:
            if await request.is_disconnected():
                # Abort the request if the client disconnects.
                await engine.abort(request_id)
                return Response(status_code=499)
            final_outputs.append((step_output, time.time()))

        request_events = engine.get_and_pop_request_lifetime_events(request_id)
        text_output = prompt + ''.join([step_output[0].new_token for step_output in final_outputs])
        ret = {
            "text": text_output,
            "request_id": request_id,
            "route": str(step_output.request.policy),
            "routing": step_output.request.routing,
            "input_tokens": step_output.request.original_input_len,
            "timestamps": [step_output[1] for step_output in final_outputs],
            "lifetime_events": json_encode_lifetime_events(request_events)
        }
        return JSONResponse(ret)


@app.get("/experiment")
async def experiment():
    if not getattr(engine, "ready", False):
        return Response(status_code=503, content="Engine warmup in progress")
    core = engine.engine
    scheduler = core.global_scheduler
    return {
        "backend": "adaptsplit", "tsc_stream": True,
        "kv_migration_chunk_blocks": core.cache_config.kv_migration_chunk_blocks,
        "kv_migration_window": core.cache_config.kv_migration_window,
        "model": core.model_config.model.split("/")[-1],
        "policy": scheduler.global_schedule_policy, "settings": core.extra_configs.baseline_config,
        "prefill_devices": core.prefill_devices, "decoding_devices": core.decoding_devices,
        "layers": engine.get_decoding_distribution(), "dtype": core.model_config.dtype,
        "engine_args": vars(args),
        "kv_block_size": core.cache_config.block_size,
        "initial_max_batch": [e.sched_config.max_batch_size for e in core.prefill_engines] +
                             [core.decoding_engine.scheduler.init_batch_size],
        "kv_blocks": [e.block_manager.max_num_gpu_blocks for e in [*core.prefill_engines, core.decoding_engine]],
        "max_tokens_per_batch": [e.sched_config.max_tokens_per_batch for e in [*core.prefill_engines, core.decoding_engine]],
        "actor": scheduler.agent.meta if scheduler.agent else None,
    }


@app.post("/profile")
async def profile() -> Response:
    await asyncio.sleep(0.1)
    profiles = engine.profile()
    return JSONResponse(profiles)


@app.post("/summary")
async def summary(request: Request) -> Response:
    request_dict = await request.json()
    start = request_dict["start"]
    end = request_dict["end"]
    if request_dict.get("include_samples"):
        from partitioning.utils import get_avg_power, power_samples_in_window

        devices = engine.engine.prefill_devices + engine.engine.decoding_devices
        samples = await asyncio.to_thread(power_samples_in_window, devices, start, end)
        return JSONResponse({"power_samples_w": samples, "average_power_w": get_avg_power(samples, avg=True)})
    summarys = engine.summary(start, end)
    summarys.pop('pc-3090-1', None)
    return JSONResponse(summarys)


@app.post("/reset")
async def reset():
    engine.reset()
    return {
        "ok": True
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", type=str, default="localhost")
    parser.add_argument("--port", type=int, default=32313)
    
    adaptsplit.engine.add_engine_cli_args(parser)
    args = parser.parse_args()
    
    set_random_seed(args.seed)
    # ray.init()
    
    engine = AsyncLLM.from_engine_args(args)

    uvicorn_config = uvicorn.Config(
        app,
        host=args.host,
        port=args.port,
        log_level="warning",
        timeout_keep_alive=TIMEOUT_KEEP_ALIVE
    )
    uvicorn_server = uvicorn.Server(uvicorn_config)
    
    async def main_coroutine():
        task2 = asyncio.create_task(uvicorn_server.serve())
        
        async def start_event_loop_wrapper():
            try:
                task = asyncio.create_task(engine.start_event_loop())
                await task
            except Exception as e:
                traceback.print_exc()
                task2.cancel()
                os._exit(1) # Kill myself, or it will print tons of errors. Don't know why.
        
        task1 = asyncio.create_task(start_event_loop_wrapper())
        
        try:
            await task2
        except:
            # This is a workaround
            # When task1 exited for some reason (e.g. error in the engine),
            # task2 will raise many exceptions, which is annoying and I do 
            # not know why
            pass
    
    asyncio.run(main_coroutine())
