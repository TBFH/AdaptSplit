import time
import json
import weakref
from pathlib import Path
from typing import List, Union, Optional, Dict, Any, AsyncGenerator

import asyncio
from tqdm import tqdm
import argparse

from adaptsplit.config import (
    ModelConfig,
    ParallelConfig,
    CacheConfig,
    DisaggParallelConfig,
    PrefillStageSchedConfig,
    DecodingStageSchedConfig,
    ExtraConfig
)
from adaptsplit.single_stage_engine import StepOutput
from adaptsplit.engine import LLMEngine
from adaptsplit.logger import init_logger
from adaptsplit.request import Request, SamplingParams


logger = init_logger(__name__)


def _close_offline_loop(loop):
    pending = asyncio.all_tasks(loop)
    for task in pending:
        task.cancel()
    if pending:
        loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
    loop.close()


class OfflineLLM:
    """A Large Language Model (LLM) for offline inference.
    It wraps around the LLMEngine and provides the **generate** interface to do
    offline inference on a list of prompts, which only return when all the prompts
    finish generation. If you want to do online inference where each user can asynchronously
    get the generation results in a streaming fashion, please refer to the **AsyncLLM** class.
    """

    def __init__(
        self,
        model_config: ModelConfig,
        disagg_parallel_config: DisaggParallelConfig,
        cache_config: CacheConfig,
        prefill_sched_config: PrefillStageSchedConfig,
        decoding_sched_config: DecodingStageSchedConfig,
        extra_configs: ExtraConfig,
        prefill_devices: Optional[List[str]] = None,
        decoding_devices: Optional[List[str]] = None,
        global_schedule_policy: str = 'default',
    ):
        self.engine = LLMEngine(
            model_config,
            disagg_parallel_config,
            cache_config,
            prefill_sched_config,
            decoding_sched_config,
            extra_configs,
            prefill_devices,
            decoding_devices,
            global_schedule_policy
        )
        self.extra_configs = self.engine.extra_configs
        asyncio.run(self.engine.initialize())
        # The dispatch and KV migration queues belong to one loop across generate() calls.
        self._loop = asyncio.new_event_loop()
        self._engine_task = None
        self._close_loop = weakref.finalize(self, _close_offline_loop, self._loop)

    def generate(
        self,
        prompts: Optional[Union[List[str], str]] = None,
        prompt_token_ids: Optional[List[List[int]]] = None,
        sampling_params: Optional[Union[SamplingParams, List[SamplingParams]]] = None,
    ) -> List[List[StepOutput]]:
        if prompts is None and prompt_token_ids is None:
            raise ValueError("prompts or prompt_token_ids must be provided")
        if isinstance(prompts, str):
            # Convert a single prompt to a list.
            prompts = [prompts]
        if prompts is not None and prompt_token_ids is not None:
            if len(prompts) != len(prompt_token_ids):
                raise ValueError(
                    "The lengths of prompts and prompt_token_ids must be the same."
                )

        num_requests = len(prompts) if prompts is not None else len(prompt_token_ids)
        if sampling_params is None:
            sampling_params = [SamplingParams()] * num_requests
        elif isinstance(sampling_params, SamplingParams):
            sampling_params = [sampling_params] * num_requests
        else:
            assert (
                len(sampling_params) == num_requests
            ), f"prompts should pair with the list of sampling parameters, \
                 but got {num_requests} prompts and {len(sampling_params)} sampling parameters"
            
        if self.extra_configs.req_pbar:
            pbar = tqdm(total=num_requests, desc="Processed prompts")

        async def deal_with_request_coroutine(req_index: int) -> List[StepOutput]:
            prompt = prompts[req_index] if prompts is not None else None
            token_ids = None if prompt_token_ids is None else prompt_token_ids[req_index]
            step_outputs = []
            async for step_output in self.engine.generate(prompt, token_ids, sampling_params[req_index]):
                step_outputs.append(step_output)
            if self.extra_configs.req_pbar:
                pbar.update(1)
            return step_outputs
        
        async def run_batch() -> List[List[StepOutput]]:
            await self.engine.warmup()
            return await asyncio.gather(*(deal_with_request_coroutine(i) for i in range(num_requests)))

        async def generate_main() -> List[List[StepOutput]]:
            if self._engine_task is None:
                self._engine_task = asyncio.create_task(self.engine.start_all_event_loops())
            batch_task = asyncio.create_task(run_batch())
            try:
                done, _ = await asyncio.wait((self._engine_task, batch_task), return_when=asyncio.FIRST_COMPLETED)
                if self._engine_task in done:
                    await self._engine_task
                    raise RuntimeError("Engine stopped before the offline batch finished")
                return await batch_task
            finally:
                batch_task.cancel()
                await asyncio.gather(batch_task, return_exceptions=True)
                if self.extra_configs.req_pbar:
                    pbar.close()

        try:
            return self._loop.run_until_complete(generate_main())
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        """Stop the offline scheduling tasks after the last generate() call."""
        self._close_loop()
    
    def collect_records(self) -> None:
        time.sleep(1)
        self.engine.collect_records()
    
    def collect_exec_times(self) -> List[List[float]]:
        time.sleep(1)
        return self.engine.collect_exec_times()
    
    def collect_prebenchmark_profiles(self) -> List[List[str]]:
        time.sleep(1)
        return self.engine.collect_prebenchmark_profiles()
    
    def get_decoding_distribution(self):
        return self.engine.disagg_parallel_config.decoding.pipeline_distribution
    
    def profile(self) -> Dict[str, Any]:
        return self.engine.profile_all()
    
    def summary(self, start: float, end: float) -> Dict[str, Any]:
        return self.engine.summary_all(start, end)
    
    def reset(self) -> None:
        self.engine.reset_all()

    def get_search_time(self) -> float:
        return self.engine.search_time

class AsyncLLM:
    """A Large Language Model (LLM) for online inference."""

    def __init__(
        self,
        model_config: ModelConfig,
        disagg_parallel_config: DisaggParallelConfig,
        cache_config: CacheConfig,
        prefill_sched_config: PrefillStageSchedConfig,
        decoding_sched_config: DecodingStageSchedConfig,
        extra_configs: ExtraConfig,
        prefill_devices: Optional[List[str]] = None,
        decoding_devices: Optional[List[str]] = None,
        global_schedule_policy: str = 'default',
    ):
        self.engine = LLMEngine(
            model_config,
            disagg_parallel_config,
            cache_config,
            prefill_sched_config,
            decoding_sched_config,
            extra_configs,
            prefill_devices,
            decoding_devices,
            global_schedule_policy
        )
        self.extra_configs = self.engine.extra_configs
        asyncio.run(self.engine.initialize())
    
    def from_engine_args(
        args: argparse.Namespace
    ):
        return AsyncLLM(
            model_config=ModelConfig(
                model=args.model,
                tokenizer=args.tokenizer,
                # trust_remote_code=args.trust_remote_code,
                seed=args.seed,
                # use_dummy_weights=args.use_dummy_weights
            ),
            disagg_parallel_config=DisaggParallelConfig(
                prefill=ParallelConfig(
                    # tensor_parallel_size=args.prefill_tensor_parallel_size,
                    # pipeline_parallel_size=args.prefill_pipeline_parallel_size
                    data_parallel_size=args.prefill_data_parallel_size
                ),
                decoding=ParallelConfig(
                    # tensor_parallel_size=args.decoding_tensor_parallel_size,
                    pipeline_parallel_size=args.decoding_pipeline_parallel_size,
                    pipeline_distribution=eval(args.decoding_pipeline_distribution)
                )
            ),
            prefill_devices=eval(args.prefill_devices),
            decoding_devices=eval(args.decoding_devices),
            cache_config=CacheConfig(
                block_size=args.block_size,
                max_num_blocks_per_req=args.max_num_blocks_per_req,
                gpu_memory_utilization=args.gpu_memory_utilization,
                kv_migration_chunk_blocks=args.kv_migration_chunk_blocks,
                kv_migration_window=args.kv_migration_window,
                cpu_swap_space=args.swap_space
            ),
            prefill_sched_config=PrefillStageSchedConfig(
                policy=args.prefill_sched_policy,
                max_batch_size=args.prefill_max_batch_size,
                max_tokens_per_batch=args.prefill_max_tokens_per_batch
            ),
            decoding_sched_config=DecodingStageSchedConfig(
                policy=args.decoding_sched_policy,
                max_batch_size=args.decoding_max_batch_size,
                max_tokens_per_batch=args.decoding_max_tokens_per_batch,
                # model_name=args.model,
                waiting_block_prop_threshold=args.waiting_block_prop_threshold
            ),
            global_schedule_policy=args.global_schedule_policy,
            extra_configs=ExtraConfig(
                print_log=args.print_log,
                sched_bar=args.sched_bar,
                req_pbar=args.req_pbar,
                enable_records=args.enable_records,
                records_dir=args.records_dir,
                pptimer_url=args.pptimer_url,
                prebenchmark=args.prebenchmark,
                auto_batchsize=args.auto_batchsize,
                baseline_config=json.loads(Path(args.baseline_config).read_text()) if args.baseline_config else {},
                agent_outputs_dir=args.agent_outputs_dir
            )
        )

    async def start_event_loop(self):
        """Start the underlying LLMEngine's event loop
        
        This function should be called at the beginning of the server.
        """
        async def warmup():
            await self.engine.warmup()
            self.ready = True
            logger.info("Engine ready to accept requests.")

        try:
            await asyncio.gather(self.engine.start_all_event_loops(), warmup())
        finally:
            self.ready = False
        
    async def generate(
        self,
        request_id: str,
        prompt: Optional[str] = None,
        prompt_token_ids: Optional[List[int]] = None,
        sampling_params: SamplingParams = SamplingParams(),
    ) -> AsyncGenerator[StepOutput, None]:
        """Generate outputs for a single request.

        This method is a coroutine. It adds the request into the engine, and
        yields the StepOutput objects from the LLMEngine for the request.

        Args:
            request_id: The unique id of the request.
            prompt: The prompt string. Can be None if prompt_token_ids is
                provided.
            prompt_token_ids: The token IDs of the prompt. If None, we
                use the tokenizer to convert the prompts to token IDs.
            sampling_params: The sampling parameters of the request.

        Yields:
            The output `StepOutput` objects from the LLMEngine for the
            request.
        """
        if prompt is None and prompt_token_ids is None:
            raise ValueError("prompt or prompt_token_ids must be provided")

        arrival_time = time.time()
        async for step_output in  self.engine.generate(
            prompt,
            prompt_token_ids,
            sampling_params,
            arrival_time,
            request_id
        ):
            yield step_output
            
        # Here the engine has all the request's lifetime events in engine.request_lifetime_events[request_id]
        # But unfortunately I don't know how to return it and when to clear it...
        # TODO Find a reliable way to return and clear the lifetime events

    def get_and_pop_request_lifetime_events(self, request_id: str):
        return self.engine.request_lifetime_events.pop(request_id)
    
    async def abort(self, request_id: str) -> None:
        """Abort a request.

        Abort a submitted request. If the request is finished or not found,
        this method will be a no-op.

        Args:
            request_id: The unique id of the request.
        """

        logger.info(f"Aborted request {request_id}.")
        self.engine.abort_request(request_id)

    def profile(self) -> Dict[str, Any]:
        return self.engine.profile_all()
    
    def summary(self, start: float, end: float) -> Dict[str, Any]:
        return self.engine.summary_all(start, end)
    
    def reset(self) -> None:
        self.engine.reset_all()
    
    def collect_records(self) -> None:
        self.engine.collect_records()
    
    def collect_exec_times(self) -> List[List[float]]:
        return self.engine.collect_exec_times()
    
    def get_decoding_distribution(self):
        return self.engine.disagg_parallel_config.decoding.pipeline_distribution
