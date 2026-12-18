import time, copy
from typing import Callable, Optional, List, Dict, Tuple
from abc import ABC, abstractmethod
import asyncio

import ray
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy, NodeAffinitySchedulingStrategy
from ray.util.placement_group import PlacementGroup

import torch

from adaptsplit.logger import init_logger
from adaptsplit.config import (
    ModelConfig,
    ParallelConfig,
    CacheConfig,
    ExtraConfig
)
from adaptsplit.request import (
    Request, 
    BatchedRequests,
    MigratingRequest
)
from adaptsplit.utils import Counter, cudaMemoryIpcHandle, Stage, Policy
from adaptsplit.lifetime import LifetimeEvent, LifetimeEventType
from adaptsplit.tokenizer import get_tokenizer
from adaptsplit.block_manager import BlockManager
from adaptsplit.worker import ParaWorker
from adaptsplit.prefill_stage_scheduler import PrefillStageSchedConfig, PrefillStageScheduler, get_prefill_stage_scheduler
from adaptsplit.decoding_stage_scheduler import DecodingStageSchedConfig, DecodingStageScheduler, get_decoding_stage_scheduler

logger = init_logger(__name__)

# Sleep for this many seconds when there is no request in PrefillStageLLMEngine.step()
# We need to sleep for a while because the whole program is a asyncio-based,
# event driven, single thread program. We save some CPU time for other coroutines.
SLEEP_WHEN_PREFILL_NO_REQUEST = 0.003

# Sleep for this many seconds when there is no request in DecodingStageLLMEngine.step()
SLEEP_WHEN_DECODING_NO_REQUEST = 0.003

# Sleep for this many seconds in each event loop, useful for debugging
SLEEP_IN_EACH_EVENT_LOOP = 0

# Print engine status every this many seconds
PRINT_STATUS_INTERVAL = 1

class StepOutput:
    """The output of request in one step of inference.
    It contains the information of corresponding request and the generated tokens until this step.
    """

    def __init__(self, request: Request, new_token: str, new_token_id: int):
        self.request = request
        self.request_id = request.request_id
        self.prompt = request.prompt
        self.new_token = new_token
        self.new_token_id = new_token_id
        self.is_finished = request.is_finished

    def __repr__(self) -> str:
        return (
            f"StepOutput(request_id={self.request_id}, "
            f"new_token={self.new_token}, "
            f"new_token_id={self.new_token_id}, "
            f"is_finished={self.is_finished})"
        )

    
class SingleStageLLMEngine(ABC):
    """
    SingleStageLLMEngine: An LLMEngine that runs either the prefill stage or the decoding stage.
    
    This class is the base class for PrefillStageLLMEngine and DecodingStageLLMEngine.
    """
    @abstractmethod
    def _get_scheduler(self) -> PrefillStageScheduler | DecodingStageScheduler:
        raise NotImplementedError()
    
    def _free_request_resources(self, request_id: int) -> None:
        self.block_manager.free_blocks(request_id)
        self._remote_call_all_workers_async("clear_request_resource", request_id)
    
    def __init__(
        self,
        stage: Stage,
        model_config: ModelConfig,
        parallel_config: ParallelConfig,
        cache_config: CacheConfig,
        sched_config: PrefillStageSchedConfig | DecodingStageSchedConfig,
        extra_configs: ExtraConfig,
        deployment,
        engine_on_new_step_output_callback: Callable[[int, StepOutput], None],   # The LLMEngine's callback function when a new StepOutput of a particular request is generated
        engine_on_new_lifetime_event_callback: Optional[Callable[[int, LifetimeEvent, bool], None]] = None,   # The LLMEngine's callback function when a new LifetimeEvent of a particular request is generated
        device_map: Dict[str, str] = None,
        engine_on_request_fail_callback: Optional[Callable[[Request], None]] = None
    ):
        self.stage = stage
        self.model_config = model_config
        self.parallel_config = parallel_config
        self.cache_config = cache_config
        self.sched_config = sched_config
        self.extra_configs = extra_configs
        self.engine_on_new_step_output_callback = engine_on_new_step_output_callback
        self.engine_on_new_lifetime_event_callback = engine_on_new_lifetime_event_callback
        self.engine_on_request_fail_callback = engine_on_request_fail_callback

        self.tokenizer = get_tokenizer(
            model_config.tokenizer,
            tokenizer_mode=model_config.tokenizer_mode,
            trust_remote_code=model_config.trust_remote_code,
        )

        self.deployment = deployment
        
        # workers[i][j] is the j-th tensor-parallel worker in pipeline stage i
        self.workers = []

        self.device_map = device_map
        self.prebenchmark_profiles = None
    
    async def initialize(self):
        """Initialize workers, load models and initialize k/v cache
        
        We seperate this function from __init__ because we want to run it in an async way
        to enable parallel initialization between Engines.
        """
        logger.info(f"Initializing {self.stage.name} workers")
        await self._init_workers()

        if self.extra_configs.pb_profile and self.stage == Stage.DECODING:
            logger.info(f"Prebenchmark profiling.")
            await asyncio.sleep(10)
            self.prebenchmark_profiles = self._prebenchmark_profile()
        
        logger.info(f"Initializing {self.stage.name} models")
        await self._init_model()
        
        logger.info(f"Initializing {self.stage.name} kvcaches")
        self.num_gpu_blocks, self.num_cpu_blocks = await self._init_kvcache()

        self.block_manager = BlockManager(
            self.stage,
            self.num_gpu_blocks,
            self.num_cpu_blocks,
            self.model_config,
            self.parallel_config,
            self.cache_config,
            self._remote_call_all_workers_async,
        )
        
        self.scheduler: PrefillStageScheduler | DecodingStageScheduler = self._get_scheduler()

        logger.info(f"Scheduler: {self.scheduler}")
        logger.info(f"Block manager: {self.block_manager}")

    def _prebenchmark_profile(self) -> List[List[str]]:
        ASSUMED_BLOCK_PER_REQ = 2

        def get_block_size_in_bytes(num_layers: int, pp_size: int) -> float:
            num_heads = self.model_config.get_num_heads()
            head_dim = self.model_config.get_head_size()
            key_cache_size = num_layers * num_heads * self.cache_config.block_size * head_dim
            dtype_size = self.model_config.get_dtype_size()
            single_block_size = key_cache_size * 2 * dtype_size
            max_batchsize = self.extra_configs.pb_max_batchsize
            return single_block_size * max_batchsize * pp_size * ASSUMED_BLOCK_PER_REQ
        
        tmp_pc = ParallelConfig(pipeline_parallel_size=self.model_config.hf_config.num_hidden_layers)
        single_layer_size_in_bytes = self.model_config.get_model_size_in_bytes(tmp_pc)

        available_vram_maps = {}
        futures = self._remote_call_all_workers_async(
            "_profile_num_available_blocks",
            self.cache_config.block_size,
            self.cache_config.gpu_memory_utilization,
            self.cache_config.cpu_swap_space,
        )
        for future in futures:
            result = ray.get(future)
            node_name = self.device_map[result['node_id']]
            available_vram = result['available_vram']
            available_vram_maps[node_name] = available_vram * self.cache_config.gpu_memory_utilization
        
        pp_size = len(available_vram_maps)
        nlayer_thres = self.extra_configs.pb_nlayer_thres
        res = []
        for nlayer in range(1, nlayer_thres + 1):
            if len(available_vram_maps) == 0:
                break
            sub_res = []
            out_nodes = []
            for node, avail_vram in available_vram_maps.items():
                space_for_layer = avail_vram - get_block_size_in_bytes(nlayer, pp_size)
                space_layer_need = single_layer_size_in_bytes * nlayer
                if space_for_layer > space_layer_need:
                    sub_res.append(node)
                else:
                    out_nodes.append(node)
            if len(sub_res) > 0:
                res.append(sub_res)
            if len(out_nodes) > 0:
                for node in out_nodes:
                    del available_vram_maps[node]
                    pp_size -= 1
        return res

    async def _init_workers(self):
        """
        for each pipeline stage, create tensor_parallel_size workers
        each worker will be assigned a GPU
        the worker will be placed in the corresponding placement group
        """
        logger.info("Initializing workers")
        
        pp_id = copy.deepcopy(torch.ops.nccl_ops.generate_nccl_id())
        
        init_handlers = []
        for i in range(self.parallel_config.pipeline_parallel_size):
            workers = []
            tp_id = copy.deepcopy(torch.ops.nccl_ops.generate_nccl_id())
            for j in range(self.parallel_config.tensor_parallel_size):
                tmp_parallel_config = copy.deepcopy(self.parallel_config)
                tmp_parallel_config.pipeline_parallel_rank = i
                tmp_parallel_config.tensor_parallel_rank = j
                worker = ParaWorker.options(
                    scheduling_strategy=NodeAffinitySchedulingStrategy(
                        node_id=self.deployment[i*self.parallel_config.tensor_parallel_size+j],
                        soft=False
                    )
                ).remote(
                    worker_id=(i*self.parallel_config.tensor_parallel_size+j),
                    stage=self.stage,
                    model_config=self.model_config,
                    cache_config=self.cache_config,
                    extra_configs=self.extra_configs,
                    parallel_config=tmp_parallel_config,
                    pipeline_parallel_id=pp_id,
                    tensor_parallel_id=tp_id,
                )
                workers.append(worker)
                init_handlers.append(worker.ready.remote())
            self.workers.append(workers)
            
        await asyncio.gather(*init_handlers)

    async def _init_model(self):
        """
        init model by call init_model() on all workers
        """
        handlers = self._remote_call_all_workers_async("init_model")
        await asyncio.gather(*handlers)

    async def _init_kvcache(self):
        """
        Profile available blocks and initialize k/v cache on all workers
        """
        logger.info("Profiling available blocks")

        futures = self._remote_call_all_workers_async(
            "_profile_num_available_blocks",
            self.cache_config.block_size,
            self.cache_config.gpu_memory_utilization,
            self.cache_config.cpu_swap_space,
        )
        outlogs = f"\n\033[1;32m--[Node Profiles for {self.stage} Stage]--\033[0m\n"
        gpu_blocks = []
        for future in futures:
            result = ray.get(future)
            node_name = self.device_map[result['node_id']]
            gpu_block = result['num_gpu_blocks']
            available_vram = result['available_vram']
            model_vram = result['model_vram']
            kvcache_vram = result['kvcache_vram']
            gpu_blocks.append(gpu_block)
            outlogs += f"{node_name}: \n"
            outlogs += f"\t Node ID: {result['node_id']} \n"
            outlogs += f"\t VRAM Available: {((available_vram) / (1024**3)):.2f} GiB \n"
            outlogs += f"\t VRAM Utilization Constraint: {self.cache_config.gpu_memory_utilization * 100}% \n"
            outlogs += f"\t Estimated model size: {((model_vram) / (1024**3)):.2f} GiB \n"
            outlogs += f"\t Free after load: {result['free_after_load'] / 2**30:.2f} GiB \n"
            outlogs += f"\t Runtime reserve: {result['reserve'] / 2**30:.2f} GiB \n"
            outlogs += f"\t KV cache budget: {((kvcache_vram) / (1024**3)):.2f} GiB \n"
            outlogs += f"\t Num Blocks for KVCache: {gpu_block} \n"
            outlogs += f"\t Num Layers Loaded: {result['num_layers']} \n"
        print(outlogs)

        num_gpu_blocks = min(gpu_blocks)
        if num_gpu_blocks < 1:
            raise RuntimeError("No KV blocks fit after loading weights and reserving runtime memory. "
                               "Check the per-worker memory report and layer distribution.")
        num_cpu_blocks = 1  # Do not set to 0 to avoid division by 0
        logger.info(f"Profiling result: num_gpu_blocks: {num_gpu_blocks}, num_cpu_blocks: {num_cpu_blocks}")
        
        logger.info("Allocating kv cache")
        await asyncio.gather(*self._remote_call_all_workers_async(
            "init_kvcache_and_swap", num_gpu_blocks, num_cpu_blocks
        ))
        
        return num_gpu_blocks, num_cpu_blocks

    def _remote_call_all_workers_async(self, func_name: str, *args):
        """
        call func_name asynchronously on all workers, return the futures immediately
        """
        handlers = []
        for stage in self.workers:
            for worker in stage:
                handlers.append(getattr(worker, func_name).remote(*args))
        return handlers
    
    def _record_prefill_forward(self, batch):
        if not self.extra_configs.baseline_config:
            return
        prompts = [r for r in batch.requests if r.is_prefill_stage()]
        traced = [r for r in prompts if "dopd" in r.routing or "prefill_unit" in r.routing]
        if traced:
            record = {
                "timestamp": time.time(), "stage": str(self.stage),
                "prefill_ids": [r.request_id for r in prompts],
                "decode_ids": [r.request_id for r in batch.requests if not r.is_prefill_stage()],
                "prefill_tokens": sum(r.get_input_len() for r in prompts),
            }
            for request in traced:
                request.routing.setdefault("forwards", []).append(record)

    def remote_forward_async(self, *args):
        """
        call all worker's forward asynchronously and transmit intermediate results between workers
        """
        intermed = None
        for stage in self.workers:
            for worker in stage:
                intermed = worker.step.remote(*args, intermed)
        return intermed

    def collect_exec_times(self) -> List[List[float]]:
        res = []
        futures = self._remote_call_all_workers_async("get_execution_times")
        for fut in futures:
            reslut = ray.get(fut)
            res.append(reslut)
        return res

    def abort_request(self, request_id: int):
        """
        abort_request: Abort one request and free its resources
        """
        # Currently there may be some race conditions here,
        # so we just do nothing
        # TODO. Implement request abortion
        logger.warn(f"Request abortion is not implemented yet")
        return
        self.scheduler.abort_request(request_id)
        self._free_request_resources(request_id)
    
    @abstractmethod
    async def start_event_loop(self):
        raise NotImplementedError()
    
    @abstractmethod
    async def print_engine_status(self):
        raise NotImplementedError()
        
    
class PrefillStageLLMEngine(SingleStageLLMEngine):
    def _get_scheduler(self) -> PrefillStageScheduler:
        return get_prefill_stage_scheduler(
            self.sched_config,
            self.parallel_config,
            self.block_manager,
            self.extra_configs
        )
    
    def __init__(
        self,
        bridge_queue: asyncio.Queue[MigratingRequest],
        model_config: ModelConfig,
        parallel_config: ParallelConfig,
        cache_config: CacheConfig,
        sched_config: PrefillStageSchedConfig,
        extra_configs: ExtraConfig,
        deployment,
        engine_on_new_step_output_callback: Callable[[int, StepOutput], None],
        engine_on_new_lifetime_event_callback: Callable[[int, LifetimeEvent, bool], None],
        device_map: Dict[str, str],
        engine_on_request_fail_callback: Callable[[Request], None]
    ):
        super().__init__(
            Stage.PREFILL,
            model_config,
            parallel_config,
            cache_config,
            sched_config,
            extra_configs,
            deployment,
            engine_on_new_step_output_callback,
            engine_on_new_lifetime_event_callback,
            device_map,
            engine_on_request_fail_callback
        )
        
        # All the batchedrequests that are pushed into the pipeline
        # Note: len(batched_in_pipeline) <= pp_size and batches are appended in FIFO
        self.batches_in_pipeline: List[BatchedRequests] = []
        self.batches_ret_futures = []
        
        self.bridge_queue = bridge_queue
    
    def add_request(self, request: Request):
        self.scheduler.add_request(request)
    
    def _free_request_resources(self, request_id: int):
        super()._free_request_resources(request_id)
        
    async def _step(self):
        """
        Run one step of inference on the batch of requests chosen by the scheduler.
        
        Note: if pipeline parallelism is used, one step only kicks one stage of execution,
        and each request needs #pp steps in total to generate one token.
        
        Note2. Pipeline parallel is not tested yet
        """
        # pick next batch from scheduler
        batched_requests = self.scheduler.get_next_batch()

        if len(batched_requests):
            # allocate blocks as needed
            failed_reqs = self.block_manager.allocate_blocks_batched(batched_requests)
            if len(failed_reqs) > 0:
                # 失败请求重新加入等待队列等待处理
                for req in failed_reqs:
                    req.sampling_params.max_tokens = req.sampling_params.max_tokens - len(req.generated_token_ids)
                    req.prompt = req.prompt + ' ' + ' '.join(req.generated_tokens)
                    req.prompt_token_ids += req.generated_token_ids
                    req.generated_tokens = []
                    req.generated_token_ids = []
                    req.is_finished = False
                    req.is_running = False
                    self.scheduler.add_request(req)
                    self.engine_on_request_fail_callback(req)    # 记录失败请求

        if len(batched_requests) == 0:
            # Two cases may cause len(batched_requests) == 0:
            # 1. No request in the waiting queue
            # 2. No enough free blocks (e.g. the decoding stage is too slow)
            self.batches_in_pipeline.append(batched_requests)
            self.batches_ret_futures.append(None)
            await asyncio.sleep(SLEEP_WHEN_PREFILL_NO_REQUEST)
        else:
            # logger.info(f"(prefill) Forwarding with lengths {[len(request.prompt_token_ids) for request in batched_requests.requests]}")
            
            # Log down the lifetime event
            for request in batched_requests.requests:
                if request.is_prefill_stage():
                    self.engine_on_new_lifetime_event_callback(
                        request.request_id,
                        LifetimeEvent(LifetimeEventType.PrefillBegin)
                    )
                else:
                    self.engine_on_new_lifetime_event_callback(
                        request.request_id,
                        LifetimeEvent(LifetimeEventType.DecodingBegin),
                        True
                    )
            
            # push the batch into pipeline
            self._record_prefill_forward(batched_requests)
            batched_requests.start_one_iteration(time.time())
            self.batches_in_pipeline.append(batched_requests)

            remote_call = self.remote_forward_async(
                batched_requests.get_request_ids(),
                batched_requests.get_input_tokens_batched(),
                batched_requests.get_first_token_indexes(),
                self.block_manager.get_partial_block_table(
                    batched_requests.get_request_ids()
                ),
            )
            
            # only the leader of the last stage return valid output, i.e., generated tokens ids
            # self.batches_ret_futures.append(remote_calls[(pp_size - 1) * tp_size])
            self.batches_ret_futures.append(remote_call)

        if len(self.batches_in_pipeline) == self.parallel_config.pipeline_parallel_size:
            # if the pipeline is full, block until the earliest batch returns
            # if pipeline parallelism is not used, i.e., pp = 1, this should always be true
            if self.batches_ret_futures[0] is None:
                # No request in the batch
                self.batches_in_pipeline.pop(0)
                self.batches_ret_futures.pop(0)
            else:
                generated_tokens_ids, _ = await self.batches_ret_futures[0]
                    
                end_time = time.time()
                # LLaMA: add a space to the front for token begins with SPIECE_UNDERLINE("▁")
                if (self.model_config.hf_config.model_type == "llama"):
                    SPIECE_UNDERLINE = "▁"
                    if generated_tokens_ids != [] and (max(generated_tokens_ids) > self.model_config.hf_config.vocab_size or min(generated_tokens_ids) < 0):
                        # print('Warning: generated token id exceeds vocab size', f'generated_tokens_ids: {generated_tokens_ids}')
                        generated_tokens_ids = [max(0, min(x, self.model_config.hf_config.vocab_size - 1)) for x in generated_tokens_ids]
                    _tokenlist = self.tokenizer.convert_ids_to_tokens(generated_tokens_ids)
                    generated_tokens = []
                    for _token in _tokenlist:
                        newstr = self.tokenizer.convert_tokens_to_string([_token,])
                        if (_token.startswith(SPIECE_UNDERLINE)):
                            newstr = " " + newstr
                        generated_tokens.append(newstr)
                else:
                    generated_tokens = [
                        self.tokenizer.decode(gen_token_id, skip_special_tokens=True)
                        for gen_token_id in generated_tokens_ids
                    ]

                finished_batch = self.batches_in_pipeline[0]
                finished_batch.finish_one_iteration(
                    generated_tokens, generated_tokens_ids, end_time
                )
                
                for request, new_token, new_token_id in zip(
                    finished_batch.requests, generated_tokens, generated_tokens_ids
                ):
                    self.engine_on_new_step_output_callback(
                        request.request_id,
                        StepOutput(request, new_token, new_token_id)
                    )
                    if request.policy == Policy.HPLD:
                        self.engine_on_new_lifetime_event_callback(
                            request.request_id,
                            LifetimeEvent(LifetimeEventType.PrefillEnd)
                        )
                    if request.policy == Policy.HPHD:
                        if request.get_output_len() == 1:
                            self.engine_on_new_lifetime_event_callback(
                                request.request_id,
                                LifetimeEvent(LifetimeEventType.PrefillEnd)
                            )
                        elif request.is_finished:
                            self.engine_on_new_lifetime_event_callback(
                                request.request_id,
                                LifetimeEvent(LifetimeEventType.DecodingEnd)
                            )

                # put HPLD requests into the bridge queue if it is not finished
                for request in finished_batch.requests:
                    if not request.is_finished and request.policy == Policy.HPLD:
                        migrating_req = MigratingRequest(
                            request,
                            self.block_manager.get_block_table(request.request_id),
                            self.parallel_config,
                        )
                        self.bridge_queue.put_nowait(migrating_req) # This won't panic because the queue is unbounded

                finished_reqs = self.scheduler.on_finish_requests(finished_batch)

                # free blocks for finished requests
                for req in finished_reqs:
                    self._free_request_resources(req.request_id)

                self.batches_in_pipeline.pop(0)
                self.batches_ret_futures.pop(0)
                
    
    def clear_migrated_blocks_callback(self, migrated_request: MigratingRequest):
        """
        Called when the decoding engine finishes migrating the blocks of the request.
        """
        self._free_request_resources(migrated_request.req.request_id)
        self.scheduler.on_request_migrated(migrated_request)
        
    async def start_event_loop(self):
        async def event_loop1():
            while True:
                await self._step()
                await asyncio.sleep(SLEEP_IN_EACH_EVENT_LOOP)
        
        async def event_loop2():
            while True:
                self.print_engine_status()
                await asyncio.sleep(PRINT_STATUS_INTERVAL)

        await asyncio.gather(event_loop1(), event_loop2())
        
    def print_engine_status(self):
        if self.extra_configs.print_log:
            self.block_manager.print_block_usage()
            self.scheduler.print_status()
        if self.extra_configs.sched_bar:
            self.scheduler.update_pbar()

class DecodingStageLLMEngine(SingleStageLLMEngine):
    def _get_scheduler(self) -> DecodingStageScheduler:
        return get_decoding_stage_scheduler(
            self.sched_config,
            self.parallel_config,
            self.block_manager,
            self._migrate_blocks,
            self.extra_configs
        )
        
    def __init__(
        self,
        bridge_queue: asyncio.Queue[MigratingRequest],
        model_config: ModelConfig,
        parallel_config: ParallelConfig,
        cache_config: CacheConfig,
        sched_config: DecodingStageSchedConfig,
        extra_configs: ExtraConfig,
        deployment,
        clear_migrated_blocks_callbacks: List[Callable[[Request], None]],
        engine_on_new_step_output_callback: Callable[[int, StepOutput], None],
        engine_on_new_lifetime_event_callback: Callable[[int, LifetimeEvent, bool], None],
        prefill_workers: List[List[List[ParaWorker]]],
        device_map: Dict[str, str],
        reset_request_callbacks: List[Callable[[Request], None]],
        engine_on_request_fail_callback: Callable[[Request], None]
    ):
        super().__init__(
            Stage.DECODING,
            model_config,
            parallel_config,
            cache_config,
            sched_config,
            extra_configs,
            deployment,
            engine_on_new_step_output_callback,
            engine_on_new_lifetime_event_callback,
            device_map,
            engine_on_request_fail_callback
        )
        
        self.bridge_queue = bridge_queue
        self.clear_migrated_blocks_callbacks = clear_migrated_blocks_callbacks
        self.reset_request_callbacks = reset_request_callbacks
        
        # All the batchedrequests that are pushed into the pipeline
        # Note: len(batched_in_pipeline) <= pp_size and batches are appended in FIFO
        self.batches_in_pipeline: List[BatchedRequests] = []
        self.batches_ret_futures = []

        self.prefill_workers = prefill_workers
        self.migration_pairs = []

    def add_new_request(self, request: Request):
        self.scheduler.add_new_request(request)
    
    def _free_request_resources(self, request_id: int):
        super()._free_request_resources(request_id)
        # self.request_events.pop(request_id)
        # self.request_outputs.pop(request_id)
        
    def init_migrate_pairs(self):
        # 检查worker所部署分层是否重叠
        def check_overlap(prefill: ParallelConfig, decode: ParallelConfig):
            prefill_dist = prefill.pipeline_distribution[0:prefill.pipeline_parallel_rank+1]
            decode_dist = decode.pipeline_distribution[0:decode.pipeline_parallel_rank+1]
            prefill_range = list(range(sum(prefill_dist[:-1]), sum(prefill_dist)))
            decode_range = list(range(sum(decode_dist[:-1]), sum(decode_dist)))
            overlap = sorted(set(prefill_range) & set(decode_range))
            if overlap:
                prefill_idxes = [i - prefill_range[0] for i in overlap]
                decode_idxes = [i - decode_range[0] for i in overlap]
                return (prefill_idxes[0], prefill_idxes[-1] + 1), (decode_idxes[0], decode_idxes[-1] + 1)
            else:
                return None

        for prefill_workers in self.prefill_workers:
            migration_pair = []
            for stage in prefill_workers:
                prefill_worker = stage[0]
                for stage in self.workers:
                    decode_worker = stage[0]
                    prefill_pc = ray.get(prefill_worker.get_parallel_config.remote())
                    decode_pc = ray.get(decode_worker.get_parallel_config.remote())
                    overlap_res = check_overlap(prefill_pc, decode_pc)
                    if overlap_res:
                        prefill_bound, decode_bound = overlap_res
                        migration_pair.append((prefill_worker, decode_worker, prefill_bound, decode_bound))
            self.migration_pairs.append(migration_pair)
        
        print(f"\033[1;35m migration_pairs: {self.migration_pairs} \033[0m")
        
    @staticmethod
    async def _transfer_chunks(pairs, source, target, chunk, window):
        # Each pair advances independently. A slow stage never holds up the next
        # chunk for the other stages. Lanes own disjoint slices of the block table.
        async def transfer_lane(pair, offset):
            src, dst, src_layers, dst_layers = pair
            for start in range(offset, len(source), chunk * window):
                indices = slice(start, start + chunk)
                payload = src.send_kvcache.remote(source[indices], src_layers)
                ack = dst.receive_kvcache.remote(target[indices], dst_layers, payload)
                del payload
                await ack

        offsets = range(0, min(len(source), chunk * window), chunk)
        await asyncio.gather(*(transfer_lane(pair, offset) for offset in offsets for pair in pairs))

    async def _migrate_blocks(
        self,
        migrating_req: MigratingRequest
    ) -> None:
        """
        Migrate one request from the prefill engine to the decoding engine
        
        This function will be called be the decoding stage scheduler
        
        This function performs the following steps:
        - Allocate blocks on the decoding engine's side
        - Transfer the blocks
        - Clear the blocks on the prefill engine's side
        """
        # Allocate blocks on the decoding engine's side
        
        # Here we temporarily backup the generated tokens and generated token ids
        # since we are going to overwrite them later when allocating blocks
        generated_token_bkup = migrating_req.req.generated_tokens
        generated_token_ids_bkup = migrating_req.req.generated_token_ids
        migrating_req.req.generated_tokens = []
        migrating_req.req.generated_token_ids = []
        self.block_manager.allocate_blocks(migrating_req.req)
        migrating_req.req.generated_tokens = generated_token_bkup
        migrating_req.req.generated_token_ids = generated_token_ids_bkup
        
        target_block_indexes = self.block_manager.get_block_table(migrating_req.req.request_id)
        assert len(target_block_indexes) == len(migrating_req.block_indexes)
        
        # Transfer the blocks
        self.engine_on_new_lifetime_event_callback(
            migrating_req.req.request_id,
            LifetimeEvent(LifetimeEventType.MigrationBegin)
        )

        prefill_idx = migrating_req.prefill_parallel_config.data_parallel_rank

        # 仅支持流水线并行，不支持张量并行
        # 重叠分层间进行KVCache传输
        await self._transfer_chunks(self.migration_pairs[prefill_idx], migrating_req.block_indexes,
                                    target_block_indexes, self.cache_config.kv_migration_chunk_blocks,
                                    self.cache_config.kv_migration_window)

        self.engine_on_new_lifetime_event_callback(
            migrating_req.req.request_id,
            LifetimeEvent(LifetimeEventType.MigrationEnd)
        )
    
        # Clear the blocks on the prefill engine's side
        self.clear_migrated_blocks_callbacks[prefill_idx](migrating_req)
            
    async def _step(self) -> None:
        """
        Run one step of inference on the batch of requests chosen by the scheduler.
        Note: if pipeline parallelism is used, one step only kicks one stage of execution,
        and each request needs #pp steps in total to generate one token.
        """

        # pick next batch from scheduler
        # this may trigger swap_in if some requests have been swapped out to CPU
        # this may also trigger swap_out if GPU blocks are not enough
        batched_requests = self.scheduler.get_next_batch()

        if len(batched_requests):
            # Allocate blocks as needed
            failed_reqs = self.block_manager.allocate_blocks_batched(batched_requests)
            if len(failed_reqs) > 0:
                # 失败请求重新加入等待队列等待处理
                for req in failed_reqs:
                    req.sampling_params.max_tokens = req.sampling_params.max_tokens - len(req.generated_token_ids)
                    req.prompt = req.prompt + ' ' + ' '.join(req.generated_tokens)
                    req.prompt_token_ids += req.generated_token_ids
                    req.generated_tokens = []
                    req.generated_token_ids = []
                    req.is_finished = False
                    req.is_running = False
                    if req.policy == Policy.HPLD and self.stage == Stage.DECODING:
                        assert req.prefill_idx is not None, "req.prefill_idx should not be None"
                        self.reset_request_callbacks[req.prefill_idx](req)
                    else:
                        self.scheduler.add_new_request(req)
                    self.engine_on_request_fail_callback(req)    # 记录失败请求

        if len(batched_requests) == 0:
            self.batches_in_pipeline.append(batched_requests)
            self.batches_ret_futures.append(None)
            await asyncio.sleep(SLEEP_WHEN_DECODING_NO_REQUEST)
        else:
            # Log down the lifetime event
            for request in batched_requests.requests:
                if request.is_prefill_stage():
                    self.engine_on_new_lifetime_event_callback(
                        request.request_id,
                        LifetimeEvent(LifetimeEventType.PrefillBegin)
                    )
                else:
                    self.engine_on_new_lifetime_event_callback(
                        request.request_id,
                        LifetimeEvent(LifetimeEventType.DecodingBegin),
                        True
                    )

            # Check if all requests are on GPU (i.e. not swapped out)
            assert self.block_manager.is_all_requests_on_gpu(
                batched_requests
            ), "Some requests are currently swapped out to CPU"

            # push the batch into pipeline
            self._record_prefill_forward(batched_requests)
            batched_requests.start_one_iteration(time.time())
            self.batches_in_pipeline.append(batched_requests)

            remote_call = self.remote_forward_async(
                batched_requests.get_request_ids(),
                batched_requests.get_input_tokens_batched(),
                batched_requests.get_first_token_indexes(),
                self.block_manager.get_partial_block_table(
                    batched_requests.get_request_ids()
                ),
            )
            # only the leader of the last stage return valid output, i.e., generated tokens ids
            # self.batches_ret_futures.append(remote_calls[(pp_size - 1) * tp_size])
            self.batches_ret_futures.append(remote_call)

        if len(self.batches_in_pipeline) == self.parallel_config.pipeline_parallel_size:
            # if the pipeline is full, block until the earliest batch returns
            # if pipeline parallelism is not used, i.e., pp = 1, this should always be true
            if self.batches_ret_futures[0] is None:
                self.batches_in_pipeline.pop(0)
                self.batches_ret_futures.pop(0)
            else:
                generated_tokens_ids, _ = await self.batches_ret_futures[0]
                
                end_time = time.time()
                # LLaMA: add a space to the front for token begins with SPIECE_UNDERLINE("▁")
                if (self.model_config.hf_config.model_type == "llama"):
                    SPIECE_UNDERLINE = "▁"
                    if generated_tokens_ids != [] and (max(generated_tokens_ids) > self.model_config.hf_config.vocab_size or min(generated_tokens_ids) < 0):
                        # print('Warning: generated token id exceeds vocab size', f'generated_tokens_ids: {generated_tokens_ids}')
                        generated_tokens_ids = [max(0, min(x, self.model_config.hf_config.vocab_size - 1)) for x in generated_tokens_ids]
                    _tokenlist = self.tokenizer.convert_ids_to_tokens(generated_tokens_ids)
                    generated_tokens = []
                    for _token in _tokenlist:
                        newstr = self.tokenizer.convert_tokens_to_string([_token,])
                        if (_token.startswith(SPIECE_UNDERLINE)):
                            newstr = " " + newstr
                        generated_tokens.append(newstr)
                else:
                    generated_tokens = [
                        self.tokenizer.decode(gen_token_id, skip_special_tokens=True)
                        for gen_token_id in generated_tokens_ids
                    ]

                finished_batch = self.batches_in_pipeline[0]
                finished_batch.finish_one_iteration(
                    generated_tokens, generated_tokens_ids, end_time
                )

                for request, new_token, new_token_id in zip(
                    finished_batch.requests, generated_tokens, generated_tokens_ids
                ):
                    self.engine_on_new_step_output_callback(
                        request.request_id,
                        StepOutput(request, new_token, new_token_id)
                    )
                    if request.policy == Policy.LPLD:
                        if request.get_output_len() == 1:
                            self.engine_on_new_lifetime_event_callback(
                                request.request_id,
                                LifetimeEvent(LifetimeEventType.PrefillEnd)
                            )
                        elif request.is_finished:
                            self.engine_on_new_lifetime_event_callback(
                                request.request_id,
                                LifetimeEvent(LifetimeEventType.DecodingEnd)
                            )
                    if request.policy == Policy.HPLD and request.is_finished:
                        self.engine_on_new_lifetime_event_callback(
                            request.request_id,
                            LifetimeEvent(LifetimeEventType.DecodingEnd)
                        )
                
                finished_reqs = self.scheduler.pop_finished_requests()

                # free blocks for finished requests
                if finished_reqs:
                    self.block_manager.free_blocks_batched(finished_reqs)
                    self._remote_call_all_workers_async(
                        "clear_request_resource_batched", finished_reqs
                    )

                # pop the finished batch
                self.batches_in_pipeline.pop(0)
                self.batches_ret_futures.pop(0)

    async def _migration_loop(self, ready):
        # One request owns the transfer window. post_process admits it to the
        # decode queue only after all destinations have acknowledged their writes.
        while True:
            await ready.wait()
            ready.clear()
            await self.scheduler.post_process()

    async def start_event_loop(self):
        migration_ready = asyncio.Event()

        async def event_loop1():
            # Event loop 1. Add migrating request to the scheduler
            while True:
                migrating_req = await self.bridge_queue.get()
                await self.scheduler.add_request(migrating_req)
                self.bridge_queue.task_done()
                migration_ready.set()
        
        async def event_loop2():
            # Event loop 2. Run step()
            while True:
                await self._step()
                if self.scheduler.unaccepted_queue:
                    migration_ready.set()
                await asyncio.sleep(SLEEP_IN_EACH_EVENT_LOOP)
        
        async def event_loop3():
            # Event loop 3. Print engine status
            while True:
                self.print_engine_status()
                await asyncio.sleep(PRINT_STATUS_INTERVAL)
                
        await asyncio.gather(event_loop1(), event_loop2(), event_loop3(),
                             self._migration_loop(migration_ready))
    
    def print_engine_status(self):
        if self.extra_configs.print_log:
            self.block_manager.print_block_usage()
            self.scheduler.print_status()
        if self.extra_configs.sched_bar:
            self.scheduler.update_pbar()
