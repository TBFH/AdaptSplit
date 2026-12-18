import time
import copy
from typing import List, Optional, Tuple, Dict, Any, AsyncGenerator
import asyncio
import math
import argparse
from pathlib import Path
import requests
import ray
from ray.util.placement_group import PlacementGroup
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

from adaptsplit.config import (
    ModelConfig, 
    DisaggParallelConfig, 
    ParallelConfig, 
    CacheConfig, 
    PrefillStageSchedConfig,
    DecodingStageSchedConfig,
    ExtraConfig
)
from adaptsplit.logger import init_logger
from adaptsplit.request import (
    SamplingParams,
    Request,
    create_request,
)
from adaptsplit.tokenizer import get_tokenizer
from adaptsplit.utils import Counter, Policy
from adaptsplit.worker import converted_weights, kv_budget, release_weight_pages
from adaptsplit.single_stage_engine import (
    StepOutput,
    PrefillStageLLMEngine,
    DecodingStageLLMEngine
)
from adaptsplit.lifetime import LifetimeEvent, LifetimeEventType
from adaptsplit.global_scheduler import GlobalScheduler, load_scheduler_agent
from adaptsplit.baselines import UnroutablePrompt


logger = init_logger(__name__)

# 配置相关环境变量，防止通信问题导致的程序卡死
import os
# os.environ['NCCL_P2P_DISABLE'] = '1'
# os.environ['NCCL_IB_DISABLE'] = '1'
# os.environ['NCCL_SOCKET_IFNAME'] = 'eno4'
# os.environ['CUDA_VISIBLE_DEVICES'] = '1'


@ray.remote(num_gpus=1)
def resource_inspect(reclaim_model=None):
    if reclaim_model:
        release_weight_pages(converted_weights(reclaim_model), "before partition search")
    # GPU Overall Inspect
    import pycuda.driver as cuda
    cuda.init()
    device = cuda.Device(0)
    device_name = device.name()
    context = device.make_context()
    total_memory = device.total_memory() / (1024 ** 2)
    free_memory = cuda.mem_get_info()[0] / (1024 ** 2)
    used_memory = total_memory - free_memory
    context.pop()
    return {
        "GPU_Name": device_name,
        "Total_VRAM": total_memory,
        "Used_VRAM": used_memory,
        "Free_VRAM": free_memory,
    }


class LLMEngine:
    """
    LLMEngine: An LLMEngine launches the model executor workers and maintains runtime information.

    ## Overview

    This class, LLMEngine, receives requests from upper wrapper class and provides
    interface LLMEngine.generate() that yields the generated tokens for each request.

    It supports the feature of "disaggregate", which basically means to run 
    the prefill stage and the decoding stage on different GPUs to avoid interference.

    ## Implementation

    First let's inspect the automaton of one request:

            After
            prefill
            stage        |-------------|
    Waiting --------> Decoding <-------| After one decoding stage
                         |
                         |
                         V
                      Finished

    This class is implemented based on queues and event loops. There are three
    queues, two for scheduling and one for communication between event loops:
      - The waiting queue, maintained inside the PrefillStageScheduler, which
        contains all the requests that are waiting for processing.
      - The decoding queue, maintained inside the DecodingStageScheduler, which
        contains all the requests that need further decoding.
      - The "bridge" queue, which contains all the requests that have just finished
        the prefill stage but have not been accepted by the decoding stage.
        (Producer: prefill stage event loop, Consumer: decoding stage event loop)
      
    Two event loops are executed concurrently and endlessly:
      - Prefill stage event loop. This event loop fetches requests from the waiting
        queue, forwards them to the prefill stage, and then puts them into the
        "bridge" queue.
      - Decoding stage event loop. This event loop accepts requests from the
        "bridge" queue (put them into the decoding queue), and then fetches requests
        from the decoding queue, forwards them to the decoding stage, and then
        informs the caller of the generated tokens.

    Note: Users may not use LLMEngine directly, but use more user-friendly wrapper classes
    OfflineLLM and AsyncLLM instead.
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
        global_schedule_policy: str = 'default'
    ):
        # pipeline_distribution definition
        if len(disagg_parallel_config.prefill.pipeline_distribution) == 0:
            pp_size = disagg_parallel_config.prefill.pipeline_parallel_size
            disagg_parallel_config.prefill.pipeline_distribution = [model_config.get_num_layers() // pp_size] * pp_size
        layers = disagg_parallel_config.decoding.pipeline_distribution
        model_name = Path(model_config.model).name
        if not layers:
            from partitioning.uneven_partition import predictor_paths, search_optimal_partition

            if decoding_devices is not None:
                predictor_paths(model_name, decoding_devices)
        # The two partitioning benchmarks intentionally load only part of the model.
        if layers and not (extra_configs.pb_profile or extra_configs.prebenchmark):
            if any(type(n) is not int or n < 1 for n in layers) or sum(layers) != model_config.get_num_layers():
                raise ValueError(
                    f"Decoding layers {layers} must be positive integers adding up to "
                    f"{model_config.get_num_layers()} for {model_config.model}. "
                    "Use [] to search for a partition automatically."
                )

        # Check local training outputs before connecting to Ray or reserving GPUs.
        agent = None
        if global_schedule_policy == "default":
            agent = load_scheduler_agent(model_name, extra_configs.agent_outputs_dir)

        self.model_config = model_config
        self.cache_config = cache_config
        self.prefill_sched_config = prefill_sched_config
        self.decoding_sched_config = decoding_sched_config
        if global_schedule_policy in ("splitwise", "dopd") and not extra_configs.baseline_config:
            # Direct smoke runs use short prompts. Formal experiments pass calibrated settings.
            extra_configs = copy.copy(extra_configs)
            if global_schedule_policy == "splitwise":
                extra_configs.baseline_config = dict(prefill_threshold=512, decode_threshold=256,
                                                     mean_output_tokens=16)
            else:
                extra_configs.baseline_config = dict(ultra_short=8, initial_budget=32,
                                                     window_s=30, max_wait_ms=25)
        self.extra_configs = extra_configs

        self.request_counter = Counter()
        self.tokenizer = get_tokenizer(
            model_config.tokenizer,
            tokenizer_mode=model_config.tokenizer_mode,
            trust_remote_code=model_config.trust_remote_code,
        )
        
        self.bridge_queue = asyncio.Queue()

        if not ray.is_initialized():
            ray.init(
                # include_dashboard=False
                address="ray://219.222.20.79:30807"
            )
        
        if prefill_devices != None:
            assert (
                len(prefill_devices) == disagg_parallel_config.prefill.data_parallel_size
            ), "num of available prefill devices does not fit data_parallel_size"
        if decoding_devices != None:
            assert (
                len(decoding_devices) == disagg_parallel_config.decoding.pipeline_parallel_size
            ), "num of available decoding devices does not fits pipeline_parallel_size"

        self.prefill_devices = prefill_devices
        self.decoding_devices = decoding_devices

        self.device_map = {}
        self._device_nodeid_mapping()

        self.node_resources = {}
        if prefill_devices is None or decoding_devices is None or not layers:
            self._init_inspect()

        self.disagg_parallel_config = disagg_parallel_config
        prefill_deployment, decoding_deployment = self._init_deployments()
        self.prefill_devices = [self.device_map[node] for node in prefill_deployment]
        self.decoding_devices = [self.device_map[node] for node in decoding_deployment]

        self.search_time = -1.0
        if not layers:
            search_start = time.time()
            disagg_parallel_config.decoding.pipeline_distribution = search_optimal_partition(
                model=model_name,
                devices=self.decoding_devices,
                nlayer_range=self._cal_nlayer_range(),
                total_nlayer=self.model_config.get_num_layers(),
                max_batch_size_callback=self._max_batch_size_callback
            )
            self.search_time = time.time() - search_start

        print(f"\033[1;34m prefill_deployment: {prefill_deployment} \t\t decoding_deployment: {decoding_deployment} \033[0m")
        
        logger.info("Initializing prefill stage LLM engine")
        self.prefill_engines: List[PrefillStageLLMEngine] = []
        for i in range(disagg_parallel_config.prefill.data_parallel_size):
            parallel_config = copy.deepcopy(disagg_parallel_config.prefill)
            parallel_config.data_parallel_rank = i
            self.prefill_engines.append(
                PrefillStageLLMEngine(
                    self.bridge_queue,
                    model_config,
                    parallel_config,
                    cache_config,
                    prefill_sched_config,
                    extra_configs,
                    [prefill_deployment[i]],
                    self._on_new_step_output_callback,
                    self._on_new_lifetime_event_callback,
                    self.device_map,
                    self._on_request_fail_callback
                )
            )
        
        logger.info("Initializing decoding stage LLM engine")
        self.decoding_engine = DecodingStageLLMEngine(
            self.bridge_queue,
            model_config,
            disagg_parallel_config.decoding,
            cache_config,
            decoding_sched_config,
            extra_configs,
            decoding_deployment,
            [engine.clear_migrated_blocks_callback for engine in self.prefill_engines],
            self._on_new_step_output_callback,
            self._on_new_lifetime_event_callback,
            [engine.workers for engine in self.prefill_engines],
            self.device_map,
            [engine.add_request for engine in self.prefill_engines],
            self._on_request_fail_callback
        )
        
        # request_id -> list of StepOutput
        # Created when calling self.generate()
        # Cleared when the request is finished
        self.request_outputs: Dict[int, asyncio.Queue[StepOutput]] = {}
        
        # request_id -> list of LifetimeEvent
        # Created when calling self.generate()
        # Cleared by the caller of self.generate() (i.e. the engine does not clear that)
        # TODO: clear this automatically to avoid memory leak
        self.request_lifetime_events: Dict[int, List[LifetimeEvent]] = {}

        self.failed_requests: List[int] = []

        # Initialize global scheduler
        self.global_scheduler = GlobalScheduler(
            model=model_name,
            prefill_engines=self.prefill_engines,
            decoding_engine=self.decoding_engine,
            global_schedule_policy=global_schedule_policy,
            profile_func_callback=self.profile_all,
            settings=extra_configs.baseline_config,
            agent=agent,
            reject_callback=lambda rid, exc: self.request_outputs[rid].put_nowait(exc)
        )
        
        self.engine_initialized = False

    def _partition_blocks(self, device: str, layers: int) -> int:
        # Use the same reserve as the worker. Before loading, only the model
        # estimate is available. Embeddings are counted once per stage.
        node = next(node for node, name in self.device_map.items() if name == device)
        free = int(self.node_resources[node]["Free_VRAM"] * 2**20)
        pc = ParallelConfig(pipeline_distribution=[layers],
                            tensor_parallel_size=self.disagg_parallel_config.decoding.tensor_parallel_size)
        model_bytes = self.model_config.get_model_size_in_bytes(pc)
        block_bytes = (2 * layers * self.model_config.get_num_heads(pc)
                       * self.model_config.get_head_size() * self.cache_config.block_size
                       * self.model_config.get_dtype_size())
        blocks, _ = kv_budget(free, free, model_bytes, self.cache_config.gpu_memory_utilization, block_bytes)
        return blocks

    def _cal_nlayer_range(self) -> List[Tuple[int, int]]:
        ranges = []
        # A candidate must fit a full request and one typical request per stage.
        required = max(self.cache_config.max_num_blocks_per_req,
                       math.ceil(256 / self.cache_config.block_size) * len(self.decoding_devices))
        for device in self.decoding_devices:
            limit = 0
            for layers in range(1, self.model_config.get_num_layers() + 1):
                if self._partition_blocks(device, layers) < required:
                    break
                limit = layers
            if not limit:
                raise RuntimeError(f"{device} cannot fit one layer with {required} KV blocks")
            ranges.append((1, limit))
        return ranges

    def _max_batch_size_callback(self, partition_scheme: List[int], assumed_req_len: int = 256) -> int:
        blocks = min(self._partition_blocks(device, layers)
                     for device, layers in zip(self.decoding_devices, partition_scheme))
        per_request = math.ceil(assumed_req_len / self.cache_config.block_size)
        return blocks // per_request // len(self.decoding_devices)

    def _init_inspect(self):
        requested = None
        if self.prefill_devices is not None and self.decoding_devices is not None:
            requested = set(self.prefill_devices + self.decoding_devices)
        futures = []
        for node_id, device in self.device_map.items():
            if requested is not None and device not in requested:
                continue
            # Automatic partition search runs before the model workers exist.
            reclaim = (requested is not None and device.startswith("jetson-")
                       and self.cache_config.release_weight_pages and not self.model_config.use_dummy_weights)
            future = resource_inspect.options(
                scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=node_id, soft=False)
            ).remote(self.model_config.model if reclaim else None)
            futures.append((node_id, future))
        for node_id, future in futures:
            self.node_resources[node_id] = ray.get(future)

    def _device_nodeid_mapping(self):
        for node in ray.nodes():
            if not node['Alive']:
                continue
            resources = node['Resources']
            if resources.get('GPU', 0) >= 1:
                for key in resources:
                    if key.startswith('device:'):
                        self.device_map[node['NodeID']] = key.split(':', 1)[1]
                        break

    def _init_deployments(self):
        by_name = {name: node_id for node_id, name in self.device_map.items()}
        explicit = (self.prefill_devices or []) + (self.decoding_devices or [])
        if len(set(explicit)) != len(explicit):
            raise ValueError(f"Each GPU device can be assigned only once: {explicit}")
        missing = set(explicit) - by_name.keys()
        if missing:
            raise ValueError(f"GPU devices missing from the Ray cluster: {sorted(missing)}")
        available = [node for node, res in self.node_resources.items()
                     if res['Free_VRAM'] > 4096 and self.device_map[node] not in explicit]

        def select(devices, count):
            if devices is not None:
                return [by_name[name] for name in devices]
            if len(available) < count:
                raise RuntimeError(f"Need {count} more GPU nodes, found {len(available)}")
            nodes = available[:count]
            del available[:count]
            return nodes

        prefill_size = self.disagg_parallel_config.prefill.data_parallel_size
        decoding_size = self.disagg_parallel_config.decoding.world_size
        return select(self.prefill_devices, prefill_size), select(self.decoding_devices, decoding_size)
    
    def _on_new_step_output_callback(self, request_id: int, step_output: StepOutput):
        """
        Called by self.prefill_engine or self.decoding_engine when a new output token
        is generated
        """
        if self.global_scheduler.splitwise is not None:
            self.global_scheduler.splitwise.output(step_output.request)
        self.request_outputs[request_id].put_nowait(step_output)
        
    def _on_new_lifetime_event_callback(self, request_id: int, event: LifetimeEvent, dont_add_if_dup: bool = False):
        """
        Called by self.prefill_engine or self.decoding_engine when a new lifetime event
        is generated
        """
        def dup_check(event: LifetimeEvent) -> bool:
            for e in self.request_lifetime_events[request_id]:
                if e.event_type == event.event_type:
                    return True
            return False
        
        # if dont_add_if_dup == True and self.request_lifetime_events[request_id][-1].event_type == event.event_type, don't add it
        if dont_add_if_dup and len(self.request_lifetime_events[request_id]) > 0 and dup_check(event):
            return
        self.request_lifetime_events[request_id].append(event)
        if event.event_type == LifetimeEventType.PrefillBegin and self.global_scheduler.splitwise:
            self.global_scheduler.splitwise.start_prefill(request_id)

    def _on_request_fail_callback(self, request: Request):
        if self.global_scheduler.splitwise is not None:
            self.global_scheduler.splitwise.retry(request)
        self.failed_requests.append(request.request_id)
        print(f"Num failed requests: {len(set(self.failed_requests))}, request.policy: {request.policy}")
        
    async def initialize(self):
        prefill_init_tasks = []
        for engine in self.prefill_engines:
            prefill_init_tasks.append(asyncio.create_task(engine.initialize()))
        await asyncio.gather(
            *prefill_init_tasks,
            self.decoding_engine.initialize()
        )
        self.decoding_engine.init_migrate_pairs()
        self.engine_initialized = True
        
    def _remote_call_all_workers(
        self, 
        func_name: str, 
        *args
    ):
        """
        call func_name on all workers, blocked until all workers finish, and return all the results
        """
        handlers = self._remote_call_all_workers_async(func_name, *args)
        return ray.get(handlers)

    def _remote_call_all_workers_async(
        self, 
        func_name: str,
        *args
    ):
        """
        call func_name asynchronously on all workers (prefill/decoding/both), return the futures immediately
        """
        handlers = []
        for engine in self.prefill_engines:
            handlers += engine._remote_call_all_workers_async(func_name, *args)
        handlers += self.decoding_engine._remote_call_all_workers_async(func_name, *args)
        return handlers

    async def _start_my_event_loop(self):
        pass
    
    async def start_all_event_loops(self):
        """
        start_all_event_loops: Start prefill_engine's, decoding_engine's, and
        mine (LLMEngine's) event loops
        """
        logger.info("Starting LLMEngine's event loops")
        assert self.engine_initialized, "Engine not initialized. Please call engine.initialize() before starting event loops."
        prefill_tasks = []
        for engine in self.prefill_engines:
            prefill_tasks.append(asyncio.create_task(engine.start_event_loop()))
        await asyncio.gather(
            *prefill_tasks,
            self.decoding_engine.start_event_loop(),
            self.global_scheduler.start_event_loop()
            # self._start_my_event_loop()
        )
        
    async def generate(
        self,
        prompt: Optional[str],
        prompt_token_ids: Optional[List[str]],
        sampling_params: SamplingParams,
        arrival_time: Optional[float] = None,
        request_id: Optional[int] = None,
    ) -> AsyncGenerator[StepOutput, None]:
        """
        generate - Generate outputs for one request
        
        This function is intended to be used as an async generator, i.e., it can be
        used in a for loop. For example, `async for output in engine.generate(...)`
        """
        assert self.engine_initialized, "Engine not initialized. Please call engine.initialize() before generating."
        sampling_params.verify_routing(self.global_scheduler.global_schedule_policy)
        req = create_request(
            prompt,
            prompt_token_ids,
            sampling_params,
            self.request_counter,
            self.tokenizer,
            arrival_time,
            request_id,
            Policy(sampling_params.policy) if sampling_params.policy else None
        )
        self.request_outputs[req.request_id] = asyncio.Queue()
        self.request_lifetime_events[req.request_id] = []
        
        self._on_new_lifetime_event_callback(req.request_id, LifetimeEvent(LifetimeEventType.Issued))
        self.global_scheduler.add_request(req)
        
        while True:
            try:
                step_output = await self.request_outputs[req.request_id].get()
            except asyncio.CancelledError:
                # The engine returns
                # Exception should be handled by the engine, not me
                return
            except GeneratorExit:
                return
            if isinstance(step_output, UnroutablePrompt):
                del self.request_outputs[req.request_id]
                del self.request_lifetime_events[req.request_id]
                raise step_output
            yield step_output
            if step_output.is_finished:
                break
                
        del self.request_outputs[req.request_id]

    def abort_request(self, request_id: int):
        for engine in self.prefill_engines:
            engine.abort_request(request_id)
        self.decoding_engine.abort_request(request_id)

    def collect_prebenchmark_profiles(self) -> List[List[str]]:
        return self.decoding_engine.prebenchmark_profiles

    def collect_exec_times(self) -> List[List[float]]:
        # for engine in self.prefill_engines:
        #     engine.collect_exec_times()
        return self.decoding_engine.collect_exec_times()

    def collect_records(self):
        # Collecting pp_gantte data
        try:
            response = requests.post(f"{self.extra_configs.pptimer_url}/collect", timeout=3)
            if response.status_code == 200:
                records = response.json()
            else:
                print(f"Collect PP_Gantte Failed, State Code: {response.status_code}")
                return None
        except requests.exceptions.RequestException as e:
            print(f"Collect PP_Gantte Failed: {e}")
            return None
        # Post-processing pp_gantte data
        all_records = []
        for stage_record in records:
            counter = {}
            for record in stage_record:
                rid = record["req_id"]
                if rid not in counter:
                    counter[rid] = 1
                else:
                    counter[rid] += 1
                record["desc"] = counter[rid]
                all_records.append(record)
        # Save pp_gantte data as csv
        import csv
        import os
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        directory = self.extra_configs.records_dir
        filename = os.path.join(directory, f"pp-records_{timestamp}.csv")
        if directory and not os.path.exists(directory):
            os.makedirs(directory, exist_ok=True)
        fieldnames = list(all_records[0].keys())
        with open(filename, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_records)
        print(f"PP_Gantte saved to {filename}")

    async def warmup(self):
        async def warmup_task(policy: Policy):
            req = create_request(
                None,
                [20] * 8,
                SamplingParams(max_tokens=8, ignore_eos=True),
                self.request_counter,
                self.tokenizer,
                None,
                None,
                policy
            )
            self.request_outputs[req.request_id] = asyncio.Queue()
            self.request_lifetime_events[req.request_id] = []
            self.global_scheduler.add_request(req)
            while True:
                try:
                    step_output = await self.request_outputs[req.request_id].get()
                except asyncio.CancelledError:
                    return
                except GeneratorExit:
                    return
                if step_output.is_finished:
                    break
            del self.request_outputs[req.request_id]
            del self.request_lifetime_events[req.request_id]

        assert self.engine_initialized, "Engine not initialized. Please call engine.initialize() before generating."
        request_tasks = []
        for _ in range(len(self.prefill_engines)):
            request_tasks.append(asyncio.create_task(warmup_task(Policy.HPHD)))
            request_tasks.append(asyncio.create_task(warmup_task(Policy.HPLD)))
        for _ in range(self.decoding_sched_config.max_batch_size * len(self.prefill_devices)):
            request_tasks.append(asyncio.create_task(warmup_task(Policy.LPLD)))
        await asyncio.gather(*request_tasks)
        self.request_counter.reset()
        self.decoding_engine.scheduler.reset_batchsize_counter()
        if self.extra_configs.prebenchmark:
            for engine in self.prefill_engines:
                engine.collect_exec_times()
            self.decoding_engine.collect_exec_times()
        if self.extra_configs.enable_records:
            try:
                requests.post(f"{self.extra_configs.pptimer_url}/collect", timeout=3)
            except requests.exceptions.RequestException as e:
                print(f"Collect PP_Gantte Failed: {e}")
        print("Done Warming Up Engine.")
        await asyncio.sleep(1)

    def reset_all(self):
        # decoding scheduler batchsize counter
        self.decoding_engine.scheduler.reset_batchsize_counter()
        # Start independent benchmark replays from the same routing state.
        self.global_scheduler.reset()
        self.request_counter.reset()
    
    def profile_all(self) -> Dict[str, Any]:
        h_queue_len = 0
        migration_len = 0
        h_kv_cache_util = 0
        h_inflight = 0
        for engine in self.prefill_engines:
            h_queue_len += engine.scheduler.get_num_waiting_requests()
            migration_len += engine.scheduler.get_num_unaccepted_requests()
            h_kv_cache_util += engine.block_manager.get_block_usage()
            h_inflight += engine.scheduler.get_processing_num_requests()
        l_queue_len = self.decoding_engine.scheduler.get_waiting_num_requests()
        h_kv_cache_util = h_kv_cache_util / len(self.prefill_engines)
        l_kv_cache_util = self.decoding_engine.block_manager.get_block_usage()
        h_inflight = h_inflight / len(self.prefill_engines)
        l_inflight = self.decoding_engine.scheduler.get_processing_num_requests()
        return {
            "h_queue_len": h_queue_len,
            "l_queue_len": l_queue_len,
            "migration_len": migration_len,
            "h_kv_cache_util": h_kv_cache_util,
            "l_kv_cache_util": l_kv_cache_util,
            "h_inflight": h_inflight,
            "l_inflight": l_inflight,
        }

    def summary_all(self, start: float, end: float) -> Dict[str, Any]:
        from partitioning.utils import profile_powers

        return profile_powers(
            devices=self.prefill_devices + self.decoding_devices,
            start=start,
            end=end,
            step=1
        )
        
def add_engine_cli_args(parser: argparse.ArgumentParser):
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--tokenizer", type=str, default=None)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--use-dummy-weights", action="store_true")
    
    parser.add_argument("--prefill-pipeline-parallel-size", type=int, default=1)
    parser.add_argument("--prefill-tensor-parallel-size", type=int, default=1)
    parser.add_argument("--decoding-pipeline-parallel-size", type=int, default=4)
    parser.add_argument("--decoding-tensor-parallel-size", type=int, default=1)
    
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--max-num-blocks-per-req", type=int, default=256)
    parser.add_argument("--kv-migration-chunk-blocks", type=int, default=32,
                        help="Maximum KV blocks per Ray transfer (default 32)")
    parser.add_argument("--kv-migration-window", type=int, default=2,
                        help="Maximum concurrent chunks per source/destination pair (default 2)")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument("--swap-space", type=int, default=1)
    
    parser.add_argument("--prefill-sched-policy", type=str, default="fcfs")
    parser.add_argument("--prefill-max-batch-size", type=int, default=32)
    parser.add_argument("--prefill-max-tokens-per-batch", type=int, default=16384)
    
    parser.add_argument("--decoding-sched-policy", type=str, default="fcfs")
    parser.add_argument("--decoding-max-batch-size", type=int, default=32)
    parser.add_argument("--decoding-max-tokens-per-batch", type=int, default=16384)
    
    parser.add_argument("--simulator-mode", action="store_true")
    parser.add_argument("--profiler-data-path", type=str, default=None)
    parser.add_argument("--gpu-mem-size-gb", type=float, default=None)

    parser.add_argument("--prefill-data-parallel-size", type=int, default=2)
    parser.add_argument(
        '--prefill-devices',
        type=str,
        default="['pc-3090', 'pc-4090']"
    )
    parser.add_argument(
        '--decoding-devices',
        type=str,
        default="['jetson-64g-4', 'jetson-16g-2', 'jetson-16g-8', 'jetson-8g-1']"
    )
    parser.add_argument('--decoding-pipeline-distribution', type=str, default="[]",
                        help="按解码设备顺序指定各自的层数。省略或填 [] 时，使用训练好的预测器自动分层。")
    parser.add_argument('--waiting-block-prop-threshold', type=float, default=0.5)
    parser.add_argument("--global-schedule-policy",
                        choices=["default", "random", "hphd", "hpld", "lpld", "splitwise", "dopd"],
                        default="default", help="只有 default 需要加载训练好的 PPO 调度器。")
    parser.add_argument("--baseline-config", help="JSON settings for the selected baseline")
    parser.add_argument("--agent-outputs-dir", help="Deployable PPO checkpoint directory")

    parser.add_argument("--print-log", action="store_true", default=False)
    parser.add_argument("--sched-bar", action="store_true", default=False)
    parser.add_argument("--req-pbar", action="store_true", default=False)
    parser.add_argument("--enable-records", action="store_true", default=False)
    parser.add_argument("--records-dir", type=str, default=None)
    parser.add_argument("--pptimer-url", type=str, default=None)
    parser.add_argument("--prebenchmark", action="store_true", default=False)
    parser.add_argument("--auto-batchsize", action="store_true", default=False)
