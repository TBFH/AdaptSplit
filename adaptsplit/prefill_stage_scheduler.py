from abc import ABC, abstractmethod
import copy
import time
from typing import List, Callable, Tuple
from tqdm import tqdm

from adaptsplit.config import PrefillStageSchedConfig, ParallelConfig, ExtraConfig
from adaptsplit.logger import init_logger
from adaptsplit.request import Request, BatchedRequests, MigratingRequest
from adaptsplit.block_manager import BlockManager
from adaptsplit.utils import Policy

logger = init_logger(__name__)


class PrefillStageScheduler(ABC):
    """
    PrefillStageScheduler: The abstract class for a prefill scheduler.
    
    It should maintain all the requests in the current systems, and support two basic ops:
        - add_request: Add a newly arrived request into the waiting queue
        - get_next_batch: Get the next batch for the prefill stage
    
    This scheduler is much simpler than DecodingStageScheduler since one request
    will only be processed by one prefill stage.      
    """

    @abstractmethod
    def add_request(self, request: Request) -> None:
        """
        Add a request to the scheduler.
        """
        raise NotImplementedError()

    @abstractmethod
    def abort_request(self, request_id: int) -> None:
        """
        Cancel a request from the scheduler.
        """
        raise NotImplementedError()

    @abstractmethod
    def get_next_batch(self) -> BatchedRequests:
        """
        Get a batch of requests for the execution of next iteration
        """
        raise NotImplementedError()

    @abstractmethod
    def get_num_waiting_requests(self) -> int:
        """
        Get the number of requests that are waiting for processing.
        """
        raise NotImplementedError()
    
    @abstractmethod
    def get_num_unaccepted_requests(self) -> int:
        """
        Get the number of requests that are waiting to be accepted by Decoding Engine.
        """
        raise NotImplementedError()

    @abstractmethod
    def print_status(self) -> None:
        """
        Print the status of the scheduler.
        """
        raise NotImplementedError()
    
    @abstractmethod
    def update_pbar(self) -> None:
        """
        Show the progress bar of the scheduler.
        """
        raise NotImplementedError()
    
    def on_finish_requests(self, batch: BatchedRequests) -> List[Request]:
        """
        Callback function when a batch of requests finish the prefill stage.
        """
        pass
    
    def on_request_migrated(self, migrated_request: MigratingRequest) -> None:
        """
        Callback function when a request is migrated to the decoding stage
        """
        pass
    
    def post_process(self) -> None:
        """
        Post process after each iteration. PrefillEventLoop will call this
        function after each iteration.
        """
        pass


class PrefillStageFCFSScheduler(PrefillStageScheduler):
    """
    A first-come-first-serve scheduler.
    """

    def __init__(
        self,
        sched_config: PrefillStageSchedConfig, 
        parallel_config: ParallelConfig,
        block_manager: BlockManager,
        extra_configs: ExtraConfig
    ):
        assert (
            sched_config.policy == "fcfs"
        ), f"can not initialize a FCFS scheduler with policy {sched_config.policy}"
        self.sched_config = sched_config
        # If the current batch is full, the requests will be put into the waiting queue.
        self.waiting_queue: List[Request] = []
        self.dopd_short_dispatched = False
        self.parallel_config = copy.deepcopy(parallel_config)
        self.extra_configs = copy.deepcopy(extra_configs)
        self.block_manager = block_manager
        # Requests that finished the prefill stage but are not accepted by the decoding stage.
        self.unaccepted_queue: List[Request] = []

        self.cur_index = -1
        self.batch_queues = [
            BatchedRequests() for i in range(parallel_config.pipeline_parallel_size)
        ]

        # The number of on-the-fly (i.e. processing) request blocks
        # Adds when calling get_next_batch()
        # Subtracts when calling on_finish_requests()
        # self.num_on_fly_request_block = 0

        if extra_configs.sched_bar:
            self.pbar_dict = []
            self.waiting_q_bar = None
            self.unaccepted_q_bar = None
            self.init_pbars()

    def init_pbars(self):
        position_ref = self.parallel_config.data_parallel_rank * 3
        # Waiting Queue
        self.waiting_q_bar = tqdm(
            total=999,
            desc=f'[Prefill-{self.parallel_config.data_parallel_rank}] Waiting_Queue',
            bar_format='{l_bar}{bar}| num_requests: {n_fmt}',
            position=position_ref,
            leave=True,
            ncols=100
        )
        # 初始化进度条：固定格式，默认颜色
        self.pbar = tqdm(
            total=self.sched_config.max_batch_size,
            desc=f'[Prefill-{self.parallel_config.data_parallel_rank}] Batch_Queue',     # 进度条左侧显示对象名称
            bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt}',
            position=position_ref+1,   # 固定位置，避免刷屏
            leave=True,         # 运行结束后保留进度条
            ncols=100
        )
        # Unaccepted Queue
        self.unaccepted_q_bar = tqdm(
            total=999,
            desc=f'[Prefill-{self.parallel_config.data_parallel_rank}] Unaccepted_Queue', 
            bar_format='{l_bar}{bar}| num_requests: {n_fmt}',
            position=position_ref+2,
            leave=True,
            ncols=100
        )

    def update_pbar(self):
        COLOR_CODES = {
            'green': '\033[92m',
            'reset': '\033[0m',
        }
        # 更新队列信息
        self.waiting_q_bar.n = len(self.waiting_queue)
        self.waiting_q_bar.refresh()
        self.unaccepted_q_bar.n = len(self.unaccepted_queue)
        self.unaccepted_q_bar.refresh()
        # 更新各批次占用率
        batch = self.batch_queues[0]
        tokens_to_cal = batch.get_num_input_tokens()
        self.pbar.n = len(batch)
        bar_format = f'{COLOR_CODES["reset"]}{{l_bar}}{COLOR_CODES["green"]}{{bar}}{COLOR_CODES["reset"]}| {{n_fmt}}/{{total_fmt}} [num_tokens: {tokens_to_cal}]'
        self.pbar.bar_format = bar_format
        self.pbar.refresh()

    def add_request(self, request: Request) -> None:
        """
        Add a request to the scheduler.
        """
        if "dopd" in request.routing:
            request.routing["prefill_enqueued"] = time.time()
        self.waiting_queue.append(request)

    def abort_request(self, request_id: int) -> None:
        """
        Cancel a request from the scheduler.
        """
        for i, request in enumerate(self.waiting_queue):
            if request.request_id == request_id:
                del self.waiting_queue[i]
                return

    def _get_block_needed(self, length: int):
        block_size = self.block_manager.cache_config.block_size
        return (length + block_size - 1) // block_size
    
    def _get_last_stage_batch(self) -> BatchedRequests:
        last_stage_index = (
            self.cur_index + 1
        ) % self.parallel_config.pipeline_parallel_size
        return self.batch_queues[last_stage_index]
            
    def get_next_batch(self) -> BatchedRequests:
        """
        Get the next batch for the prefill stage in a FCFS-like manner, and pop them
        """
        self.cur_index = (
            self.cur_index + 1
        ) % self.parallel_config.pipeline_parallel_size

        def _check_add_to_cur_batch(request: Request) -> bool:
            """
            Check whether the request can be added to the current batch.
            """
            return (
                # Limit 1. batch size
                len(self.batch_queues[self.cur_index]) < self.sched_config.max_batch_size
            ) and (
                # Limit 2. tokens per batch
                self.batch_queues[self.cur_index].get_num_input_tokens()
                + request.get_num_input_tokens()
                <= self.sched_config.max_tokens_per_batch
            ) and (
                # Limit 3. GPU blocks
                sum([
                    sum([
                        self._get_block_needed(req.get_input_len() + req.get_output_len())
                        for req in self.batch_queues[index].requests
                    ])
                    for index in range(self.parallel_config.pipeline_parallel_size)
                ]) 
                + sum([
                    self._get_block_needed(req.get_input_len())
                    for req in self.unaccepted_queue
                ]) 
                + self._get_block_needed(request.get_input_len())
                <= self.block_manager.max_num_gpu_blocks
            )
    
        if self.waiting_queue and "dopd" in self.waiting_queue[0].routing:
            return self._dopd_batch(_check_add_to_cur_batch)

        while len(self.waiting_queue) > 0:
            request = self.waiting_queue[0]
            if _check_add_to_cur_batch(request):
                self.batch_queues[self.cur_index].add_request(request)
                self.waiting_queue.pop(0)
            else:
                break

        return self.batch_queues[self.cur_index]

    def _dopd_batch(self, can_add):
        batch = self.batch_queues[self.cur_index]
        # Give the oldest long prompt the next slot after a ready short batch.
        if self.dopd_short_dispatched:
            long_index = next((i for i, r in enumerate(self.waiting_queue)
                               if r.routing.get("dopd", {}).get("kind") == "long"), None)
            if long_index is not None and can_add(self.waiting_queue[long_index]):
                self.waiting_queue.insert(0, self.waiting_queue.pop(long_index))
        first = self.waiting_queue[0]
        config = first.routing["dopd"]
        budget = config["budget"]
        oldest = first.routing["prefill_enqueued"]
        total = 0
        admitted = []
        reason = "queue_empty"
        while self.waiting_queue:
            req = self.waiting_queue[0]
            if "dopd" not in req.routing:
                reason = "explicit_route"
                break
            n = req.get_input_len()
            long_prompt = req.routing["dopd"]["kind"] == "long" or n >= budget
            if admitted and long_prompt:
                reason = "next_long"
                break
            if admitted and total + n > budget:
                reason = "next_exceeds_budget"
                break
            if not can_add(req):
                reason = "engine_capacity"
                break
            admitted.append(self.waiting_queue.pop(0))
            batch.add_request(req)
            total += n
            if long_prompt:
                reason = "long_single"
                break
            if total == budget:
                reason = "budget"
                break
            if (time.time() - oldest) * 1000 >= config["max_wait_ms"]:
                reason = "deadline"
                break
        if admitted:
            self.dopd_short_dispatched = bool(self.waiting_queue) and reason != "long_single"
        for req in admitted:
            req.routing["batch_reason"] = reason
            req.routing["batch_budget"] = budget
            req.routing["oldest_wait_ms"] = (time.time() - oldest) * 1000
        return batch

    def on_finish_requests(self, batch: BatchedRequests) -> List[Request]:
        # for request in batch.requests:
        #     if not request.is_finished and request.policy == Policy.HPLD:
        #         self.unaccepted_queue.append(request)

        # Todo1: pop unfinished 'HPLD' requests but not return
        # Todo2: pop finished requests and return
        finished_requests, unfinished_requests = [], []
        for request in self._get_last_stage_batch().requests:
            if request.is_finished:
                finished_requests.append(request)
            elif request.policy == Policy.HPHD:
                unfinished_requests.append(request)
            else:
                self.unaccepted_queue.append(request)
        self._get_last_stage_batch().set_requests(unfinished_requests)
        return finished_requests
    
    def on_request_migrated(self, migrated_request: MigratingRequest):
        for i, request in enumerate(self.unaccepted_queue):
            if request.request_id == migrated_request.req.request_id:
                del self.unaccepted_queue[i]
                return
    
    # Getter functions
    def get_total_num_requests(self) -> int:
        return self.get_processing_num_requests() + self.get_num_waiting_requests()

    def get_processing_num_requests(self) -> int:
        num = 0
        for batch in self.batch_queues:
            num = num + len(batch.requests)
        return num
    
    def get_num_waiting_requests(self) -> int:
        return len(self.waiting_queue)
    
    def get_num_unaccepted_requests(self) -> int:
        return len(self.unaccepted_queue)

    def __repr__(self) -> str:
        return (
            f"FCFS(max_batch_size={self.sched_config.max_batch_size}, "
            f"max_tokens_per_batch={self.sched_config.max_tokens_per_batch})"
        )
    
    def print_status(self):
        logger.info(f"(prefill-{self.parallel_config.data_parallel_rank}) requests: {len(self.waiting_queue)} waiting, {self.get_processing_num_requests()} on-the-fly, {len(self.unaccepted_queue)} unaccepted")

def get_prefill_stage_scheduler(
    sched_config: PrefillStageSchedConfig,
    parallel_config: ParallelConfig,
    block_manager: BlockManager,
    extra_configs: ExtraConfig
) -> PrefillStageScheduler:
    if sched_config.policy == "fcfs":
        return PrefillStageFCFSScheduler(sched_config, parallel_config, block_manager, extra_configs)
    else:
        raise NotImplementedError(f"Unknown prefill scheduler policy {sched_config.policy}")
