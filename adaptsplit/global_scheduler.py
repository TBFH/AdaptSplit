from typing import List, Callable, Tuple, Optional, Dict, Any
import random
import asyncio
import time
from pathlib import Path
from adaptsplit.baselines import Dopd, Splitwise, UnroutablePrompt

from adaptsplit.single_stage_engine import (
    StepOutput,
    PrefillStageLLMEngine,
    DecodingStageLLMEngine
)
from adaptsplit.config import PrefillStageSchedConfig, ParallelConfig
from adaptsplit.logger import init_logger
from adaptsplit.request import Request, BatchedRequests, MigratingRequest
from adaptsplit.utils import Policy

from adaptsplit.agent.PPO import OnlineSchedulerPolicy

logger = init_logger(__name__)

random.seed(1)

class GlobalScheduler:
    """
    GlobalScheduler: A dispatcher of requests maintained within LLMEngine.

    It receives all requests from LLMEngine.generate() and should decide whether to 
    be processed by PrefillStageLLMEngine or DecodingStageLLMEngine for each request.
    An agent is built inside to perform this sheduling policy, which is trained 
    using the LLM-empowered deep reinforcement learning method.

    We designed three different inference route which also builds up the action space:
        - HPHD: Prefilling and Decoding in PrefillStageLLMEngine;
        - HPLD: Prefilling in PrefillStageLLMEngine, Decoding in DecodingStageLLMEngine;
        - LPLD: Prefilling and Decoding in DecodingStageLLMEngine;
    
    PrefillStageLLMEngine is deployed upon High-Performance edge nodes, and 
    DecodingStageLLMEngine is deployed upon Low-Performance edge nodes
    """

    def __init__(
        self,
        model: str,
        prefill_engines: List[PrefillStageLLMEngine],
        decoding_engine: DecodingStageLLMEngine,
        global_schedule_policy: str = 'default',
        profile_func_callback: Optional[Callable[[], Dict[str, Any]]] = None,
        settings=None,
        agent_outputs_dir=None,
        reject_callback=None
    ):
        if global_schedule_policy == 'default':
            self.agent = OnlineSchedulerPolicy(
                model=model,
                agent_outputs_dir=agent_outputs_dir or Path(__file__).parent / "agent/outputs",
                embedder_dir="/home/austin/repos/AdaptSplit/AdaptSplit/adaptsplit/agent/sentence_embedding/generated",
            )
        else:
            self.agent = None
        self.request_queue = asyncio.Queue()
        # engines
        self.prefill_engines = prefill_engines
        self.decoding_engine = decoding_engine
        self.profile_func_callback = profile_func_callback
        self.reject_callback = reject_callback

        self.global_schedule_policy = global_schedule_policy
        self.splitwise = Splitwise(settings, len(prefill_engines)) if global_schedule_policy == "splitwise" else None
        self.dopd = Dopd(settings, prefill_engines[0].sched_config.max_tokens_per_batch) if global_schedule_policy == "dopd" else None
        self.reset()

    def reset(self):
        self.prefill_index = -1
        if self.dopd:
            self.dopd.reset()
        if self.splitwise:
            if self.splitwise.jobs:
                raise RuntimeError("Cannot reset while Splitwise requests are outstanding")
            self.splitwise.turn = 0
    
    def add_request(self, request: Request) -> None:
        # Add a request to the scheduler.
        self.request_queue.put_nowait(request)

    def _send_request(self, request: Request) -> None:
        request.routing["decision_begin"] = time.time()
        selected_high = None

        if not request.policy:
            if self.splitwise or self.dopd:
                free, fits, prefill_fits = [], [], []
                for engine in [*self.prefill_engines, self.decoding_engine]:
                    manager = engine.block_manager
                    blocks = manager.get_num_blocks_needed(request)
                    free.append(blocks <= manager.get_num_avail_gpu_blocks())
                    fits.append(blocks <= manager.max_num_gpu_blocks)
                    prefill_fits.append(request.get_input_len() <= engine.sched_config.max_tokens_per_batch)
            if self.splitwise:
                route, selected_high = self.splitwise.assign(request, free, fits, prefill_fits)
                policy = Policy(route)
            elif self.dopd:
                category = self.dopd.classify(request.get_input_len(), time.monotonic())
                request.routing["dopd"] = category
                policy = Policy.LPLD if category["kind"] == "local" else Policy.HPLD
                if not fits[-1] or (policy == Policy.LPLD and not prefill_fits[-1]):
                    raise UnroutablePrompt("Prompt exceeds the capacity of the D pipeline")
                if policy == Policy.HPLD:
                    count = len(self.prefill_engines)
                    order = [(self.prefill_index + 1 + i) % count for i in range(count)]
                    selected_high = next((i for i in order if fits[i] and prefill_fits[i]), None)
                    if selected_high is None:
                        raise UnroutablePrompt("Prompt exceeds the capacity of every P replica")
            elif self.global_schedule_policy == 'random':
                policy = random.choice(list(Policy))
            elif self.global_schedule_policy == 'hphd':
                policy = Policy.HPHD
            elif self.global_schedule_policy == 'hpld':
                policy = Policy.HPLD
            elif self.global_schedule_policy == 'lpld':
                policy = Policy.LPLD
            elif self.global_schedule_policy == 'default':
                assert (
                    self.profile_func_callback != None
                ), "[GlobalScheduler] No profile_func_callback found"
                assert (
                    request.sampling_params.ttft_slo and request.sampling_params.tpot_slo
                ), "[GlobalScheduler] ttft and tpot slo for request is needed when global_schedule_policy is 'default'"
                profiles = self.profile_func_callback()
                policy = self.agent.predict(request, profiles)
            else:
                raise ValueError(f"global schedule policy {self.global_schedule_policy} is not supported")
            request.policy = policy

        # print(f"[Global Scheduler] request_id: {request.request_id} policy: {request.policy}")
        if request.policy == Policy.HPHD or request.policy == Policy.HPLD:
            if selected_high is None:
                selected_high = (self.prefill_index + 1) % len(self.prefill_engines)
            self.prefill_index = selected_high
            request.routing.update(high_replica=selected_high, decision_end=time.time())
            self.prefill_engines[selected_high].add_request(request)
        elif request.policy == Policy.LPLD:
            request.routing["decision_end"] = time.time()
            self.decoding_engine.add_new_request(request)
        else:
            raise ValueError(f"Policy {request.policy} is not supported.")

    async def start_event_loop(self):
        while True:
            req = await self.request_queue.get()
            try:
                self._send_request(req)
            except UnroutablePrompt as exc:
                self.reject_callback(req.request_id, exc)
            finally:
                self.request_queue.task_done()
