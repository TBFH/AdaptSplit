# 在开发机运行。先确认本轮使用的 Ray 节点已经上线，并停掉占用同一批 GPU 的 API 服务。
# cd /home/austin/repos/AdaptSplit/AdaptSplit
# conda activate adaptsplit
# python examples/smoke_offline.py

from adaptsplit import OfflineLLM, SamplingParams
from adaptsplit.config import (
    CacheConfig, DecodingStageSchedConfig, DisaggParallelConfig, ExtraConfig,
    ModelConfig, ParallelConfig, PrefillStageSchedConfig,
)


# 第一次试跑可以直接用下面的手动分层和 random，两项训练都可以先跳过。
# 1. LAYERS 按 DECODING_DEVICES 的顺序填。这里四台 Jetson 一共加载 32 层。
#    想测自动非均匀分层就改为 []，需要先在 partitioning/checkpoints 下准备各设备的预测器。
# 2. GLOBAL_POLICY 可改为 hphd、hpld、lpld、splitwise 或 dopd，这些策略都可以直接用。
#    改为 default 才需要训练好的 PPO。用其他目录下的权重时，把 AGENT_OUTPUTS_DIR 改成该目录。
#    两个选项可以独立改，比如手动分层搭配 default，只要准备好 PPO 即可。
MODEL = "/mnt/Data/austin/hf_models/Llama-2-7b-chat-hf"
# MODEL = "/mnt/Data/austin/hf_models/opt-1.3b"
PREFILL_DEVICES = ["pc-3090", "pc-4090"]
DECODING_DEVICES = ['jetson-64g-1','jetson-16g-2','jetson-16g-3','jetson-8g-2']
LAYERS = [14, 8, 8, 2]
# LAYERS = [9, 6, 6, 3]
GLOBAL_POLICY = "random"
AGENT_OUTPUTS_DIR = None
TTFT_SLO_MS = 1200
TPOT_SLO_MS = 500

# 每行依次填输入文本、要生成多少个 token、试跑 random 时是否指定路线。
# 默认第一条随机选，后三条各走一遍固定路线。把 GLOBAL_POLICY 改成其他策略后，四条都由该策略调度。
# hphd 全程在 PC，hpld 在 PC 做 prefill 后转到 Jetson 生成后续 token，lpld 全程在 Jetson。
REQUESTS = [
    ("Explain in one sentence why the sky is blue.", 16, None),
    ("List three common colors.", 8, "hphd"),
    ("Complete the sequence: one, two, three,", 12, "hpld"),
    ("A quick brown fox", 8, "lpld"),
]


def main():
    llm = OfflineLLM(
        model_config=ModelConfig(model=MODEL, tokenizer=None),
        disagg_parallel_config=DisaggParallelConfig(
            prefill=ParallelConfig(
                data_parallel_size=len(PREFILL_DEVICES)
            ),
            decoding=ParallelConfig(
                pipeline_parallel_size=len(DECODING_DEVICES), 
                pipeline_distribution=LAYERS,
            ),
        ),
        prefill_devices=PREFILL_DEVICES, 
        decoding_devices=DECODING_DEVICES,
        cache_config=CacheConfig(
            block_size=16, 
            max_num_blocks_per_req=256,
            gpu_memory_utilization=0.8, 
            cpu_swap_space=1
        ),
        prefill_sched_config=PrefillStageSchedConfig(
            policy="fcfs", 
            max_batch_size=32, 
            max_tokens_per_batch=16384,
        ),
        decoding_sched_config=DecodingStageSchedConfig(
            policy="fcfs", 
            max_batch_size=32, 
            max_tokens_per_batch=16384,
            waiting_block_prop_threshold=0.5,
        ),
        global_schedule_policy=GLOBAL_POLICY,
        extra_configs=ExtraConfig(
            auto_batchsize=True, 
            agent_outputs_dir=AGENT_OUTPUTS_DIR
        ),
    )
    print(f"模型 {MODEL}，Jetson 各自加载的层数 {llm.get_decoding_distribution()}")
    params = [
        SamplingParams(max_tokens=length, ignore_eos=True, policy=route if GLOBAL_POLICY == "random" else None, ttft_slo=TTFT_SLO_MS, tpot_slo=TPOT_SLO_MS)
        for _, length, route in REQUESTS
    ]
    try:
        outputs = llm.generate(prompts=[prompt for prompt, _, _ in REQUESTS], sampling_params=params)
    finally:
        llm.close()
    passed = 0
    for i, ((prompt, target, _), steps) in enumerate(zip(REQUESTS, outputs), 1):
        actual_route = str(steps[-1].request.policy) if steps else None
        expected_route = params[i - 1].policy
        if GLOBAL_POLICY in ("hphd", "hpld", "lpld"):
            expected_route = GLOBAL_POLICY
        ok = (len(steps) == target and steps[-1].is_finished and actual_route in ("hphd", "hpld", "lpld")
              and (expected_route is None or actual_route == expected_route))
        passed += int(ok)
        generated = "".join(step.new_token for step in steps)
        print(f"\n请求 {i}　{'通过' if ok else '失败'}　实际路线 {actual_route}　生成 {len(steps)}/{target} 个 token")
        print(f"输入　{prompt}\n输出　{generated!r}")
    print(f"\n通过 {passed}/{len(REQUESTS)} 条请求")
    if passed != len(REQUESTS) or len(outputs) != len(REQUESTS):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
