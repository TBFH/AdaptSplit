# 终端 A、B 都在开发机打开，各自先执行以下三行。离线脚本跑完后再启动服务。
# ```
# cd /home/austin/repos/AdaptSplit/AdaptSplit
# conda activate adaptsplit
# ```
#
# 启动前AdaptSplit前，先确保集群所有设备都同步了最新修改的代码
# ```
# python /home/austin/tools/ray_test/rayserve_pods.py --sync-adaptsplit --asyn
# ```
# 启动前还需要注意检查A100开发机上是否有足够显存，因为不管离线还是在线引擎都是在开发机本地启动的，一些中间变量可能占用少量显存，只不过模型权重及kvcache这些显存大头是在集群设备worker上。
# 若要更改开发机的显存占用在哪张卡上，可以修改 engine.py 中的 os.environ['CUDA_VISIBLE_DEVICES']
#
# 终端 A 启动 API 服务。下面按 Llama-2-7B 和四台 Jetson 写，设备顺序与分层顺序相同。
# '''
# python -m adaptsplit.api_server.adaptsplit_api_server \
#   --host 127.0.0.1 \
#   --port 32313 \
#   --model /mnt/Data/austin/hf_models/opt-1.3b \
#   --prefill-data-parallel-size 2 \
#   --prefill-devices "['pc-3090','pc-4090']" \
#   --decoding-pipeline-parallel-size 1 \
#   --decoding-devices "['jetson-8g-2']" \
#   --decoding-pipeline-distribution "[24]" \
#   --global-schedule-policy random \
#   --auto-batchsize \
#   --gpu-memory-utilization 0.8
# '''
'''
python -m adaptsplit.api_server.adaptsplit_api_server \
  --host 127.0.0.1 \
  --port 32313 \
  --model /mnt/Data/austin/hf_models/Llama-2-7b-chat-hf \
  --prefill-data-parallel-size 2 \
  --prefill-devices "['pc-3090','pc-4090']" \
  --decoding-pipeline-parallel-size 4 \
  --decoding-devices "['jetson-64g-1','jetson-16g-2','jetson-16g-3','jetson-8g-2']" \
  --decoding-pipeline-distribution "[14,8,8,2]" \
  --global-schedule-policy random \
  --auto-batchsize \
  --kv-migration-chunk-blocks 32 \
  --kv-migration-window 2
'''

#
# 上面手动指定了层数，并让所有请求都在 PC 做 prefill，再把 KV 传到 Jetson 继续生成。
# 用这条命令可以先跳过预测器和 PPO 的训练。后面想分别测试这两个功能，改终端 A 的参数即可。
# 1. 删掉 --decoding-pipeline-distribution "[12,7,7,6]"，引擎会自动搜索非均匀分层方案。
#    这时 partitioning/checkpoints 下需要有该模型在四台 Jetson 上的预测器，缺文件会报出路径。
# 2. 把 hpld 改成 default，服务会从 adaptsplit/agent/outputs 加载已经训练好的 PPO。
#    也可加 --agent-outputs-dir 指定权重目录。如果只想试 PPO，可以保留手动分层。
#
# 终端 A 出现 “Engine ready to accept requests.” 后，在终端 B 发请求。
'''
python examples/smoke_online.py --port 32313 --num-requests 64 --request-rate 1 --max-tokens 16 --power
'''
# 这里平均每秒发 1 条，前一条还在生成时就可以发下一条。每条的输入、输出、路线和延迟都会写进 JSON。
# 默认文件在当前目录的 examples/outputs/smoke_online/。要指定文件名，可加 --output /tmp/adaptsplit-online.json。
# --power 查询从第一条请求发出到最后一个 token 生成之间的实测功耗，需重启更新后的 API 服务。
# 目前这批设备的监控每 15 秒采一次。测试太短时可能没有采样点，可增加 --num-requests。
# 日志中 summary.power_samples_w 每一项是 [Unix 时间戳, 功率 W]，可与 Grafana 的原始数据逐条对照。
# 想测另一种策略，在 A 按 Ctrl+C，改 --global-schedule-policy 后重启，再跑同一条客户端命令。
# random、hphd、hpld、lpld、splitwise、dopd 都可以直接试。后两种默认用适合短请求的示例参数，
# 正式对比时用 --baseline-config 指定自己选好的 JSON 参数文件。

import argparse
import asyncio
from datetime import datetime
import json
import math
from pathlib import Path
import random
import time

import aiohttp
import numpy as np


PROMPTS = [
    "A quick brown fox",
    "Give one practical example of a task that could run on an edge device.",
    "Explain in two sentences why an inference server might process several requests together.",
]


async def send_request(session, url, index, args, policy):
    prompt = PROMPTS[index % len(PROMPTS)]
    payload = dict(prompt=prompt, stream=False, max_tokens=args.max_tokens, ignore_eos=True,
                   ttft_slo=args.ttft_slo_ms, tpot_slo=args.tpot_slo_ms)
    row = dict(index=index + 1, prompt=prompt, target_tokens=args.max_tokens, ok=False)
    start = time.perf_counter()
    row["sent_at"] = time.time()
    try:
        async with session.post(url + "/generate", json=payload) as response:
            if response.status != 200:
                raise ValueError(f"HTTP {response.status}　{await response.text()}")
            body = await response.json()
            row["received_at"] = time.time()
        ts = body["timestamps"]
        count = len(ts)
        row.update(request_id=body["request_id"], route=body["route"], input_tokens=body["input_tokens"],
                   output_tokens=count, generated=body["text"].removeprefix(prompt), timestamps=ts,
                   routing=body["routing"], lifetime_events=body["lifetime_events"])
        if count != args.max_tokens:
            raise ValueError(f"要求生成 {args.max_tokens} 个 token，实际返回 {count} 个")
        if policy in ("hphd", "hpld", "lpld") and row["route"] != policy:
            raise ValueError(f"服务设置的路线是 {policy}，实际走了 {row['route']}")
        # sent_at 和服务端的 token 时间戳都是 Unix 时间。跨机运行时两台机器需要对时。
        if (any(not math.isfinite(t) for t in ts) or ts[0] < row["sent_at"] or ts[-1] > row["received_at"]
                or any(b < a for a, b in zip(ts, ts[1:]))):
            raise ValueError("token 时间戳顺序异常，请检查客户端与服务端的时钟")
        row["last_token_at"] = ts[-1]
        row["ttft_ms"] = (ts[0] - row["sent_at"]) * 1000
        # 只生成一个 token 的请求没有后续 token 间隔，汇总 TPOT 时跳过。
        row["tpot_ms"] = (ts[-1] - ts[0]) * 1000 / (count - 1) if count > 1 else None
        row["ok"] = True
    except (aiohttp.ClientError, asyncio.TimeoutError, KeyError, ValueError) as exc:
        row["error"] = str(exc) or type(exc).__name__
    row["latency_ms"] = (time.perf_counter() - start) * 1000
    if row["ok"]:
        tpot = "无后续 token" if row["tpot_ms"] is None else f"{row['tpot_ms']:.1f} ms"
        print(f"请求 {row['index']}　{row['route']}　{count} 个 token　TTFT {row['ttft_ms']:.1f} ms　"
              f"TPOT {tpot}　总耗时 {row['latency_ms']:.1f} ms\n  输出 {row['generated']!r}")
    else:
        print(f"请求 {row['index']} 失败　{row['error']}")
    return row


def local_time(timestamp):
    return datetime.fromtimestamp(timestamp).astimezone().isoformat(timespec="milliseconds")


async def collect_power(session, url, service, summary):
    if summary["failed"]:
        raise ValueError("有请求失败，无法确认全部请求的推理结束时间，本轮跳过功耗统计。")
    window = dict(start=summary["wall_start"], end=summary["wall_end"], include_samples=True)
    async with session.post(url + "/summary", json=window) as response:
        response.raise_for_status()
        power = await response.json()
    if "power_samples_w" not in power:
        raise ValueError("当前 /summary 只返回均值，请重启更新后的 AdaptSplit API 服务。")
    summary["power_samples_w"] = power["power_samples_w"]
    summary["average_power_w"] = power["average_power_w"]
    # PC 取 GPU 0，Jetson 取整块板的功率。
    devices = service["prefill_devices"] + service["decoding_devices"]
    channels = {d + "-0" if d.startswith("pc-") else d for d in devices}
    for channel, samples in summary["power_samples_w"].items():
        print(f"{channel}　{len(samples)} 个实测点，首末采样时间 "
              f"{local_time(samples[0][0])} 至 {local_time(samples[-1][0])}")
    missing = channels - summary["power_samples_w"].keys()
    if missing:
        raise ValueError(f"推理区间内没有这些设备的采样点，请检查监控或延长测试时间　{', '.join(sorted(missing))}")


async def run(args):
    url = f"http://{args.host}:{args.port}"
    timeout = aiohttp.ClientTimeout(total=args.timeout)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.get(url + "/experiment", timeout=10) as response:
            if response.status != 200:
                raise SystemExit(f"服务尚未就绪　HTTP {response.status}　{await response.text()}")
            service = await response.json()
        print(f"模型 {service['model']}，策略 {service['policy']}，分层 {service['layers']}")
        rng = random.Random(args.seed)
        tasks = []
        start = time.perf_counter()
        next_send = start
        for index in range(args.num_requests):
            if index:
                next_send += rng.expovariate(args.request_rate)
                await asyncio.sleep(max(0, next_send - time.perf_counter()))
            tasks.append(asyncio.create_task(send_request(session, url, index, args, service["policy"])))
        rows = await asyncio.gather(*tasks)
        elapsed = time.perf_counter() - start
        ok = [r for r in rows if r["ok"]]
        summary = dict(sent=len(rows), succeeded=len(ok), failed=len(rows) - len(ok), elapsed_s=elapsed,
                       requests_s=len(ok) / elapsed, output_tokens_s=sum(r["output_tokens"] for r in ok) / elapsed)
        # gather 按提交顺序返回。最后发出的请求可能先完成，要比较所有请求的末 token 时间。
        wall_start = min(r["sent_at"] for r in rows)
        last_sent = max(r["sent_at"] for r in rows)
        summary.update(wall_start=wall_start, last_sent_at=last_sent)
        print(f"第一条请求发出　{local_time(wall_start)}\n最后一条请求发出　{local_time(last_sent)}")
        if not summary["failed"]:
            last = max(rows, key=lambda r: r["last_token_at"])
            wall_end = last["last_token_at"]
            received = max(r["received_at"] for r in rows)
            summary.update(wall_end=wall_end, last_finished_index=last["index"],
                           last_received_at=received, inference_s=wall_end - wall_start)
            print(f"最后一个 token 生成　{local_time(wall_end)}（请求 {last['index']}）\n"
                  f"最后一个响应收完　{local_time(received)}\n"
                  f"推理区间　{wall_start:.6f} 至 {wall_end:.6f}，共 {wall_end - wall_start:.3f} 秒")
        for field in ("ttft_ms", "tpot_ms", "latency_ms"):
            values = [r[field] for r in ok if r[field] is not None]
            summary[field] = {f"p{p}": float(np.percentile(values, p)) for p in (50, 95)} if values else {}
        if args.power:
            try:
                await collect_power(session, url, service, summary)
            except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
                summary["power_error"] = str(exc) or type(exc).__name__

    path = args.output or Path("examples/outputs/smoke_online") / (datetime.now().strftime("%Y%m%d-%H%M%S-%f") + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    report = dict(service=service, client=vars(args), summary=summary, requests=rows)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    print(f"\n成功 {len(ok)} 条，失败 {summary['failed']} 条，总耗时 {elapsed:.2f} 秒。"
          f"每秒完成 {summary['requests_s']:.2f} 条，每秒生成 {summary['output_tokens_s']:.2f} 个 token。")
    for field, label in (("ttft_ms", "TTFT"), ("tpot_ms", "TPOT"),
                         ("latency_ms", "E2E")):
        if summary[field]:
            print(f"{label}　P50 {summary[field]['p50']:.1f} ms，P95 {summary[field]['p95']:.1f} ms")
    if args.power:
        print("设备平均功耗（W）", summary.get("average_power_w", {}))
        if "power_error" in summary:
            print(summary["power_error"])
    print(f"日志 {path.resolve()}")
    return 1 if summary["failed"] or "power_error" in summary else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="用几条短请求检查 AdaptSplit 在线推理")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=32313)
    parser.add_argument("--num-requests", type=int, default=6)
    parser.add_argument("--request-rate", type=float, default=1.0, help="平均每秒发多少条请求")
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--ttft-slo-ms", type=float, default=1200)
    parser.add_argument("--tpot-slo-ms", type=float, default=500)
    parser.add_argument("--seed", type=int, default=0, help="控制请求到达的时间间隔")
    parser.add_argument("--timeout", type=float, default=180, help="单条请求最多等待多少秒")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--power", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.request_rate) or args.request_rate <= 0:
        parser.error("--request-rate 需要填写一个大于 0 的有限数")
    if min(args.num_requests, args.max_tokens, args.timeout) <= 0:
        parser.error("--num-requests、--max-tokens 和 --timeout 都需要大于 0")
    try:
        raise SystemExit(asyncio.run(run(args)))
    except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
        raise SystemExit(f"无法读取服务信息，请检查终端 A 的启动日志和端口。{exc}") from exc
