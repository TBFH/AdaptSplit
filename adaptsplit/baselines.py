"""Cluster scheduling on the fixed H replicas and one L pipeline."""
from dataclasses import dataclass
import time


class UnroutablePrompt(ValueError):
    """No connected execution unit can ever admit this prompt."""


@dataclass
class SplitwiseConfig:
    prefill_threshold: int
    decode_threshold: int
    mean_output_tokens: int

    def __post_init__(self):
        if min(self.prefill_threshold, self.decode_threshold, self.mean_output_tokens) <= 0:
            raise ValueError("Splitwise token budgets must be positive")


@dataclass
class Commitment:
    prefill: int
    decode: int
    pending_prompt: int
    generated: int = 0
    prefilling: bool = True


class Splitwise:
    def __init__(self, settings, high_count):
        self.config = SplitwiseConfig(**settings)
        self.low = high_count
        self.jobs = {}
        self.turn = 0

    def mixed(self):
        return {j.decode for j in self.jobs.values() if j.decode != self.low} | {
            self.low for j in self.jobs.values() if j.prefill == self.low and j.prefilling
        }

    def assign(self, request, free, fits, prefill_fits):
        p = [0] * (self.low + 1)
        d = p.copy()
        for job in self.jobs.values():
            p[job.prefill] += job.pending_prompt
            d[job.decode] += max(1, self.config.mean_output_tokens - job.generated)

        mixed = self.mixed()
        pairs = [(h, self.low) for h in range(self.low)]
        pairs += [(h, h) for h in range(self.low)] + [(self.low, self.low)]
        pairs = [(a, b) for a, b in pairs if fits[a] and fits[b] and prefill_fits[a]]
        if not pairs:
            raise UnroutablePrompt("Prompt exceeds KV or batch capacity on every connected pair")

        def stage_rank(unit, load, threshold, dedicated):
            if load >= threshold:
                return 3
            if dedicated:
                return 0
            return 1 if unit in mixed else 2

        def rank(pair):
            a, b = pair
            pr = stage_rank(a, p[a], self.config.prefill_threshold, a != self.low)
            dr = stage_rank(b, d[b], self.config.decode_threshold, b == self.low)
            # Prefer the dedicated destination when equally overloaded.
            borrowed = int(a == self.low) + int(b != self.low)
            return (not (free[a] and free[b]), max(pr, dr), pr + dr,
                    borrowed if max(pr, dr) == 3 else 0,
                    p[a] / self.config.prefill_threshold + d[b] / self.config.decode_threshold,
                    (a - self.turn) % self.low)

        a, b = min(pairs, key=rank)
        self.turn = (a + 1) % self.low
        self.jobs[request.request_id] = Commitment(a, b, request.get_input_len())
        request.routing.update(prefill_unit=a, decode_unit=b, pending_prefill=p, committed_decode=d,
                               kv_available=free, mixed_before=sorted(mixed),
                               borrowed=sorted(self.mixed() - mixed))
        return "lpld" if a == self.low else ("hphd" if a == b else "hpld"), a

    def start_prefill(self, rid):
        if rid in self.jobs:
            self.jobs[rid].pending_prompt = 0

    def retry(self, request):
        if request.request_id in self.jobs:
            job = self.jobs[request.request_id]
            job.pending_prompt = request.get_input_len()
            job.prefilling = True

    def output(self, request):
        job = self.jobs.get(request.request_id)
        if job is None:
            return
        before = self.mixed() if job.prefilling or request.is_finished else set()
        job.generated += 1
        job.prefilling = False
        if request.is_finished:
            del self.jobs[request.request_id]
        if before:
            returned = before - self.mixed()
            if returned:
                request.routing.setdefault("returns", []).append([time.time(), sorted(returned)])


@dataclass
class DopdConfig:
    ultra_short: int
    initial_budget: int
    window_s: float
    max_wait_ms: float


class Dopd:
    def __init__(self, settings, capacity):
        self.config = DopdConfig(**settings)
        self.capacity = capacity
        if not 0 <= self.config.ultra_short < self.config.initial_budget <= capacity:
            raise ValueError("DOPD requires 0 <= U < initial_budget <= max_tokens_per_batch")
        if self.config.window_s <= 0 or self.config.max_wait_ms < 0:
            raise ValueError("Invalid DOPD window or wait time")
        self.reset()

    def reset(self):
        self.window_start = None
        self.total = self.count = 0
        self.budget = self.config.initial_budget

    def classify(self, n, now):
        if self.window_start is None:
            self.window_start = now
        elapsed = now - self.window_start
        if elapsed >= self.config.window_s:
            self.budget = min(self.capacity, max(self.config.ultra_short + 1, round(self.total / self.count)))
            self.window_start += int(elapsed / self.config.window_s) * self.config.window_s
            self.total = self.count = 0
        self.count += 1
        self.total += n
        kind = "local" if n <= self.config.ultra_short else ("long" if n >= self.budget else "short")
        return dict(kind=kind, budget=self.budget, max_wait_ms=self.config.max_wait_ms)
