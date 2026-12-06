"""Per-request ledger and outcome metrics."""
from __future__ import annotations
import csv
from collections import defaultdict
from dataclasses import dataclass, asdict, fields

REWORK_MULTIPLIER = 1.5  # a silent failure found later costs 1.5x the human fallback (estimate)


@dataclass
class LedgerRow:
    request_id: int
    task_id: int
    task_type: str
    policy: str
    attempt: int
    model: str
    provider: str
    mode: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: float
    energy_j: float
    check_passed: bool
    true_success: bool | None
    exec_hour: int
    adapter: str = "simulated"


@dataclass
class TaskOutcome:
    task_id: int
    task_type: str
    policy: str
    status: str            # success | silent_failure | human_fallback
    attempts: int
    cost_usd: float
    latency_ms: float      # end-to-end across attempts (realtime tasks)
    energy_j: float
    deferred: bool
    sla_ms: float
    human_cost_usd: float  # human fallback / rework cost attributable to this task


class Ledger:
    def __init__(self):
        self.rows: list[LedgerRow] = []
        self.outcomes: list[TaskOutcome] = []

    def add(self, row: LedgerRow):
        self.rows.append(row)

    def to_csv(self, path):
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([f.name for f in fields(LedgerRow)])
            for r in self.rows:
                w.writerow([getattr(r, f.name) for f in fields(LedgerRow)])


def percentile(values, q: float) -> float:
    """Linear-interpolated percentile, q in [0, 100]."""
    if not values:
        return 0.0
    v = sorted(values)
    k = (len(v) - 1) * q / 100
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def _metrics(outs: list[TaskOutcome], reqs: int) -> dict:
    n = len(outs)
    succ = sum(o.status == "success" for o in outs)
    cost = sum(o.cost_usd for o in outs)
    human = sum(o.human_cost_usd for o in outs)
    rt = [o for o in outs if not o.deferred]
    lat = [o.latency_ms for o in rt]
    energy = sum(o.energy_j for o in outs)
    return dict(
        tasks=n, completed=succ, success_rate=succ / n if n else 0.0,
        silent_failures=sum(o.status == "silent_failure" for o in outs),
        human_fallbacks=sum(o.status == "human_fallback" for o in outs),
        requests=reqs, requests_per_task=reqs / n if n else 0.0,
        inference_cost_usd=cost,
        cost_per_completed_task=cost / succ if succ else float("inf"),
        fully_loaded_cost_usd=cost + human,
        fully_loaded_cost_per_task=(cost + human) / n if n else 0.0,
        p50_latency_ms=percentile(lat, 50), p95_latency_ms=percentile(lat, 95),
        sla_attainment=(sum(o.latency_ms <= o.sla_ms for o in rt) / len(rt)) if rt else 1.0,
        deferred_tasks=n - len(rt),
        energy_kwh=energy / 3.6e6,
        energy_wh_per_completed=(energy / 3600 / succ) if succ else 0.0,
    )


def summarize(ledger: Ledger, baseline: str) -> dict:
    by_pol = defaultdict(list)
    by_pol_type = defaultdict(list)
    reqs = defaultdict(int)
    reqs_type = defaultdict(int)
    model_mix = defaultdict(lambda: defaultdict(lambda: {"requests": 0, "cost_usd": 0.0}))
    hourly = defaultdict(lambda: [0] * 24)
    for o in ledger.outcomes:
        by_pol[o.policy].append(o)
        by_pol_type[(o.policy, o.task_type)].append(o)
    for r in ledger.rows:
        reqs[r.policy] += 1
        reqs_type[(r.policy, r.task_type)] += 1
        mm = model_mix[r.policy][r.model]
        mm["requests"] += 1
        mm["cost_usd"] += r.cost_usd
        hourly[r.policy][r.exec_hour] += r.input_tokens + r.output_tokens
    policies = {p: _metrics(o, reqs[p]) for p, o in by_pol.items()}
    base = policies.get(baseline)
    for p, m in policies.items():
        if base:
            m["savings_vs_baseline_pct"] = 1 - m["cost_per_completed_task"] / base["cost_per_completed_task"]
            m["daily_savings_usd"] = base["inference_cost_usd"] - m["inference_cost_usd"]
            m["fully_loaded_savings_pct"] = 1 - m["fully_loaded_cost_per_task"] / base["fully_loaded_cost_per_task"]
            m["energy_savings_pct"] = 1 - m["energy_kwh"] / base["energy_kwh"] if base["energy_kwh"] else 0.0
    by_type = defaultdict(dict)
    for (p, t), o in by_pol_type.items():
        m = _metrics(o, reqs_type[(p, t)])
        if base and (baseline, t) in by_pol_type:
            b = _metrics(by_pol_type[(baseline, t)], reqs_type[(baseline, t)])
            m["savings_vs_baseline_pct"] = 1 - m["cost_per_completed_task"] / b["cost_per_completed_task"]
        by_type[t][p] = m
    return dict(baseline=baseline, policies=policies, by_task_type=dict(by_type),
                model_mix={p: dict(v) for p, v in model_mix.items()},
                hourly_tokens={p: v for p, v in hourly.items()})
