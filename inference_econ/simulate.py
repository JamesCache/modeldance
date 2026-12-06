"""Synthetic enterprise workload run through every routing policy (SIMULATED)."""
from __future__ import annotations
import json, random
from dataclasses import dataclass, asdict
from pathlib import Path
from .catalog import load_catalog, Model
from .tasks import TASK_TYPES
from .router import build_policies, BASELINE, Policy
from .adapters import SimulatedAdapter
from .metering import Ledger, LedgerRow, TaskOutcome, summarize, REWORK_MULTIPLIER

# Business-hours arrival curve for interactive agent work (relative weights by hour).
HOUR_WEIGHTS = [1, 1, 1, 1, 1, 2, 3, 6, 9, 10, 10, 10, 9, 10, 10, 9, 8, 6, 4, 3, 2, 2, 1, 1]
OFFPEAK_HOURS = [0, 1, 2, 3, 4, 5]


@dataclass
class Task:
    id: int
    type: str
    tin: int
    tout: int
    arrival_hour: int
    deferrable: bool


def generate_workload(n: int, seed: int = 42) -> list[Task]:
    rng = random.Random(seed)
    types = list(TASK_TYPES.values())
    weights = [t.mix for t in types]
    out = []
    for i in range(n):
        t = rng.choices(types, weights)[0]
        out.append(Task(i, t.id,
                        max(50, int(t.mean_in * rng.lognormvariate(0, 0.3))),
                        max(10, int(t.mean_out * rng.lognormvariate(0, 0.3))),
                        rng.choices(range(24), HOUR_WEIGHTS)[0],
                        rng.random() < t.deferrable_share))
    return out


def run_task(policy: Policy, task: Task, catalog: dict[str, Model], ledger: Ledger,
             sim: SimulatedAdapter, next_id) -> TaskOutcome:
    tt = TASK_TYPES[task.type]
    plan = policy.plan(tt, task.deferrable)
    deferred = plan.mode == "deferred"
    hour = random.Random(task.id).choice(OFFPEAK_HOURS) if deferred else task.arrival_hour
    cost = lat = energy = 0.0
    passed = true = False
    attempt = 0
    for attempt, (mid, decay) in enumerate(plan.steps, 1):
        m = catalog[mid]
        c = sim.complete(m, tt, "", task.tin, task.tout, decay)
        true = bool(c.simulated_success)
        passed = true or sim.rng.random() >= tt.verifier_recall  # check misses some failures
        rc = m.cost(c.input_tokens, c.output_tokens, plan.mode) + tt.verifier_cost_usd
        re = m.energy_j(c.input_tokens, c.output_tokens)
        cost, lat, energy = cost + rc, lat + c.latency_ms, energy + re
        ledger.add(LedgerRow(next_id(), task.id, task.type, policy.name, attempt, m.id, m.provider, plan.mode,
                             c.input_tokens, c.output_tokens, rc, c.latency_ms, re, passed, true, hour, c.adapter))
        if passed:
            break
    if passed and true:
        status, human = "success", 0.0
    elif passed:
        status, human = "silent_failure", tt.human_fallback_usd * REWORK_MULTIPLIER
    else:
        status, human = "human_fallback", tt.human_fallback_usd
    o = TaskOutcome(task.id, task.type, policy.name, status, attempt, cost, lat, energy, deferred, tt.sla_p95_ms, human)
    ledger.outcomes.append(o)
    return o


def run_simulation(n_tasks: int = 12000, seed: int = 42, catalog: dict[str, Model] | None = None) -> dict:
    catalog = catalog or load_catalog()
    tasks = generate_workload(n_tasks, seed)
    ledger = Ledger()
    counter = iter(range(1, 10**9))
    policies = build_policies(catalog)
    for p in policies:
        for t in tasks:
            # common random numbers: a task draws the same outcomes under every policy that routes it the same way
            sim = SimulatedAdapter(random.Random(seed * 1_000_003 + t.id))
            run_task(p, t, catalog, ledger, sim, lambda: next(counter))
    summary = summarize(ledger, BASELINE)
    plans = {p.name: {tid: {"realtime": p.plan(tt, False).to_dict(),
                            **({"deferred": p.plan(tt, True).to_dict()} if p.uses_scheduler and tt.deferrable_share else {})}
                      for tid, tt in TASK_TYPES.items()} for p in policies}
    return dict(
        meta=dict(n_tasks=n_tasks, seed=seed, simulated=True,
                  note=("SIMULATED workload and success outcomes. Token list prices are sourced from provider pricing "
                        "pages (see catalog) except items marked estimate; latency, energy, success rates, verifier "
                        "recall and human-fallback costs are assumptions.")),
        summary=summary, plans=plans,
        policies=[{"name": p.name, "description": p.description} for p in policies],
        catalog=[m.to_dict() for m in catalog.values()],
        task_types=[{k: v for k, v in asdict(t).items()} for t in TASK_TYPES.values()],
        ledger=ledger)


def write_outputs(result: dict, out_dir: str | Path = "runs") -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    result["ledger"].to_csv(out / "ledger.csv")
    data = {k: v for k, v in result.items() if k != "ledger"}
    (out / "latest.json").write_text(json.dumps(data, indent=2, default=str))
    return {"summary": str(out / "latest.json"), "ledger": str(out / "ledger.csv")}
