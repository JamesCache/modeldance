"""Routing policies and the outcome-aware optimizer.

A plan is a *ladder*: try model 1, run the task's success check, escalate to model 2
if the check fails, and so on; the last rung may retry. For each ladder we compute in
closed form:
  P(success), P(silent failure), expected cost, conservative p95 latency, expected energy
and the optimizer picks the feasible ladder with the lowest expected cost per
successfully completed task.
"""
from __future__ import annotations
import itertools
from dataclasses import dataclass, field
from .catalog import Model
from .tasks import TaskType, RETRY_DECAY
from .metering import REWORK_MULTIPLIER

TAIL_REACH = 0.05  # a rung reached with >5% probability counts toward the p95 latency bound


@dataclass
class Plan:
    task_type: str
    steps: list            # [(model_id, decay)]
    mode: str              # realtime | deferred
    expected_cost: float
    p_success: float
    p_silent: float
    p_human: float
    p95_ms: float
    expected_energy_j: float
    failure_cost: float = 0.0   # expected human fallback + rework cost per task
    feasible: bool = True
    reason: str = ""

    @property
    def expected_total(self) -> float:
        """Fully loaded expected cost per task: inference + verification + failure handling."""
        return self.expected_cost + self.failure_cost

    @property
    def cost_per_success(self) -> float:
        return self.expected_cost / self.p_success if self.p_success > 0 else float("inf")

    @property
    def label(self) -> str:
        out, prev = [], None
        for mid, d in self.steps:
            out.append(f"retry {mid}" if mid == prev else mid)
            prev = mid
        return " -> ".join(out) + (" [deferred]" if self.mode == "deferred" else "")

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d.update(cost_per_success=self.cost_per_success, expected_total=self.expected_total, label=self.label)
        return d


def evaluate(task: TaskType, models: list[Model], tin: int, tout: int,
             retries_on_last: int = 0, mode: str = "realtime") -> Plan:
    seq = [(m, 1.0) for m in models] + [(models[-1], RETRY_DECAY ** k) for k in range(1, retries_on_last + 1)]
    reach, cost, ps, psil, energy, p95 = 1.0, 0.0, 0.0, 0.0, 0.0, 0.0
    for m, decay in seq:
        s = task.success_prob(m, decay)
        cost += reach * (m.cost(tin, tout, mode) + task.verifier_cost_usd)
        energy += reach * m.energy_j(tin, tout)
        if reach > TAIL_REACH:
            p95 += m.latency_p95_ms(tout)
        ps += reach * s
        psil += reach * (1 - s) * (1 - task.verifier_recall)
        reach *= (1 - s) * task.verifier_recall
    fail = reach * task.human_fallback_usd + psil * task.human_fallback_usd * REWORK_MULTIPLIER
    return Plan(task.id, [(m.id, d) for m, d in seq], mode, cost, ps, psil, reach, p95, energy, fail)


def check_constraints(plan: Plan, task: TaskType, models: list[Model], enforce: bool = True) -> Plan:
    why = []
    if plan.mode == "deferred":
        if any(m.deferred_turnaround_h() > task.deadline_h for m in models):
            why.append("deadline")
    elif plan.p95_ms > task.sla_p95_ms:
        why.append("latency SLA")
    if plan.p_success < task.min_success:
        why.append("accuracy SLA")
    if plan.expected_energy_j > task.energy_budget_j:
        why.append("energy budget")
    plan.feasible = not why
    plan.reason = "ok" if not why else "violates " + ", ".join(why)
    return plan


class Policy:
    name = "base"
    description = ""
    uses_scheduler = False

    def __init__(self, catalog: dict[str, Model]):
        self.catalog = catalog
        self._cache: dict = {}

    def plan(self, task: TaskType, deferred: bool = False) -> Plan:
        key = (task.id, deferred and self.uses_scheduler)
        if key not in self._cache:
            self._cache[key] = self._plan(task, deferred and self.uses_scheduler)
        return self._cache[key]

    def _plan(self, task: TaskType, deferred: bool) -> Plan:
        raise NotImplementedError

    def _finish(self, task, models, retries, mode="realtime"):
        p = evaluate(task, models, task.mean_in, task.mean_out, retries, mode)
        return check_constraints(p, task, models)

    def by_cost(self, task, tiers=None, realtime=True):
        ms = [m for m in self.catalog.values() if (tiers is None or m.tier in tiers)
              and (m.realtime_available or not realtime)]
        return sorted(ms, key=lambda m: m.cost(task.mean_in, task.mean_out))


class AlwaysFrontier(Policy):
    name = "always_frontier"
    description = "Baseline: every task goes to a frontier model (whichever frontier model is cheapest per completed task for that task type), one retry."

    def _plan(self, task, deferred):
        plans = [self._finish(task, [m], 1) for m in self.by_cost(task, {"frontier"})]
        return min(plans, key=lambda p: p.expected_total)


class AlwaysCheapest(Policy):
    name = "always_cheapest"
    description = "Every task goes to the cheapest model per task, up to two retries."

    def _plan(self, task, deferred):
        return self._finish(task, [self.by_cost(task)[0]], 2)


class StaticCascade(Policy):
    name = "static_cascade"
    description = "Fixed ladder for every task: cheapest small -> cheapest mid -> best frontier, verify between rungs."

    def _plan(self, task, deferred):
        small = self.by_cost(task, {"small", "open_small", "open_hosted"})[0]
        mid = self.by_cost(task, {"mid"})[0]
        frontier = AlwaysFrontier(self.catalog).plan(task).steps[0][0]
        return self._finish(task, [small, mid, self.catalog[frontier]], 1)


class OutcomeAware(Policy):
    name = "outcome_aware"
    description = ("Optimizer: searches every ladder of up to 3 models (+ optional retry) and picks the lowest expected "
                   "cost per completed task, counting the human cost of failures, that meets the latency SLA, accuracy "
                   "SLA and energy budget.")
    max_len = 3

    def __init__(self, catalog, objective: str = "fully_loaded"):
        super().__init__(catalog)
        self.objective = objective  # fully_loaded (default) | inference (AI-only cost per success)

    def score(self, p: Plan):
        return (p.expected_total if self.objective == "fully_loaded" else p.cost_per_success, p.p95_ms)

    def candidates(self, task, deferred):
        mode = "deferred" if deferred else "realtime"
        pool = self.by_cost(task, realtime=not deferred)
        if deferred:
            pool = [m for m in pool if m.supports_deferred() and m.deferred_turnaround_h() <= task.deadline_h]
        plans = []
        for n in range(1, self.max_len + 1):
            for combo in itertools.combinations(pool, n):  # pool sorted by cost -> ladders escalate in price
                for r in (0, 1):
                    p = evaluate(task, list(combo), task.mean_in, task.mean_out, r, mode)
                    plans.append(check_constraints(p, task, list(combo)))
        return plans

    def _plan(self, task, deferred):
        plans = self.candidates(task, deferred)
        if deferred and not any(p.feasible for p in plans):
            return self._plan(task, False)
        feasible = [p for p in plans if p.feasible]
        if feasible:
            return min(feasible, key=self.score)
        best = max(plans, key=lambda p: (p.p_success, -p.cost_per_success))
        best.reason = "no feasible ladder; fell back to highest success (" + best.reason + ")"
        return best


class OutcomeAwareScheduled(OutcomeAware):
    name = "outcome_aware+scheduler"
    description = ("Outcome-aware router plus a scheduler that moves deferrable jobs to batch APIs (50% list discount) "
                   "or idle owned GPU capacity off-peak, as long as the job's deadline allows.")
    uses_scheduler = True

    def _plan(self, task, deferred):
        realtime = super()._plan(task, False)
        if not deferred:
            return realtime
        later = super()._plan(task, True)
        # defer only when it is actually better for the business outcome
        return later if later.feasible and self.score(later) < self.score(realtime) else realtime


POLICIES = [AlwaysFrontier, AlwaysCheapest, StaticCascade, OutcomeAware, OutcomeAwareScheduled]
BASELINE = AlwaysFrontier.name


def build_policies(catalog) -> list[Policy]:
    return [P(catalog) for P in POLICIES]
