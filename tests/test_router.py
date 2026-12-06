import math
import pytest
from inference_econ.catalog import load_catalog
from inference_econ.tasks import TASK_TYPES, RETRY_DECAY
from inference_econ.router import (evaluate, check_constraints, AlwaysFrontier, AlwaysCheapest,
                                   StaticCascade, OutcomeAware, OutcomeAwareScheduled)

CAT = load_catalog()
T = TASK_TYPES


def test_catalog_labels_every_price():
    for m in CAT.values():
        assert m.price_status in ("sourced", "estimate")
        if m.price_status == "sourced":
            assert m.price_source.startswith("https://") and m.price_checked
    assert any(m.price_status == "estimate" for m in CAT.values())


def test_cost_math_and_batch_discount():
    m = CAT["claude-opus-5.5"]  # $4 in / $20 out per 1M
    assert m.cost(1_000_000, 0) == pytest.approx(4.0)
    assert m.cost(0, 1_000_000) == pytest.approx(20.0)
    assert m.cost(1_000_000, 1_000_000, "deferred") == pytest.approx(12.0)


def test_single_model_ladder_closed_form():
    t, m = T["ticket_triage"], CAT["gpt-6-luna"]
    p = evaluate(t, [m], 1000, 100)
    s = t.success_prob(m)
    assert p.p_success == pytest.approx(s)
    assert p.p_silent == pytest.approx((1 - s) * (1 - t.verifier_recall))
    assert p.p_human == pytest.approx((1 - s) * t.verifier_recall)
    assert p.p_success + p.p_silent + p.p_human == pytest.approx(1.0)
    assert p.expected_cost == pytest.approx(m.cost(1000, 100) + t.verifier_cost_usd)


def test_escalation_only_paid_when_check_fails():
    t, a, b = T["code_fix"], CAT["gpt-oss-120b@together"], CAT["claude-opus-5.5"]
    p = evaluate(t, [a, b], 14000, 2500)
    reach_b = (1 - t.success_prob(a)) * t.verifier_recall
    expected = a.cost(14000, 2500) + t.verifier_cost_usd + reach_b * (b.cost(14000, 2500) + t.verifier_cost_usd)
    assert p.expected_cost == pytest.approx(expected)
    assert p.p_success == pytest.approx(t.success_prob(a) + reach_b * t.success_prob(b))
    assert p.p_success + p.p_silent + p.p_human == pytest.approx(1.0)


def test_retry_decay_applied():
    t, m = T["research_summary"], CAT["gpt-6-luna"]
    p = evaluate(t, [m], 1000, 100, retries_on_last=1)
    assert p.steps == [(m.id, 1.0), (m.id, RETRY_DECAY)]


def test_constraints_flag_latency_and_accuracy():
    t = T["ticket_triage"]
    slow = check_constraints(evaluate(t, [CAT["gpt-6.2-astra"]], t.mean_in, t.mean_out), t, [CAT["gpt-6.2-astra"]])
    assert not slow.feasible and "latency SLA" in slow.reason
    weak = check_constraints(evaluate(t, [CAT["qwen3.5-9b@together"]], t.mean_in, t.mean_out), t, [CAT["qwen3.5-9b@together"]])
    assert not weak.feasible and "accuracy SLA" in weak.reason


@pytest.mark.parametrize("tid", list(T))
def test_outcome_aware_is_feasible_and_optimal(tid):
    t = T[tid]
    pol = OutcomeAware(CAT)
    best = pol.plan(t)
    assert best.feasible
    assert best.p_success >= t.min_success and best.p95_ms <= t.sla_p95_ms and best.expected_energy_j <= t.energy_budget_j
    # no feasible candidate beats it on the objective
    assert all(best.expected_total <= c.expected_total + 1e-12 for c in pol.candidates(t, False) if c.feasible)


@pytest.mark.parametrize("tid", list(T))
def test_outcome_aware_beats_baselines_on_expected_objective(tid):
    t = T[tid]
    oa = OutcomeAware(CAT).plan(t)
    for P in (AlwaysFrontier, AlwaysCheapest, StaticCascade):
        other = P(CAT).plan(t)
        if other.feasible:
            assert oa.expected_total <= other.expected_total + 1e-12


def test_inference_objective_variant():
    t = T["code_fix"]
    pol = OutcomeAware(CAT, objective="inference")
    best = pol.plan(t)
    assert all(best.cost_per_success <= c.cost_per_success + 1e-12 for c in pol.candidates(t, False) if c.feasible)


def test_realtime_never_uses_offpeak_only_capacity():
    for t in T.values():
        for step, _ in OutcomeAware(CAT).plan(t).steps:
            assert CAT[step].realtime_available


def test_scheduler_respects_deadline_and_only_defers_when_better():
    pol = OutcomeAwareScheduled(CAT)
    for t in T.values():
        p = pol.plan(t, deferred=True)
        rt = pol.plan(t, deferred=False)
        assert p.expected_total <= rt.expected_total + 1e-12
        if p.mode == "deferred":
            assert all(CAT[m].deferred_turnaround_h() <= t.deadline_h for m, _ in p.steps)
    # research summaries (24h deadline) are eligible for 24h batch APIs; 12h contract jobs are not
    assert pol.plan(T["research_summary"], deferred=True).mode == "deferred"
    assert all(CAT[m].provider == "self_hosted" for m, _ in pol.candidates(T["contract_extraction"], True)[0].steps)
