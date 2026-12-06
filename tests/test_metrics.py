import pytest
from inference_econ.metering import Ledger, LedgerRow, TaskOutcome, percentile, summarize, REWORK_MULTIPLIER
from inference_econ.simulate import run_simulation, generate_workload
from inference_econ.adapters import adapter_for, SimulatedAdapter, OpenAICompatibleAdapter
from inference_econ.catalog import load_catalog
from inference_econ.tasks import check_output


def test_percentile():
    v = list(range(1, 101))
    assert percentile(v, 50) == pytest.approx(50.5)
    assert percentile(v, 95) == pytest.approx(95.05)
    assert percentile([], 95) == 0.0
    assert percentile([7], 95) == 7


def _o(policy, status, cost, lat=1000, human=0.0, deferred=False):
    return TaskOutcome(0, "t", policy, status, 1, cost, lat, 3600.0, deferred, 2000, human)


def test_summary_cost_per_completed_and_savings():
    L = Ledger()
    L.outcomes += [_o("base", "success", 1.0), _o("base", "success", 1.0)]
    L.outcomes += [_o("new", "success", 0.2), _o("new", "human_fallback", 0.2, human=5.0)]
    for p, c in (("base", 1.0), ("base", 1.0), ("new", 0.2), ("new", 0.2)):
        L.add(LedgerRow(0, 0, "t", p, 1, "m", "x", "realtime", 10, 10, c, 1000, 3600, True, True, 9))
    s = summarize(L, "base")
    b, n = s["policies"]["base"], s["policies"]["new"]
    assert b["cost_per_completed_task"] == pytest.approx(1.0)
    assert n["cost_per_completed_task"] == pytest.approx(0.4)        # 0.4 spent / 1 success
    assert n["savings_vs_baseline_pct"] == pytest.approx(0.6)
    assert n["success_rate"] == 0.5
    assert n["fully_loaded_cost_per_task"] == pytest.approx((0.4 + 5.0) / 2)
    assert n["daily_savings_usd"] == pytest.approx(1.6)
    assert b["energy_kwh"] == pytest.approx(2 * 3600 / 3.6e6)


def test_deferred_tasks_excluded_from_latency_percentiles():
    L = Ledger()
    L.outcomes += [_o("p", "success", 0.1, lat=1000), _o("p", "success", 0.1, lat=9e7, deferred=True)]
    m = summarize(L, "p")["policies"]["p"]
    assert m["p95_latency_ms"] == 1000 and m["deferred_tasks"] == 1


@pytest.fixture(scope="module")
def sim():
    return run_simulation(3000, seed=7)


def test_simulation_is_deterministic():
    a = run_simulation(500, seed=3)["summary"]["policies"]
    b = run_simulation(500, seed=3)["summary"]["policies"]
    assert a == b


def test_ledger_reconciles_with_outcomes(sim):
    L = sim["ledger"]
    for p, m in sim["summary"]["policies"].items():
        assert sum(r.cost_usd for r in L.rows if r.policy == p) == pytest.approx(m["inference_cost_usd"])
        assert sum(r.policy == p for r in L.rows) == m["requests"]
        assert m["tasks"] == 3000


def test_outcome_aware_beats_frontier_in_simulation(sim):
    P = sim["summary"]["policies"]
    for name in ("outcome_aware", "outcome_aware+scheduler"):
        assert P[name]["cost_per_completed_task"] < 0.5 * P["always_frontier"]["cost_per_completed_task"]
        assert P[name]["fully_loaded_cost_per_task"] < P["always_frontier"]["fully_loaded_cost_per_task"]
        assert P[name]["fully_loaded_cost_per_task"] < P["always_cheapest"]["fully_loaded_cost_per_task"]
        assert P[name]["success_rate"] > P["always_cheapest"]["success_rate"]
    assert P["outcome_aware+scheduler"]["inference_cost_usd"] < P["outcome_aware"]["inference_cost_usd"]


def test_workload_mix():
    w = generate_workload(10000, seed=1)
    share = sum(t.type == "ticket_triage" for t in w) / len(w)
    assert 0.47 < share < 0.53


def test_adapter_selection_uses_env_only():
    m = load_catalog()["gpt-6-luna"]
    assert isinstance(adapter_for(m, env={}), SimulatedAdapter)
    a = adapter_for(m, env={"IE_OPENAI_BASE_URL": "http://x/v1", "IE_OPENAI_API_KEY": "k"})
    assert isinstance(a, OpenAICompatibleAdapter)


def test_real_success_checks():
    assert check_output("ticket_triage", "Billing")
    assert not check_output("ticket_triage", "I think billing?")
    assert check_output("contract_extraction", '{"governing_law":"NY","termination":"30d","liability_cap":"1x","renewal":"auto"}')
    assert not check_output("contract_extraction", '{"governing_law":"NY"}')
    assert check_output("research_summary", "A [1]. B [2].")
