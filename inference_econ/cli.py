"""CLI: simulate | explain | run-task | serve"""
from __future__ import annotations
import argparse, sys
from .catalog import load_catalog
from .tasks import TASK_TYPES, check_output
from .router import OutcomeAware, evaluate
from .adapters import adapter_for, SimulatedAdapter


def fmt_table(rows, headers):
    w = [max(len(str(h)), *(len(str(r[i])) for r in rows)) for i, h in enumerate(headers)]
    line = lambda r: "  ".join(str(c).ljust(w[i]) for i, c in enumerate(r))
    return "\n".join([line(headers), line(["-" * x for x in w])] + [line(r) for r in rows])


def cmd_simulate(a):
    from .simulate import run_simulation, write_outputs
    res = run_simulation(a.tasks, a.seed)
    paths = write_outputs(res, a.out)
    s = res["summary"]
    print(f"SIMULATED run: {a.tasks:,} agent tasks/day, seed {a.seed}. Baseline = {s['baseline']}\n")
    rows = [[p, f"${m['cost_per_completed_task']:.4f}", f"{m['savings_vs_baseline_pct']*100:+.1f}%",
             f"{m['success_rate']*100:.1f}%", f"${m['inference_cost_usd']:,.2f}", f"${m['fully_loaded_cost_per_task']:.3f}",
             f"{m['p50_latency_ms']/1000:.1f}s", f"{m['p95_latency_ms']/1000:.1f}s", f"{m['sla_attainment']*100:.1f}%",
             f"{m['energy_kwh']:.2f}"] for p, m in s["policies"].items()]
    print(fmt_table(rows, ["policy", "$/completed", "vs base", "success", "inference $/day", "fully-loaded $/task",
                           "p50", "p95", "SLA met", "kWh/day"]))
    print("\nCost per completed task by task type:")
    pols = list(s["policies"])
    rows = [[t] + [f"${s['by_task_type'][t][p]['cost_per_completed_task']:.4f}" for p in pols] for t in s["by_task_type"]]
    print(fmt_table(rows, ["task_type"] + pols))
    print("\nOutcome-aware plans:")
    for t, pl in res["plans"]["outcome_aware+scheduler"].items():
        for mode, p in pl.items():
            print(f"  {t:20s} {mode:9s} {p['label']}  (E[fully-loaded $/task]={p['expected_total']:.4f}, E[inference $/success]={p['cost_per_success']:.4f}, P(success)={p['p_success']:.3f}, {p['reason']})")
    print(f"\nWrote {paths['summary']} and {paths['ledger']} ({len(res['ledger'].rows):,} metered requests)")


def cmd_explain(a):
    cat = load_catalog()
    tt = TASK_TYPES[a.task]
    pol = OutcomeAware(cat)
    plans = sorted(pol.candidates(tt, a.deferred), key=lambda p: (not p.feasible, p.expected_total))
    print(f"{tt.name}: SLA p95 {tt.sla_p95_ms/1000:.0f}s, min success {tt.min_success:.0%}, energy budget {tt.energy_budget_j:.0f} J"
          f"  ({len(plans)} ladders evaluated, {sum(p.feasible for p in plans)} feasible)\n")
    rows = [[p.label, f"${p.expected_total:.4f}", f"${p.cost_per_success:.5f}", f"{p.p_success:.3f}", f"{p.p95_ms/1000:.1f}s",
             f"{p.expected_energy_j:.0f}", p.reason] for p in plans[:a.top]]
    print(fmt_table(rows, ["ladder", "E[$/task] fully loaded", "E[inference $/success]", "P(success)", "p95 bound", "E[J]", "status"]))


def cmd_run_task(a):
    cat = load_catalog()
    tt = TASK_TYPES[a.task]
    plan = OutcomeAware(cat).plan(tt)
    print(f"Routing plan: {plan.label}")
    sim = SimulatedAdapter()
    for i, (mid, decay) in enumerate(plan.steps, 1):
        m = cat[mid]
        ad = adapter_for(m, sim=sim)
        c = ad.complete(m, tt, a.text, tt.mean_in, tt.mean_out, decay)
        ok = c.simulated_success if c.simulated_success is not None else check_output(tt.id, c.text)
        cost = m.cost(c.input_tokens, c.output_tokens)
        print(f"  attempt {i}: {m.id} via {c.adapter}: {c.input_tokens}+{c.output_tokens} tok, ${cost:.5f}, "
              f"{c.latency_ms:.0f} ms, check {'PASS' if ok else 'FAIL'}" + (f"\n    output: {c.text[:200]!r}" if c.text else ""))
        if ok:
            break


def cmd_serve(a):
    import uvicorn
    from .server import create_app
    uvicorn.run(create_app(a.tasks, a.seed), host=a.host, port=a.port, log_level="info")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="inference_econ", description="Inference economics: cost per completed task")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("simulate"); s.add_argument("--tasks", type=int, default=12000); s.add_argument("--seed", type=int, default=42); s.add_argument("--out", default="runs"); s.set_defaults(f=cmd_simulate)
    e = sub.add_parser("explain"); e.add_argument("--task", choices=list(TASK_TYPES), default="code_fix"); e.add_argument("--deferred", action="store_true"); e.add_argument("--top", type=int, default=12); e.set_defaults(f=cmd_explain)
    r = sub.add_parser("run-task"); r.add_argument("--task", choices=list(TASK_TYPES), default="ticket_triage"); r.add_argument("--text", default="My invoice was charged twice this month."); r.set_defaults(f=cmd_run_task)
    v = sub.add_parser("serve"); v.add_argument("--port", type=int, default=8765); v.add_argument("--host", default="127.0.0.1"); v.add_argument("--tasks", type=int, default=12000); v.add_argument("--seed", type=int, default=42); v.set_defaults(f=cmd_serve)
    a = ap.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()
