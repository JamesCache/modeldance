"""Enterprise agent task types, their success checks and SIMULATED success profiles.

Every probability below is a SIMULATED ASSUMPTION chosen to be plausible for the
tier (frontier > mid > small), not a benchmark result. Replace with measured
pass rates from your own eval/production ledger before trusting any number.
"""
from __future__ import annotations
import json, re
from dataclasses import dataclass, field
from .catalog import Model

RETRY_DECAY = 0.6  # a retry on the same model succeeds at 0.6x the first-try rate (failures are correlated)


@dataclass(frozen=True)
class TaskType:
    id: str
    name: str
    success_check: str          # human-readable description of the verifier
    mix: float                  # share of daily workload
    mean_in: int
    mean_out: int
    tier_success: dict          # tier -> first-attempt true success probability (SIMULATED)
    verifier_recall: float      # share of real failures the automated check catches
    verifier_cost_usd: float    # cost of running the check (estimate)
    sla_p95_ms: float           # interactive latency SLA
    min_success: float          # accuracy SLA: required end-to-end success probability
    energy_budget_j: float      # per-task energy budget
    human_fallback_usd: float   # cost when a human must finish the task (estimate)
    deferrable_share: float = 0.0
    deadline_h: float = 0.0
    model_adjust: dict = field(default_factory=dict)

    def success_prob(self, m: Model, decay: float = 1.0) -> float:
        p = self.tier_success[m.tier] + self.model_adjust.get(m.id, 0.0)
        return max(0.0, min(0.999, p)) * decay


TASK_TYPES: dict[str, TaskType] = {t.id: t for t in [
    TaskType("ticket_triage", "Support ticket triage",
             "Label must be one of the allowed queues and match the gold label (spot-audited)",
             mix=0.50, mean_in=1200, mean_out=150,
             tier_success=dict(frontier=0.97, mid=0.955, small=0.91, open_hosted=0.92, open_small=0.86, open_self=0.92),
             verifier_recall=0.70, verifier_cost_usd=0.00002, sla_p95_ms=6000, min_success=0.93,
             energy_budget_j=1000, human_fallback_usd=1.50,
             model_adjust={"gpt-6.2-astra": 0.01}),
    TaskType("contract_extraction", "Contract clause extraction",
             "Output must be valid JSON with all required clause fields; values cross-checked against source spans",
             mix=0.20, mean_in=9000, mean_out=800,
             tier_success=dict(frontier=0.955, mid=0.925, small=0.80, open_hosted=0.86, open_small=0.70, open_self=0.86),
             verifier_recall=0.90, verifier_cost_usd=0.0001, sla_p95_ms=20000, min_success=0.92,
             energy_budget_j=8000, human_fallback_usd=6.00, deferrable_share=0.40, deadline_h=12,
             model_adjust={"gpt-6.2-astra": 0.01}),
    TaskType("code_fix", "Code fix (agentic patch)",
             "Patch must apply cleanly and the repo's unit tests must pass in a sandbox",
             mix=0.10, mean_in=14000, mean_out=2500,
             tier_success=dict(frontier=0.84, mid=0.70, small=0.40, open_hosted=0.55, open_small=0.25, open_self=0.55),
             verifier_recall=0.95, verifier_cost_usd=0.002, sla_p95_ms=120000, min_success=0.85,
             energy_budget_j=40000, human_fallback_usd=40.00,
             model_adjust={"gpt-6.2-astra": 0.01, "claude-opus-5.5": 0.02}),
    TaskType("research_summary", "Research summary",
             "Every claim must cite a source passage; citation checker + rubric judge",
             mix=0.20, mean_in=20000, mean_out=1500,
             tier_success=dict(frontier=0.94, mid=0.89, small=0.68, open_hosted=0.78, open_small=0.55, open_self=0.78),
             verifier_recall=0.75, verifier_cost_usd=0.0003, sla_p95_ms=60000, min_success=0.90,
             energy_budget_j=15000, human_fallback_usd=12.00, deferrable_share=0.60, deadline_h=24,
             model_adjust={"gpt-6.2-astra": 0.01, "gemini-4-carbon": 0.01}),
]}

# ---- Real success checks, used when a live adapter returns text ----------------
TRIAGE_QUEUES = {"billing", "technical", "account", "sales", "abuse"}
CONTRACT_FIELDS = {"governing_law", "termination", "liability_cap", "renewal"}


def check_output(task_id: str, text: str) -> bool:
    text = (text or "").strip()
    if task_id == "ticket_triage":
        return text.lower().strip(" .\"'") in TRIAGE_QUEUES
    if task_id == "contract_extraction":
        try:
            obj = json.loads(text[text.find("{"): text.rfind("}") + 1])
        except Exception:
            return False
        return isinstance(obj, dict) and CONTRACT_FIELDS <= set(obj)
    if task_id == "research_summary":
        return len(re.findall(r"\[\d+\]", text)) >= 2
    if task_id == "code_fix":
        return "diff --git" in text or text.startswith("---")  # real check = run tests in sandbox
    return bool(text)
