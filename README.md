# ModelDance

> Seamless AI model interchange at the click of a button.
> Cost per completed task, not cost per token.

**Site:** [https://jamescache.github.io/modeldance/](https://jamescache.github.io/modeldance/)

ModelDance is a control plane for routing, evaluating, and governing models across providers and private
deployments through a single API, so teams can change models without vendor lock-in. This v0 is the
outcome-aware routing and metering core: it measures, routes and schedules inference against **cost per
successfully completed task**, and includes a dashboard for routing policies and cost analytics.
Evaluation and governance come next.

This prototype also answers startup request #13 from *My 2027 Requests for Startups*:
**"Inference Economics as Infrastructure."**

**Everything in the results below is a SIMULATION.** Token list prices come from provider pricing pages
(checked 2026-12-06, links in `data/catalog.json`) except where marked *estimate*. Latency, energy, task
success probabilities, verifier recall and human-fallback costs are assumptions. See "What's real vs simulated".

## The idea in one paragraph
Every agent task is run as a *ladder*: try a model, run the task's own success check (schema validation,
unit tests, citation check...), and escalate only when the check fails. For each candidate ladder the
optimizer computes, in closed form, P(success), P(silent failure), expected inference cost, a conservative
p95 latency bound and expected energy. It then picks the ladder with the lowest **fully loaded expected cost
per task** (inference + verification + the human cost of failures) that meets the task's latency SLA,
accuracy SLA and energy budget. A scheduler moves deferrable jobs to batch APIs (50% list discount) or idle
owned GPUs off-peak when the deadline allows. Every call is metered into a ledger.

## Architecture
```
data/catalog.json          model catalog: list prices + source URL/date, batch discounts, latency & energy estimates
inference_econ/
  catalog.py               Model: cost(), latency p50/p95, energy model
  tasks.py                 task types: token profile, success check, SIMULATED success-by-tier, SLAs, energy budget,
                           human-fallback cost; real output checkers for live mode
  router.py                closed-form ladder evaluator + policies:
                             always_frontier (baseline) | always_cheapest | static_cascade |
                             outcome_aware (optimizer) | outcome_aware+scheduler
  adapters.py              Adapter interface; SimulatedAdapter (default); OpenAICompatibleAdapter (env-configured)
  metering.py              per-request LedgerRow, TaskOutcome, metrics (cost/completed, success, p50/p95, SLA, kWh, savings)
  simulate.py              synthetic enterprise workload (12k agent tasks/day) through every policy, common random numbers
  server.py + static/      FastAPI dashboard + JSON API (/api/summary, /api/ledger, POST /api/simulate)
  cli.py                   simulate | explain | run-task | serve
tests/                     pytest: router math, constraints, optimality, scheduler, metrics, ledger reconciliation
```

## Run it
```bash
cd /workspace/inference-econ
python3 -m venv venv && ./venv/bin/pip install -r requirements.txt
./venv/bin/python -m inference_econ simulate                   # comparison table, writes runs/latest.json + runs/ledger.csv
./venv/bin/python -m inference_econ explain --task code_fix    # every ladder the optimizer considered, ranked
./venv/bin/python -m inference_econ run-task --task ticket_triage --text "I was charged twice"
./venv/bin/python -m inference_econ serve --port 8765          # dashboard at http://127.0.0.1:8765
./venv/bin/python -m pytest -q
./scripts/screenshot.sh                                        # headless Chrome PNGs -> screenshots-kept/
```
No API keys are needed. To send a provider's traffic to a real endpoint, set both variables for it
(any OpenAI-compatible server works, including NVIDIA NIM, vLLM or TensorRT-LLM):
```bash
export IE_OPENAI_BASE_URL=https://api.openai.com/v1  IE_OPENAI_API_KEY=...
export IE_TOGETHER_BASE_URL=https://api.together.xyz/v1 IE_TOGETHER_API_KEY=...
export IE_SELF_HOSTED_BASE_URL=http://my-nim:8000/v1 IE_SELF_HOSTED_API_KEY=...
```
`run-task` then calls the real model, meters real tokens and wall-clock latency, and applies the task's real
success check (`tasks.check_output`). Anthropic/Google native APIs need their own adapter (or an
OpenAI-compatible gateway). `simulate` always uses the simulated adapter.

## Headline results (SIMULATED, 12,000 tasks/day, seed 42)
| policy | inference $ per completed task | vs baseline | fully loaded $ per task | vs baseline | success | inference $/day | latency SLA met | kWh/day (est.) |
|---|---|---|---|---|---|---|---|---|
| always_frontier (baseline) | $0.0574 | — | $0.490 | — | 97.7% | $673.08 | 78.6% | 25.8 |
| always_cheapest | $0.0026 | −95.5% | $2.527 | **+415.8%** | 87.9% | $27.26 | 99.1% | 3.1 |
| static_cascade | $0.0072 | −87.5% | $0.677 | +38.2% | 95.8% | $82.75 | 98.2% | 5.6 |
| outcome_aware | $0.0087 | −84.9% | $0.446 | −8.9% | 97.6% | $101.49 | 97.7% | 6.5 |
| **outcome_aware+scheduler** | **$0.0076** | **−86.7%** | **$0.444** | **−9.4%** | 97.6% | $89.39 | 97.4% | 6.9 |

Reading it: the router keeps frontier-level success (97.6% vs 97.7%) while cutting inference spend ~87%
(~$213k/yr at this volume) and raising latency-SLA attainment from 78.6% to 97.4%. The cheapest-per-token
policy *looks* best on AI-only cost but is 5x worse fully loaded once failed tasks land on humans, which
is the whole thesis: cost per token is the wrong metric.

## What's real vs simulated
| item | status |
|---|---|
| Token list prices for OpenAI, Anthropic, Google, Together models | **Sourced** from the providers' public pricing pages, checked 2026-12-06 (URL per model in the catalog and dashboard). Gemini 3.8 Flash's listed price rises on 2027-01-01. |
| Batch discounts (50%) for OpenAI/Anthropic/Google | **Sourced** from the same pages. Together batch discount not verified, so not applied. |
| Self-hosted Nemotron on owned GPUs: price and off-peak discount | **Estimate** (amortized GPU cost), only offered to the scheduler off-peak |
| Latency (TTFT, tokens/sec, variance) | **Estimate** per tier |
| Energy per token | **Estimate**, order of magnitude only; no provider publishes it |
| Task success probabilities, retry decay, verifier recall | **Simulated assumptions**, not benchmarks |
| Human fallback / rework costs | **Estimate** |
| Workload mix and arrival curve | **Synthetic** |

## Next steps toward a real pilot
1. Shadow mode with one design partner: tap their agent gateway / OpenTelemetry traces, fill the ledger with real tokens, latency and outcomes, no routing changes.
2. Replace simulated success tables with measured pass rates per (task type, model) from their evals and production checks; keep them updated online (bandit-style exploration on a small traffic slice).
3. Native adapters for Anthropic, Gemini, Bedrock and Azure plus NIM/Triton telemetry (real GPU utilization and power via DCGM) for owned capacity.
4. Capacity- and rate-limit-aware scheduling (queueing model, reserved vs on-demand vs spot GPU), and caching-aware pricing.
5. Finance view: cost per completed task by business unit/agent, budgets and alerts, chargeback.
