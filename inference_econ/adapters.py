"""Provider adapters. Simulated by default; real OpenAI-compatible endpoints via env vars.

To route a provider to a real endpoint set, e.g.:
  IE_OPENAI_BASE_URL=https://api.openai.com/v1   IE_OPENAI_API_KEY=sk-...
  IE_TOGETHER_BASE_URL=https://api.together.xyz/v1 IE_TOGETHER_API_KEY=...
  IE_SELF_HOSTED_BASE_URL=http://my-nim:8000/v1  (NVIDIA NIM / vLLM / TensorRT-LLM servers are OpenAI-compatible)
Any provider without both variables falls back to the simulated adapter.
"""
from __future__ import annotations
import json, math, os, random, time, urllib.request
from dataclasses import dataclass
from .catalog import Model
from .tasks import TaskType


@dataclass
class Completion:
    text: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    simulated_success: bool | None = None  # ground truth, only known in simulation
    adapter: str = "simulated"


class Adapter:
    name = "base"

    def complete(self, model: Model, task: TaskType, prompt: str, tin: int, tout: int,
                 decay: float = 1.0) -> Completion:
        raise NotImplementedError


class SimulatedAdapter(Adapter):
    """Samples latency (lognormal around the model's p50) and a true success outcome
    from the task's simulated success profile. Deterministic for a given rng."""
    name = "simulated"

    def __init__(self, rng: random.Random | None = None):
        self.rng = rng or random.Random(0)

    def complete(self, model, task, prompt, tin, tout, decay=1.0):
        lat = model.latency_p50_ms(tout) * math.exp(self.rng.gauss(0, model.latency_sigma))
        ok = self.rng.random() < task.success_prob(model, decay)
        return Completion(text="", input_tokens=tin, output_tokens=tout, latency_ms=lat,
                          simulated_success=ok, adapter=self.name)


class OpenAICompatibleAdapter(Adapter):
    """Calls POST {base_url}/chat/completions and meters real usage + wall-clock latency."""
    name = "openai_compatible"

    def __init__(self, base_url: str, api_key: str, timeout: float = 120):
        self.base_url, self.api_key, self.timeout = base_url.rstrip("/"), api_key, timeout

    def complete(self, model, task, prompt, tin, tout, decay=1.0):
        body = json.dumps({"model": model.api_model or model.id, "max_tokens": tout,
                           "messages": [{"role": "user", "content": prompt}]}).encode()
        req = urllib.request.Request(self.base_url + "/chat/completions", data=body, headers={
            "Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"})
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            data = json.loads(r.read())
        lat = (time.perf_counter() - t0) * 1000
        usage = data.get("usage", {})
        return Completion(text=data["choices"][0]["message"]["content"] or "",
                          input_tokens=usage.get("prompt_tokens", tin),
                          output_tokens=usage.get("completion_tokens", 0),
                          latency_ms=lat, adapter=self.name)


def adapter_for(model: Model, env=os.environ, sim: SimulatedAdapter | None = None) -> Adapter:
    key = model.provider.upper()
    base, api_key = env.get(f"IE_{key}_BASE_URL"), env.get(f"IE_{key}_API_KEY")
    if base and api_key:
        return OpenAICompatibleAdapter(base, api_key)
    return sim or SimulatedAdapter()
