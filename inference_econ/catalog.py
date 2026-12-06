"""Model catalog: prices (sourced or estimated), latency and energy estimates."""
from __future__ import annotations
import json, math
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_CATALOG = Path(__file__).resolve().parent.parent / "data" / "catalog.json"
Z95 = 1.645  # one-sided 95th percentile of a standard normal
INPUT_ENERGY_RATIO = 1 / 8  # prefill energy per input token vs decode per output token (estimate)


@dataclass(frozen=True)
class Model:
    id: str
    provider: str
    tier: str
    input_per_mtok: float
    output_per_mtok: float
    batch_discount: float = 0.0
    offpeak_discount: float = 0.0
    realtime_available: bool = True
    price_status: str = "estimate"
    price_source: str | None = None
    price_checked: str | None = None
    price_note: str = ""
    ttft_ms: float = 500
    tokens_per_sec: float = 100
    latency_sigma: float = 0.3
    energy_j_per_out_token: float = 1.0
    api_model: str = ""

    def cost(self, tin: int, tout: int, mode: str = "realtime") -> float:
        """USD for one request. mode='deferred' applies the batch API discount
        (API models) or the off-peak discount (owned capacity)."""
        mult = 1.0
        if mode == "deferred":
            mult = 1.0 - max(self.batch_discount, self.offpeak_discount)
        return (tin * self.input_per_mtok + tout * self.output_per_mtok) / 1e6 * mult

    def supports_deferred(self) -> bool:
        return self.batch_discount > 0 or self.offpeak_discount > 0

    def deferred_turnaround_h(self) -> float:
        """Batch APIs target completion within 24h; owned off-peak capacity drains overnight."""
        return 8.0 if self.offpeak_discount > 0 else 24.0

    def latency_p50_ms(self, tout: int) -> float:
        return self.ttft_ms + tout / self.tokens_per_sec * 1000

    def latency_p95_ms(self, tout: int) -> float:
        return self.latency_p50_ms(tout) * math.exp(Z95 * self.latency_sigma)

    def energy_j(self, tin: int, tout: int) -> float:
        e = self.energy_j_per_out_token
        return tout * e + tin * e * INPUT_ENERGY_RATIO

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def load_catalog(path: str | Path = DEFAULT_CATALOG) -> dict[str, Model]:
    data = json.loads(Path(path).read_text())
    fields = Model.__dataclass_fields__
    return {m["id"]: Model(**{k: v for k, v in m.items() if k in fields}) for m in data["models"]}
