import time
from threading import Lock
from typing import Tuple

from app.models.models import Model, ModelCost

class ModelStats:
    def __init__(self, alpha: float = 0.2):
        self.alpha = alpha
        self.ewma_latency_ms: float = 500.0  # Default initial assumption
        self.active_requests: int = 0
        self._lock = Lock()

    def add_active_request(self):
        with self._lock:
            self.active_requests += 1

    def remove_active_request(self):
        with self._lock:
            if self.active_requests > 0:
                self.active_requests -= 1

    def record_latency(self, latency_ms: float):
        with self._lock:
            self.ewma_latency_ms = (self.alpha * latency_ms) + ((1 - self.alpha) * self.ewma_latency_ms)

    def get_score(self) -> float:
        with self._lock:
            return self.ewma_latency_ms * (1 + self.active_requests)

class LoadBalancer:
    def __init__(self):
        self.stats: dict[str, ModelStats] = {}
        self._lock = Lock()

    def _get_stats(self, model_name: str) -> ModelStats:
        with self._lock:
            if model_name not in self.stats:
                self.stats[model_name] = ModelStats()
            return self.stats[model_name]

    def add_active_request(self, model_name: str):
        self._get_stats(model_name).add_active_request()

    def remove_active_request(self, model_name: str):
        self._get_stats(model_name).remove_active_request()

    def record_latency(self, model_name: str, latency_ms: float):
        self._get_stats(model_name).record_latency(latency_ms)

    def pick_model(self, candidates: list[Tuple[Model, ModelCost]]) -> Tuple[Model, ModelCost]:
        """Picks the model with the lowest EWMA latency + active requests score."""
        if not candidates:
            raise ValueError("No candidate models provided")
        
        if len(candidates) == 1:
            return candidates[0]

        best_candidate = candidates[0]
        best_score = float('inf')

        for candidate in candidates:
            model, _ = candidate
            score = self._get_stats(model.name).get_score()
            if score < best_score:
                best_score = score
                best_candidate = candidate

        return best_candidate

load_balancer = LoadBalancer()
