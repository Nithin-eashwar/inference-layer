import time
import logging
from enum import Enum
from threading import Lock

logger = logging.getLogger(__name__)

class CircuitBreakerState(Enum):
    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"

class CircuitBreaker:
    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout: float = 60.0,
        success_threshold: int = 2
    ):
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.success_threshold = success_threshold

        self._state = CircuitBreakerState.CLOSED
        self._failures = 0
        self._successes = 0
        self._last_failure_time = 0.0
        self._lock = Lock()

    @property
    def state(self) -> CircuitBreakerState:
        with self._lock:
            if self._state == CircuitBreakerState.OPEN:
                if time.time() - self._last_failure_time >= self.recovery_timeout:
                    self._state = CircuitBreakerState.HALF_OPEN
                    self._successes = 0
                    logger.info("Circuit breaker transitioned to HALF_OPEN")
            return self._state

    def can_execute(self) -> bool:
        state = self.state
        return state in (CircuitBreakerState.CLOSED, CircuitBreakerState.HALF_OPEN)

    def record_success(self, model_name: str):
        with self._lock:
            if self._state == CircuitBreakerState.HALF_OPEN:
                self._successes += 1
                if self._successes >= self.success_threshold:
                    self._state = CircuitBreakerState.CLOSED
                    self._failures = 0
                    self._successes = 0
                    logger.info(f"Circuit breaker for {model_name} reset to CLOSED")
            elif self._state == CircuitBreakerState.CLOSED:
                self._failures = 0

    def record_failure(self, model_name: str):
        with self._lock:
            self._failures += 1
            self._last_failure_time = time.time()
            if self._state == CircuitBreakerState.HALF_OPEN:
                self._state = CircuitBreakerState.OPEN
                logger.warning(f"Circuit breaker for {model_name} returned to OPEN from HALF_OPEN")
            elif self._state == CircuitBreakerState.CLOSED and self._failures >= self.failure_threshold:
                self._state = CircuitBreakerState.OPEN
                logger.error(f"Circuit breaker for {model_name} tripped OPEN after {self._failures} failures")

class CircuitBreakerManager:
    def __init__(self):
        self.breakers: dict[str, CircuitBreaker] = {}
        self._lock = Lock()

    def get_breaker(self, model_name: str) -> CircuitBreaker:
        with self._lock:
            if model_name not in self.breakers:
                self.breakers[model_name] = CircuitBreaker()
            return self.breakers[model_name]

circuit_breaker_manager = CircuitBreakerManager()
