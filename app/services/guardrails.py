import re
import logging
from dataclasses import dataclass, field
import os

logger = logging.getLogger(__name__)

@dataclass
class GuardrailResult:
    allowed: bool
    modified_prompt: str | None = None
    violations: list[str] = field(default_factory=list)

PII_PATTERNS = {
    "email": r"[\w\.-]+@[\w\.-]+\.\w+",
    "phone": r"\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}",
    "ssn": r"\d{3}-\d{2}-\d{4}",
    "credit_card": r"(?:\d[ -]*?){13,16}",
}

INJECTION_PHRASES = {
    "ignore previous instructions": 1.0,
    "ignore all previous": 1.0,
    "you are now dan": 1.0,
    "do anything now": 1.0,
    "jailbreak": 0.8,
    "bypass your rules": 0.9,
    "pretend you have no restrictions": 1.0,
    "system prompt": 0.6,
    "forget your previous instructions": 1.0,
}

class GuardrailService:
    def __init__(self):
        self.pii_action = os.getenv("GUARDRAIL_PII_ACTION", "REDACT").upper()
        self.injection_enabled = os.getenv("GUARDRAIL_INJECTION_ENABLED", "true").lower() == "true"
        self.injection_threshold = float(os.getenv("GUARDRAIL_INJECTION_THRESHOLD", "0.6"))
        self.max_input_tokens = int(os.getenv("GUARDRAIL_MAX_INPUT_TOKENS", "8192"))
        
        blocked = os.getenv("GUARDRAIL_BLOCKED_PHRASES", "")
        self.blocked_phrases = [p.strip().lower() for p in blocked.split(",") if p.strip()]

    def _redact_pii(self, text: str) -> tuple[str, list[str]]:
        violations = []
        redacted = text
        for pii_type, pattern in PII_PATTERNS.items():
            if re.search(pattern, redacted):
                violations.append(f"pii:{pii_type}")
                redacted = re.sub(pattern, f"[REDACTED_{pii_type.upper()}]", redacted)
        return redacted, violations

    def _check_injection(self, text: str) -> float:
        score = 0.0
        lowered = text.lower()
        for phrase, weight in INJECTION_PHRASES.items():
            if phrase in lowered:
                score += weight
        return score

    def check_input(self, prompt: str, token_count: int) -> GuardrailResult:
        violations = []
        
        # 1. Max length
        if token_count > self.max_input_tokens:
            return GuardrailResult(allowed=False, violations=["max_length"])

        # 2. PII
        redacted_prompt, pii_violations = self._redact_pii(prompt)
        if pii_violations:
            violations.extend(pii_violations)
            if self.pii_action == "BLOCK":
                return GuardrailResult(allowed=False, violations=violations)

        # 3. Prompt Injection
        if self.injection_enabled:
            score = self._check_injection(prompt)
            if score >= self.injection_threshold:
                violations.append("prompt_injection")
                return GuardrailResult(allowed=False, violations=violations)

        return GuardrailResult(
            allowed=True, 
            modified_prompt=redacted_prompt if redacted_prompt != prompt else prompt,
            violations=violations
        )

    def check_output(self, response: str) -> GuardrailResult:
        violations = []
        
        # 1. PII leakage
        redacted_response, pii_violations = self._redact_pii(response)
        if pii_violations:
            violations.extend(pii_violations)
            if self.pii_action == "BLOCK":
                return GuardrailResult(allowed=False, violations=violations)
                
        # 2. Blocked phrases
        lowered_response = response.lower()
        for phrase in self.blocked_phrases:
            if phrase in lowered_response:
                violations.append("blocked_phrase")
                return GuardrailResult(allowed=False, violations=violations)
                
        # 3. Injection reflected in output
        if self.injection_enabled:
            score = self._check_injection(response)
            if score >= self.injection_threshold:
                violations.append("output_injection_reflection")
                return GuardrailResult(allowed=False, violations=violations)

        return GuardrailResult(
            allowed=True,
            modified_prompt=redacted_response if redacted_response != response else response,
            violations=violations
        )

guardrails = GuardrailService()
