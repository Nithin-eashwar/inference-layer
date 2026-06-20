import asyncio
from decimal import Decimal
from functools import lru_cache
import json
import re
from time import time
from typing import AsyncGenerator, Tuple

from fastapi import APIRouter, Depends, Header, HTTPException, logger
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
import tiktoken

from app.models.models import ApiKey, ChatHistory, Credits, Model, ModelCost
from app.db.session import get_db
from app.schemas.schemas import ChatRequest, ChatResponse
from app.services.semantic_cache import get_semantic_cache_service
from app.services.circuit_breaker import circuit_breaker_manager
from app.services.load_balancer import load_balancer
from app.services.llm_client import get_provider, ProviderException
from app.services.rate_limiter import rate_limiter
from app.services.guardrails import guardrails

router = APIRouter(prefix="/proxy", tags=["proxy"])

MIN_REQUIRED_CREDITS = Decimal("1.00")
ONE_MILLION = Decimal("1000000")
DEFAULT_TOKEN_ENCODING = "cl100k_base"

CHATML_MODEL_PREFIXES = (
    "gpt-4",
    "gpt-3.5-turbo",
    "gpt-4o",
    "o1",
    "o3",
)

HIGH_SIGNAL_QUESTION_WORDS = {
    "explain",
    "compare",
    "analyze",
    "design",
    "describe",
    "evaluate",
}

LOW_SIGNAL_QUESTION_WORDS = {
    "why",
    "how",
    "what",
    "when",
    "where",
    "which",
    "who",
}

REASONING_PHRASES = {
    "step by step",
    "trade offs",
    "trade-offs",
    "pros and cons",
    "root cause",
    "explain why",
    "reason about",
    "think through",
    "edge cases",
    "implementation plan",
}

HEURISTIC_WEIGHTS = {
    "token_count": 0.25,
    "question_depth": 0.2,
    "context_pressure": 0.1,
    "structural_markers": 0.15,
    "reasoning_keywords": 0.3,
}


def count_question_starts(prompt: str) -> float:
    # Count question words only when they start a sentence/segment.
    segments = re.split(r"(?<=[.!?])\s+|\n+", prompt.lower())
    score = 0.0
    for segment in segments:
        cleaned = segment.strip()
        if not cleaned:
            continue
        cleaned = re.sub(r"^[-*\d\.)\s\"'`]+", "", cleaned)
        first_word_match = re.match(r"([a-zA-Z]+)", cleaned)
        if not first_word_match:
            continue
        first_word = first_word_match.group(1)
        if first_word in HIGH_SIGNAL_QUESTION_WORDS:
            score += 1.0
        elif first_word in LOW_SIGNAL_QUESTION_WORDS:
            score += 0.5
    return score


@lru_cache(maxsize=64)
def get_token_encoder(model_name: str | None) -> tiktoken.Encoding:
    if model_name:
        try:
            return tiktoken.encoding_for_model(model_name)
        except KeyError:
            logger.warning(
                f"No direct tiktoken mapping for model '{model_name}', falling back to {DEFAULT_TOKEN_ENCODING}"
            )
    return tiktoken.get_encoding(DEFAULT_TOKEN_ENCODING)


def count_text_tokens(text: str, model_name: str | None = None) -> int:
    encoder = get_token_encoder(model_name)
    return len(encoder.encode(text))


def should_apply_chatml_rules(model_name: str | None) -> bool:
    if not model_name:
        return False
    lowered = model_name.lower()
    return any(lowered.startswith(prefix) for prefix in CHATML_MODEL_PREFIXES)


def count_input_tokens(req: ChatRequest, model_name: str | None = None) -> int:
    encoder = get_token_encoder(model_name)

    # ChatML overhead constants from OpenAI token accounting guidance.
    if should_apply_chatml_rules(model_name):
        tokens_per_message = 3
        tokens_per_name = 1
        total = 0
        for message in req.messages:
            total += tokens_per_message
            total += len(encoder.encode(message.role))
            total += len(encoder.encode(message.content))
            if getattr(message, "name", None):
                total += tokens_per_name

        # Assistant priming tokens.
        total += 3
        return total

    serialized_messages = "\n".join(
        f"role:{message.role}\ncontent:{message.content}"
        for message in req.messages
    )
    return count_text_tokens(serialized_messages, model_name)


def normalize(value: float, min_val: float, max_val: float) -> float:
    if value <= min_val:
        return 0.0
    if value >= max_val:
        return 1.0
    return (value - min_val) / (max_val - min_val)


def extract_prompt_text(req: ChatRequest) -> str:
    user_messages = [
        m.content.strip()
        for m in req.messages
        if m.role.lower() == "user" and m.content.strip()
    ]
    if not user_messages:
        raise HTTPException(
            status_code=422,
            detail="At least one non-empty user message is required",
        )
    return "\n".join(user_messages)


def compute_complexity_score(prompt: str) -> float:
    lowered = prompt.lower()

    token_count = count_text_tokens(prompt)
    token_score = normalize(float(token_count), 20.0, 1600.0)

    question_marks = prompt.count("?")
    question_word_score = count_question_starts(prompt)
    question_depth_raw = min(10.0, float(question_marks) + question_word_score)
    question_depth_score = normalize(question_depth_raw, 0.0, 6.0)

    context_markers = [
        "as above",
        "as discussed",
        "previous",
        "earlier",
        "before",
        "continue",
        "based on",
        "from the conversation",
    ]
    context_hits = sum(1 for marker in context_markers if marker in lowered)
    context_pressure_score = normalize(float(context_hits), 0.0, 5.0)

    bullet_lines = sum(1 for line in prompt.splitlines() if re.match(r"^\s*([-*]|\d+\.)\s+", line))
    code_fence_hits = prompt.count("```") // 2
    structural_raw = min(8.0, float(bullet_lines) + (code_fence_hits * 2.0))
    structural_score = normalize(structural_raw, 0.0, 6.0)

    phrase_hits = sum(1 for p in REASONING_PHRASES if p in lowered)
    reasoning_score = normalize(float(phrase_hits), 0.0, 4.0)

    weighted = (
        HEURISTIC_WEIGHTS["token_count"] * token_score
        + HEURISTIC_WEIGHTS["question_depth"] * question_depth_score
        + HEURISTIC_WEIGHTS["context_pressure"] * context_pressure_score
        + HEURISTIC_WEIGHTS["structural_markers"] * structural_score
        + HEURISTIC_WEIGHTS["reasoning_keywords"] * reasoning_score
    )
    return max(0.0, min(1.0, weighted))


async def select_model_for_request(payload: ChatRequest, db: AsyncSession, prompt: str) -> tuple[Model, ModelCost, str | None]:
    requested_model = (payload.model or "auto").strip()
    if requested_model and requested_model.lower() != "auto":
        model_stmt = (
            select(Model, ModelCost)
            .join(ModelCost, ModelCost.model_id == Model.id)
            .where(Model.name == requested_model)
        )
        row = (await db.execute(model_stmt)).one_or_none()
        if not row:
            raise HTTPException(status_code=404, detail="Requested model not found")
        return row[0], row[1], None

    rows = (
        await db.execute(
            select(Model, ModelCost)
            .join(ModelCost, ModelCost.model_id == Model.id)
            .order_by(ModelCost.input_cost_per1M.asc(), ModelCost.output_cost_per1M.asc())
        )
    ).all()
    if not rows:
        raise HTTPException(status_code=500, detail="No routable models with pricing found")

    complexity = compute_complexity_score(prompt)
    n = len(rows)
    index = min(n - 1, int(complexity * n))

    candidates = []
    primary_candidate_name = rows[index][0].name

    for i in range(index, n):
        cb = circuit_breaker_manager.get_breaker(rows[i][0].name)
        if cb.can_execute():
            candidates.append(rows[i])
        if len(candidates) >= 2:
            break

    if not candidates:
        raise HTTPException(status_code=503, detail="All suitable models are currently unavailable (circuit breakers open)")

    selected_model, selected_cost = load_balancer.pick_model(candidates)
    fallback_model_name = selected_model.name if selected_model.name != primary_candidate_name else None

    logger.info(f"Auto-routing selected model {selected_model.name} (fallback: {fallback_model_name}) based on complexity score {complexity:.4f}")
    return selected_model, selected_cost, fallback_model_name


def compute_transaction_cost(
    input_tokens: int,
    output_tokens: int,
    model_cost: ModelCost,
) -> Decimal:
    input_rate = Decimal(str(model_cost.input_cost_per1M))
    output_rate = Decimal(str(model_cost.output_cost_per1M))
    input_cost = (Decimal(input_tokens) / ONE_MILLION) * input_rate
    output_cost = (Decimal(output_tokens) / ONE_MILLION) * output_rate
    return (input_cost + output_cost).quantize(Decimal("0.0001"))


def format_sse_message(payload: dict, event: str | None = None) -> str:
    lines: list[str] = []
    if event:
        lines.append(f"event: {event}")

    encoded_payload = json.dumps(payload, ensure_ascii=True)
    for line in encoded_payload.splitlines():
        lines.append(f"data: {line}")

    return "\n".join(lines) + "\n\n"





@router.post("/chat", response_model=ChatResponse)
async def chat(
    payload: ChatRequest,
    x_api_key: str = Header(..., alias="X-API-Key"),
    db: AsyncSession = Depends(get_db),
):
    try:
        prompt_text = extract_prompt_text(payload)

        # 1) Validate API key
        api_key_stmt = select(ApiKey).where(
            ApiKey.api_key == x_api_key,
            ApiKey.enabled.is_(True),
            ApiKey.deleted.is_(False),
        )
        api_key_obj = (await db.execute(api_key_stmt)).scalar_one_or_none()
        if not api_key_obj:
            raise HTTPException(status_code=401, detail="Invalid or disabled API key")

        # Rate Limiting (RPM)
        rpm_allowed, _ = await rate_limiter.check_rpm(api_key_obj.user_id)
        if not rpm_allowed:
            raise HTTPException(
                status_code=429, 
                detail="Too Many Requests",
                headers={"Retry-After": "60", "X-RateLimit-Limit-RPM": str(await rate_limiter.get_rpm_limit()), "X-RateLimit-Remaining-RPM": "0"}
            )

        # 2) Lock credits row and ensure minimum available balance
        credits_stmt = (
            select(Credits)
            .where(Credits.user_id == api_key_obj.user_id)
            .with_for_update()
        )
        credits_row = (await db.execute(credits_stmt)).scalar_one_or_none()
        if not credits_row:
            raise HTTPException(status_code=403, detail="Credits record not found")

        current_balance = Decimal(str(credits_row.credits))
        if current_balance < MIN_REQUIRED_CREDITS:
            raise HTTPException(status_code=402, detail="Insufficient credits")

        # 3) Resolve model and pricing (explicit model or heuristic auto-routing)
        model_obj, model_cost, fallback_model = await select_model_for_request(payload, db, prompt_text)

        if not model_cost:
            raise HTTPException(status_code=500, detail="Model pricing not configured")

        # Rate Limiting (TPM)
        input_tokens_estimate = count_input_tokens(payload, model_obj.name)
        tpm_allowed, _ = await rate_limiter.check_tpm(api_key_obj.user_id, input_tokens_estimate)
        if not tpm_allowed:
            raise HTTPException(
                status_code=429,
                detail="Too Many Tokens",
                headers={"Retry-After": "60", "X-RateLimit-Limit-TPM": str(await rate_limiter.get_tpm_limit()), "X-RateLimit-Remaining-TPM": "0"}
            )

        # Input Guardrails
        guard_in = guardrails.check_input(prompt_text, input_tokens_estimate)
        if not guard_in.allowed:
            if "max_length" in guard_in.violations:
                raise HTTPException(status_code=413, detail="Payload Too Large")
            raise HTTPException(status_code=400, detail=f"Request blocked by guardrails: {', '.join(guard_in.violations)}")
        
        pii_redacted = (prompt_text != guard_in.modified_prompt)
        prompt_text = guard_in.modified_prompt
        guardrail_violations = guard_in.violations

        if pii_redacted:
            for m in payload.messages:
                if m.role.lower() == "user":
                    m.content = guardrails._redact_pii(m.content)[0]

        # 4) Check semantic cache first; call LLM only on miss
        semantic_cache = get_semantic_cache_service()
        cache_hit = await semantic_cache.lookup_async(
            prompt=prompt_text,
            user_id=api_key_obj.user_id,
            model_name=model_obj.name,
        )

        if cache_hit:
            response_text = cache_hit.response
            input_tokens = 0
            output_tokens = 0
            transaction_cost = Decimal("0.0000")
            logger.info(f"Semantic cache hit for user={api_key_obj.user_id}, distance={cache_hit.distance:.4f}")
        else:
            provider = get_provider(model_obj.name)
            load_balancer.add_active_request(model_obj.name)
            start_time = time()
            try:
                response_text, input_tokens, output_tokens = await provider.complete(payload, model_obj.name)
                latency_ms = (time() - start_time) * 1000
                load_balancer.record_latency(model_obj.name, latency_ms)
                circuit_breaker_manager.get_breaker(model_obj.name).record_success(model_obj.name)
            except ProviderException as e:
                circuit_breaker_manager.get_breaker(model_obj.name).record_failure(model_obj.name)
                raise HTTPException(status_code=502, detail=f"Provider error: {str(e)}")
            finally:
                load_balancer.remove_active_request(model_obj.name)
                
            transaction_cost = compute_transaction_cost(input_tokens, output_tokens, model_cost)
            logger.info(f"Semantic cache miss for user={api_key_obj.user_id}")

        # Output Guardrails
        guard_out = guardrails.check_output(response_text)
        if not guard_out.allowed:
            raise HTTPException(status_code=400, detail=f"Response blocked by guardrails: {', '.join(guard_out.violations)}")
        if response_text != guard_out.modified_prompt:
            pii_redacted = True
        response_text = guard_out.modified_prompt
        guardrail_violations.extend(guard_out.violations)

        if current_balance < transaction_cost:
            raise HTTPException(
                status_code=402,
                detail=f"Insufficient credits for this request. Needed: {transaction_cost}",
            )

        credits_row.credits = current_balance - transaction_cost

        # 5) Persist chat history row
        chat_row = ChatHistory(
            user_id=api_key_obj.user_id,
            api_id=api_key_obj.id,
            model_id=model_obj.id,
            prompt=prompt_text,
            response=response_text,
            input_token=input_tokens,
            output_token=output_tokens,
            timestamp=int(time()),
        )
        db.add(chat_row)

        await db.commit()

        if not cache_hit:
            await semantic_cache.store_async(
                prompt=prompt_text,
                response=response_text,
                user_id=api_key_obj.user_id,
                model_name=model_obj.name,
                metadata={
                    "input_token": input_tokens,
                    "output_token": output_tokens,
                    "transaction_cost": str(transaction_cost),
                },
            )

        return ChatResponse(
            response=response_text,
            model=model_obj.name,
            fallback_model=fallback_model,
            input_token=input_tokens,
            output_token=output_tokens,
            transaction_cost=transaction_cost,
            remaining_credits=Decimal(str(credits_row.credits)),
            complexity_score=compute_complexity_score(prompt_text),
            pii_redacted=pii_redacted,
            guardrail_violations=guardrail_violations,
        )

    except HTTPException:
        await db.rollback()
        raise
    except Exception:
        await db.rollback()
        raise HTTPException(status_code=500, detail="Chat pipeline failed")


@router.post("/chat/streaming")
async def chat_streaming(
    payload: ChatRequest,
    x_api_key: str = Header(..., alias="X-API-Key"),
    db: AsyncSession = Depends(get_db),
):
    try:
        prompt_text = extract_prompt_text(payload)
        complexity_score = compute_complexity_score(prompt_text)

        # 1) Validate API key
        api_key_stmt = select(ApiKey).where(
            ApiKey.api_key == x_api_key,
            ApiKey.enabled.is_(True),
            ApiKey.deleted.is_(False),
        )
        api_key_obj = (await db.execute(api_key_stmt)).scalar_one_or_none()
        if not api_key_obj:
            raise HTTPException(status_code=401, detail="Invalid or disabled API key")

        # Rate Limiting (RPM)
        rpm_allowed, _ = await rate_limiter.check_rpm(api_key_obj.user_id)
        if not rpm_allowed:
            raise HTTPException(
                status_code=429, 
                detail="Too Many Requests",
                headers={"Retry-After": "60", "X-RateLimit-Limit-RPM": str(await rate_limiter.get_rpm_limit()), "X-RateLimit-Remaining-RPM": "0"}
            )

        # 2) Ensure credits record exists and minimum available balance.
        credits_stmt = select(Credits).where(Credits.user_id == api_key_obj.user_id)
        credits_row = (await db.execute(credits_stmt)).scalar_one_or_none()
        if not credits_row:
            raise HTTPException(status_code=403, detail="Credits record not found")

        current_balance = Decimal(str(credits_row.credits))
        if current_balance < MIN_REQUIRED_CREDITS:
            raise HTTPException(status_code=402, detail="Insufficient credits")

        # 3) Resolve model and pricing (explicit model or heuristic auto-routing)
        model_obj, model_cost, fallback_model = await select_model_for_request(payload, db, prompt_text)

        if not model_cost:
            raise HTTPException(status_code=500, detail="Model pricing not configured")

        # Rate Limiting (TPM)
        input_tokens_estimate = count_input_tokens(payload, model_obj.name)
        tpm_allowed, _ = await rate_limiter.check_tpm(api_key_obj.user_id, input_tokens_estimate)
        if not tpm_allowed:
            raise HTTPException(
                status_code=429,
                detail="Too Many Tokens",
                headers={"Retry-After": "60", "X-RateLimit-Limit-TPM": str(await rate_limiter.get_tpm_limit()), "X-RateLimit-Remaining-TPM": "0"}
            )

        # Input Guardrails
        guard_in = guardrails.check_input(prompt_text, input_tokens_estimate)
        if not guard_in.allowed:
            if "max_length" in guard_in.violations:
                raise HTTPException(status_code=413, detail="Payload Too Large")
            raise HTTPException(status_code=400, detail=f"Request blocked by guardrails: {', '.join(guard_in.violations)}")
        
        pii_redacted = (prompt_text != guard_in.modified_prompt)
        prompt_text = guard_in.modified_prompt
        guardrail_violations = guard_in.violations

        if pii_redacted:
            for m in payload.messages:
                if m.role.lower() == "user":
                    m.content = guardrails._redact_pii(m.content)[0]

        # 4) Check semantic cache first; call LLM only on miss
        semantic_cache = get_semantic_cache_service()
        cache_hit = await semantic_cache.lookup_async(
            prompt=prompt_text,
            user_id=api_key_obj.user_id,
            model_name=model_obj.name,
        )

        async def stream_events() -> AsyncGenerator[str, None]:
            response_text = ""
            input_tokens = 0
            output_tokens = 0
            transaction_cost = Decimal("0.0000")
            remaining_credits = current_balance

            try:
                yield format_sse_message(
                    {
                        "type": "start",
                        "model": model_obj.name,
                        "fallback_model": fallback_model,
                        "complexity_score": complexity_score,
                    }
                )

                if cache_hit:
                    response_text = cache_hit.response
                    logger.info(
                        f"Semantic cache hit for user={api_key_obj.user_id}, distance={cache_hit.distance:.4f}"
                    )
                    if response_text:
                        yield format_sse_message({"type": "chunk", "delta": response_text})
                else:
                    logger.info(f"Semantic cache miss for user={api_key_obj.user_id}")
                    # Approximate input tokens since some providers only return it at the end
                    input_tokens = count_input_tokens(payload, model_obj.name)
                    chunks: list[str] = []
                    
                    provider = get_provider(model_obj.name)
                    load_balancer.add_active_request(model_obj.name)
                    start_time = time()
                    try:
                        async for chunk in provider.stream(payload, model_obj.name):
                            chunks.append(chunk)
                            yield format_sse_message({"type": "chunk", "delta": chunk})
                        latency_ms = (time() - start_time) * 1000
                        load_balancer.record_latency(model_obj.name, latency_ms)
                        circuit_breaker_manager.get_breaker(model_obj.name).record_success(model_obj.name)
                    except ProviderException as e:
                        circuit_breaker_manager.get_breaker(model_obj.name).record_failure(model_obj.name)
                        raise HTTPException(status_code=502, detail=f"Provider error: {str(e)}")
                    finally:
                        load_balancer.remove_active_request(model_obj.name)

                    response_text = "".join(chunks)
                    output_tokens = count_text_tokens(response_text, model_obj.name)
                    transaction_cost = compute_transaction_cost(input_tokens, output_tokens, model_cost)
                
                # Output Guardrails (Streaming applies it retroactively or checks final block)
                guard_out = guardrails.check_output(response_text)
                if not guard_out.allowed:
                    # In SSE, we've already streamed chunks. We can yield an error event at the end.
                    yield format_sse_message(
                        {
                            "type": "error",
                            "status_code": 400,
                            "detail": f"Response generated but blocked by guardrails retroactively: {', '.join(guard_out.violations)}",
                        },
                        event="error"
                    )
                    # We continue to deduct credits since the tokens were spent, but we don't save to cache.
                    cache_hit = True # Hack to avoid saving to semantic cache
                
                if response_text != guard_out.modified_prompt:
                    pii_redacted = True
                response_text = guard_out.modified_prompt
                guardrail_violations.extend(guard_out.violations)

                # 5) Lock credits row, apply final charge, and persist chat history
                credits_lock_stmt = (
                    select(Credits)
                    .where(Credits.user_id == api_key_obj.user_id)
                    .with_for_update()
                )
                locked_credits = (await db.execute(credits_lock_stmt)).scalar_one_or_none()
                if not locked_credits:
                    raise HTTPException(status_code=403, detail="Credits record not found")

                locked_balance = Decimal(str(locked_credits.credits))
                if locked_balance < transaction_cost:
                    raise HTTPException(
                        status_code=402,
                        detail=f"Insufficient credits for this request. Needed: {transaction_cost}",
                    )

                locked_credits.credits = locked_balance - transaction_cost
                remaining_credits = Decimal(str(locked_credits.credits))

                chat_row = ChatHistory(
                    user_id=api_key_obj.user_id,
                    api_id=api_key_obj.id,
                    model_id=model_obj.id,
                    prompt=prompt_text,
                    response=response_text,
                    input_token=input_tokens,
                    output_token=output_tokens,
                    timestamp=int(time()),
                )
                db.add(chat_row)
                await db.commit()

                if not cache_hit:
                    await semantic_cache.store_async(
                        prompt=prompt_text,
                        response=response_text,
                        user_id=api_key_obj.user_id,
                        model_name=model_obj.name,
                        metadata={
                            "input_token": input_tokens,
                            "output_token": output_tokens,
                            "transaction_cost": str(transaction_cost),
                        },
                    )

                yield format_sse_message(
                    {
                        "type": "complete",
                        "response": response_text,
                        "model": model_obj.name,
                        "fallback_model": fallback_model,
                        "input_token": input_tokens,
                        "output_token": output_tokens,
                        "transaction_cost": str(transaction_cost),
                        "remaining_credits": str(remaining_credits),
                        "complexity_score": complexity_score,
                    }
                )
                yield "data: [DONE]\n\n"

            except HTTPException as exc:
                await db.rollback()
                yield format_sse_message(
                    {
                        "type": "error",
                        "status_code": exc.status_code,
                        "detail": exc.detail,
                    },
                    event="error",
                )
            except Exception:
                await db.rollback()
                yield format_sse_message(
                    {
                        "type": "error",
                        "status_code": 500,
                        "detail": "Chat pipeline failed",
                    },
                    event="error",
                )

        return StreamingResponse(
            stream_events(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    except HTTPException:
        await db.rollback()
        raise
    except Exception:
        await db.rollback()
        raise HTTPException(status_code=500, detail="Chat pipeline failed")