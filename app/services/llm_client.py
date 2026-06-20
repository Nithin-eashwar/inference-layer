import os
import asyncio
import logging
from abc import ABC, abstractmethod
from typing import AsyncGenerator, Tuple

from app.schemas.schemas import ChatRequest
from app.services.circuit_breaker import circuit_breaker_manager

import google.generativeai as genai
from openai import AsyncOpenAI
# pyrefly: ignore [missing-import]
from anthropic import AsyncAnthropic
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

logger = logging.getLogger(__name__)

class ProviderException(Exception):
    pass

class LLMProvider(ABC):
    @abstractmethod
    async def complete(self, req: ChatRequest, model_name: str) -> Tuple[str, int, int]:
        """Returns (response_text, input_tokens, output_tokens)"""
        pass

    @abstractmethod
    async def stream(self, req: ChatRequest, model_name: str) -> AsyncGenerator[str, None]:
        """Yields chunks of text"""
        pass

class GeminiProvider(LLMProvider):
    def __init__(self):
        # We can support multiple keys by reading GOOGLE_API_KEY, GOOGLE_API_KEY_1, _2, etc. and round-robining
        self.api_keys = []
        for k, v in os.environ.items():
            if k.startswith("GOOGLE_API_KEY"):
                self.api_keys.append(v)
        if not self.api_keys:
            logger.warning("No GOOGLE_API_KEY environment variables found")
        self._key_index = 0
        self._lock = asyncio.Lock()
    
    async def _get_next_key(self) -> str | None:
        if not self.api_keys:
            return None
        async with self._lock:
            key = self.api_keys[self._key_index]
            self._key_index = (self._key_index + 1) % len(self.api_keys)
            return key

    def _convert_messages(self, req: ChatRequest):
        contents = []
        for msg in req.messages:
            role = "model" if msg.role == "assistant" else "user"
            contents.append({"role": role, "parts": [msg.content]})
        return contents

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=4),
        reraise=True
    )
    async def complete(self, req: ChatRequest, model_name: str) -> Tuple[str, int, int]:
        key = await self._get_next_key()
        if not key:
            raise ProviderException("Google API Key not configured")
        
        genai.configure(api_key=key)
        model = genai.GenerativeModel(model_name)
        contents = self._convert_messages(req)
        
        try:
            # google-generativeai isn't fully async yet, we offload to thread
            def _call():
                return model.generate_content(
                    contents,
                    generation_config=genai.types.GenerationConfig(
                        temperature=req.temperature,
                        max_output_tokens=req.max_tokens,
                    )
                )
            response = await asyncio.to_thread(_call)
            
            input_tokens = response.usage_metadata.prompt_token_count if response.usage_metadata else 0
            output_tokens = response.usage_metadata.candidates_token_count if response.usage_metadata else 0
            return response.text, input_tokens, output_tokens
        except Exception as e:
            logger.error(f"Gemini API error: {e}")
            raise ProviderException(str(e))

    async def stream(self, req: ChatRequest, model_name: str) -> AsyncGenerator[str, None]:
        key = await self._get_next_key()
        if not key:
            raise ProviderException("Google API Key not configured")
        
        genai.configure(api_key=key)
        model = genai.GenerativeModel(model_name)
        contents = self._convert_messages(req)
        
        try:
            def _call_stream():
                return model.generate_content(
                    contents,
                    stream=True,
                    generation_config=genai.types.GenerationConfig(
                        temperature=req.temperature,
                        max_output_tokens=req.max_tokens,
                    )
                )
            response = await asyncio.to_thread(_call_stream)
            for chunk in response:
                yield chunk.text
        except Exception as e:
            logger.error(f"Gemini API streaming error: {e}")
            raise ProviderException(str(e))


class OpenAIProvider(LLMProvider):
    def __init__(self):
        self.api_key = os.getenv("OPENAI_API_KEY")
        if self.api_key:
            self.client = AsyncOpenAI(api_key=self.api_key)
        else:
            self.client = None
    
    def _convert_messages(self, req: ChatRequest):
        return [{"role": m.role, "content": m.content} for m in req.messages]

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=4),
        reraise=True
    )
    async def complete(self, req: ChatRequest, model_name: str) -> Tuple[str, int, int]:
        if not self.client:
            raise ProviderException("OpenAI API Key not configured")
        
        try:
            resp = await self.client.chat.completions.create(
                model=model_name,
                messages=self._convert_messages(req),
                max_tokens=req.max_tokens,
                temperature=req.temperature,
            )
            return resp.choices[0].message.content or "", resp.usage.prompt_tokens, resp.usage.completion_tokens
        except Exception as e:
            logger.error(f"OpenAI API error: {e}")
            raise ProviderException(str(e))

    async def stream(self, req: ChatRequest, model_name: str) -> AsyncGenerator[str, None]:
        if not self.client:
            raise ProviderException("OpenAI API Key not configured")
        
        try:
            stream_resp = await self.client.chat.completions.create(
                model=model_name,
                messages=self._convert_messages(req),
                max_tokens=req.max_tokens,
                temperature=req.temperature,
                stream=True
            )
            async for chunk in stream_resp:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        except Exception as e:
            logger.error(f"OpenAI API streaming error: {e}")
            raise ProviderException(str(e))


class AnthropicProvider(LLMProvider):
    def __init__(self):
        self.api_key = os.getenv("ANTHROPIC_API_KEY")
        if self.api_key:
            self.client = AsyncAnthropic(api_key=self.api_key)
        else:
            self.client = None

    def _convert_messages(self, req: ChatRequest):
        return [{"role": m.role, "content": m.content} for m in req.messages if m.role in ["user", "assistant"]]

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=4),
        reraise=True
    )
    async def complete(self, req: ChatRequest, model_name: str) -> Tuple[str, int, int]:
        if not self.client:
            raise ProviderException("Anthropic API Key not configured")
        try:
            resp = await self.client.messages.create(
                model=model_name,
                max_tokens=req.max_tokens,
                temperature=req.temperature,
                messages=self._convert_messages(req)
            )
            return resp.content[0].text, resp.usage.input_tokens, resp.usage.output_tokens
        except Exception as e:
            logger.error(f"Anthropic API error: {e}")
            raise ProviderException(str(e))

    async def stream(self, req: ChatRequest, model_name: str) -> AsyncGenerator[str, None]:
        if not self.client:
            raise ProviderException("Anthropic API Key not configured")
        try:
            async with self.client.messages.stream(
                model=model_name,
                max_tokens=req.max_tokens,
                temperature=req.temperature,
                messages=self._convert_messages(req)
            ) as stream:
                async for text in stream.text_stream:
                    yield text
        except Exception as e:
            logger.error(f"Anthropic API streaming error: {e}")
            raise ProviderException(str(e))


PROVIDER_REGISTRY = {
    "gemini-2.0-flash-lite": GeminiProvider,
    "gemini-2.0-flash": GeminiProvider,
    "gemini-2.5-flash": GeminiProvider,
    "gemini-2.5-pro": GeminiProvider,
    "gemini-1.5-flash": GeminiProvider,
    "gemini-1.5-pro": GeminiProvider,
    "gpt-3.5-turbo": OpenAIProvider,
    "gpt-4": OpenAIProvider,
    "gpt-4o": OpenAIProvider,
    "gpt-4o-mini": OpenAIProvider,
    "o1": OpenAIProvider,
    "o3": OpenAIProvider,
    "claude-3-5-sonnet-20241022": AnthropicProvider,
    "claude-3-opus-20240229": AnthropicProvider,
    "claude-3-haiku-20240307": AnthropicProvider,
}

_provider_instances = {}

def get_provider(model_name: str) -> LLMProvider:
    provider_class = None
    for pattern, cls in PROVIDER_REGISTRY.items():
        if model_name.startswith(pattern):
            provider_class = cls
            break
            
    if not provider_class:
        provider_class = OpenAIProvider
        
    if provider_class not in _provider_instances:
        _provider_instances[provider_class] = provider_class()
        
    return _provider_instances[provider_class]

