import os
import time
import logging
# pyrefly: ignore [missing-import]
from redis.asyncio import Redis

logger = logging.getLogger(__name__)

# Atomic sliding window using Redis Lua
# ARGV[1] = current time in ms
# ARGV[2] = window length in ms
# ARGV[3] = score/weight to add (1 for RPM, tokens for TPM)
# ARGV[4] = random unique ID for ZADD member
SLIDING_WINDOW_LUA = """
local key = KEYS[1]
local now_ms = tonumber(ARGV[1])
local window_ms = tonumber(ARGV[2])
local score_to_add = tonumber(ARGV[3])
local member_id = ARGV[4]

local window_start_ms = now_ms - window_ms

-- Remove old elements
redis.call('ZREMRANGEBYSCORE', key, '-inf', window_start_ms)

-- Add the new request if score > 0
if score_to_add > 0 then
    redis.call('ZADD', key, now_ms, member_id .. ':' .. score_to_add)
end

-- Sum the weights of the remaining elements
local elements = redis.call('ZRANGE', key, 0, -1)
local total = 0
for _, elem in ipairs(elements) do
    local colon_idx = string.find(elem, ':')
    if colon_idx then
        local weight = tonumber(string.sub(elem, colon_idx + 1))
        if weight then
            total = total + weight
        end
    end
end

-- Set expiry to keep Redis clean
redis.call('PEXPIRE', key, window_ms)

return total
"""

class RateLimiterService:
    def __init__(self):
        self.redis_url = os.getenv("REDIS_URL", "redis://localhost:6379")
        self.rpm_limit = int(os.getenv("RATE_LIMIT_RPM", "60"))
        self.tpm_limit = int(os.getenv("RATE_LIMIT_TPM", "100000"))
        self.window_seconds = int(os.getenv("RATE_LIMIT_WINDOW", "60"))
        
        self.redis: Redis | None = None
        self._script_sha = None

    async def get_redis(self) -> Redis:
        if self.redis is None:
            self.redis = Redis.from_url(self.redis_url, decode_responses=True)
        return self.redis

    async def _execute_window(self, key: str, score_to_add: int) -> int:
        r = await self.get_redis()
        now_ms = int(time.time() * 1000)
        window_ms = self.window_seconds * 1000
        member_id = os.urandom(8).hex()
        
        if self._script_sha is None:
            self._script_sha = await r.script_load(SLIDING_WINDOW_LUA)
            
        try:
            total = await r.evalsha(
                self._script_sha,
                1, key,
                now_ms, window_ms, score_to_add, member_id
            )
            return int(total)
        except Exception:
            # Fallback if script flushed
            self._script_sha = await r.script_load(SLIDING_WINDOW_LUA)
            total = await r.evalsha(
                self._script_sha,
                1, key,
                now_ms, window_ms, score_to_add, member_id
            )
            return int(total)

    async def check_rpm(self, user_id: int) -> tuple[bool, int]:
        """Returns (allowed, current_count)"""
        key = f"rl:{user_id}:rpm"
        total = await self._execute_window(key, 1)
        return total <= self.rpm_limit, total

    async def check_tpm(self, user_id: int, input_tokens: int) -> tuple[bool, int]:
        """Returns (allowed, current_count)"""
        key = f"rl:{user_id}:tpm"
        total = await self._execute_window(key, input_tokens)
        return total <= self.tpm_limit, total

    async def get_rpm_limit(self) -> int:
        return self.rpm_limit

    async def get_tpm_limit(self) -> int:
        return self.tpm_limit

rate_limiter = RateLimiterService()
