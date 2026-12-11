"""Redis-backed query response caching with O(1) KB-version invalidation."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from difflib import SequenceMatcher
from typing import Any
from urllib.parse import urlparse

import fakeredis
import redis
from redis.exceptions import RedisError

from app.core.config import get_settings

logger = logging.getLogger(__name__)

KB_VERSION_KEY = "hr_rag:kb_version"


def _normalize_question(question: str) -> str:
    cleaned = re.sub(r"\s+", " ", question.strip().lower())
    stripped = cleaned.rstrip("?.! ")
    return stripped or cleaned


def _is_typo_equivalent(q_a: str, q_b: str) -> bool:
    """Match minor typos (e.g., allower vs allowed) without colliding distinct policy terms."""
    tokens_a = re.findall(r"[a-z0-9]+", q_a)
    tokens_b = re.findall(r"[a-z0-9]+", q_b)
    if not tokens_a or len(tokens_a) != len(tokens_b):
        return False

    diffs = 0
    for ta, tb in zip(tokens_a, tokens_b):
        if ta == tb:
            continue
        if any(ch.isdigit() for ch in ta + tb):
            return False
        if min(len(ta), len(tb)) < 4:
            return False
        if SequenceMatcher(None, ta, tb).ratio() < 0.75:
            return False
        diffs += 1
        if diffs > 2:
            return False
    return diffs > 0


def _mask_redis_url(url: str) -> str:
    try:
        parsed = urlparse(url)
        if parsed.password:
            netloc = f"{parsed.username or ''}:***@{parsed.hostname}"
            if parsed.port:
                netloc += f":{parsed.port}"
            return parsed._replace(netloc=netloc).geturl()
    except Exception:
        pass
    return url


class RedisCacheService:
    """Caches Agentic RAG responses in Redis with graceful local fallback."""

    def __init__(self) -> None:
        self._client: redis.Redis | None = None
        self._backend: str = "uninitialized"

    def _get_client(self) -> redis.Redis | None:
        settings = get_settings()
        if not settings.cache_enabled:
            self._backend = "disabled"
            return None

        if self._client is not None:
            return self._client

        try:
            client = redis.Redis.from_url(
                settings.redis_url,
                decode_responses=True,
                socket_connect_timeout=1.0,
                socket_timeout=1.0,
            )
            client.ping()
            self._client = client
            self._backend = "redis"
            logger.info("Connected to Redis cache at %s", _mask_redis_url(settings.redis_url))
        except (RedisError, OSError) as exc:
            logger.warning(
                "Redis unavailable at %s (%s); using in-process FakeRedis fallback.",
                _mask_redis_url(settings.redis_url),
                exc,
            )
            self._client = fakeredis.FakeRedis(decode_responses=True)
            self._backend = "redis-local-fallback"

        return self._client

    def reset(self) -> None:
        self._client = None
        self._backend = "uninitialized"

    def get_status(self) -> dict[str, Any]:
        settings = get_settings()
        self._get_client()
        return {
            "enabled": settings.cache_enabled,
            "backend": self._backend,
            "ttl_seconds": settings.cache_ttl_seconds,
            "url": _mask_redis_url(settings.redis_url),
        }

    def get_kb_version(self) -> int:
        client = self._get_client()
        if client is None:
            return 1
        try:
            val = client.get(KB_VERSION_KEY)
            if val is None:
                client.set(KB_VERSION_KEY, "1")
                return 1
            return int(val)
        except (RedisError, ValueError):
            return 1

    def invalidate_kb_cache(self) -> int:
        """Bump KB version key so stale policy answers are bypassed in O(1)."""
        client = self._get_client()
        if client is None:
            return 1
        try:
            new_ver = int(client.incr(KB_VERSION_KEY))
            logger.info("Invalidated HR RAG cache -> kb_version=%s", new_ver)
            return new_ver
        except RedisError as exc:
            logger.warning("Failed to bump KB cache version: %s", exc)
            return 1

    def _param_digest(
        self,
        *,
        kb_ver: int,
        model: str,
        top_k: int,
        max_retries: int,
        temperature: float,
        web_max_results: int,
    ) -> str:
        raw = json.dumps(
            {
                "v": kb_ver,
                "model": model,
                "top_k": top_k,
                "max_retries": max_retries,
                "temperature": round(float(temperature), 3),
                "web_max_results": web_max_results,
            },
            sort_keys=True,
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def build_key(
        self,
        question: str,
        *,
        model: str,
        top_k: int,
        max_retries: int,
        temperature: float,
        web_max_results: int = 5,
    ) -> str:
        kb_ver = self.get_kb_version()
        norm_q = _normalize_question(question)
        raw = json.dumps(
            {
                "v": kb_ver,
                "q": norm_q,
                "model": model,
                "top_k": top_k,
                "max_retries": max_retries,
                "temperature": round(float(temperature), 3),
                "web_max_results": web_max_results,
            },
            sort_keys=True,
        )
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]
        return f"hr_rag:v{kb_ver}:chat:{digest}"

    def _index_key(
        self,
        *,
        kb_ver: int,
        model: str,
        top_k: int,
        max_retries: int,
        temperature: float,
        web_max_results: int,
    ) -> str:
        p_digest = self._param_digest(
            kb_ver=kb_ver,
            model=model,
            top_k=top_k,
            max_retries=max_retries,
            temperature=temperature,
            web_max_results=web_max_results,
        )
        return f"hr_rag:v{kb_ver}:qindex:{p_digest}"

    def get_cached_chat(
        self,
        question: str,
        *,
        model: str,
        top_k: int,
        max_retries: int,
        temperature: float,
        web_max_results: int = 5,
    ) -> dict[str, Any] | None:
        client = self._get_client()
        if client is None:
            return None
        kb_ver = self.get_kb_version()
        norm_q = _normalize_question(question)
        key = self.build_key(
            question,
            model=model,
            top_k=top_k,
            max_retries=max_retries,
            temperature=temperature,
            web_max_results=web_max_results,
        )
        try:
            raw = client.get(key)
            if not raw:
                idx_key = self._index_key(
                    kb_ver=kb_ver,
                    model=model,
                    top_k=top_k,
                    max_retries=max_retries,
                    temperature=temperature,
                    web_max_results=web_max_results,
                )
                candidates = client.hgetall(idx_key) or {}
                for cand_norm_q, cand_key in candidates.items():
                    if _is_typo_equivalent(norm_q, cand_norm_q):
                        raw = client.get(cand_key)
                        if raw:
                            break
                        client.hdel(idx_key, cand_norm_q)
            if not raw:
                return None
            data = json.loads(raw)
            if isinstance(data, dict):
                return data
        except (RedisError, json.JSONDecodeError) as exc:
            logger.warning("Cache read error for key %s: %s", key, exc)
        return None

    def set_cached_chat(
        self,
        question: str,
        payload: dict[str, Any],
        *,
        model: str,
        top_k: int,
        max_retries: int,
        temperature: float,
        web_max_results: int = 5,
    ) -> bool:
        settings = get_settings()
        client = self._get_client()
        if client is None:
            return False

        source = payload.get("source_used", "")
        ttl = min(settings.cache_ttl_seconds, 300) if source == "insufficient_evidence" else settings.cache_ttl_seconds
        if ttl <= 0:
            return False

        kb_ver = self.get_kb_version()
        norm_q = _normalize_question(question)
        key = self.build_key(
            question,
            model=model,
            top_k=top_k,
            max_retries=max_retries,
            temperature=temperature,
            web_max_results=web_max_results,
        )
        idx_key = self._index_key(
            kb_ver=kb_ver,
            model=model,
            top_k=top_k,
            max_retries=max_retries,
            temperature=temperature,
            web_max_results=web_max_results,
        )
        serializable = {
            "answer": payload.get("answer", ""),
            "source_used": source,
            "trace": list(payload.get("trace", [])),
            "citations": list(payload.get("citations", [])),
            "current_query": payload.get("current_query", question),
            "kb_docs": [],
            "web_results": "",
            "kb_grade": payload.get("kb_grade", ""),
            "web_grade": payload.get("web_grade", ""),
            "retry_count": payload.get("retry_count", 0),
        }
        try:
            client.setex(key, ttl, json.dumps(serializable))
            client.hset(idx_key, norm_q, key)
            client.expire(idx_key, ttl)
            return True
        except (RedisError, TypeError) as exc:
            logger.warning("Cache write error for key %s: %s", key, exc)
            return False


_cache_service = RedisCacheService()


def get_cache_service() -> RedisCacheService:
    return _cache_service
