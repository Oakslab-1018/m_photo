"""Ensure city candidates always carry a Chinese label.

Offline labels come from :mod:`city_labels`. Catalog cities without one are sent
to the configured LLM in a single batch and the result is remembered for the
process. Any failure keeps the original name so the UI falls back to it.
"""
from __future__ import annotations

import logging
import re
import threading
from typing import Any

from .city_labels import city_name_zh, remember_city_name_zh

_LOGGER = logging.getLogger(__name__)
_HAN = re.compile(r"[\u4e00-\u9fff]")
_LOCK = threading.Lock()
_client: Any = None
_client_loaded = False


def _has_han(value: object) -> bool:
    return isinstance(value, str) and bool(_HAN.search(value))


def _singleton_client() -> Any:
    global _client, _client_loaded
    with _LOCK:
        if not _client_loaded:
            from ..config import get_settings
            from .deepseek import DeepSeekClient

            settings = get_settings()
            _client = (
                DeepSeekClient(settings)
                if (settings.deepseek_api_key or "").strip()
                else None
            )
            _client_loaded = True
    return _client


def ensure_chinese_names(rows: list[dict], client: Any = None) -> None:
    """Fill ``row["name_zh"]`` in place; never raises."""

    pending: dict[str, str] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        name = str(row.get("name") or "").strip()
        if not name or _has_han(row.get("name_zh")):
            continue
        city_id = str(row.get("city_id") or "")
        offline = city_name_zh(city_id, name) if city_id else ""
        if _has_han(offline):
            row["name_zh"] = offline
            continue
        pending[name] = str(row.get("country_iso") or row.get("iso") or "")

    if not pending:
        return
    llm = client if client is not None else _singleton_client()
    if llm is None:
        return

    try:
        mapping = llm.translate_city_names(
            [{"name": name, "country": country} for name, country in pending.items()]
        )
    except Exception:  # noqa: BLE001 - display fallback must never break the API
        _LOGGER.warning("城市中文名批量翻译失败", exc_info=True)
        return
    if not isinstance(mapping, dict):
        return

    for name, label in mapping.items():
        text = label.strip() if isinstance(label, str) else ""
        if _has_han(text) and len(text) <= 24:
            remember_city_name_zh(name, text)

    for row in rows:
        if not isinstance(row, dict) or _has_han(row.get("name_zh")):
            continue
        localized = city_name_zh(
            str(row.get("city_id") or ""), str(row.get("name") or "").strip()
        )
        if _has_han(localized):
            row["name_zh"] = localized


def localize_city_targets(targets: list[dict]) -> list[tuple[str, str]]:
    """给引导流程的城市候选 target 补 ``name_zh``（就地写入，绝不抛异常）。

    返回 ``(原名, 中文名)`` 列表，调用方可据此把确认话术里的原名替换为中文。
    """
    rows = [
        {
            "name": str(target.get("label") or "").strip(),
            "city_id": str(target.get("city_id") or ""),
            "country_iso": str(target.get("country_iso") or ""),
            "name_zh": target.get("name_zh"),
        }
        for target in targets
        if isinstance(target, dict)
    ]
    ensure_chinese_names(rows)
    pairs: list[tuple[str, str]] = []
    for target, row in zip((t for t in targets if isinstance(t, dict)), rows):
        zh = str(row.get("name_zh") or "").strip()
        if not _has_han(zh):
            continue
        target["name_zh"] = zh
        original = str(row.get("name") or "")
        if original and original != zh:
            pairs.append((original, zh))
    return pairs
