"""Focused ranking policy checks against the current SQLite catalog.

These tests deliberately avoid the retired JSON-era catalog fixtures: they use
the real runtime catalog bootstrapped by the application lifespan, then verify
that color/brightness heuristics are display-only while trusted text evidence
and the full-image model prior keep their intended ranking behavior.
"""
from __future__ import annotations

from fastapi.testclient import TestClient
import pytest

from backend.app.domain.geolocation.clue import Clue
from backend.app.domain.geolocation.engine import ReasoningEngine
from backend.app.domain.geolocation.model_ranking import ModelAwareEngine
from backend.app.main import create_app
from backend.app.services.catalog_access import catalog_for_settings
from backend.app.services.model_gateway import (
    MODEL_ID,
    MODEL_REVISION,
    StreetClipGateway,
    catalog_revision,
)
from backend.tests.support import make_settings


HEURISTICS = [
    Clue("climate", "cold_polar", 0.45, source="climate"),
    Clue("vegetation", "urban_sparse", 0.3, source="vegetation"),
    Clue("vehicle", "dark_vehicle", 0.4, source="vehicle"),
    Clue("building", "generic", 0.25, source="building"),
]


@pytest.fixture
def runtime_settings(tmp_path):
    settings = make_settings(tmp_path)
    app = create_app(settings)
    with TestClient(app):
        yield settings


def full_evidence(settings, leader: str = "FR") -> dict:
    countries = catalog_for_settings(settings).countries()
    rows = [
        {"iso": country["iso"], "raw_cosine": 0.40 if country["iso"] == leader else 0.10}
        for country in countries
    ]
    rows.sort(key=lambda row: (-row["raw_cosine"], row["iso"]))
    return {
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "catalog_revision": catalog_revision(countries),
        "rankings": rows,
        "margin": round(rows[0]["raw_cosine"] - rows[1]["raw_cosine"], 6),
        "uncertain": False,
    }


def test_reasoning_engine_ignores_automated_color_heuristics(runtime_settings):
    engine = ReasoningEngine()
    assert engine.infer(HEURISTICS, top_n=5) == []
    legacy_pipeline = Clue(
        "vegetation",
        "urban_sparse",
        0.3,
        source="pipeline",
    )
    assert engine.infer([legacy_pipeline], top_n=5) == []

    trusted = Clue(
        "language",
        "ja",
        0.9,
        source="ocr",
        extra={"origin_source": "ocr", "reliable": True},
    )
    scores = engine.infer([*HEURISTICS, trusted], top_n=5)
    assert scores
    assert scores[0].iso == "JP"
    assert scores[0].score_type == "rule_weight"


def test_model_fusion_ignores_automated_color_heuristics(runtime_settings):
    gateway = StreetClipGateway(runtime_settings)
    evidence = gateway.validate(full_evidence(runtime_settings, leader="FR"))
    engine = ModelAwareEngine()
    engine.evidence = evidence

    scores = engine.infer(HEURISTICS, top_n=5)
    assert scores[0].iso == "FR"
    assert scores[0].score_type == "cosine"
    assert scores[0].raw_cosine == pytest.approx(0.40)
    assert all(not score.fusion for score in scores)


def _ocr_language(value: str, confidence: float = 0.9, group: str | None = None) -> Clue:
    extra = {"origin_source": "ocr", "reliable": True}
    if group:
        extra["origin_group"] = group
    return Clue("language", value, confidence, source="ocr", extra=extra)


def test_latin_script_alone_never_ranks_countries(runtime_settings):
    """latin 命中 209/250 个国家，单凭它无法区分国家，不应产生候选。"""
    engine = ReasoningEngine()
    latin = [_ocr_language("latin", 0.99, f"ocr:latin-{index}") for index in range(40)]
    assert engine.infer(latin, top_n=5) == []


def test_korean_evidence_outranks_bulk_latin_signage(runtime_settings):
    """韩文招牌应压过大量英文招牌，且重复韩文行不叠加分数。"""
    engine = ReasoningEngine()
    latin = [_ocr_language("latin", 0.99, f"ocr:latin-{index}") for index in range(40)]
    korean = [_ocr_language("ko", 0.99, f"ocr:ko-{index}") for index in range(9)]
    japanese = [_ocr_language("ja", 0.90, "ocr:ja-0")]

    scores = engine.infer([*latin, *korean, *japanese], top_n=10)
    assert scores
    assert {scores[0].iso, scores[1].iso} == {"KR", "KP"}
    assert scores[0].score == pytest.approx(1.0)
    assert scores[1].score == pytest.approx(1.0)
    # 目录里 ko 只对应 KR/KP；日文证据较弱但仍应排在（被忽略的）latin 国家之前。
    jp = next((score for score in scores if score.iso == "JP"), None)
    assert jp is not None
    assert jp.score == pytest.approx(0.90 / 0.99, abs=1e-6)
    assert all(score.iso in {"KR", "KP", "JP"} for score in scores)


def test_region_summary_drops_latin_hint_when_specific_script_exists():
    from backend.app.services.region_analysis import _summary

    def build(values):
        return _summary(
            quality={"issues": [], "metrics": {}},
            ocr_status={"enabled": True, "available": True, "state": "ok"},
            model_status={},
            observations=[{"kind": "ocr_text", "text": "홍콩반점"}],
            clues=[{"dimension": "language", "value": value} for value in values],
            applied=True,
        )

    korean = build(["latin", "ko"])
    assert "重点考虑韩国" in korean
    assert "美国、欧洲" not in korean

    latin_only = build(["latin"])
    assert "美国、欧洲" in latin_only


def test_analyzer_metadata_marks_color_clues_display_only(runtime_settings, tmp_path):
    from pathlib import Path
    from PIL import Image

    from backend.app.domain.geolocation.analysis.building import BuildingAnalyzer
    from backend.app.domain.geolocation.analysis.climate import ClimateAnalyzer
    from backend.app.domain.geolocation.analysis.vegetation import VegetationAnalyzer
    from backend.app.domain.geolocation.analysis.vehicle import VehicleAnalyzer

    image = Path(tmp_path) / "color.png"
    Image.new("RGB", (64, 64), (20, 20, 20)).save(image)
    for analyzer in (ClimateAnalyzer(), VegetationAnalyzer(), BuildingAnalyzer(), VehicleAnalyzer()):
        clues = analyzer.analyze(str(image))
        # 判断不出植被/建筑风格时不再产出「不明显」类噪音线索。
        if isinstance(analyzer, (VegetationAnalyzer, BuildingAnalyzer)):
            assert clues == []
            continue
        assert clues
        for clue in clues:
            assert clue.extra["display_only"] is True
            assert clue.extra["affects_ranking"] is False
            assert clue.extra["reliable"] is False
