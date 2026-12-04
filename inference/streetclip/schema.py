"""Request validation and ranking schema helpers.

This module imports only the standard library, Pillow and Pydantic. Importing
``schema`` must never require torch, transformers or CUDA so unit tests and
contract reviews can run on a CPU-only checkout.
"""

from __future__ import annotations

import hashlib
import io
import math
from dataclasses import dataclass
from typing import Literal, Sequence

from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .config import (
    CITY_REFERENCE_FUSION_WEIGHT,
    MAX_UPLOAD_BYTES,
    MODEL_ID,
    MODEL_REVISION,
    UNCERTAIN_MARGIN_THRESHOLD,
)
from .scene import (
    SCENE_DIMENSIONS,
    SCENE_MAX_CANDIDATES,
    SCENE_UNCERTAIN_MARGIN_THRESHOLD,
)
from .landmarks import LANDMARK_MAX_CANDIDATES

CITY_TEXT_ONLY_SCORE_TYPE = "city_text_cosine"
CITY_HYBRID_SCORE_TYPE = "city_reference_hybrid"
CITY_STATUS_OK = "ok"
CITY_STATUS_NO_CITIES = "no_cities"
CITY_TOP_N = 10
SCENE_STATUS_OK = "ok"
LANDMARK_STATUS_OK = "ok"

SceneDimension = Literal[
    "road",
    "building",
    "vegetation",
    "terrain",
    "surface",
    "water",
    "vehicle",
    "vegetation_type",
    "utility",
]


class ImageValidationError(ValueError):
    """Base class for deterministic, user-safe image validation failures."""


class EmptyImageError(ImageValidationError):
    """The uploaded byte string is empty."""


class ImageTooLargeError(ImageValidationError):
    """The uploaded byte string exceeds the configured 16 MiB bound."""


class DecodeError(ImageValidationError):
    """The bytes are not a decodable image."""


class ExifGpsPresentError(ImageValidationError):
    """The upload carries EXIF GPS metadata and must not be processed."""


class InvalidCountryError(ValueError):
    """The requested ISO code is not a supported 2-letter candidate."""


class SceneCandidate(BaseModel):
    """One fixed zero-shot scene concept with a bounded cosine score."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    value: str = Field(min_length=1, max_length=64)
    label: str = Field(min_length=1, max_length=64)
    raw_cosine: float = Field(ge=-1.0, le=1.0, allow_inf_nan=False)


class SceneGroup(BaseModel):
    """One known scene dimension with at most its two best candidates."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    dimension: SceneDimension
    candidates: list[SceneCandidate] = Field(
        min_length=1,
        max_length=SCENE_MAX_CANDIDATES,
    )
    margin: float = Field(ge=0.0, le=2.0, allow_inf_nan=False)
    uncertain: bool


class SceneAnalysisResponse(BaseModel):
    """Strict public response for ``POST /analyze-region``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_revision: str = Field(default=MODEL_REVISION, min_length=1, max_length=128)
    image_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    status: Literal["ok"] = SCENE_STATUS_OK
    scene_groups: list[SceneGroup] = Field(
        min_length=len(SCENE_DIMENSIONS),
        max_length=len(SCENE_DIMENSIONS),
    )

    @model_validator(mode="after")
    def _validate_known_dimensions(self) -> "SceneAnalysisResponse":
        dimensions = [group.dimension for group in self.scene_groups]
        if len(set(dimensions)) != len(SCENE_DIMENSIONS):
            raise ValueError("scene_groups must contain each known dimension once")
        if set(dimensions) != set(SCENE_DIMENSIONS):
            raise ValueError("scene_groups contains an unknown or missing dimension")
        return self

    def as_dict(self) -> dict[str, object]:
        return self.model_dump(mode="json")


class LandmarkCandidate(BaseModel):
    """One curated famous landmark with a bounded image/text cosine."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    value: str = Field(min_length=1, max_length=64)
    label: str = Field(min_length=1, max_length=64)
    country_iso: str = Field(pattern=r"^[A-Z]{2}$")
    city: str = Field(min_length=1, max_length=120)
    city_zh: str = Field(min_length=1, max_length=120)
    raw_cosine: float = Field(ge=-1.0, le=1.0, allow_inf_nan=False)


class LandmarkAnalysisResponse(BaseModel):
    """Strict public response for ``POST /predict-landmarks``.

    ``generic_margin`` is the cosine gap to the best ordinary-scene prompt and
    may be negative: a landmark claim weaker than a generic description is
    reported honestly rather than clamped.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_revision: str = Field(default=MODEL_REVISION, min_length=1, max_length=128)
    image_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    status: Literal["ok"] = LANDMARK_STATUS_OK
    candidates: list[LandmarkCandidate] = Field(
        default_factory=list,
        max_length=LANDMARK_MAX_CANDIDATES,
    )
    margin: float = Field(ge=0.0, le=2.0, allow_inf_nan=False)
    generic_margin: float = Field(ge=-2.0, le=2.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _validate_unique_values(self) -> "LandmarkAnalysisResponse":
        values = [candidate.value for candidate in self.candidates]
        if len(set(values)) != len(values):
            raise ValueError("duplicate landmark candidates")
        return self

    def as_dict(self) -> dict[str, object]:
        return self.model_dump(mode="json")


@dataclass(frozen=True)
class Ranking:
    iso: str
    raw_cosine: float

@dataclass(frozen=True)
class Prediction:
    model: str
    model_revision: str
    catalog_revision: str
    rankings: tuple[Ranking, ...]
    margin: float
    uncertain: bool

    def as_dict(self) -> dict[str, object]:
        return {
            "model": self.model,
            "model_revision": self.model_revision,
            "catalog_revision": self.catalog_revision,
            "rankings": [
                {"iso": ranking.iso, "raw_cosine": ranking.raw_cosine}
                for ranking in self.rankings
            ],
            "margin": self.margin,
            "uncertain": self.uncertain,
        }


@dataclass(frozen=True)
class CityScore:
    city_id: int
    iso: str
    name: str
    region: str
    lat: float
    lng: float
    raw_cosine: float
    score: float
    score_type: str
    reference_cosine: float | None

    def as_dict(self) -> dict[str, object]:
        return {
            "city_id": self.city_id,
            "iso": self.iso,
            "name": self.name,
            "region": self.region,
            "lat": self.lat,
            "lng": self.lng,
            "raw_cosine": self.raw_cosine,
            "score": self.score,
            "score_type": self.score_type,
            "reference_cosine": self.reference_cosine,
        }


@dataclass(frozen=True)
class CityPrediction:
    country_iso: str
    city_limit_per_country: int
    city_catalog_revision: str | None
    cities_considered: int
    status: str
    city_scores: tuple[CityScore, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "country_iso": self.country_iso,
            "scope": {
                "city_limit_per_country": self.city_limit_per_country,
                "city_catalog_revision": self.city_catalog_revision,
                "cities_considered": self.cities_considered,
            },
            "status": self.status,
            "city_scores": [score.as_dict() for score in self.city_scores],
        }


def validate_image_bytes(payload: bytes, *, max_bytes: int = MAX_UPLOAD_BYTES) -> None:
    """Validate size and decodability without retaining EXIF/GPS metadata."""
    if not payload:
        raise EmptyImageError("empty upload")
    if len(payload) > max_bytes:
        raise ImageTooLargeError(f"image exceeds {max_bytes} byte limit")
    try:
        with Image.open(io.BytesIO(payload)) as probe:
            probe.verify()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise DecodeError("upload is not a valid image") from exc


def decode_image_bytes(payload: bytes) -> Image.Image:
    """Decode a bounded upload, apply EXIF orientation, strip metadata.

    The returned image is converted to RGB and has no EXIF metadata attached.
    EXIF GPS tags are rejected explicitly because the service must never use
    or forward location metadata.
    """
    validate_image_bytes(payload)
    try:
        with Image.open(io.BytesIO(payload)) as source:
            exif = source.getexif()
            if exif:
                gps_ifd = exif.get_ifd(0x8825) if hasattr(exif, "get_ifd") else {}
                if gps_ifd:
                    raise ExifGpsPresentError("image contains EXIF GPS metadata")
            oriented = ImageOps.exif_transpose(source)
            rgb = oriented.convert("RGB")
            rgb.load()
            rgb.info.clear()
            return rgb
    except ExifGpsPresentError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise DecodeError("upload is not a valid image") from exc


def _finite_cosine(value: object, *, label: str) -> float:
    try:
        parsed = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a number") from exc
    if not math.isfinite(parsed):
        raise ValueError(f"{label} must be finite")
    if parsed < -1.0000001 or parsed > 1.0000001:
        raise ValueError(f"{label} is outside [-1, 1]: {parsed}")
    return min(1.0, max(-1.0, parsed))


def compute_image_sha256(payload: bytes) -> str:
    """Return the SHA-256 identity of the original uploaded bytes."""
    return hashlib.sha256(payload).hexdigest()


def _coerce_scene_group(raw: SceneGroup | dict[str, object]) -> SceneGroup:
    """Normalize a raw predictor group and derive display-safe metadata."""
    if isinstance(raw, SceneGroup):
        candidates = list(raw.candidates)
    else:
        if not isinstance(raw, dict):
            raise ValueError("scene group must be a mapping or SceneGroup")
        candidate_rows = raw.get("candidates")
        if not isinstance(candidate_rows, (list, tuple)):
            raise ValueError("scene group candidates must be a list")
        candidates = [
            candidate
            if isinstance(candidate, SceneCandidate)
            else SceneCandidate.model_validate(candidate)
            for candidate in candidate_rows
        ]
    if not candidates:
        raise ValueError("scene group must have at least one candidate")
    candidates.sort(key=lambda item: (-item.raw_cosine, item.value))
    top = candidates[:SCENE_MAX_CANDIDATES]
    margin = top[0].raw_cosine - top[1].raw_cosine if len(top) >= 2 else 0.0
    dimension = raw.dimension if isinstance(raw, SceneGroup) else raw.get("dimension")
    return SceneGroup.model_validate(
        {
            "dimension": dimension,
            "candidates": top,
            "margin": max(0.0, float(margin)),
            "uncertain": bool(margin < SCENE_UNCERTAIN_MARGIN_THRESHOLD),
        }
    )


def build_scene_analysis(
    *,
    image_sha256: str,
    scene_groups: Sequence[SceneGroup | dict[str, object]],
    model_revision: str = MODEL_REVISION,
) -> SceneAnalysisResponse:
    """Validate and normalize the six-group zero-shot scene response.

    Candidate order and margins are recomputed from the bounded cosine values,
    so a predictor cannot return more than two candidates or an inconsistent
    top1-top2 margin. The returned labels are whatever the fixed predictor
    vocabulary supplied; this function performs no extra model work.
    """
    normalized: dict[str, SceneGroup] = {}
    for raw in scene_groups:
        group = _coerce_scene_group(raw)
        if group.dimension in normalized:
            raise ValueError(f"duplicate scene dimension: {group.dimension}")
        normalized[group.dimension] = group

    missing = [dimension for dimension in SCENE_DIMENSIONS if dimension not in normalized]
    if missing:
        raise ValueError("missing scene dimensions: " + ", ".join(missing))
    extra = [dimension for dimension in normalized if dimension not in SCENE_DIMENSIONS]
    if extra:
        raise ValueError("unknown scene dimensions: " + ", ".join(extra))

    return SceneAnalysisResponse(
        model_revision=model_revision,
        image_sha256=image_sha256,
        status=SCENE_STATUS_OK,
        scene_groups=[normalized[dimension] for dimension in SCENE_DIMENSIONS],
    )


def build_landmark_analysis(
    *,
    image_sha256: str,
    landmark_scores: object,
    model_revision: str = MODEL_REVISION,
) -> LandmarkAnalysisResponse:
    """Validate and normalize the bounded zero-shot landmark response.

    Candidate order and the top1-top2 margin are recomputed from the supplied
    cosines, so a predictor cannot return an inconsistent ranking. An empty
    candidate list stays valid: "no famous landmark" must be representable.
    """
    if not isinstance(landmark_scores, dict):
        raise ValueError("landmark scores must be a mapping")
    raw_candidates = landmark_scores.get("candidates")
    if not isinstance(raw_candidates, (list, tuple)):
        raise ValueError("landmark candidates must be a sequence")
    if len(raw_candidates) > LANDMARK_MAX_CANDIDATES:
        raise ValueError("too many landmark candidates")
    candidates: list[LandmarkCandidate] = []
    seen: set[str] = set()
    for raw in raw_candidates:
        if not isinstance(raw, dict):
            raise ValueError("invalid landmark candidate")
        candidate = LandmarkCandidate(
            value=raw.get("value"),
            label=raw.get("label"),
            country_iso=str(raw.get("country_iso") or "").upper(),
            city=raw.get("city"),
            city_zh=raw.get("city_zh"),
            raw_cosine=_finite_cosine(
                raw.get("raw_cosine"), label="landmark raw_cosine"
            ),
        )
        if candidate.value in seen:
            raise ValueError(f"duplicate landmark candidate: {candidate.value}")
        seen.add(candidate.value)
        candidates.append(candidate)
    candidates.sort(key=lambda item: (-item.raw_cosine, item.value))
    margin = (
        candidates[0].raw_cosine - candidates[1].raw_cosine
        if len(candidates) >= 2
        else 0.0
    )
    generic_margin = _finite_cosine(
        landmark_scores.get("generic_margin"),
        label="landmark generic_margin",
    )
    return LandmarkAnalysisResponse(
        model_revision=model_revision,
        image_sha256=image_sha256,
        status=LANDMARK_STATUS_OK,
        candidates=candidates,
        margin=min(2.0, max(0.0, float(margin))),
        generic_margin=min(2.0, max(-2.0, float(generic_margin))),
    )


def _bounded_unit(value: float) -> float:
    """Clamp a cosine-like similarity into the [0, 1] fusion range."""
    return min(1.0, max(0.0, float(value)))

def build_prediction(
    *,
    catalog_revision: str,
    rankings: list[tuple[str, float]] | tuple[tuple[str, float], ...],
    margin_threshold: float = UNCERTAIN_MARGIN_THRESHOLD,
) -> Prediction:
    """Validate, sort descending and wrap a complete country ranking.

    Raw cosine values are finite floats in ``[-1, 1]`` (within floating point
    tolerance). Ties are broken deterministically by ISO code.
    """
    if not rankings:
        raise ValueError("rankings must not be empty")
    cleaned: list[Ranking] = []
    seen: set[str] = set()
    for iso, raw_cosine in rankings:
        if not isinstance(iso, str) or not iso:
            raise ValueError("ranking ISO codes must be non-empty strings")
        iso = iso.upper()
        if iso in seen:
            raise ValueError(f"duplicate ISO code in rankings: {iso}")
        seen.add(iso)
        value = _finite_cosine(raw_cosine, label=f"raw_cosine for {iso}")
        cleaned.append(Ranking(iso=iso, raw_cosine=value))
    cleaned.sort(key=lambda item: (-item.raw_cosine, item.iso))
    margin = cleaned[0].raw_cosine - cleaned[1].raw_cosine if len(cleaned) >= 2 else 0.0
    return Prediction(
        model=MODEL_ID,
        model_revision=MODEL_REVISION,
        catalog_revision=catalog_revision,
        rankings=tuple(cleaned),
        margin=float(margin),
        uncertain=bool(margin < margin_threshold),
    )


def build_city_prediction(
    *,
    country_iso: str,
    city_catalog_revision: str | None,
    city_limit_per_country: int,
    candidates: list[dict[str, object]] | tuple[dict[str, object], ...],
    reference_matches: object | None = None,
    reference_weight: float = CITY_REFERENCE_FUSION_WEIGHT,
) -> CityPrediction:
    """Build the bounded city-level response contract.

    ``candidates`` carry the real GeoNames identity/coordinates plus the text
    prototype cosine. When a loaded reference index returns matches, only
    matches whose ``city_id`` equals a scored candidate participate in the
    fusion; every other row stays text-only. The fused ``score`` is a bounded
    similarity in [0, 1], never a probability, while ``raw_cosine`` remains the
    unmodified city text-prototype cosine.
    """
    iso = country_iso.strip().upper()
    if len(iso) != 2:
        raise ValueError("country_iso must be a two-letter ISO code")
    if city_limit_per_country <= 0:
        raise ValueError("city_limit_per_country must be positive")

    reference_by_city: dict[int, float] = {}
    if isinstance(reference_matches, dict):
        for match in reference_matches.get("matches") or ():
            if not isinstance(match, dict):
                continue
            city_id = match.get("city_id")
            if isinstance(city_id, bool):
                continue
            try:
                city_id_int = int(city_id)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                continue
            try:
                raw = _finite_cosine(match.get("raw_cosine"), label="reference raw_cosine")
            except ValueError:
                continue
            if city_id_int > 0:
                reference_by_city[city_id_int] = max(
                    reference_by_city.get(city_id_int, float("-inf")), raw
                )

    scores: list[CityScore] = []
    seen_ids: set[int] = set()
    for candidate in candidates:
        if not isinstance(candidate, dict):
            raise ValueError("city candidate must be a mapping")
        city_id = candidate.get("city_id")
        if isinstance(city_id, bool):
            raise ValueError("city_id must be an integer")
        try:
            city_id_int = int(city_id)  # type: ignore[arg-type]
        except (TypeError, ValueError) as exc:
            raise ValueError("city_id must be an integer") from exc
        if city_id_int in seen_ids:
            raise ValueError(f"duplicate city_id in candidates: {city_id_int}")
        seen_ids.add(city_id_int)
        candidate_iso = str(candidate.get("iso", iso)).strip().upper()
        if candidate_iso != iso:
            raise ValueError(f"candidate {city_id_int} does not belong to {iso}")
        raw_cosine = _finite_cosine(candidate.get("raw_cosine"), label=f"raw_cosine for {city_id_int}")
        reference_cosine = reference_by_city.get(city_id_int)
        if reference_cosine is None:
            score_type = CITY_TEXT_ONLY_SCORE_TYPE
            score = _bounded_unit(raw_cosine)
        else:
            score_type = CITY_HYBRID_SCORE_TYPE
            bounded_reference = _bounded_unit(reference_cosine)
            bounded_text = _bounded_unit(raw_cosine)
            weight = min(1.0, max(0.0, float(reference_weight)))
            score = (1.0 - weight) * bounded_text + weight * bounded_reference
            reference_cosine = float(reference_cosine)
        lat = candidate.get("lat")
        lng = candidate.get("lng")
        name = str(candidate.get("name") or "").strip()
        region = str(candidate.get("region") or "").strip()
        if not name:
            raise ValueError(f"candidate {city_id_int} has no city name")
        try:
            lat_value = float(lat)  # type: ignore[arg-type]
            lng_value = float(lng)  # type: ignore[arg-type]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"candidate {city_id_int} has invalid coordinates") from exc
        if not math.isfinite(lat_value) or not math.isfinite(lng_value):
            raise ValueError(f"candidate {city_id_int} has non-finite coordinates")
        if lat_value < -90.0 or lat_value > 90.0 or lng_value < -180.0 or lng_value > 180.0:
            raise ValueError(f"candidate {city_id_int} has out-of-range coordinates")
        scores.append(
            CityScore(
                city_id=city_id_int,
                iso=candidate_iso,
                name=name,
                region=region,
                lat=lat_value,
                lng=lng_value,
                raw_cosine=raw_cosine,
                score=min(1.0, max(0.0, score)),
                score_type=score_type,
                reference_cosine=reference_cosine,
            )
        )

    scores.sort(key=lambda item: (-item.score, item.city_id))
    top = tuple(scores[:CITY_TOP_N])
    status = CITY_STATUS_OK if top else CITY_STATUS_NO_CITIES
    return CityPrediction(
        country_iso=iso,
        city_limit_per_country=int(city_limit_per_country),
        city_catalog_revision=city_catalog_revision,
        cities_considered=len(scores),
        status=status,
        city_scores=top,
    )


__all__ = [
    "CITY_HYBRID_SCORE_TYPE",
    "CITY_STATUS_NO_CITIES",
    "CITY_STATUS_OK",
    "CITY_TEXT_ONLY_SCORE_TYPE",
    "CITY_TOP_N",
    "CityPrediction",
    "CityScore",
    "DecodeError",
    "EmptyImageError",
    "ExifGpsPresentError",
    "ImageTooLargeError",
    "ImageValidationError",
    "InvalidCountryError",
    "Prediction",
    "Ranking",
    "SCENE_STATUS_OK",
    "SceneAnalysisResponse",
    "SceneCandidate",
    "SceneGroup",
    "build_city_prediction",
    "build_prediction",
    "build_scene_analysis",
    "compute_image_sha256",
    "decode_image_bytes",
    "validate_image_bytes",
]
