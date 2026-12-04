"""FastAPI application for the standalone StreetCLIP inference service."""

from __future__ import annotations

import hmac
import json
import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from .catalog import CatalogError, Country, compute_catalog_revision
from .config import MODEL_ID, MODEL_REVISION, Settings, load_settings
from .predictor import (
    LandmarkAnalysisUnavailableError,
    Predictor,
    PredictorUnavailableError,
    SceneAnalysisUnavailableError,
)
from .schema import (
    DecodeError,
    EmptyImageError,
    ExifGpsPresentError,
    ImageTooLargeError,
    ImageValidationError,
    InvalidCountryError,
)
from services.city_scene_contract import (
    MAX_CITY_SCENE_CITIES,
    MAX_CITY_SCENE_CLUES,
    validate_city_scene_clues,
)
from .service import (
    InvalidCityIdsError,
    InvalidCitySceneCluesError,
    StreetClipService,
)

logger = logging.getLogger(__name__)

MAX_TARGET_CITY_IDS = 10
MAX_CITY_IDS_JSON_LENGTH = 4096
MAX_CITY_SCENE_JSON_LENGTH = 8192


def _sanitize_error_detail(detail: str) -> str:
    """Keep error text short and free of paths or secrets."""
    text = " ".join(str(detail).split())
    return text[:300]


def _bearer_token(authorization: str | None) -> str | None:
    """Extract a token from ``Bearer <token>`` or a bare ``<token>`` header."""
    if not authorization:
        return None
    value = authorization.strip()
    if not value:
        return None
    parts = value.split(" ", 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        token = parts[1].strip()
        return token or None
    return value


def _parse_city_ids(value: str) -> tuple[int, ...]:
    """Parse the optional targeted-city form field without trusting JSON types."""
    if len(value) > MAX_CITY_IDS_JSON_LENGTH:
        raise HTTPException(status_code=400, detail="city_ids is too long")
    try:
        decoded = json.loads(value)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="city_ids must be a JSON array") from exc
    if not isinstance(decoded, list) or not 1 <= len(decoded) <= MAX_TARGET_CITY_IDS:
        raise HTTPException(
            status_code=400,
            detail=f"city_ids must contain 1 to {MAX_TARGET_CITY_IDS} unique positive integers",
        )

    city_ids: list[int] = []
    seen: set[int] = set()
    for city_id in decoded:
        if isinstance(city_id, bool) or not isinstance(city_id, int) or city_id <= 0:
            raise HTTPException(
                status_code=400,
                detail="city_ids must contain positive integers",
            )
        if city_id in seen:
            raise HTTPException(status_code=400, detail="city_ids must be unique")
        seen.add(city_id)
        city_ids.append(city_id)
    return tuple(city_ids)


def _parse_city_scene_city_ids(value: str) -> tuple[int, ...]:
    """Parse the required 1..20 unique positive city IDs for scene scoring."""
    if len(value) > MAX_CITY_SCENE_JSON_LENGTH:
        raise HTTPException(status_code=400, detail="city_ids is too long")
    try:
        decoded = json.loads(value)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="city_ids must be a JSON array") from exc
    if not isinstance(decoded, list) or not 1 <= len(decoded) <= MAX_CITY_SCENE_CITIES:
        raise HTTPException(
            status_code=400,
            detail=(
                f"city_ids must contain 1 to {MAX_CITY_SCENE_CITIES} "
                "unique positive integers"
            ),
        )
    city_ids: list[int] = []
    seen: set[int] = set()
    for city_id in decoded:
        if isinstance(city_id, bool) or not isinstance(city_id, int) or city_id <= 0:
            raise HTTPException(
                status_code=400,
                detail="city_ids must contain positive integers",
            )
        if city_id in seen:
            raise HTTPException(status_code=400, detail="city_ids must be unique")
        seen.add(city_id)
        city_ids.append(city_id)
    return tuple(city_ids)


def _parse_city_scene_clues(value: str) -> tuple[tuple[str, str], ...]:
    """Parse fixed dimension/value clues; never accept prompt text."""
    if len(value) > MAX_CITY_SCENE_JSON_LENGTH:
        raise HTTPException(status_code=400, detail="clues is too long")
    try:
        decoded = json.loads(value)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="clues must be a JSON array") from exc
    try:
        return validate_city_scene_clues(decoded)
    except ValueError as exc:
        detail = f"clues must contain 1 to {MAX_CITY_SCENE_CLUES} fixed dimension/value entries"
        raise HTTPException(status_code=400, detail=detail) from exc


async def require_api_key(
    request: Request,
    authorization: str | None = Header(default=None, alias="Authorization"),
) -> None:
    """Reusable bearer-auth dependency bound to ``app.state.settings``.

    The per-app dependency created by :func:`create_app` is preferred; this
    module-level variant exists for callers that compose their own routers
    and is kept behaviourally identical.
    """
    expected = getattr(request.app.state.settings, "api_key", None)
    if not expected:
        return
    supplied = _bearer_token(authorization)
    if supplied is None or not hmac.compare_digest(supplied.encode("utf-8"), expected.encode("utf-8")):
        raise HTTPException(
            status_code=401,
            detail="missing or invalid bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )


def create_app(
    settings: Settings | None = None,
    *,
    predictor: Predictor | None = None,
    service: StreetClipService | None = None,
) -> FastAPI:
    """Create the FastAPI app.

    ``predictor`` and ``service`` are injection points for unit tests. If no
    service is supplied, a lazily populated real StreetCLIP service is created
    during app startup (and failures leave ``/health`` reporting ready=false).
    """
    resolved = settings or load_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        """Load catalog and real weights once, before serving requests."""
        active: StreetClipService = application.state.service
        try:
            active.load()
        except Exception:
            logger.exception(
                "StreetCLIP startup load failed; /health reports ready=false"
            )
        yield

    application = FastAPI(
        title="m_photo StreetCLIP inference",
        version="0.1.0",
        lifespan=lifespan,
    )
    application.state.settings = resolved

    if service is None:
        service = StreetClipService(resolved, predictor=predictor)
    application.state.service = service

    async def api_key_dependency(authorization: str | None = Header(default=None)) -> None:
        expected = resolved.api_key
        if not expected:
            return
        supplied = _bearer_token(authorization)
        if supplied is None or not hmac.compare_digest(supplied.encode("utf-8"), expected.encode("utf-8")):
            raise HTTPException(
                status_code=401,
                detail="missing or invalid bearer token",
                headers={"WWW-Authenticate": "Bearer"},
            )

    @application.get("/health")
    def health() -> JSONResponse:
        service_impl: StreetClipService = application.state.service
        payload = service_impl.health()
        status_code = 200 if payload.get("ready") else 503
        return JSONResponse(status_code=status_code, content=payload)

    @application.post("/predict")
    async def predict(
        _auth: None = Depends(api_key_dependency),
        file: UploadFile = File(..., description="single street-level image"),
    ) -> JSONResponse:
        service_impl: StreetClipService = application.state.service
        try:
            payload = await file.read(resolved.max_upload_bytes + 1)
        except Exception as exc:  # pragma: no cover - Starlette read errors
            raise HTTPException(status_code=400, detail="unable to read upload") from exc
        finally:
            await file.close()

        try:
            result = await run_in_threadpool(service_impl.predict, payload)
        except ImageTooLargeError as exc:
            raise HTTPException(status_code=413, detail=_sanitize_error_detail(str(exc))) from exc
        except EmptyImageError as exc:
            raise HTTPException(status_code=400, detail=_sanitize_error_detail(str(exc))) from exc
        except ExifGpsPresentError as exc:
            raise HTTPException(status_code=422, detail=_sanitize_error_detail(str(exc))) from exc
        except (DecodeError, ImageValidationError) as exc:
            raise HTTPException(status_code=400, detail=_sanitize_error_detail(str(exc))) from exc
        except PredictorUnavailableError as exc:
            raise HTTPException(status_code=503, detail="model unavailable") from exc
        except Exception:  # pragma: no cover - defensive sanitization
            logger.exception("unhandled prediction failure")
            raise HTTPException(status_code=500, detail="internal inference error") from None
        return JSONResponse(status_code=200, content=result)

    @application.post("/predict-batch")
    async def predict_batch(
        _auth: None = Depends(api_key_dependency),
        files: list[UploadFile] = File(..., description="bounded list of street-level images"),
    ) -> JSONResponse:
        service_impl: StreetClipService = application.state.service
        batch_max_size = service_impl.batch_max_size
        aggregate_limit = service_impl.batch_max_aggregate_bytes
        payloads: list[bytes] = []
        try:
            if not files:
                raise HTTPException(status_code=400, detail="batch must contain at least one image")
            if len(files) > batch_max_size:
                raise HTTPException(
                    status_code=413,
                    detail=f"batch contains {len(files)} images; maximum is {batch_max_size}",
                )

            aggregate_bytes = 0
            for index, file in enumerate(files, start=1):
                try:
                    payload = await file.read(resolved.max_upload_bytes + 1)
                except Exception as exc:  # pragma: no cover - Starlette read errors
                    raise HTTPException(status_code=400, detail="unable to read upload") from exc
                if len(payload) > resolved.max_upload_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=(
                            f"image {index} exceeds "
                            f"{resolved.max_upload_bytes} byte limit"
                        ),
                    )
                aggregate_bytes += len(payload)
                if aggregate_bytes > aggregate_limit:
                    raise HTTPException(
                        status_code=413,
                        detail=(
                            "batch exceeds "
                            f"{aggregate_limit} aggregate byte limit"
                        ),
                    )
                payloads.append(payload)
        finally:
            for file in files:
                await file.close()

        try:
            result = await run_in_threadpool(service_impl.predict_batch, payloads)
        except ImageTooLargeError as exc:
            raise HTTPException(status_code=413, detail=_sanitize_error_detail(str(exc))) from exc
        except EmptyImageError as exc:
            raise HTTPException(status_code=400, detail=_sanitize_error_detail(str(exc))) from exc
        except ExifGpsPresentError as exc:
            raise HTTPException(status_code=422, detail=_sanitize_error_detail(str(exc))) from exc
        except (DecodeError, ImageValidationError) as exc:
            raise HTTPException(status_code=400, detail=_sanitize_error_detail(str(exc))) from exc
        except PredictorUnavailableError as exc:
            logger.warning("batch prediction unavailable: %s", exc)
            raise HTTPException(status_code=503, detail="model unavailable") from exc
        except Exception:  # pragma: no cover - defensive sanitization
            logger.exception("unhandled batch prediction failure")
            raise HTTPException(status_code=500, detail="internal inference error") from None
        return JSONResponse(status_code=200, content=result)

    @application.post("/predict-cities")
    async def predict_cities(
        _auth: None = Depends(api_key_dependency),
        file: UploadFile = File(..., description="single street-level image"),
        country_iso: str = Form(..., description="ISO-3166 alpha-2 country code"),
        city_ids: str | None = Form(
            default=None,
            description="optional JSON array of 1-10 targeted catalog city IDs",
        ),
    ) -> JSONResponse:
        service_impl: StreetClipService = application.state.service
        try:
            payload = await file.read(resolved.max_upload_bytes + 1)
        except Exception as exc:  # pragma: no cover - Starlette read errors
            raise HTTPException(status_code=400, detail="unable to read upload") from exc
        finally:
            await file.close()

        targeted_city_ids = _parse_city_ids(city_ids) if city_ids is not None else None
        try:
            if targeted_city_ids is None:
                # Preserve the legacy two-argument call for injected fake services.
                result = await run_in_threadpool(
                    service_impl.predict_cities, country_iso, payload
                )
            else:
                result = await run_in_threadpool(
                    service_impl.predict_cities,
                    country_iso,
                    payload,
                    city_ids=targeted_city_ids,
                )
        except (InvalidCountryError, InvalidCityIdsError) as exc:
            raise HTTPException(status_code=400, detail=_sanitize_error_detail(str(exc))) from exc
        except ImageTooLargeError as exc:
            raise HTTPException(status_code=413, detail=_sanitize_error_detail(str(exc))) from exc
        except EmptyImageError as exc:
            raise HTTPException(status_code=400, detail=_sanitize_error_detail(str(exc))) from exc
        except ExifGpsPresentError as exc:
            raise HTTPException(status_code=422, detail=_sanitize_error_detail(str(exc))) from exc
        except (DecodeError, ImageValidationError) as exc:
            raise HTTPException(status_code=400, detail=_sanitize_error_detail(str(exc))) from exc
        except PredictorUnavailableError as exc:
            raise HTTPException(status_code=503, detail="model unavailable") from exc
        except Exception:  # pragma: no cover - defensive sanitization
            logger.exception("unhandled city prediction failure")
            raise HTTPException(status_code=500, detail="internal inference error") from None
        return JSONResponse(status_code=200, content=result)

    @application.post("/city-clue-scores")
    async def city_clue_scores(
        _auth: None = Depends(api_key_dependency),
        file: UploadFile = File(..., description="single street-level image"),
        country_iso: str = Form(..., description="ISO-3166 alpha-2 country code"),
        city_ids: str = Form(
            ...,
            description="required JSON array of 1-20 targeted catalog city IDs",
        ),
        clues: str = Form(
            ...,
            description="required JSON array of 1-6 fixed dimension/value clues",
        ),
    ) -> JSONResponse:
        """Experimental scene-condition model matching, not city verification.

        The request can only select catalog city IDs and contract-defined scene
        conditions. The model service, not an LLM, owns image encoding and fixed
        prompt matching; no city attributes or coordinates are inferred here.
        """
        service_impl: StreetClipService = application.state.service
        try:
            payload = await file.read(resolved.max_upload_bytes + 1)
        except Exception as exc:  # pragma: no cover - Starlette read errors
            raise HTTPException(status_code=400, detail="unable to read upload") from exc
        finally:
            await file.close()

        targeted_city_ids = _parse_city_scene_city_ids(city_ids)
        canonical_clues = _parse_city_scene_clues(clues)
        try:
            result = await run_in_threadpool(
                service_impl.city_scene_scores,
                country_iso,
                payload,
                city_ids=targeted_city_ids,
                clues=canonical_clues,
            )
        except (InvalidCountryError, InvalidCityIdsError, InvalidCitySceneCluesError) as exc:
            raise HTTPException(status_code=400, detail=_sanitize_error_detail(str(exc))) from exc
        except ImageTooLargeError as exc:
            raise HTTPException(status_code=413, detail=_sanitize_error_detail(str(exc))) from exc
        except EmptyImageError as exc:
            raise HTTPException(status_code=400, detail=_sanitize_error_detail(str(exc))) from exc
        except ExifGpsPresentError as exc:
            raise HTTPException(status_code=422, detail=_sanitize_error_detail(str(exc))) from exc
        except (DecodeError, ImageValidationError) as exc:
            raise HTTPException(status_code=400, detail=_sanitize_error_detail(str(exc))) from exc
        except PredictorUnavailableError as exc:
            logger.warning("city scene-condition scoring unavailable: %s", exc)
            raise HTTPException(status_code=503, detail="model unavailable") from exc
        except Exception:  # pragma: no cover - defensive sanitization
            logger.exception("unhandled city scene-condition scoring failure")
            raise HTTPException(status_code=500, detail="internal inference error") from None
        return JSONResponse(status_code=200, content=result)

    @application.post("/analyze-region")
    async def analyze_region(
        _auth: None = Depends(api_key_dependency),
        file: UploadFile = File(..., description="single street-level image"),
    ) -> JSONResponse:
        service_impl: StreetClipService = application.state.service
        try:
            payload = await file.read(resolved.max_upload_bytes + 1)
        except Exception as exc:  # pragma: no cover - Starlette read errors
            raise HTTPException(status_code=400, detail="unable to read upload") from exc
        finally:
            await file.close()

        try:
            result = await run_in_threadpool(service_impl.analyze_region, payload)
        except SceneAnalysisUnavailableError as exc:
            logger.warning("scene analysis unavailable: %s", exc)
            raise HTTPException(
                status_code=503,
                detail="scene analysis capability unavailable",
            ) from exc
        except ImageTooLargeError as exc:
            raise HTTPException(status_code=413, detail=_sanitize_error_detail(str(exc))) from exc
        except EmptyImageError as exc:
            raise HTTPException(status_code=400, detail=_sanitize_error_detail(str(exc))) from exc
        except ExifGpsPresentError as exc:
            raise HTTPException(status_code=422, detail=_sanitize_error_detail(str(exc))) from exc
        except (DecodeError, ImageValidationError) as exc:
            raise HTTPException(status_code=400, detail=_sanitize_error_detail(str(exc))) from exc
        except PredictorUnavailableError as exc:
            logger.warning("scene analysis capability failed: %s", exc)
            raise HTTPException(status_code=503, detail="scene analysis capability unavailable") from exc
        except Exception:  # pragma: no cover - defensive sanitization
            logger.exception("unhandled region analysis failure")
            raise HTTPException(status_code=500, detail="internal inference error") from None
        return JSONResponse(status_code=200, content=result)

    @application.post("/predict-landmarks")
    async def predict_landmarks(
        _auth: None = Depends(api_key_dependency),
        file: UploadFile = File(..., description="single street-level image"),
    ) -> JSONResponse:
        service_impl: StreetClipService = application.state.service
        try:
            payload = await file.read(resolved.max_upload_bytes + 1)
        except Exception as exc:  # pragma: no cover - Starlette read errors
            raise HTTPException(status_code=400, detail="unable to read upload") from exc
        finally:
            await file.close()

        try:
            result = await run_in_threadpool(service_impl.predict_landmarks, payload)
        except LandmarkAnalysisUnavailableError as exc:
            logger.warning("landmark analysis unavailable: %s", exc)
            raise HTTPException(
                status_code=503,
                detail="landmark analysis capability unavailable",
            ) from exc
        except ImageTooLargeError as exc:
            raise HTTPException(status_code=413, detail=_sanitize_error_detail(str(exc))) from exc
        except EmptyImageError as exc:
            raise HTTPException(status_code=400, detail=_sanitize_error_detail(str(exc))) from exc
        except ExifGpsPresentError as exc:
            raise HTTPException(status_code=422, detail=_sanitize_error_detail(str(exc))) from exc
        except (DecodeError, ImageValidationError) as exc:
            raise HTTPException(status_code=400, detail=_sanitize_error_detail(str(exc))) from exc
        except PredictorUnavailableError as exc:
            logger.warning("landmark analysis capability failed: %s", exc)
            raise HTTPException(status_code=503, detail="landmark analysis capability unavailable") from exc
        except Exception:  # pragma: no cover - defensive sanitization
            logger.exception("unhandled landmark analysis failure")
            raise HTTPException(status_code=500, detail="internal inference error") from None
        return JSONResponse(status_code=200, content=result)

    return application


app = create_app()


__all__ = [
    "MAX_CITY_IDS_JSON_LENGTH",
    "MAX_CITY_SCENE_JSON_LENGTH",
    "MAX_TARGET_CITY_IDS",
    "app",
    "create_app",
    "require_api_key",
]
