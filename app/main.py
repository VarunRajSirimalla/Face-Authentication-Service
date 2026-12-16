import logging
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.api.metrics import ERRORS
from app.api.routes import router
from app.domain.errors import FaceError

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("face.api")


def _err(request: Request, status: int, code: str, message: str) -> JSONResponse:
    ERRORS.labels(code).inc()
    return JSONResponse(status_code=status, content={
        "request_id": getattr(request.state, "request_id", None),
        "error": {"code": code, "message": message}})


@asynccontextmanager
async def lifespan(app: FastAPI):
    if getattr(app.state, "container", None) is None:      # tests inject their own
        from app.container import build_container
        from app.infrastructure.config import get_settings
        app.state.container = build_container(get_settings())
    yield
    for close in app.state.container.closers:
        close()


def create_app(container=None) -> FastAPI:
    app = FastAPI(title="Face Recognition Service", version="1.0.0", lifespan=lifespan)
    app.state.container = container

    @app.middleware("http")
    async def request_id_mw(request: Request, call_next):
        request.state.request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        return response

    @app.exception_handler(FaceError)
    async def face_error(request: Request, exc: FaceError):
        return _err(request, exc.status, exc.code, exc.message)

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        return _err(request, exc.status_code, str(exc.detail), str(exc.detail))

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        return _err(request, 422, "INVALID_REQUEST", "; ".join(
            f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()))

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception):
        log.exception("unhandled error")
        return _err(request, 500, "INTERNAL_ERROR", "Unexpected error")

    @app.get("/health")
    async def health(request: Request):
        c = request.app.state.container
        db_ok = c.repo.ping()
        body = {"status": "ok" if db_ok else "degraded", "db": db_ok,
                "liveness_provider": c.liveness_name}
        return JSONResponse(body, status_code=200 if db_ok else 503)

    @app.get("/metrics")
    async def metrics():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    app.include_router(router)
    return app


app = create_app()
