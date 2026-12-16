import time
from typing import List

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from fastapi.concurrency import run_in_threadpool

from app.api.auth import require_api_key
from app.api.image_utils import decode_image
from app.api.metrics import DECISIONS, LATENCY
from app.api.schemas import (DeleteResponse, EnrollResponse, IdentifyResponse,
                             StatusResponse, VerifyResponse)

router = APIRouter(prefix="/v1/faces", dependencies=[Depends(require_api_key)])

EMP_ID = Form(..., pattern=r"^[A-Za-z0-9_.@\-]{1,64}$")


def _c(request: Request):
    return request.app.state.container


async def _decode(request: Request, upload: UploadFile):
    s = _c(request).settings
    return decode_image(await upload.read(), s.max_image_bytes, s.max_image_side)


@router.post("/enroll", response_model=EnrollResponse)
async def enroll(request: Request, employee_id: str = EMP_ID,
                 images: List[UploadFile] = File(...)):
    c, t0 = _c(request), time.time()
    decoded = [await _decode(request, f) for f in images]
    r = await run_in_threadpool(c.enroll.execute, employee_id, decoded, request.state.request_id)
    LATENCY.labels("enroll").observe(time.time() - t0)
    return EnrollResponse(request_id=request.state.request_id, employee_id=r.employee_id,
                          templates_stored=r.templates_stored,
                          average_quality=r.average_quality, model_version=r.model_version)


@router.post("/verify", response_model=VerifyResponse)
async def verify(request: Request, employee_id: str = EMP_ID, image: UploadFile = File(...)):
    c, t0 = _c(request), time.time()
    img = await _decode(request, image)
    r = await run_in_threadpool(c.verify.execute, employee_id, img, request.state.request_id)
    DECISIONS.labels("verify", r.decision).inc()
    LATENCY.labels("verify").observe(time.time() - t0)
    return VerifyResponse(request_id=request.state.request_id, decision=r.decision,
                          similarity=r.similarity, liveness_score=r.liveness_score,
                          face_quality=r.face_quality, model_version=r.model_version,
                          reason=r.reason)


@router.post("/identify", response_model=IdentifyResponse)
async def identify(request: Request, image: UploadFile = File(...)):
    c, t0 = _c(request), time.time()
    img = await _decode(request, image)
    r = await run_in_threadpool(c.identify.execute, img, request.state.request_id)
    DECISIONS.labels("identify", r.decision).inc()
    LATENCY.labels("identify").observe(time.time() - t0)
    return IdentifyResponse(request_id=request.state.request_id, decision=r.decision,
                            employee_id=r.employee_id, similarity=r.similarity,
                            runner_up_similarity=r.runner_up_similarity,
                            liveness_score=r.liveness_score, face_quality=r.face_quality,
                            model_version=r.model_version, reason=r.reason)


@router.get("/{employee_id}", response_model=StatusResponse)
async def status(request: Request, employee_id: str):
    return await run_in_threadpool(_c(request).manage.status, employee_id)


@router.delete("/{employee_id}", response_model=DeleteResponse)
async def delete(request: Request, employee_id: str):
    n = await run_in_threadpool(_c(request).manage.delete, employee_id, request.state.request_id)
    return DeleteResponse(request_id=request.state.request_id, employee_id=employee_id,
                          templates_deleted=n)
