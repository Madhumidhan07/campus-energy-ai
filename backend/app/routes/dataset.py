"""Dataset upload endpoint with validation and consistent model retraining."""

from __future__ import annotations

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile

from backend.app.config import settings
from backend.app.database import fetch_active_dataset_meta
from backend.app.schemas import DatasetSourceInfo, DatasetUploadResponse
from backend.app.services.dataset_service import DatasetUploadError, process_dataset_upload

router = APIRouter(tags=["Dataset Management"])


@router.get("/dataset", response_model=DatasetSourceInfo, summary="Get the active dataset")
async def get_active_dataset(request: Request) -> DatasetSourceInfo:
    return DatasetSourceInfo(**fetch_active_dataset_meta(request.app.state.db_path))


@router.post("/dataset/upload", response_model=DatasetUploadResponse, summary="Upload CSV dataset and retrain model")
async def upload_dataset(
    request: Request,
    file: UploadFile = File(...),
    is_synthetic: bool = Form(default=False),
) -> DatasetUploadResponse:
    if settings.public_demo_mode:
        raise HTTPException(
            status_code=403,
            detail="Dataset upload and model retraining are disabled in public demonstration mode.",
        )
    content = await file.read()
    try:
        return process_dataset_upload(
            filename=file.filename or "uploaded.csv",
            content_bytes=content,
            is_synthetic=is_synthetic,
            db_path=request.app.state.db_path,
            processed_csv_path=request.app.state.processed_csv_path,
            models_dir=request.app.state.models_dir,
            config_path=request.app.state.config_path,
            manager=request.app.state.artifact_manager,
        )
    except DatasetUploadError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

