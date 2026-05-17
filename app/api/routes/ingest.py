from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from app.core.config import settings
from app.core.dependencies import get_vector_store
from app.db.vector_store import VectorStore
from app.services.pipeline import run_ingestion_pipeline

router = APIRouter(tags=["Ingestion"])


@router.post("/json", summary="Ingest JSON compliance data")
async def ingest_json(
    file: UploadFile = File(...), vector_store: VectorStore = Depends(get_vector_store)
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required")

    try:
        content = await file.read()
        json_content = content.decode("utf-8")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to read file: {str(e)}")

    try:
        result = await run_ingestion_pipeline(json_content, file.filename, vector_store)

        if "error" in result:
            raise HTTPException(status_code=400, detail=result["error"])

        vector_store.save(settings.VECTOR_STORE_PATH)

        return {
            "status": "success",
            "chunks_created": result["chunks_created"],
            "standard": result["standard"],
            "filename": result["filename"],
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")
