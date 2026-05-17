from fastapi import APIRouter

router = APIRouter(tags=["Health"])


@router.get("/", summary="Health check")
async def health():
    return {"status": "ok"}
