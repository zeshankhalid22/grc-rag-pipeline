from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from app.core.dependencies import get_vector_store
from app.db.vector_store import VectorStore
from app.services.retrieval import retrieve_and_generate

router = APIRouter(tags=["Query"])


class QueryRequest(BaseModel):
    query: str


class QueryResponse(BaseModel):
    query: str
    response: str
    sources: list[dict[str, Any]]


@router.post("/", response_model=QueryResponse, summary="Query the RAG system")
async def query_rag(
    request: QueryRequest, vector_store: VectorStore = Depends(get_vector_store)
):
    if not request.query or not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    try:
        result = await retrieve_and_generate(request.query, vector_store)

        return QueryResponse(
            query=request.query,
            response=result["response"],
            sources=result["sources"],
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")
