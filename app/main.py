from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, Query, Request
from pydantic import BaseModel, Field
from fastapi.responses import FileResponse


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=4000, pattern=r"\S")
    company: Optional[str] = None
    fiscal_year: Optional[int] = None
    document_id: Optional[str] = None
    filing_type: Optional[str] = None
    dataset: Optional[Literal["sec_edgar", "financebench"]] = None
    top_k: int = Field(default=6, ge=1, le=20)
    rerank: bool = True


@asynccontextmanager
async def lifespan(app):
    from gemini_client import make_qa
    app.state.qa = make_qa()
    yield


app = FastAPI(title="FinGround", version="1.0", lifespan=lifespan)


@app.get("/")
def demo():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/health")
def health(request: Request):
    qa = request.app.state.qa
    return {"index_ready": True, "documents": len(qa.retriever.list_documents()),
            "llm_configured": qa.llm is not None}


@app.get("/documents")
def documents(request: Request):
    return request.app.state.qa.retriever.list_documents()


@app.post("/ask")
def ask(payload: Question, request: Request):
    return request.app.state.qa.answer(**payload.model_dump()).to_dict()


@app.get("/retrieve")
def retrieve(request: Request, q: str = Query(min_length=1, max_length=4000, pattern=r"\S"),
             company: Optional[str] = None, fiscal_year: Optional[int] = None,
             top_k: int = Query(default=5, ge=1, le=20), rerank: bool = True):
    return request.app.state.qa.retriever.search(q, company=company, fiscal_year=fiscal_year,
                                                  top_k=top_k, rerank=rerank).to_dict()
