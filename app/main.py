from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal, Optional

from fastapi import FastAPI, Query, Request
from fastapi.responses import FileResponse
from pydantic import AfterValidator, BaseModel, Field

from finground_rag.documents import normalize_filing_type

FiscalYear = Annotated[int, Field(ge=1990, le=2100)]
FilingType = Annotated[str, AfterValidator(normalize_filing_type)]
Company = Annotated[str, Field(pattern=r"\S")]
Dataset = Literal["sec_edgar", "financebench"]


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=4000, pattern=r"\S")
    company: Optional[Company] = None
    fiscal_year: Optional[FiscalYear] = None
    document_id: Optional[str] = None
    filing_type: Optional[FilingType] = None
    dataset: Optional[Dataset] = None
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
             company: Optional[Company] = None, fiscal_year: Optional[FiscalYear] = None,
             filing_type: Optional[FilingType] = None, dataset: Optional[Dataset] = None,
             top_k: int = Query(default=5, ge=1, le=20), rerank: bool = True):
    return request.app.state.qa.retriever.search(q, company=company, fiscal_year=fiscal_year,
                                                  filing_type=filing_type, dataset=dataset,
                                                  top_k=top_k, rerank=rerank).to_dict()
