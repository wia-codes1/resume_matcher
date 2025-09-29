# backend/app/routers/match.py
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List
from ..services.matcher import index_resumes, match_job_description, load_index
from ..services.parser import parse_resume

router = APIRouter(prefix="/match", tags=["match"])

class ResumeIn(BaseModel):
    id: str
    filename: str
    text: str
    detected_name: str = None

class IndexRequest(BaseModel):
    resumes: List[ResumeIn]

@router.post("/index")
def index_endpoint(payload: IndexRequest):
    records = [r.dict() for r in payload.resumes]
    res = index_resumes(records)
    return res

class JDIn(BaseModel):
    job_description: str
    top_k: int = 5

@router.post("/job")
def match_job_endpoint(payload: JDIn):
    results = match_job_description(payload.job_description, payload.top_k)
    if not results:
        raise HTTPException(status_code=404, detail="No index found. Index some resumes first.")
    return {"results": results}
