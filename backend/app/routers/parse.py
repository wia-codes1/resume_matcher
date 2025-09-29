# backend/app/routers/parse.py
from fastapi import APIRouter, UploadFile, File, HTTPException
from ..services.parser import parse_resume

router = APIRouter(prefix="/parse", tags=["parse"])

@router.post("/resume")
async def parse_resume_endpoint(file: UploadFile = File(...)):
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file")
    result = parse_resume(data, file.filename)
    # don't return full text if it's huge in the first test
    preview = result["text"][:2000]
    result = {**result, "text": preview}
    return result
