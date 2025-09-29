# quick_index.py (run from project root)
import json
from backend.app.services.parser import parse_resume
from backend.app.services.matcher import index_resumes

p = "data/sample_resume.pdf"
data = open(p, "rb").read()
parsed = parse_resume(data, "sample_resume.pdf")
record = {
  "id": "sample1",
  "filename": parsed["filename"],
  "text": parsed["text"][:4000],  # optionally shorten
  "detected_name": parsed.get("detected_name")
}
print(index_resumes([record]))
