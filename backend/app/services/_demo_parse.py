# backend/app/services/_demo_parse.py
import sys, pathlib

# Add project root to sys.path (two levels up from this file)
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.services.parser import parse_resume

if __name__ == "__main__":
    import sys as _sys
    path = pathlib.Path(_sys.argv[1])
    data = path.read_bytes()
    res = parse_resume(data, path.name)
    print("Detected name:", res["detected_name"])
    print("Emails:", res["entities"]["emails"])
    print("Phones:", res["entities"]["phones"])
    print("Links:", res["entities"]["links"])
    print("\n--- TEXT PREVIEW ---\n")
    print(res["text"][:2000])
