import sys
from pathlib import Path
from urllib.parse import parse_qsl, urlencode

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import app

_inner = app.wsgi_app

def _restore_path(environ, start_response):
    pairs = parse_qsl(environ.get("QUERY_STRING", ""), keep_blank_values=True)
    original = next((v for k, v in pairs if k == "__path"), None)
    if original:
        environ["PATH_INFO"] = original if original.startswith("/") else "/" + original
        environ["QUERY_STRING"] = urlencode([(k, v) for k, v in pairs if k != "__path"])
    return _inner(environ, start_response)

app.wsgi_app = _restore_path
