import sys
from pathlib import Path
from urllib.parse import parse_qsl, urlencode

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import app as _flask_app

class RestorePath:
    def __init__(self, wsgi_app):
        self.wsgi_app = wsgi_app
    def __call__(self, environ, start_response):
        pairs = parse_qsl(environ.get("QUERY_STRING", ""), keep_blank_values=True)
        rest = [(k, v) for k, v in pairs if k != "__path"]
        original = next((v for k, v in pairs if k == "__path"), None)
        if original == "/__debug":
            import json
            body = json.dumps({k: str(v) for k, v in environ.items() if k.isupper()}, indent=1).encode()
            start_response("200 OK", [("Content-Type", "application/json")])
            return [body]
        if original:
            environ["PATH_INFO"] = original if original.startswith("/") else "/" + original
            environ["QUERY_STRING"] = urlencode(rest)
        return self.wsgi_app(environ, start_response)

app = RestorePath(_flask_app)
del _flask_app
