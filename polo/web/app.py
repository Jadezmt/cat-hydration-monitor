"""The Polo Water website.

Run it on the Pi (or locally) with:

    .venv/bin/uvicorn polo.web.app:app --host 0.0.0.0 --port 8000 --no-access-log

--no-access-log matters on the Pi: one log line per request would be a steady
trickle of writes to the SD card. The site itself writes to the database only
when something changes (a sign-in, a label, a setting).
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlencode

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import PlainTextResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import MutableHeaders
from starlette.exceptions import HTTPException as StarletteHTTPException

from .. import config
from . import (alerts_routes, api, auth_routes, cats_routes, deps, devices_routes, health_routes,
               live_routes, reports_routes, routes, shadow_routes)

CSP = ("default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
       "script-src 'self'; object-src 'none'; base-uri 'self'; form-action 'self'; "
       "frame-ancestors 'none'")


class SecurityHeaders:
    """Adds the same protective headers to every response. Pages are private
    (they describe a home), so they are never stored by the browser; static
    files and frames set their own caching."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        static = scope["path"].startswith("/static/")

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers.setdefault("Content-Security-Policy", CSP)
                headers.setdefault("X-Content-Type-Options", "nosniff")
                headers.setdefault("X-Frame-Options", "DENY")
                headers.setdefault("Referrer-Policy", "same-origin")
                if scope.get("scheme") == "https":
                    # Reached over HTTPS: tell the browser to keep using it for this name.
                    headers.setdefault("Strict-Transport-Security", "max-age=31536000")
                headers.setdefault("Cache-Control",
                                   "public, max-age=604800" if static else "no-store")
            await send(message)

        await self.app(scope, receive, send_with_headers)


def create_app(db_path: Path | str | None = None, data_dir: Path | str | None = None,
               ollama_url: str | None = None) -> FastAPI:
    """Builds the site. The arguments exist for tests; in production everything
    comes from polo.config (environment variables)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        app.state.pool.close()

    # No /docs or /openapi.json: they would be pages reachable without signing in.
    app = FastAPI(title="Polo Water", docs_url=None, redoc_url=None, openapi_url=None,
                  lifespan=lifespan)
    app.state.db_path = Path(db_path) if db_path else config.DB_PATH
    app.state.data_dir = Path(data_dir) if data_dir else config.DATA_DIR
    app.state.ollama_url = (ollama_url or config.OLLAMA_URL).rstrip("/")
    app.state.pool = deps.Pool(app.state.db_path)

    app.add_middleware(SecurityHeaders)
    # Static files hold nothing private (styles, scripts, icons) and the
    # sign-in page needs them, so they are the one thing served to anyone.
    app.mount("/static", StaticFiles(directory=deps.STATIC_DIR), name="static")
    app.include_router(health_routes.router)    # no sign-in: see the module
    app.include_router(auth_routes.public)
    app.include_router(auth_routes.private)
    app.include_router(routes.router)
    for feature in (devices_routes, cats_routes, alerts_routes, reports_routes, live_routes,
                    shadow_routes, api):
        app.include_router(feature.router)

    @app.exception_handler(deps.SetupNeeded)
    async def setup_needed(request: Request, exc: deps.SetupNeeded):
        if deps.is_htmx(request):
            return Response(status_code=401, headers={"HX-Redirect": "/setup"})
        return RedirectResponse("/setup", 303)

    @app.exception_handler(deps.NotSignedIn)
    async def not_signed_in(request: Request, exc: deps.NotSignedIn):
        if deps.is_htmx(request):
            # HTMX follows HX-Redirect whatever the status is.
            return Response(status_code=401, headers={"HX-Redirect": "/login"})
        if request.method == "GET" and "text/html" in request.headers.get("accept", ""):
            target = request.url.path
            if request.url.query:
                target += "?" + request.url.query
            return RedirectResponse(
                "/login" if target == "/" else "/login?" + urlencode({"next": target}), 303)
        return PlainTextResponse("Sign in first.", status_code=401)

    @app.exception_handler(RequestValidationError)
    async def bad_request(request: Request, exc: RequestValidationError):
        # A mangled address or form (?days=abc). No need to echo the details.
        return await http_error(request, StarletteHTTPException(
            400, "That address or form was not understood."))

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException):
        wants_page = "text/html" in request.headers.get("accept", "") and not deps.is_htmx(request)
        if not wants_page:
            return PlainTextResponse(str(exc.detail), status_code=exc.status_code,
                                     headers=exc.headers)
        titles = {403: "Not allowed", 404: "Page not found", 405: "Page not found"}
        return deps.templates.TemplateResponse(
            request, "error.html",
            {"title": titles.get(exc.status_code, "Something went wrong"),
             "detail": exc.detail if exc.status_code != 404 or exc.detail != "Not Found"
             else "There is nothing at this address."},
            status_code=exc.status_code)

    return app


app = create_app()
