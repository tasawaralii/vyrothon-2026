from fastapi import FastAPI

from app.api.routes import auth, discovery, grabs, health
from app.core.config import get_settings
from app.core.database import init_db
from app.core.error_handlers import register_error_handlers


def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Grabpic: Intelligent Identity & Retrieval Engine for large-scale "
            "event image indexing and selfie-based retrieval."
        ),
    )

    register_error_handlers(app)

    app.include_router(health.router, prefix=settings.api_prefix)
    app.include_router(discovery.router, prefix=settings.api_prefix)
    app.include_router(auth.router, prefix=settings.api_prefix)
    app.include_router(grabs.router, prefix=settings.api_prefix)

    @app.on_event("startup")
    def on_startup() -> None:
        init_db()

    return app


app = create_app()
