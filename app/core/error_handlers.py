from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.core.exceptions import GrabpicError


def register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(GrabpicError)
    async def grabpic_error_handler(_: Request, exc: GrabpicError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "code": exc.code,
                    "message": exc.message,
                }
            },
        )
