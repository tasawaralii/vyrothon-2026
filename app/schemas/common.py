from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str = "ok"
    service: str = "grabpic"


class ErrorBody(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorBody
