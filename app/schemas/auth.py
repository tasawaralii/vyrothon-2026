from pydantic import BaseModel


class SelfieAuthResponse(BaseModel):
    grab_id: str
    access_token: str
    token_type: str = "bearer"
    distance: float
