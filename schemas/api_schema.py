from pydantic import BaseModel

class GenerateQuestion(BaseModel):
    job: dict

class GenerateResponse(BaseModel):
    job: dict
    question: str
    user_response: str
