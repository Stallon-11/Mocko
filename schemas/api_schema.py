from pydantic import BaseModel

class GenerateQuestion(BaseModel):
    subject_field: str

class GenerateResponse(BaseModel):
    question: str
    user_response: str
