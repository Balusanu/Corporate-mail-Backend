import os
from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_classic.chains import LLMChain

from prompts import email_prompt

load_dotenv()

app = FastAPI(
    title="Corporate Email Generator API",
    version="2.0"
)

# ------------------------
# Request Model
# ------------------------
class EmailRequest(BaseModel):
    text: str
    tone: str
    email_type: str
    length: str
    formality: str
    audience: str
    urgency: str
    cta: bool
    signature: str
    language_style: str

# ------------------------
# LLM
# ------------------------
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.4
)

chain = LLMChain(llm=llm, prompt=email_prompt)

# ------------------------
# Endpoint
# ------------------------
@app.post("/generate")
def generate_email(req: EmailRequest):

    response = chain.invoke(req.dict())

    return {
        "email": response["text"]
    }
