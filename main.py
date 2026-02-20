import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from prompts import email_prompt


# ---------------------------------------------------
# Load Environment Variables
# ---------------------------------------------------
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not set in environment variables")


# ---------------------------------------------------
# FastAPI App
# ---------------------------------------------------
app = FastAPI(
    title="AI Corporate Email Generator API",
    version="3.0.0"
)

# Enable CORS (important for Streamlit frontend)
FRONTEND_URL = os.getenv("FRONTEND_URL")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[FRONTEND_URL],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------
# Request Schema (Pydantic v2)
# ---------------------------------------------------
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


# ---------------------------------------------------
# LLM Setup (Groq)
# ---------------------------------------------------
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.4
)

# Output parser
parser = StrOutputParser()

# LCEL chain (Prompt → LLM → Parser)
chain = email_prompt | llm | parser


# ---------------------------------------------------
# Health Check Endpoint
# ---------------------------------------------------
@app.get("/health")
async def health_check():
    return {"status": "healthy"}


# ---------------------------------------------------
# Generate Email Endpoint
# ---------------------------------------------------
@app.post("/generate")
async def generate_email(request: EmailRequest):
    try:
        # Pydantic v2 uses model_dump()
        input_data = request.model_dump()

        response = await chain.ainvoke(input_data)

        return {"email": response}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))