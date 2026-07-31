"""
FastAPI application exposing the financial assistant as a REST API.

This module initializes the web application, configures CORS settings,
and provides an endpoint for processing user queries through the
FinancialAssistant service.
"""
from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Dict, Optional
from fastapi.middleware.cors import CORSMiddleware
from src.services.assistant import FinancialAssistant
from fastapi.responses import StreamingResponse, JSONResponse

load_dotenv()
app = FastAPI()
assistant = FinancialAssistant()

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

class ChatRequest(BaseModel):
    """
    Request model for chat interactions.

    Attributes:
        query (str): User's financial question.
        chat_history (list[dict], optional): Previous conversation messages used for query reformulation.
    """
    query: str
    chat_history: Optional[List[Dict[str,str]]] = []

@app.post("/api/chat")
def chat_endpoint(request: ChatRequest):
    """
    Processes a chat request and returns the assistant's response.

    The endpoint receives the user's query together with the recent chat
    history, forwards them to the financial assistant, and returns the
    generated answer as a JSON response.

    Args:
        request (ChatRequest): Incoming chat request.

    Returns:
        dict: JSON object containing either the assistant's response or
        an error message if processing fails.
    """
    try: 
        user_query = request.query
        chat_history = request.chat_history
        print(f"\n[API] React'tan gelen soru: {user_query}")

        return StreamingResponse(
            assistant.ask(user_query, chat_history),
            media_type="text/plain",
        )
    except Exception as e:
        print(f"[API ERROR]: {e}")
        return JSONResponse(
            status_code=500,
            content={"error": f"Bir hata oluştu: {str(e)}"}
        )