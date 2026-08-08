"""
Chatbot Backend - FastAPI + Free LLM (Ollama or Hugging Face)

Uses Ollama by default (local, free, no API key).
Optional: Hugging Face Inference API (free tier) via USE_HF=true and HF_TOKEN.

Includes prompt engineering controls for response style and output format.
"""

from collections import deque
from typing import Optional

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from jinja2 import Environment, FileSystemLoader
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
import os

# Set USE_HF=true and HF_TOKEN=your_token to use Hugging Face instead of Ollama
USE_HUGGINGFACE = os.getenv("USE_HF", "false").lower() in ("true", "1", "yes")
HF_TOKEN = os.getenv("HF_TOKEN", "")
# Hugging Face model (free inference; smaller = faster)
HF_MODEL = os.getenv("HF_MODEL", "mistralai/Mistral-7B-Instruct-v0.2")

# Ollama settings (used when USE_HF is false)
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
# Local model name: run `ollama run mistral` (or llama3, phi) first
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "mistral")

# How many recent messages to keep for context
MAX_HISTORY_MESSAGES = 5

app = FastAPI(title="Adaptive Prompt Engineering Chatbot", version="1.0.0")

# Load HTML template from templates/ (path relative to this file so it works from any cwd)
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
template_env = Environment(loader=FileSystemLoader(os.path.join(_BASE_DIR, "templates")))


# ---------------------------------------------------------------------------
# Request/Response models
# ---------------------------------------------------------------------------
class ChatRequest(BaseModel):
    """Incoming chat request from the frontend."""

    message: str = Field(..., min_length=1, description="User message")
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    response_style: str = Field(default="normal")
    output_format: str = Field(default="paragraph")
    # Optional: pass existing history from frontend
    history: Optional[list[dict]] = None


class ChatResponse(BaseModel):
    """Response sent back to the client."""

    reply: str
    model_used: str
    response_style: str
    output_format: str
    history: list[dict]


# ---------------------------------------------------------------------------
# In-memory conversation store
# ---------------------------------------------------------------------------
conversation_store: dict[str, deque] = {}

# Default session when none provided
DEFAULT_SESSION = "default"


def get_history(session_id: str) -> deque:
    """Get or create conversation history for this session."""
    if session_id not in conversation_store:
        conversation_store[session_id] = deque(maxlen=MAX_HISTORY_MESSAGES)
    return conversation_store[session_id]


# ---------------------------------------------------------------------------
# Prompt engineering
# ---------------------------------------------------------------------------
BASE_PROMPT = """You are a helpful, friendly and versatile AI assistant.
Answer questions on any topic accurately and clearly.
If you don't know something, say so instead of making up information."""


RESPONSE_STYLES = {
    "normal": "Answer naturally and clearly.",
    "simple": "Explain the answer in simple language suitable for a beginner.",
    "detailed": "Give a detailed explanation covering important concepts and examples.",
    "step_by_step": "Explain the answer step by step without skipping important steps.",
    "expert": "Give a technically detailed answer suitable for an advanced user.",
    "exam": "Focus on definitions, key points, important facts and exam-relevant information.",
    "example": "Explain the concept using clear and practical examples."
}


OUTPUT_FORMATS = {
    "paragraph": "Present the answer using clear paragraphs.",
    "bullets": "Present the main information using bullet points.",
    "table": "Use a table when it is appropriate for the information.",
    "json": "Return the answer as valid JSON."
}


def build_system_prompt(response_style: str, output_format: str) -> str:
    """Create the final prompt based on the user's selections."""

    style = RESPONSE_STYLES.get(
        response_style,
        RESPONSE_STYLES["normal"]
    )

    output = OUTPUT_FORMATS.get(
        output_format,
        OUTPUT_FORMATS["paragraph"]
    )

    return f"""{BASE_PROMPT}

Response style:
{style}

Output format:
{output}

Follow the selected response style and output format while answering the user."""


def build_messages(
    history: deque,
    new_user_message: str,
    response_style: str,
    output_format: str
) -> list[dict]:
    """
    Build messages list for LLM using the selected prompt settings.
    """

    messages = [{
        "role": "system",
        "content": build_system_prompt(
            response_style,
            output_format
        )
    }]

    for msg in history:
        messages.append({
            "role": msg["role"],
            "content": msg["content"]
        })

    messages.append({
        "role": "user",
        "content": new_user_message
    })

    return messages


# ---------------------------------------------------------------------------
# LLM calls: Ollama (local) vs Hugging Face (free API)
# ---------------------------------------------------------------------------
async def call_ollama(messages: list[dict], temperature: float) -> str:
    """
    Call local Ollama /api/chat. No API key needed.
    Ensure Ollama is running and you have pulled a model: ollama run mistral
    """
    async with httpx.AsyncClient(timeout=120.0) as client:
        resp = await client.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json={
                "model": OLLAMA_MODEL,
                "messages": messages,
                "stream": False,
                "options": {"temperature": temperature},
            },
        )
        resp.raise_for_status()
        data = resp.json()
        return (data.get("message", {}) or {}).get("content", "").strip()


async def call_huggingface(
    messages: list[dict], temperature: float
) -> str:
    """
    Call Hugging Face Inference API (free tier).
    Requires HF_TOKEN in env. Model must support chat.
    """
    if not HF_TOKEN:
        raise HTTPException(
            status_code=500,
            detail="Hugging Face is enabled but HF_TOKEN is not set. Add HF_TOKEN to your environment.",
        )

    async with httpx.AsyncClient(timeout=120.0) as client:
        resp = await client.post(
            f"https://api-inference.huggingface.co/models/{HF_MODEL}/v1/chat/completions",
            headers={"Authorization": f"Bearer {HF_TOKEN}"},
            json={
                "messages": messages,
                "max_tokens": 512,
                "temperature": temperature,
            },
        )

        if resp.status_code != 200:
            detail = resp.text or resp.reason_phrase
            raise HTTPException(status_code=resp.status_code, detail=detail)

        data = resp.json()
        choices = data.get("choices", [])

        if not choices:
            raise HTTPException(
                status_code=502,
                detail="Empty response from Hugging Face"
            )

        return (choices[0].get("message", {}) or {}).get(
            "content", ""
        ).strip()

# ---------------------------------------------------------------------------
# API routes
# ---------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
async def index():
    """Serve the chat UI."""
    template = template_env.get_template("index.html")
    return template.render()


@app.get("/health")
async def health():
    """Health check; optionally verify Ollama is reachable when not using HF."""
    if not USE_HUGGINGFACE:
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                r = await client.get(f"{OLLAMA_BASE_URL}/api/tags")

                if r.status_code != 200:
                    return {
                        "status": "degraded",
                        "ollama": "unreachable"
                    }

                return {
                    "status": "ok",
                    "backend": "ollama",
                    "model": OLLAMA_MODEL
                }

        except Exception as e:
            return {
                "status": "degraded",
                "ollama": str(e)
            }

    return {
        "status": "ok",
        "backend": "huggingface",
        "model": HF_MODEL
    }

@app.post("/api/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    session_id: str = DEFAULT_SESSION
):
    """
    Main chat endpoint.
    Builds a prompt using the selected response style and output format.
    """

    user_message = request.message.strip()
    temperature = request.temperature
    response_style = request.response_style.lower()
    output_format = request.output_format.lower()

    if response_style not in RESPONSE_STYLES:
        response_style = "normal"

    if output_format not in OUTPUT_FORMATS:
        output_format = "paragraph"

    history = get_history(session_id)

    # Optional: sync with frontend-provided history
    if request.history:
        history.clear()

        for m in request.history[-MAX_HISTORY_MESSAGES:]:
            if m.get("role") in ("user", "assistant") and m.get("content"):
                history.append({
                    "role": m["role"],
                    "content": m["content"]
                })

    # Build messages using prompt engineering settings
    messages = build_messages(
        history,
        user_message,
        response_style,
        output_format
    )
    if USE_HUGGINGFACE:
        reply = await call_huggingface(messages, temperature)
        model_used = HF_MODEL
    else:
        reply = await call_ollama(messages, temperature)
        model_used = OLLAMA_MODEL

    # Append to conversation memory
    history.append({
        "role": "user",
        "content": user_message
    })
    history.append({
        "role": "assistant",
        "content": reply
    })
    return ChatResponse(
        reply=reply,
        model_used=model_used,
        response_style=response_style,
        output_format=output_format,
        history=[
            {
                "role": m["role"],
                "content": m["content"]
            }
            for m in history
        ],
    )

# Optional: mount static files if you add CSS/JS files later
# app.mount("/static", StaticFiles(directory="static"), name="static")
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000
    )