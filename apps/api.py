"""HTTP API: uvicorn apps.api:app"""
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from estate_lead_agent.chat import MAX_MESSAGE_LENGTH, ChatService, create_service

REQUESTS_PER_MINUTE = 30
_recent: dict[str, deque] = defaultdict(deque)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.service = create_service()
    yield
    app.state.service.close()


app = FastAPI(title="Ashcombe & Rowe lead agent", lifespan=lifespan)


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=MAX_MESSAGE_LENGTH)


class ChatOut(BaseModel):
    session_id: str
    reply: str
    ended: bool


def service(request: Request) -> ChatService:
    return request.app.state.service


def rate_limit(request: Request) -> None:
    """Simple per-address limit. Use a shared store such as Redis with more than one worker."""
    calls = _recent[request.client.host if request.client else "unknown"]
    now = time.monotonic()
    while calls and now - calls[0] > 60:
        calls.popleft()
    if len(calls) >= REQUESTS_PER_MINUTE:
        raise HTTPException(429, "Too many messages. Please wait a moment.")
    calls.append(now)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/sessions", response_model=ChatOut, dependencies=[Depends(rate_limit)])
def start(chat: ChatService = Depends(service)):
    session_id, greeting = chat.start()
    return ChatOut(session_id=session_id, reply=greeting, ended=False)


@app.post("/sessions/{session_id}/messages", response_model=ChatOut, dependencies=[Depends(rate_limit)])
def send(session_id: str, body: ChatIn, chat: ChatService = Depends(service)):
    try:
        reply = chat.send(session_id, body.message)
    except KeyError:
        raise HTTPException(404, "Session not found") from None
    return ChatOut(session_id=session_id, reply=reply.text, ended=reply.ended)


@app.delete("/sessions/{session_id}", status_code=204)
def delete(session_id: str, chat: ChatService = Depends(service)):
    """Erase a visitor's conversation, for example after a data deletion request."""
    chat.delete(session_id)
