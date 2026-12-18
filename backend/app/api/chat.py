from datetime import date

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.audit import audit
from app.core.security import get_current_user
from app.db.models import ChatSession, User
from app.db.session import get_db
from app.deps import effective_sectors
from app.services.chat import stream_answer

router = APIRouter(prefix="/chat", tags=["chat"])


class AskIn(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    sectors: list[str] | None = None
    date_from: date | None = None
    date_to: date | None = None
    doc_ids: list[int] | None = None


def _own_session(db: Session, user: User, session_id: int) -> ChatSession:
    s = db.get(ChatSession, session_id)
    if s is None or s.user_id != user.id:
        raise HTTPException(404, "Conversation not found")
    return s


def message_out(m) -> dict:
    return {"id": m.id, "role": m.role, "content": m.content, "citations": m.citations, "provider": m.provider,
            "model": m.model, "created_at": m.created_at.isoformat()}


@router.post("/sessions", status_code=201)
def create_session(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    s = ChatSession(user_id=user.id)
    db.add(s)
    db.commit()
    return {"id": s.id, "title": s.title}


@router.get("/sessions")
def list_sessions(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    rows = db.scalars(select(ChatSession).where(ChatSession.user_id == user.id).order_by(ChatSession.id.desc()).limit(50)).all()
    return [{"id": s.id, "title": s.title, "created_at": s.created_at.isoformat()} for s in rows]


@router.get("/sessions/{session_id}")
def get_session(session_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    s = _own_session(db, user, session_id)
    return {"id": s.id, "title": s.title, "messages": [message_out(m) for m in s.messages]}


@router.delete("/sessions/{session_id}", status_code=204)
def delete_session(session_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    s = _own_session(db, user, session_id)
    db.delete(s)
    db.commit()


@router.post("/sessions/{session_id}/messages")
def ask(session_id: int, body: AskIn, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    session = _own_session(db, user, session_id)
    sectors = effective_sectors(user, body.sectors)
    audit(db, user, "chat.ask", f"session:{session.id}", sectors=sectors, date_from=str(body.date_from), date_to=str(body.date_to))
    gen = stream_answer(
        db, user, session, body.question.strip(), sectors=sectors, date_from=body.date_from, date_to=body.date_to, doc_ids=body.doc_ids
    )
    return StreamingResponse(gen, media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
