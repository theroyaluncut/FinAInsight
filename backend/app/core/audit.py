from sqlalchemy.orm import Session

from app.db.models import AuditLog, User


def audit(db: Session, user: User | int | None, action: str, resource: str | None = None, **detail) -> None:
    """Record an action. Never pass document text or chat content in `detail`."""
    uid = user.id if isinstance(user, User) else user
    db.add(AuditLog(user_id=uid, action=action, resource=resource, detail=detail))
    db.commit()
