import base64
import hashlib
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone

import bcrypt
import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.models import Document, User
from app.db.session import get_db

ALGORITHM = "HS256"
_bearer = HTTPBearer(auto_error=False)


def _prehash(password: str) -> bytes:
    # bcrypt only reads 72 bytes; pre-hash so long passphrases are fully used.
    return base64.b64encode(hashlib.sha256(password.encode("utf-8")).digest())


def hash_password(password: str) -> str:
    return bcrypt.hashpw(_prehash(password), bcrypt.gensalt(rounds=12)).decode("ascii")


def verify_password(password: str, hashed: str) -> bool:
    try:
        return bcrypt.checkpw(_prehash(password), hashed.encode("ascii"))
    except ValueError:
        return False


def validate_password_strength(password: str) -> None:
    if len(password) < 10:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Password must be at least 10 characters")


def create_token(user_id: int, kind: str) -> str:
    s = get_settings()
    ttl = timedelta(minutes=s.access_token_minutes) if kind == "access" else timedelta(days=s.refresh_token_days)
    now = datetime.now(timezone.utc)
    payload = {"sub": str(user_id), "type": kind, "iat": now, "exp": now + ttl}
    return jwt.encode(payload, s.secret_key, algorithm=ALGORITHM)


def decode_token(token: str, kind: str) -> int:
    try:
        payload = jwt.decode(token, get_settings().secret_key, algorithms=[ALGORITHM])
    except jwt.PyJWTError as exc:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or expired token") from exc
    if payload.get("type") != kind:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Wrong token type")
    return int(payload["sub"])


def get_current_user(
    creds: HTTPAuthorizationCredentials | None = Depends(_bearer),
    db: Session = Depends(get_db),
) -> User:
    if creds is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Not authenticated", headers={"WWW-Authenticate": "Bearer"})
    user = db.get(User, decode_token(creds.credentials, "access"))
    if user is None or not user.is_active:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "User inactive or not found")
    return user


def require_role(*roles: str):
    allowed = set(roles)

    def dep(user: User = Depends(get_current_user)) -> User:
        if user.role not in allowed:
            raise HTTPException(status.HTTP_403_FORBIDDEN, f"Requires role: {', '.join(sorted(allowed))}")
        return user

    return dep


# ---- sector entitlements -------------------------------------------------

def allowed_sectors(user: User) -> list[str] | None:
    """None means unrestricted."""
    if user.role == "admin" or not user.sectors:
        return None
    return list(user.sectors)


def can_view_document(user: User, doc: Document) -> bool:
    sectors = allowed_sectors(user)
    return sectors is None or doc.sector in sectors


def get_visible_document(db: Session, user: User, doc_id: int) -> Document:
    doc = db.get(Document, doc_id)
    # 404 (not 403) for out-of-entitlement docs so existence isn't leaked.
    if doc is None or not can_view_document(user, doc):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found")
    return doc


# ---- login throttling ----------------------------------------------------

class LoginThrottle:
    def __init__(self) -> None:
        self._fails: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def _prune(self, key: str, now: float, window: int) -> deque[float]:
        q = self._fails[key]
        while q and now - q[0] > window:
            q.popleft()
        return q

    def check(self, key: str) -> None:
        s = get_settings()
        with self._lock:
            q = self._prune(key, time.monotonic(), s.login_window_seconds)
            if len(q) >= s.login_max_failures:
                raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "Too many failed logins; try again shortly")

    def fail(self, key: str) -> None:
        with self._lock:
            self._fails[key].append(time.monotonic())

    def reset(self, key: str) -> None:
        with self._lock:
            self._fails.pop(key, None)


login_throttle = LoginThrottle()
