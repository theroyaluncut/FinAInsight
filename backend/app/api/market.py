from fastapi import APIRouter, Depends, HTTPException, Query

from app.core.security import get_current_user
from app.db.models import User
from app.market.base import MarketDataError
from app.market.service import get_market_service

router = APIRouter(prefix="/market", tags=["market"])


def _svc_call(fn, *args):
    try:
        return fn(*args)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except MarketDataError as exc:
        raise HTTPException(502, f"Market data unavailable: {exc}") from exc


@router.get("/{ticker}/quote")
def quote(ticker: str, user: User = Depends(get_current_user)):
    return _svc_call(get_market_service().quote, ticker).to_dict()


@router.get("/{ticker}/fundamentals")
def fundamentals(ticker: str, user: User = Depends(get_current_user)):
    return _svc_call(get_market_service().fundamentals, ticker).to_dict()


@router.get("/{ticker}/history")
def history(ticker: str, days: int = Query(90, ge=5, le=365), user: User = Depends(get_current_user)):
    return _svc_call(get_market_service().history, ticker, days).to_dict()
