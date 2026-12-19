from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from typing import Optional
from app.utils.auth import get_current_user
from app.database import get_supabase

router = APIRouter(prefix="/bookmarks", tags=["bookmarks"])


class BookmarkCreate(BaseModel):
    status: Optional[str] = "saved"
    notes: Optional[str] = None


@router.get("/")
async def list_bookmarks(current_user: dict = Depends(get_current_user)):
    db = get_supabase()
    user_id = str(current_user["id"])
    res = (
        db.table("user_bookmarks")
        .select("id, scheme_id, status, notes, created_at, government_schemes(*)")
        .eq("user_id", user_id)
        .order("created_at", desc=True)
        .execute()
    )
    return {"bookmarks": res.data or []}


@router.post("/{scheme_id}")
async def add_bookmark(
    scheme_id: str,
    body: Optional[BookmarkCreate] = None,
    current_user: dict = Depends(get_current_user),
):
    db = get_supabase()
    user_id = str(current_user["id"])
    payload = {
        "user_id": user_id,
        "scheme_id": scheme_id,
        "status": (body.status if body and body.status else "saved"),
        "notes": (body.notes if body else None),
    }
    res = db.table("user_bookmarks").upsert(payload, on_conflict="user_id,scheme_id").execute()
    if not res.data:
        raise HTTPException(status_code=500, detail="Failed to save bookmark")
    return {"bookmark": res.data[0]}


@router.delete("/{scheme_id}")
async def remove_bookmark(
    scheme_id: str,
    current_user: dict = Depends(get_current_user),
):
    db = get_supabase()
    user_id = str(current_user["id"])
    db.table("user_bookmarks").delete().eq("user_id", user_id).eq("scheme_id", scheme_id).execute()
    return {"deleted": True, "scheme_id": scheme_id}
