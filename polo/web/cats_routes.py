"""Pages for the cats of the household: /cats. Owned by the cats feature.

Anyone signed in can see the cats; only an admin can change them (the same
split as Settings, which is where the one cat's name used to live).

The model tells cats apart by words. A reference photo is therefore put into
words by the model once, here, when it is uploaded for a cat that has no
description (one call to the PC, a second or so). If the PC does not answer,
the photo is kept and the worker describes it before it next needs it.
"""

from __future__ import annotations

import time
from datetime import timedelta

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import RedirectResponse

from .. import cats, stats
from . import deps, routes
from .deps import Page, admin_page, page

router = APIRouter(dependencies=[Depends(deps.require_user)])

NOTICES = {
    "added": "Added.",
    "saved": "Saved.",
    "photo": "Photo saved.",
    "photo-later": "Photo saved. The model did not answer, so the photo has not been put into "
                   "words yet; that will happen when a cat next comes to the bowl.",
    "photo-removed": "Photo removed.",
    "deactivated": "Removed from the household. Past drinks keep the name.",
    "deleted": "Removed.",
    "back": "Back in the household.",
}


def _cats_page(p: Page, status_code: int = 200, **context):
    conn, now, hh = p.conn, time.time(), p.household
    today = stats.local_date(now)
    week = {r["cat_id"]: r for r in stats.by_cat(conn, today - timedelta(days=6), today)}
    rows = []
    for cat in sorted(hh.all_cats, key=lambda c: (not c["active"], c["id"])):
        seen = week.get(cat["id"])
        from_photo = cats.photo_words(conn, cat)
        rows.append({**cat, "week_count": seen["count"] if seen else 0,
                     "last_start_ts": seen["last_start_ts"] if seen else None,
                     "photo_words": from_photo,
                     # Without words the model has nothing to recognise the cat
                     # by: a photo counts only once it has been put into words.
                     "unrecognisable": hh.multi and cat["active"]
                     and not (cat["description"] or from_photo)})
    return p.render("cats.html", status_code, cats=rows, now=now, today=today,
                    notice=NOTICES.get(p.request.query_params.get("ok", "")),
                    unknown_week=(week.get(None) or {}).get("count", 0),
                    can_add=len(hh.cats) < cats.MAX_ACTIVE, max_cats=cats.MAX_ACTIVE,
                    name_max=cats.NAME_MAX, description_max=cats.DESCRIPTION_MAX,
                    photo_max=cats.PHOTO_MAX_SIDE, **context)


# The single model call; tests replace it. None = polo.judge.ask_json.
ask_fn = None


def _describe_photo(p: Page, cat_id: int) -> bool:
    """Has the model put the cat's photo into words if those words are needed
    (a photo, no description, no words yet). False when it was needed and did
    not work; the worker will then do it."""
    cat = cats.get(p.conn, cat_id)
    if not cat or not cat["photo"] or cat["description"] or cats.photo_words(p.conn, cat):
        return True
    try:
        ask = ask_fn
        if ask is None:
            from .. import judge
            ask = judge.ask_json
        cats.describe_photo(p.conn, p.data_dir, cat, ask,
                            model=routes.judge_settings(p.conn)["model"],
                            ollama_url=p.request.app.state.ollama_url)
    except Exception:   # the PC is off, the model is missing, the answer is unusable
        return False
    return True


def _done(what: str) -> RedirectResponse:
    return RedirectResponse(f"/cats?ok={what}", 303)


def _refused(p: Page, error: cats.CatError, **context):
    p.forget_household()
    return _cats_page(p, 400, error=str(error), **context)


@router.get("/cats")
def cats_page(p: Page = Depends(page)):
    return _cats_page(p)


@router.post("/cats")
def cat_add(p: Page = Depends(admin_page), name: str = Form(""), description: str = Form("")):
    try:
        cats.add(p.conn, name, description)
    except cats.CatError as e:
        return _refused(p, e, new={"name": name, "description": description})
    return _done("added")


@router.post("/cats/{cat_id}")
def cat_save(cat_id: int, p: Page = Depends(admin_page), name: str = Form(""),
             description: str = Form("")):
    if cats.get(p.conn, cat_id) is None:
        raise HTTPException(404, "That cat does not exist.")
    try:
        cats.update(p.conn, cat_id, name=name, description=description)
    except cats.CatError as e:
        return _refused(p, e)
    _describe_photo(p, cat_id)      # the description may just have been emptied
    return _done("saved")


@router.post("/cats/{cat_id}/photo")
def cat_photo(cat_id: int, p: Page = Depends(admin_page), photo: UploadFile = File(...)):
    if cats.get(p.conn, cat_id) is None:
        raise HTTPException(404, "That cat does not exist.")
    try:
        # One byte more than allowed is enough to know it is too large.
        cats.set_photo(p.conn, p.data_dir, cat_id, photo.file.read(cats.PHOTO_MAX_BYTES + 1))
    except cats.CatError as e:
        return _refused(p, e)
    return _done("photo" if _describe_photo(p, cat_id) else "photo-later")


@router.post("/cats/{cat_id}/photo/remove")
def cat_photo_remove(cat_id: int, p: Page = Depends(admin_page)):
    try:
        cats.clear_photo(p.conn, p.data_dir, cat_id)
    except cats.CatError:
        raise HTTPException(404, "That cat does not exist.") from None
    return _done("photo-removed")


@router.post("/cats/{cat_id}/remove")
def cat_remove(cat_id: int, p: Page = Depends(admin_page)):
    """Takes the cat out of the household: deactivated when it has history,
    deleted when nothing refers to it."""
    if cats.get(p.conn, cat_id) is None:
        raise HTTPException(404, "That cat does not exist.")
    try:
        return _done(cats.remove(p.conn, p.data_dir, cat_id))
    except cats.CatError as e:
        return _refused(p, e)


@router.post("/cats/{cat_id}/restore")
def cat_restore(cat_id: int, p: Page = Depends(admin_page)):
    if cats.get(p.conn, cat_id) is None:
        raise HTTPException(404, "That cat does not exist.")
    try:
        cats.reactivate(p.conn, cat_id)
    except cats.CatError as e:
        return _refused(p, e)
    return _done("back")
