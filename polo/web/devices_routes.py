"""Pages for managing cameras: /devices. Owned by the devices feature.

Anyone signed in can see the cameras and how they are doing; only an admin
can add one or change one. A camera's upload token is shown exactly once, in
the answer to the request that created it (adding the camera, or asking for
a new token); the database keeps only its hash.
"""

from __future__ import annotations

import time
from urllib.parse import quote

from fastapi import APIRouter, Depends, Form
from fastapi.responses import RedirectResponse

from .. import devices, stats
from . import deps, views
from .deps import Page, admin_page, page

router = APIRouter(dependencies=[Depends(deps.require_user)])

NOTICES = {
    "saved": "Saved.",
    "off": "Switched off. Its uploads are refused until you switch it on again; "
           "its events stay.",
    "on": "Switched on again.",
    "deleted": "Camera removed.",
}


def _cameras(p: Page, now: float) -> list[dict]:
    """Every camera with its sign of life: `seen_ts`, `state` (see
    devices.state) and the newest picture it sent, if any."""
    rows = devices.overview(p.conn, now)
    for d in rows:
        d["local"] = d["kind"] == "local"
        d["picture"] = d["picture_ts"] = None
        if d["local"]:
            # The Pi's own camera has no check-ins; its heartbeat frames are its sign of life.
            beat = views.heartbeat(p.data_dir)
            d["seen_ts"] = beat["ts"] if beat else None
            if beat:
                d["picture"], d["picture_ts"] = beat["url"], beat["ts"]
        else:
            d["seen_ts"] = d["last_seen_ts"]
            try:
                taken = devices.heartbeat_file(p.data_dir, d["id"]).stat().st_mtime
            except OSError:
                taken = None
            if taken is not None:
                # The file is replaced in place, and /media lets browsers keep
                # images for a week: the time in the address makes each one new.
                d["picture"] = f"/media/devices/{d['id']}/heartbeat.jpg?v={int(taken)}"
                d["picture_ts"] = taken
        d["state"] = devices.state(d, d["seen_ts"], now)
    return rows


def _page(p: Page, status_code: int = 200, **context):
    now = time.time()
    cameras = _cameras(p, now)
    return p.render(
        "devices.html", status_code, cameras=cameras, now=now, today=stats.local_date(now),
        n_remote=sum(not d["local"] for d in cameras),
        notice=NOTICES.get(p.request.query_params.get("ok", "")),
        hub_url=str(p.request.base_url).rstrip("/"),
        quiet_min=int(devices.QUIET_AFTER_S // 60),
        name_max=devices.MAX_NAME_CHARS, bowl_max=devices.MAX_BOWL_CHARS, **context)


def _done(what: str, device_id: int | None = None) -> RedirectResponse:
    anchor = f"#camera-{device_id}" if device_id is not None else ""
    return RedirectResponse(f"/devices?ok={quote(what)}{anchor}", 303)


@router.get("/devices")
def cameras_page(p: Page = Depends(page)):
    return _page(p)


@router.post("/devices")
def add_camera(p: Page = Depends(admin_page), name: str = Form(""), bowl: str = Form("")):
    try:
        device_id, token = devices.register(p.conn, name, bowl)
    except devices.DeviceError as e:
        return _page(p, 400, error=str(e), new_name=name, new_bowl=bowl)
    # Rendered here, not after a redirect: this answer is the only place the
    # token ever appears.
    return _page(p, new_token={"device": devices.get(p.conn, device_id), "token": token,
                               "fresh": True})


@router.post("/devices/{device_id}/token")
def new_token(device_id: int, p: Page = Depends(admin_page)):
    try:
        token = devices.regenerate_token(p.conn, device_id)
    except devices.DeviceError as e:
        return _page(p, 400, error=str(e))
    return _page(p, new_token={"device": devices.get(p.conn, device_id), "token": token,
                               "fresh": False})


@router.post("/devices/{device_id}/rename")
def rename_camera(device_id: int, p: Page = Depends(admin_page), name: str = Form(""),
                  bowl: str = Form("")):
    try:
        devices.rename(p.conn, device_id, name, bowl)
    except devices.DeviceError as e:
        return _page(p, 400, error=str(e))
    return _done("saved", device_id)


@router.post("/devices/{device_id}/enabled")
def switch_camera(device_id: int, p: Page = Depends(admin_page), on: str = Form("")):
    try:
        devices.set_enabled(p.conn, device_id, on == "1")
    except devices.DeviceError as e:
        return _page(p, 400, error=str(e))
    return _done("on" if on == "1" else "off", device_id)


@router.post("/devices/{device_id}/delete")
def delete_camera(device_id: int, p: Page = Depends(admin_page)):
    try:
        devices.delete(p.conn, device_id, p.data_dir)
    except devices.DeviceError as e:
        return _page(p, 400, error=str(e))
    return _done("deleted")
