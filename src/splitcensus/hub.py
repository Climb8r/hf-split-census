"""Stage 1: list the most-downloaded public datasets on the Hub (resumable)."""
from __future__ import annotations
import json, os, re
from pathlib import Path
from .http import Client

API = "https://huggingface.co/api/datasets?sort=downloads&direction=-1&limit=100"
KEEP = ("id", "author", "downloads", "likes", "tags", "gated", "private", "disabled", "lastModified", "createdAt")

def _next_link(link_header: str | None) -> str | None:
    if not link_header:
        return None
    m = re.search(r'<([^>]+)>;\s*rel="next"', link_header)
    return m.group(1) if m else None

def fetch_top(n: int, ckpt_dir: Path, client: Client | None = None) -> list[dict]:
    """Fetch the top-n datasets by downloads. Each page is saved as page_XXXX.json together
    with the cursor for the next page, so a rerun resumes from the last saved page."""
    client = client or Client()
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    state_f = ckpt_dir / "state.json"
    state = json.loads(state_f.read_text()) if state_f.exists() else {"next": API, "page": 0}
    rows = load_pages(ckpt_dir)
    while len(rows) < n and state["next"]:
        r = client.get(state["next"])
        r.raise_for_status()
        page = [{k: d.get(k) for k in KEEP} for d in r.json()]
        (ckpt_dir / f"page_{state['page']:04d}.json").write_text(json.dumps(page))
        rows.extend(page)
        state = {"next": _next_link(r.headers.get("link")), "page": state["page"] + 1}
        state_f.write_text(json.dumps(state))
    return rows[:n]

def load_pages(ckpt_dir: Path) -> list[dict]:
    rows: list[dict] = []
    for f in sorted(ckpt_dir.glob("page_*.json")):
        rows.extend(json.loads(f.read_text()))
    return rows
