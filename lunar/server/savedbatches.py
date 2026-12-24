"""Named validation batch drafts, stored atomically beside saved prompts."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..core import paths
from .prompts import clean_name

router = APIRouter(prefix="/api/saved-batches", tags=["validation"])
MAX_SETS = 500
MAX_ROWS = 100
_lock = Lock()


class BatchRow(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    prompt: str = Field(max_length=20_000)
    weight: float = Field(ge=-5, le=5)
    seedCount: int = Field(ge=1, le=64)
    keepSeeds: bool
    seeds: list[int] = Field(max_length=64)

    def checked(self) -> dict:
        if any(seed < 0 or seed > 0xffffffff for seed in self.seeds):
            raise ValueError("seeds must be unsigned 32-bit integers")
        return self.model_dump()


class SaveBody(BaseModel):
    name: str
    rows: list[BatchRow] = Field(min_length=1, max_length=MAX_ROWS)


class DeleteBody(BaseModel):
    name: str


def store_file() -> Path:
    return paths.CONFIG_DIR / "saved-batches.json"


def read() -> list[dict]:
    try:
        raw = json.loads(store_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    items = raw.get("sets") if isinstance(raw, dict) else None
    if not isinstance(items, list):
        return []
    result, seen = [], set()
    for item in items:
        try:
            body = SaveBody.model_validate(item and {"name": item["name"], "rows": item["rows"]})
            name = clean_name(body.name)
            rows = [row.checked() for row in body.rows]
            saved_at = item["saved_at"]
            if not isinstance(saved_at, str) or not saved_at or name.lower() in seen:
                continue
        except (ValidationError, ValueError, KeyError, TypeError):
            continue
        seen.add(name.lower())
        result.append({"name": name, "rows": rows, "saved_at": saved_at})
        if len(result) >= MAX_SETS:
            break
    return result


def _write(items: list[dict]) -> None:
    target = store_file()
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.name + ".tmp")
    temp.write_text(json.dumps({"sets": items}, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(temp, target)


@router.get("")
def listing():
    with _lock:
        return {"sets": read()}


@router.post("")
def save_batches(body: SaveBody):
    try:
        name = clean_name(body.name)
        rows = [row.checked() for row in body.rows]
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    entry = {"name": name, "rows": rows, "saved_at": datetime.now(timezone.utc).isoformat()}
    with _lock:
        items = read()
        for index, item in enumerate(items):
            if item["name"].lower() == name.lower():
                items[index] = entry
                break
        else:
            if len(items) >= MAX_SETS:
                raise HTTPException(422, f"There is room for {MAX_SETS} saved batch sets")
            items.append(entry)
        _write(items)
        return {"sets": items}


@router.post("/delete")
def delete_batches(body: DeleteBody):
    with _lock:
        items = read()
        kept = [item for item in items if item["name"].lower() != " ".join(body.name.split()).lower()]
        if len(kept) == len(items):
            raise HTTPException(404, "Saved batches not found")
        _write(kept)
        return {"sets": kept}
