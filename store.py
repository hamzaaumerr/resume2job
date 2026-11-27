"""Resume2Job: vector-DB layer: stores the profile as small, searchable chunks in ChromaDB.

Storage model
-------------
Every profile entry the user saves is split into atomic chunks:
  * experience / projects -> one chunk per bullet; the role/project header is kept
    in metadata and also prefixed to the embedded text, so a bullet is embedded with
    its context ("Data Engineer, Acme: Built Airflow pipelines ...").
  * skills                -> one chunk per skill.
  * contact / education   -> one chunk per entry (always included in a resume).
Retrieval then returns only the chunks that match the job description, and
`format_hits` rebuilds readable blocks (header + only the matching bullets).

Groq has no embeddings API, so embeddings are computed locally by Chroma's built-in
default embedding function (ONNX MiniLM; no API key, no torch).
"""
from __future__ import annotations

import re
import time
import uuid
from pathlib import Path

import chromadb

DB_PATH = Path(__file__).parent / "chroma_db"

SECTIONS = {
    "contact": "Contact info",
    "education": "Education",
    "skills": "Skills",
    "experience": "Experience",
    "projects": "Projects",
}
ROLE_SECTIONS = ("experience", "projects")
_BULLET = re.compile(r"^\s*(?:[-•*–—▪●◦]|\d+[.)])\s+")


# ---------------------------------------------------------------- chunking
def _split_top_level(line: str) -> list[str]:
    """Split on , ; | • but not inside brackets, e.g. 'AWS (S3, Lambda), Docker'."""
    parts, cur, depth = [], [], 0
    for ch in line:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        if ch in ",;|•" and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return parts


def split_skills(text: str) -> list[str]:
    items: list[str] = []
    for line in text.splitlines():
        line = _BULLET.sub("", line)
        m = re.match(r"^\s*[^:,(]{1,30}:\s*(.+)$", line)  # drop "Languages:" style labels
        if m:
            line = m.group(1)
        items += _split_top_level(line)
    seen, out = set(), []
    for it in (i.strip(" \t-–—*") for i in items):
        if it and it.lower() not in seen:
            seen.add(it.lower())
            out.append(it)
    return out


def split_entry(section: str, text: str) -> tuple[str, list[str]]:
    """Return (header, chunks) for one entry."""
    text = text.strip()
    if section in ("contact", "education"):
        return "", [text]
    if section == "skills":
        return "", split_skills(text) or [text]

    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
    first_bullet = next((i for i, ln in enumerate(lines) if _BULLET.match(ln)), None)
    if first_bullet is not None:
        header = " ".join(ln.strip() for ln in lines[:first_bullet])
        items: list[str] = []
        for ln in lines[first_bullet:]:
            if _BULLET.match(ln):
                items.append(_BULLET.sub("", ln).strip())
            else:  # wrapped continuation of the previous bullet
                items[-1] += " " + ln.strip()
        return header, [i for i in items if i]

    # No bullets: first line is the header, the rest is split into sentences.
    if len(lines) == 1:
        return "", [lines[0]]
    header, items = lines[0], []
    for ln in lines[1:]:
        items += [s for s in re.split(r"(?<=[.!?])\s+", ln.strip()) if s] if len(ln) > 200 else [ln.strip()]
    return header, items


def chunk_text(text: str, size: int = 700) -> list[str]:
    """Split a long job description into paragraph-ish query chunks.

    The embedding model truncates long inputs, so one query per chunk keeps the whole
    job description represented in retrieval.
    """
    paras = [p.strip() for p in re.split(r"\n\s*\n|\n(?=[-•*])", text) if p.strip()]
    chunks, cur = [], ""
    for p in paras:
        if cur and len(cur) + len(p) > size:
            chunks.append(cur)
            cur = p
        else:
            cur = f"{cur}\n{p}".strip()
    if cur:
        chunks.append(cur)
    return chunks or [text.strip()[:size]]


# ---------------------------------------------------------------- formatting
def format_hits(hits: list[dict]) -> list[str]:
    """Rebuild readable blocks: role/project header + only the retrieved bullets."""
    groups: dict[str, list[dict]] = {}
    for h in hits:
        groups.setdefault(h["entry_id"], []).append(h)
    blocks = []
    for hs in sorted(groups.values(), key=lambda g: g[0]["created"]):
        hs.sort(key=lambda h: h["item_order"])
        lines = [f"- {h['text']}" for h in hs]
        if hs[0]["header"]:
            lines.insert(0, hs[0]["header"])
        blocks.append("\n".join(lines))
    return blocks


def format_skills(hits: list[dict]) -> str:
    return ", ".join(h["text"] for h in sorted(hits, key=lambda h: (h["created"], h["item_order"])))


# ---------------------------------------------------------------- store
def _collection_name(profile: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]", "_", profile).strip("_-")[:50] or "default"
    return f"profile-{slug}"


class ProfileStore:
    def __init__(self, profile: str = "default", path: Path = DB_PATH):
        self.client = chromadb.PersistentClient(path=str(path))
        self.col = self.client.get_or_create_collection(
            _collection_name(profile), metadata={"hnsw:space": "cosine"}
        )
        self._migrate_legacy()

    # -- writes
    def add(self, section: str, text: str, created: float | None = None) -> str:
        if section not in SECTIONS:
            raise ValueError(f"Unknown section: {section}")
        text = text.strip()
        if not text:
            raise ValueError("Entry is empty")
        header, items = split_entry(section, text)
        entry_id, created = uuid.uuid4().hex, created or time.time()
        docs, metas, ids = [], [], []
        for n, item in enumerate(items):
            # Embed bullets together with their role/project header for better matching.
            docs.append(f"{header}: {item}" if header and section in ROLE_SECTIONS else item)
            metas.append(
                {
                    "section": section,
                    "entry_id": entry_id,
                    "header": header,
                    "item": item,
                    "item_order": n,
                    "created": created,
                    "entry_text": text,  # original text, used by the UI list
                }
            )
            ids.append(f"{entry_id}-{n}")
        self.col.add(ids=ids, documents=docs, metadatas=metas)
        return entry_id

    def delete(self, entry_id: str) -> None:
        self.col.delete(where={"entry_id": entry_id})

    def _migrate_legacy(self) -> None:
        """Re-chunk entries saved by the old version (one record per whole entry)."""
        res = self.col.get(include=["documents", "metadatas"])
        for i, d, m in zip(res["ids"], res["documents"], res["metadatas"]):
            if "entry_id" not in (m or {}) and (m or {}).get("section") in SECTIONS:
                self.col.delete(ids=[i])
                self.add(m["section"], d, created=m.get("created"))

    # -- reads (entry level, for the UI)
    def list(self, section: str) -> list[dict]:
        res = self.col.get(where={"section": section}, include=["metadatas"])
        entries: dict[str, dict] = {}
        for m in res["metadatas"]:
            entries.setdefault(
                m["entry_id"], {"id": m["entry_id"], "text": m["entry_text"], "created": m["created"]}
            )
        return sorted(entries.values(), key=lambda e: e["created"])

    def all_texts(self, section: str) -> list[str]:
        return [e["text"] for e in self.list(section)]

    def count(self, section: str) -> int:
        return len(self.col.get(where={"section": section}, include=[])["ids"])

    # -- retrieval (chunk level)
    def retrieve(
        self,
        section: str,
        queries: list[str],
        k: int,
        min_similarity: float = 0.0,
        min_keep: int = 0,
        literal_text: str | None = None,
    ) -> list[dict]:
        """Return only the chunks relevant to the queries (the job description).

        * semantic search over all chunks of the section (best match over all query chunks)
        * keep chunks with similarity >= min_similarity, at most k, but never fewer than min_keep
        * if literal_text is given (skills), chunks that appear verbatim in it always qualify
        """
        if k <= 0:
            return []
        res = self.col.get(where={"section": section}, include=["metadatas"])
        metas = dict(zip(res["ids"], res["metadatas"]))
        if not metas:
            return []

        sims: dict[str, float] = {}
        via: dict[str, str] = {}
        if queries:
            out = self.col.query(
                query_texts=queries,
                n_results=min(max(k * 3, 10), len(metas)),
                where={"section": section},
                include=["distances"],
            )
            for ids, dists in zip(out["ids"], out["distances"]):
                for i, dist in zip(ids, dists):
                    sim = 1.0 - dist  # cosine distance -> similarity
                    if sim > sims.get(i, -1.0):
                        sims[i], via[i] = sim, "semantic"

        if literal_text:
            for i, m in metas.items():
                item = m["item"]
                if 2 <= len(item) <= 40:
                    flags = 0 if len(item) <= 3 else re.IGNORECASE  # avoid matching "go", "r"
                    if re.search(rf"(?<!\w){re.escape(item)}(?!\w)", literal_text, flags):
                        sims[i], via[i] = 1.0, "exact"

        ranked = sorted(sims.items(), key=lambda kv: kv[1], reverse=True)
        chosen = [kv for kv in ranked if kv[1] >= min_similarity][:k]
        if len(chosen) < min_keep:
            chosen = ranked[: min(min_keep, k)]

        return [
            {
                "id": i,
                "entry_id": metas[i]["entry_id"],
                "header": metas[i]["header"],
                "text": metas[i]["item"],
                "similarity": round(s, 3),
                "via": via[i],
                "created": metas[i]["created"],
                "item_order": metas[i]["item_order"],
            }
            for i, s in chosen
        ]
