import json
import re
import unicodedata
from typing import Dict, List, Optional, Union


def clean_text(text: str) -> str:
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x0c", "\n")
    text = re.sub(r"-\s*\n\s*", "", text)                       # rejoin hyphenated line breaks
    text = re.sub(r"[\x00-\x08\x0b\x0e-\x1f\x7f]+", "", text)  # strip control chars
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _dedupe_and_filter(chunks: List[Dict], min_chars: int = 40) -> List[Dict]:
    seen = set()
    out: List[Dict] = []
    for c in chunks:
        t = c.get("text", "")
        if not t:
            continue
        t_norm = re.sub(r"\s+", " ", t).strip()
        if len(t_norm) < min_chars:
            continue
        key = t_norm[:200]
        if key in seen:
            continue
        seen.add(key)
        out.append({"text": t_norm, "metadata": c.get("metadata", {})})
    return out


def _split_with_overlap(
    text: str, max_words: int = 200, overlap_ratio: float = 0.1
) -> List[str]:
    words = text.split()
    if not words:
        return []
    if len(words) <= max_words:
        return [" ".join(words)]
    overlap = max(1, int(max_words * overlap_ratio))
    step = max_words - overlap
    out = []
    i = 0
    while i < len(words):
        out.append(" ".join(words[i : i + max_words]))
        if i + max_words >= len(words):
            break
        i += step
    return out


def chunk_iso(
    data: Union[str, dict, list],
    chunk_size: int = 200,
    overlap_ratio: float = 0.1,
    min_chars: int = 40,
) -> List[Dict]:
    obj = None
    if isinstance(data, str):
        s = data.strip()
        if not s:
            return []
        try:
            obj = json.loads(s)
        except Exception:
            return []
    elif isinstance(data, (dict, list)):
        obj = data
    else:
        return []

    controls = (
        obj
        if isinstance(obj, list)
        else obj.get("controls")
        if isinstance(obj, dict)
        else None
    )
    if not controls:
        return []

    chunks: List[Dict] = []
    for ctl in controls:
        title = (ctl.get("title") or ctl.get("Title") or "").strip()
        control_field = (ctl.get("Control") or ctl.get("control") or "").strip()
        purpose = clean_text(ctl.get("Purpose") or ctl.get("purpose") or "")
        guidance = clean_text(ctl.get("Guidance") or ctl.get("guidance") or "")
        other = clean_text(
            ctl.get("Other information")
            or ctl.get("Other_information")
            or ctl.get("other_information")
            or ""
        )

        header_lines = [f"title: {title}", f"control: {control_field}"]
        if purpose:
            header_lines.append(f"purpose: {purpose}")
        header_text = "\n".join(header_lines)
        meta = {
            "standard": "ISO27002",
            "control": control_field,
            "title": title,
            "section": "header",
        }
        chunks.append({"text": header_text, "metadata": meta})

        if guidance:
            parts = _split_with_overlap(
                guidance, max_words=chunk_size, overlap_ratio=overlap_ratio
            )
            for idx, p in enumerate(parts, 1):
                txt = "\n".join(["title: Guidance", f"guidance: {p}"])
                meta = {
                    "standard": "ISO27002",
                    "control": control_field,
                    "title": title,
                    "section": "guidance",
                    "part": idx,
                }
                chunks.append({"text": txt, "metadata": meta})

        if other:
            parts = _split_with_overlap(
                other, max_words=chunk_size, overlap_ratio=overlap_ratio
            )
            for idx, p in enumerate(parts, 1):
                txt = "\n".join(["title: Other information", f"other_information: {p}"])
                meta = {
                    "standard": "ISO27002",
                    "control": control_field,
                    "title": title,
                    "section": "other_information",
                    "part": idx,
                }
                chunks.append({"text": txt, "metadata": meta})

    return _dedupe_and_filter(chunks, min_chars=min_chars)


def chunk_cis(
    data: Union[str, dict],
    chunk_size: int = 200,
    overlap_ratio: float = 0.1,
    min_chars: int = 40,
) -> List[Dict]:
    obj = None
    if isinstance(data, str):
        s = data.strip()
        if not s:
            return []
        try:
            obj = json.loads(s)
        except Exception:
            return []
    elif isinstance(data, dict):
        obj = data
    else:
        return []

    controls = obj.get("controls") if isinstance(obj, dict) else None
    if not controls:
        return []

    chunks: List[Dict] = []
    for ctl in controls:
        control_id = ctl.get("control") or ctl.get("id")
        context_title = ctl.get("title")
        overview = clean_text(ctl.get("overview", "") or "")
        why = clean_text(ctl.get("why_critical", "") or "")
        proc = clean_text(ctl.get("procedures_and_tools", "") or "")
        safs = ctl.get("safeguards") or []

        ov_parts = []
        if overview:
            ov_parts.append(f"overview: {overview}")
        if why:
            ov_parts.append(f"why_critical: {why}")
        if ov_parts:
            txt = "\n".join(["title: overview. why_critical"] + ov_parts)
            meta = {
                "standard": "CIS",
                "control": control_id,
                "context": context_title,
                "section": "overview",
            }
            chunks.append({"text": txt, "metadata": meta})

        if proc:
            meta = {
                "standard": "CIS",
                "control": control_id,
                "context": context_title,
                "section": "procedures_and_tools",
            }
            parts = (
                _split_with_overlap(
                    proc, max_words=chunk_size, overlap_ratio=overlap_ratio
                )
                if len(proc.split()) > chunk_size
                else [proc]
            )
            for idx, p in enumerate(parts, 1):
                meta_p = dict(meta)
                meta_p.update({"part": idx})
                chunks.append(
                    {
                        "text": "\n".join(
                            ["title: procedure_and_tools", f"procedures_and_tools: {p}"]
                        ),
                        "metadata": meta_p,
                    }
                )

        # safeguards: group two per entry then split by size
        buf: List[Dict] = []
        for sg in safs:
            sg_id = sg.get("safeguard")
            sg_title = (sg.get("title") or "").strip()
            sg_content = clean_text(sg.get("content") or "")
            entry = f"title: {sg_title}\ncontent: {sg_content}"
            buf.append({"id": sg_id, "text": entry})
            if len(buf) == 2:
                combined = "\n\n".join([b["text"] for b in buf])
                parts = _split_with_overlap(
                    combined, max_words=chunk_size, overlap_ratio=overlap_ratio
                )
                for idx, p in enumerate(parts, 1):
                    meta = {
                        "standard": "CIS",
                        "control": control_id,
                        "context": context_title,
                        "section": "safeguards",
                        "safeguards": [buf[0]["id"], buf[1]["id"]],
                        "part": idx,
                    }
                    chunks.append({"text": p, "metadata": meta})
                buf = []
        if buf:
            combined = buf[0]["text"]
            parts = _split_with_overlap(
                combined, max_words=chunk_size, overlap_ratio=overlap_ratio
            )
            for idx, p in enumerate(parts, 1):
                meta = {
                    "standard": "CIS",
                    "control": control_id,
                    "context": context_title,
                    "section": "safeguards",
                    "safeguards": [buf[0]["id"]],
                    "part": idx,
                }
                chunks.append({"text": p, "metadata": meta})

    return _dedupe_and_filter(chunks, min_chars=min_chars)


def chunk_gdpr(
    data: Union[str, dict, list],
    chunk_size: int = 200,
    overlap_ratio: float = 0.1,
    min_chars: int = 40,
) -> List[Dict]:
    obj = None
    if isinstance(data, str):
        s = data.strip()
        if not s:
            return []
        try:
            obj = json.loads(s)
        except Exception:
            return []
    elif isinstance(data, (dict, list)):
        obj = data
    else:
        return []

    articles = (
        obj.get("articles")
        if isinstance(obj, dict)
        else obj
        if isinstance(obj, list)
        else None
    )
    if not articles:
        return []

    def extract_article_prefix(title: str) -> str:
        if not title:
            return ""
        t = title.strip()
        m = re.match(r"(?i)article\s*(\d+)\s*[:\-\.]?\s*(.*)$", t)
        if m:
            num = m.group(1)
            rest = m.group(2).strip()
            return f"{num} {rest}" if rest else f"{num}"
        m2 = re.match(r"^(\d+)\b[:\-\.]?\s*(.*)$", t)
        if m2:
            num = m2.group(1)
            rest = m2.group(2).strip()
            return f"{num} {rest}" if rest else f"{num}"
        return t

    chunks: List[Dict] = []
    for art in articles:
        title = (art.get("title") or "").strip()
        prefix = extract_article_prefix(title)
        raw_content = art.get("content") or ""
        if isinstance(raw_content, list):
            raw_content = "\n".join([str(x) for x in raw_content])
        elif isinstance(raw_content, dict):
            raw_content = "\n".join([str(v) for v in raw_content.values()])
        content = clean_text(raw_content or "")
        if not content:
            continue
        parts = _split_with_overlap(
            content, max_words=chunk_size, overlap_ratio=overlap_ratio
        )
        for idx, p in enumerate(parts, 1):
            if prefix:
                text = f"{prefix}: {p}"
            else:
                text = p
            meta = {
                "standard": "GDPR",
                "article": prefix or title,
                "section": "article",
                "part": idx,
            }
            chunks.append({"text": text, "metadata": meta})

    return _dedupe_and_filter(chunks, min_chars=min_chars)


def chunk_text_to_dict(
    text: str,
    chunk_size: int = 300,
    standard: Optional[str] = None,
    min_chars: int = 40,
) -> List[Dict]:
    text = clean_text(text)
    if not text:
        return []
    paragraphs = [p.strip() for p in re.split(r"\n+", text) if p.strip()]
    out: List[Dict] = []
    for p in paragraphs:
        words = p.split()
        if len(words) <= chunk_size:
            out.append({"text": p, "metadata": {"standard": standard or "TEXT"}})
        else:
            for i in range(0, len(words), chunk_size):
                seg = " ".join(words[i : i + chunk_size])
                out.append({"text": seg, "metadata": {"standard": standard or "TEXT"}})
    return _dedupe_and_filter(out, min_chars=min_chars)


