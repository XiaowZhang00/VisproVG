#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Scan DIOR_RSVG_processed XML annotations:
1) Collect vocabulary of all <object><name> values.
2) For each XML, find the earliest-occurring vocabulary entry inside <object><description>
   while ignoring spaces in the description text.
3) Compare that first matched vocab "word" with the XML's own <object><name> and report
   the proportion of files where they match.

Notes on normalization:
- Matching is case-insensitive.
- Spaces are ignored (per requirement).
- In addition, we also ignore '-' and '_' for robustness because some labels contain
  hyphens (e.g. "Expressway-toll-station") while descriptions may use spaces.
  This does not change behavior for purely space-separated labels.
"""

from __future__ import annotations

import argparse
import re
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


def _norm_keep_only(s: str, *, drop_spaces: bool, drop_hyphen_underscore: bool) -> str:
    s = (s or "").strip().lower()
    if drop_spaces:
        s = s.replace(" ", "")
    if drop_hyphen_underscore:
        s = s.replace("-", "").replace("_", "")
    return s


@dataclass(frozen=True)
class VocabEntry:
    raw: str
    norm_space: str
    norm_space_hu: str  # hu = hyphen/underscore removed too


def collect_vocab(xml_files: Sequence[Path]) -> List[VocabEntry]:
    names: Dict[str, str] = {}
    for p in xml_files:
        try:
            root = ET.parse(p).getroot()
        except Exception:
            continue
        for obj in root.findall(".//object"):
            name_el = obj.find("name")
            if name_el is None or not (name_el.text or "").strip():
                continue
            raw = (name_el.text or "").strip()
            key = raw.lower()
            # keep first-seen canonical form
            if key not in names:
                names[key] = raw

    vocab = [
        VocabEntry(
            raw=v,
            norm_space=_norm_keep_only(v, drop_spaces=True, drop_hyphen_underscore=False),
            norm_space_hu=_norm_keep_only(v, drop_spaces=True, drop_hyphen_underscore=True),
        )
        for v in names.values()
    ]
    # longer first helps with tie-breaking when same start index
    vocab.sort(key=lambda e: (-len(e.norm_space_hu), e.raw))
    return vocab


def _norm_with_index_map(
    s: str, *, drop_spaces: bool, drop_hyphen_underscore: bool
) -> Tuple[str, List[int]]:
    """
    Return (normalized_string, norm_index_to_original_index).

    norm_index_to_original_index[i] gives the original index in `s` for the i-th
    character of the normalized string.
    """
    s0 = s or ""
    norm_chars: List[str] = []
    idx_map: List[int] = []
    for i, ch in enumerate(s0):
        c = ch.lower()
        if drop_spaces and c == " ":
            continue
        if drop_hyphen_underscore and c in "-_":
            continue
        norm_chars.append(c)
        idx_map.append(i)
    return "".join(norm_chars), idx_map


def _replace_first_vocab_with_candidate(
    description: str,
    vocab: Sequence[VocabEntry],
    *,
    candidate_raw: str,
) -> str:
    """
    Replace the *first matched vocab span* in `description` with `candidate_raw`,
    using the same normalization rules as matching (ignore spaces; also '-'/'_').
    """
    hit0 = first_vocab_match(description, vocab)
    if hit0 is None:
        return description

    d_norm, idx_map = _norm_with_index_map(
        description, drop_spaces=True, drop_hyphen_underscore=True
    )
    t_norm = _norm_keep_only(hit0.raw, drop_spaces=True, drop_hyphen_underscore=True)
    if not t_norm:
        return description

    start = d_norm.find(t_norm)
    if start == -1:
        return description
    end = start + len(t_norm)

    orig_start = idx_map[start]
    orig_end = idx_map[end - 1] + 1
    return description[:orig_start] + candidate_raw + description[orig_end:]


_NEEDS_TO_BE_FOUND_RE = re.compile(r"\bthat needs to be found\b", re.IGNORECASE)


def _apply_needs_to_be_found_rule(
    description: str,
    vocab: Sequence[VocabEntry],
    vocab_norm_to_raw: Dict[str, str],
) -> str:
    """
    If description contains: 'xxx that needs to be found', take the category 'xxx'
    right before the phrase, and replace the *first category* occurring in description.
    """
    m = _NEEDS_TO_BE_FOUND_RE.search(description or "")
    if not m:
        return description

    prefix = (description or "")[: m.start()]
    # Rule-match the category immediately before the phrase:
    # among all vocab entries that occur in the prefix, pick the one whose
    # match ends closest to the prefix end.
    prefix_norm = _norm_keep_only(prefix, drop_spaces=True, drop_hyphen_underscore=True)
    if not prefix_norm:
        return description

    best: Optional[Tuple[int, int, str]] = None  # (end_pos, start_pos, canonical_raw)
    for entry in vocab:
        t = entry.norm_space_hu
        if not t:
            continue
        pos = prefix_norm.rfind(t)
        if pos == -1:
            continue
        end_pos = pos + len(t)
        canonical = vocab_norm_to_raw.get(t, entry.raw)
        cand = (end_pos, pos, canonical)
        if best is None or cand > best:
            best = cand

    if best is None:
        return description
    canonical_raw = best[2]
    return _replace_first_vocab_with_candidate(description, vocab, candidate_raw=canonical_raw)


def first_vocab_match(description: str, vocab: Sequence[VocabEntry]) -> Optional[VocabEntry]:
    """
    Return the vocab entry whose normalized string appears earliest in the normalized description.
    Matching ignores spaces; additionally tries a hyphen/underscore-stripped variant for robustness.
    """
    d0 = _norm_keep_only(description, drop_spaces=True, drop_hyphen_underscore=False)
    d1 = _norm_keep_only(description, drop_spaces=True, drop_hyphen_underscore=True)
    if not d0 and not d1:
        return None

    best: Optional[Tuple[int, int, VocabEntry]] = None  # (pos, variant_id, entry)
    for entry in vocab:
        # variant 0: ignore spaces only
        if entry.norm_space:
            pos0 = d0.find(entry.norm_space)
            if pos0 != -1:
                cand = (pos0, 0, entry)
                if best is None or cand < best:
                    best = cand
        # variant 1: ignore spaces + '-'/'_'
        if entry.norm_space_hu:
            pos1 = d1.find(entry.norm_space_hu)
            if pos1 != -1:
                cand = (pos1, 1, entry)
                if best is None or cand < best:
                    best = cand

    return None if best is None else best[2]


def parse_one(xml_path: Path) -> Optional[Tuple[str, str]]:
    """
    Return (object_name, description) for the FIRST <object> in the file.
    If the XML has no object or missing fields, return None.
    """
    root = ET.parse(xml_path).getroot()
    obj = root.find(".//object")
    if obj is None:
        return None
    name_el = obj.find("name")
    desc_el = obj.find("description")
    name = (name_el.text or "").strip() if name_el is not None else ""
    desc = (desc_el.text or "").strip() if desc_el is not None else ""
    if not name:
        return None
    return name, desc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--ann_dir",
        type=str,
        default="data/OPT_RSVG_processed/Annotations",
        help="Annotations directory containing XML files",
    )
    ap.add_argument(
        "--show_vocab",
        action="store_true",
        help="Print the collected vocabulary (sorted)",
    )
    ap.add_argument(
        "--show_mismatches",
        type=int,
        default=2472,
        help="Print up to N mismatched examples (0 to disable)",
    )
    args = ap.parse_args()

    ann_dir = Path(args.ann_dir)
    if not ann_dir.exists():
        print(f"ERROR: ann_dir not found: {ann_dir}", file=sys.stderr)
        return 2

    xml_files = sorted(ann_dir.glob("*.xml"))
    if not xml_files:
        print(f"ERROR: no xml files under: {ann_dir}", file=sys.stderr)
        return 2

    vocab = collect_vocab(xml_files)
    vocab_norm_to_raw: Dict[str, str] = {}
    for e in vocab:
        # Prefer first-seen canonical raw for the same normalized form.
        if e.norm_space_hu and e.norm_space_hu not in vocab_norm_to_raw:
            vocab_norm_to_raw[e.norm_space_hu] = e.raw
    vocab_raw_sorted = sorted({v.raw for v in vocab}, key=lambda s: (s.lower(), s))

    print(f"XML files: {len(xml_files)}")
    print(f"Unique object-name vocab size: {len(vocab_raw_sorted)}")
    if args.show_vocab:
        print("Vocab:")
        for w in vocab_raw_sorted:
            print(f"  {w}")

    total = 0
    matched_any = 0
    consistent = 0
    no_description = 0
    no_vocab_hit = 0
    shown = 0

    for p in xml_files:
        total += 1
        try:
            parsed = parse_one(p)
        except Exception:
            continue
        if parsed is None:
            continue
        obj_name, desc = parsed
        if not desc:
            no_description += 1
            continue

        desc = _apply_needs_to_be_found_rule(desc, vocab, vocab_norm_to_raw)
        hit = first_vocab_match(desc, vocab)
        if hit is None:
            no_vocab_hit += 1
            continue
        matched_any += 1

        obj_norm = _norm_keep_only(obj_name, drop_spaces=True, drop_hyphen_underscore=True)
        hit_norm = _norm_keep_only(hit.raw, drop_spaces=True, drop_hyphen_underscore=True)
        ok = obj_norm == hit_norm
        if ok:
            consistent += 1
        else:
            if args.show_mismatches and shown < args.show_mismatches:
                shown += 1
                print(
                    f"[Mismatch] {p.name}: name={obj_name!r}, first_desc_vocab={hit.raw!r}, desc={desc!r}"
                )

    denom = matched_any if matched_any > 0 else 1
    ratio = consistent / denom

    print("")
    print("Stats:")
    print(f"  total_xml: {total}")
    print(f"  no_description: {no_description}")
    print(f"  no_vocab_hit_in_description: {no_vocab_hit}")
    print(f"  with_vocab_hit: {matched_any}")
    print(f"  consistent(name == first_desc_vocab): {consistent}")
    print(f"  consistency_ratio (over with_vocab_hit): {ratio:.6f}  ({consistent}/{matched_any})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

