"""Line finder for ruled notebook paper: text lines are anchored to the printed rule lines.

Surya's detector picks up rules and margin numbers on notebook pages; on ruled paper the rules are a far better
signal. find_ruled_lines() automatically detects whether handwriting sits ON the printed rule lines (typical
Persian/English notebook writing) or BETWEEN consecutive rules, and returns non-overlapping line boxes
(x1, y1, x2, y2) top to bottom, or None when the page has no regular rules (then use the normal detector).
"""
from __future__ import annotations

import cv2
import numpy as np

MIN_RULES = 6
CROP_X = (0.03, 0.92)


def _rule_rows(gray: np.ndarray) -> tuple[list[int], float, tuple[int, int]]:
    """y positions of the printed rules, their spacing, and the x range of the paper interior."""
    h, w = gray.shape
    x1, x2 = int(w * 0.12), int(w * 0.88)
    prof = np.percentile(255.0 - gray[:, x1:x2], 20, axis=1)
    prof = prof - cv2.blur(prof.reshape(-1, 1), (1, 41)).ravel()
    if prof.std() < 0.5:
        return [], 0.0, (x1, x2)
    ac = np.correlate(prof, prof, mode="full")[h - 1:]
    lo, hi = 40, min(h // 3, 500)
    if hi <= lo:
        return [], 0.0, (x1, x2)
    spacing = float(lo + int(np.argmax(ac[lo:hi])))
    thr = prof.std() * 1.2
    cand = [i for i in range(2, h - 2) if prof[i] > prof[i - 1] and prof[i] >= prof[i + 1] and prof[i] > thr]
    rules: list[int] = []
    for i in cand:
        if rules and i - rules[-1] < 0.4 * spacing:
            if prof[i] > prof[rules[-1]]:
                rules[-1] = i
        else:
            rules.append(i)
    return _extend(rules, prof, spacing, h), spacing, (x1, x2)


def _extend(rules: list[int], prof: np.ndarray, spacing: float, h: int) -> list[int]:
    """Follow the grid beyond the strong rules: down the page at the fixed spacing, up only while a rule is visible."""
    if not rules:
        return rules
    floor = prof.std() * 0.45
    out = sorted(rules)
    for step in (+1, -1):
        y = out[-1] if step > 0 else out[0]
        while True:
            guess = y + step * spacing
            lo, hi = int(guess - 0.2 * spacing), int(guess + 0.2 * spacing)
            if lo < 2 or hi > h - 2:
                break
            seg = prof[lo:hi]
            if seg.max() < floor and step < 0:
                break
            y = lo + int(np.argmax(seg)) if seg.max() >= floor else int(guess)
            out.append(y) if step > 0 else out.insert(0, y)
    return out


def _is_spiral_or_header(top: int, bottom: int, h: int) -> bool:
    """Skip top spiral-binding rings and Subject/Date notebook headers (above ~4.5% page height)."""
    return top < int(h * 0.045) or bottom < int(h * 0.065)


def _complete_rule_grid(rules: list[int], spacing: float) -> list[int]:
    """Interpolate any missing intermediate rule lines when a gap spans multiple line spacings."""
    if len(rules) < 2:
        return list(rules)
    out = [rules[0]]
    for prev, nxt in zip(rules[:-1], rules[1:]):
        gap = nxt - prev
        if gap > 1.7 * spacing:
            n_sub = int(round(gap / spacing))
            step = gap / n_sub
            for k in range(1, n_sub):
                out.append(int(round(prev + k * step)))
        out.append(nxt)
    return out


def _writes_on_rules(text_ink: np.ndarray, rules: list[int], spacing: float, check_x1: int, check_x2: int) -> bool:
    """Return True when handwriting sits on the printed rule lines rather than centered between them."""
    h = text_ink.shape[0]
    on_rule: list[float] = []
    mid_band: list[float] = []
    for r1, r2 in zip(rules[:-1], rules[1:]):
        g = r2 - r1
        if g < 0.7 * spacing or g > 1.3 * spacing:
            continue
        q1, q2 = int(r1 + 0.25 * g), int(r1 + 0.75 * g)
        if q2 > q1:
            mid_band.append(float(text_ink[q1:q2, check_x1:check_x2].mean()))
        a1, a2 = max(0, int(r2 - 0.25 * g)), min(h, int(r2 + 0.25 * g))
        if a2 > a1:
            on_rule.append(float(text_ink[a1:a2, check_x1:check_x2].mean()))
    if not on_rule or not mid_band:
        return False
    return float(np.mean(on_rule)) >= float(np.mean(mid_band)) * 1.15


def _deduplicate_boxes(boxes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    """Drop duplicate/heavily-overlapping vertical boxes, keeping the wider/cleaner one."""
    if len(boxes) <= 1:
        return boxes
    kept: list[tuple[int, int, int, int]] = []
    for box in boxes:
        x1, y1, x2, y2 = box
        merged = False
        for idx, (kx1, ky1, kx2, ky2) in enumerate(kept):
            ov_y = max(0, min(y2, ky2) - max(y1, ky1))
            min_h = max(1, min(y2 - y1, ky2 - ky1))
            if ov_y / min_h > 0.55:
                if (x2 - x1) > (kx2 - kx1):
                    kept[idx] = box
                merged = True
                break
        if not merged:
            kept.append(box)
    return kept


def find_ruled_lines(rgb: np.ndarray) -> list[tuple[int, int, int, int]] | None:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    rules, spacing, _ = _rule_rows(gray)
    if len(rules) < MIN_RULES or spacing < 20:
        return None
    gaps = np.diff(rules)
    near = [abs(g / spacing - round(g / spacing)) <= 0.2 and round(g / spacing) >= 1 for g in gaps]
    if float(np.mean(near)) < 0.6:
        return None

    check_x1, check_x2 = int(w * 0.11), int(w * 0.90)
    span_x1, span_x2 = int(w * 0.005), int(w * 0.945)

    background = cv2.medianBlur(gray, 51)
    ink = ((background.astype(np.int16) - gray.astype(np.int16)) > 35).astype(np.uint8) * 255
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    # Strip only page-wide printed horizontal rules (>65% page width) so empty rules don't trigger ink.
    horiz_kernel = np.ones((1, max(40, int(w * 0.65))), np.uint8)
    horiz_rules = cv2.morphologyEx(ink, cv2.MORPH_OPEN, horiz_kernel)
    text_ink = cv2.subtract(ink, horiz_rules)

    full_rules = _complete_rule_grid(rules, spacing)
    on_rules = _writes_on_rules(text_ink, full_rules, spacing, check_x1, check_x2)

    all_bands: list[tuple[int, int, int, int, int | None]] = []  # (check_y1, check_y2, crop_y1, crop_y2, rule_y)
    if on_rules:
        # Handwriting baseline sits on each printed rule: ascenders go ~0.65*spacing above, descenders ~0.35*spacing below.
        for r in full_rules:
            c_top = max(0, int(round(r - 0.50 * spacing)))
            c_bot = min(h, int(round(r + 0.25 * spacing)))
            y1 = max(0, int(round(r - 0.65 * spacing)))
            y2 = min(h, int(round(r + 0.35 * spacing)))
            all_bands.append((c_top, c_bot, y1, y2, r))
    else:
        pad_y = int(spacing * 0.12)
        for top, bottom in zip(full_rules[:-1], full_rules[1:]):
            all_bands.append((top + 1, bottom - 1, max(0, top - pad_y), min(h, bottom + pad_y), None))

    boxes: list[tuple[int, int, int, int]] = []
    pad_x = max(8, int(w * 0.015))
    min_line_w = max(24, int(w * 0.06))
    for c_top, c_bot, y1, y2, rule_y in all_bands:
        if _is_spiral_or_header(y1, y2, h):
            continue
        band = text_ink[c_top:c_bot, check_x1:check_x2]
        if rule_y is not None and band.size > 0:
            # Exclude +-2px right on the printed rule when testing whether a line has actual handwriting.
            band = band.copy()
            rr = rule_y - c_top
            band[max(0, rr - 2) : min(band.shape[0], rr + 3), :] = 0
        if band.size == 0 or band.mean() / 255.0 < 0.008:
            continue
        ys, xs = np.where(text_ink[y1:y2, span_x1:span_x2] > 0)
        if len(xs) == 0:
            continue
        min_x = max(0, span_x1 + int(xs.min()) - pad_x)
        max_x = min(w, span_x1 + int(xs.max()) + pad_x)
        # Skip tiny margin-only specks or printed line numbers (e.g. "20" on the far left).
        if (max_x - min_x) < min_line_w and max_x < int(w * 0.18):
            continue
        min_y = max(0, y1 + int(ys.min()) - 4)
        max_y = min(h, y1 + int(ys.max()) + 4)
        boxes.append((min_x, min_y, max_x, max_y))

    boxes = _deduplicate_boxes(boxes)
    return boxes or None
