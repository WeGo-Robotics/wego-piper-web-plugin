"""찾을 말과 답의 정리 — torch 없이 시험한다."""

from __future__ import annotations

SAME = 0.6              # 같은 말의 네모가 이만큼 겹치면 하나다


def pairs(text: str) -> dict[str, str]:
    """`red box=빨간 통` 줄들(`;` 도 된다) → {"red box": "빨간 통"}. 이름을 안 적으면 영어 그대로."""
    out: dict[str, str] = {}
    for part in str(text or "").replace("\n", ";").split(";"):
        en, _, name = part.partition("=")
        en = " ".join(en.lower().split()).rstrip(".")
        if en:
            out[en] = name.strip() or en
    return out


def korean(words: dict[str, str]) -> list[str]:
    """영어가 아닌 찾을 말 — 모델이 못 알아듣는다."""
    return [w for w in words if not w.isascii()]


def over(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])  # noqa: E731
    return w * h / (area(a) + area(b) - w * h)


def clean(labels: list[str], scores: list[float], boxes: list[list[float]], words: dict[str, str], shape: tuple[int, int]) -> list[tuple[str, float, list[float]]]:
    """모델의 답 → [(찾은 말, 믿음, 네모)]. 두 말이 섞인 답과 겹친 네모를 버리고 화면 안으로 자른다."""
    h, w = shape
    out: list[tuple[str, float, list[float]]] = []
    for word, s, b in sorted(zip(labels, scores, boxes), key=lambda x: -x[1]):
        b = [min(max(b[0], 0), w), min(max(b[1], 0), h), min(max(b[2], 0), w), min(max(b[3], 0), h)]
        if word not in words or b[2] - b[0] < 2 or b[3] - b[1] < 2:
            continue
        if any(o[0] == word and over(o[2], b) > SAME for o in out):
            continue
        out.append((word, float(s), b))
    return out
