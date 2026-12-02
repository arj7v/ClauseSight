"""Display labels. DISPLAY ONLY: clause-type keys stay snake_case everywhere else, because the
type filter, the reranker's type_match feature and the risk rules all match on the raw keys."""

import re

TYPE_LABELS = {"ip_ownership": "IP ownership", "rofr": "ROFR / ROFO / ROFN"}   # acronym overrides

_SUB = re.compile(r"^(?:[a-z]{1,2}|[A-Z]|[ivxlcdm]+|\d{1,2})$")   # (a), (B), (iv), (3)


def type_label(t: str) -> str:
    return TYPE_LABELS.get(t, t.replace("_", " ").capitalize())


def section_ref(path: tuple[str, ...]) -> str:
    """('15', '15.3') -> '15.3'; ('13', '13.2', 'a') -> '13.2(a)'; ('1', 'a', 'iv') -> '1(a)(iv)'.
    A dotted number already shows its nesting, so its parent is dropped; short sub-labels are
    parenthesised onto their parent; anything else (defined terms, recitals) joins with ' › '."""
    out = ""
    for part in path:
        base = out.split("(")[0]
        if not out or "(" not in out and part.startswith(base + "."):
            out = part
        elif _SUB.match(part):
            out += f"({part})"
        else:
            out += f" › {part}"
    return out
