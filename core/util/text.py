def normalize_whitespace(s: str) -> str:
    return " ".join((s or "").split())


def strip_html(s: str) -> str:
    import re

    return re.sub(r"<[^>]+>", "", s or "")

