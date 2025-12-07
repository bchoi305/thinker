def detect_basic_pii(text: str) -> bool:
    """Very simple PII heuristic: emails or phone-like patterns.

    Replace with a stronger detector in production.
    """
    import re

    if not text:
        return False
    email = re.search(r"[\w\.-]+@[\w\.-]+", text)
    phone = re.search(r"\b\+?\d[\d\s\-]{7,}\b", text)
    return bool(email or phone)

