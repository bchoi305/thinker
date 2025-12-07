import uuid
from datetime import datetime, timezone


def seed_preferences(write_record):
    """Call this once at startup to ensure at least one preference memory exists."""
    pref = {
        "id": str(uuid.uuid4()),
        "kind": "preference",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "ttl": None,
        "source": {
            "uri": None,
            "collector": "bootstrap",
            "license": None,
            "hash": None,
        },
        "provenance": {
            "parents": [],
            "transform": "seed",
            "model": "bootstrap",
            "params": {},
        },
        "content": {
            "preference": "Prioritize high-credibility, well-licensed sources and maintain topic diversity.",
            "strength": 0.9,
        },
        "embeddings": None,
        "scores": {},
        "tags": ["preference", "bootstrap"],
        "security": {"pii": False, "compliance": ["robots-ok"]},
        "human_feedback": {"rating": None, "notes": None},
    }
    write_record("data/memory", pref)

