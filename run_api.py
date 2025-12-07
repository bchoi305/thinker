import os
import uvicorn

# Load environment from .env if present for convenience
try:
    from dotenv import load_dotenv  # type: ignore
    load_dotenv()
except Exception:
    pass


if __name__ == "__main__":
    # Bind host/port via env for flexibility. Note: 0.0.0.0 is a listen address;
    # connect using localhost or the machine's IP in a browser.
    host = os.environ.get("THINKER_HOST", "127.0.0.1")
    port = int(os.environ.get("THINKER_PORT", "8000"))
    uvicorn.run("apps.api.main:app", host=host, port=port, reload=False)
