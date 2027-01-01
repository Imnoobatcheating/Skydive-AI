import os
import secrets
import sys
from pathlib import Path
from dotenv import load_dotenv

if getattr(sys, "frozen", False):
    BASE_DIR = Path(sys.executable).resolve().parent
else:
    BASE_DIR = Path(__file__).resolve().parent.parent

_env_data_dir = os.getenv("SKYDIVE_DATA_DIR", "").strip()
DATA_DIR = Path(_env_data_dir).expanduser().resolve() if _env_data_dir else (BASE_DIR / "data")
DATA_DIR.mkdir(parents=True, exist_ok=True)

load_dotenv(BASE_DIR.parent / ".env")
load_dotenv(DATA_DIR / ".env")

DB_PATH = DATA_DIR / "skydive.db"
HOST = os.getenv("SKYDIVE_HOST", "127.0.0.1")
PORT = int(os.getenv("SKYDIVE_PORT", "8765"))
API_TOKEN = os.getenv("SKYDIVE_API_TOKEN") or secrets.token_urlsafe(24)

KEYRING_SERVICE = "SkydiveAI"


def save_secret(key_name: str, value: str) -> bool:
    """Store sensitive credential in Windows Credential Manager via keyring."""
    try:
        import keyring
        if value:
            keyring.set_password(KEYRING_SERVICE, key_name, value)
        else:
            try:
                keyring.delete_password(KEYRING_SERVICE, key_name)
            except Exception:
                pass
        return True
    except Exception:
        return False


def get_secret(key_name: str, default: str = "") -> str:
    """Retrieve sensitive credential from Windows Credential Manager or env."""
    try:
        import keyring
        val = keyring.get_password(KEYRING_SERVICE, key_name)
        if val:
            return val
    except Exception:
        pass
    return os.getenv(key_name.upper(), default)
