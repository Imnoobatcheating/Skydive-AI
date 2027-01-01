import multiprocessing
import signal
import sys
import uvicorn
from app.config import API_TOKEN, DATA_DIR, HOST, PORT
from app.main import app


def _handle_exit_signal(signum, _frame):
    print(f"Skydive AI Backend received signal {signum}, shutting down cleanly...", flush=True)
    sys.exit(0)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    signal.signal(signal.SIGINT, _handle_exit_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_exit_signal)

    print(f"Skydive AI Backend starting on http://{HOST}:{PORT}", flush=True)
    print(f"Data directory: {DATA_DIR}", flush=True)
    print(f"Session Token configured: {'yes' if API_TOKEN else 'no'}", flush=True)
    uvicorn.run(app, host=HOST, port=PORT, reload=False, log_level="info")
