import os

import uvicorn

from .server import PORT, app

if __name__ == "__main__":
    print(f"Figment: http://127.0.0.1:{PORT}", flush=True)
    uvicorn.run(app, host=os.environ.get("FIGMENT_HOST", "127.0.0.1"), port=PORT, log_level="warning")
