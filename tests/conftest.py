import os
import tempfile

_tmp = tempfile.mkdtemp()
os.environ.update({"DATA_DIR": _tmp, "SUPERVISOR_PROVIDER": "offline", "WORKER_PROVIDER": "offline",
                   "FALLBACK_PROVIDER": "", "DATABASE_URL": "", "REDIS_URL": "", "CHROMA_HOST": ""})
