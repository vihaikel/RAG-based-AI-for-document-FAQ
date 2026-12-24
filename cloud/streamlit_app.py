"""Berkas masuk untuk Streamlit Community Cloud: ui/app.py beserta API di satu proses."""

import logging
import os
import runpy
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).parents[1]
# Community Cloud belum tentu memasang paket projek ini.
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from rag_assistant.api import local
from rag_assistant.retrieval.embed import RetrievalError

logger = logging.getLogger(__name__)


@st.cache_resource(show_spinner="Menyiapkan model. Pertama kali bisa beberapa menit.")
def start() -> str:
    return local.start_api(local.load_local_services())


try:
    os.environ["API_URL"] = start()
except RetrievalError as error:
    st.error(str(error))
    st.stop()
except Exception:
    logger.exception("Aplikasi gagal dimulai")
    st.error("Aplikasi belum bisa dimulai. Coba buka ulang beberapa saat lagi.")
    st.stop()

runpy.run_path(str(ROOT / "ui" / "app.py"), run_name="__main__")
