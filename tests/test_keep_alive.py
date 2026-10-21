"""Every HTTP server keeps idle connections longer than any client's pool does.

httpx expires idle pooled connections after 5 s and uvicorn closed them after
5 s, so a client could send on a connection the server was closing at that
moment ("Server disconnected without sending a response"; one in 2,418 posts
in a testbed knee run). With the server's keep-alive above the client's
expiry, the client always retires a connection first.
"""
import re
from pathlib import Path

import httpx

from src.market.defaults import SERVER_KEEP_ALIVE_S

ROOT = Path(__file__).resolve().parents[1]


def test_server_keep_alive_outlasts_the_client_pool_expiry():
    assert SERVER_KEEP_ALIVE_S > httpx.Limits().keepalive_expiry * 2


def test_every_uvicorn_server_sets_the_keep_alive():
    starts = []
    for f in list((ROOT / "src").rglob("*.py")) + list((ROOT / "scripts").rglob("*.py")):
        text = f.read_text()
        for m in re.finditer(r"uvicorn\.(run|Config)\(", text):
            depth, i = 0, m.end() - 1
            while True:
                depth += {"(": 1, ")": -1}.get(text[i], 0)
                if depth == 0:
                    break
                i += 1
            starts.append((f.relative_to(ROOT), "timeout_keep_alive=SERVER_KEEP_ALIVE_S" in text[m.start():i]))
    assert starts, "no uvicorn server starts found"
    assert [s for s, ok in starts if not ok] == []
