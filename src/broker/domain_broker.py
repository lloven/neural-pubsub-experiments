"""The v2 domain broker (07b V4). So far it serves only its measured RTT table.

``GET /rtt`` (read-only) gives min_k, EWMA and probe count per peer for stream B's
run-time WAN check (C-S5). Registry, epoch loop and Export push land here later.
"""

from __future__ import annotations

from fastapi import FastAPI

from src.measurement.rtt import RttTable


class DomainBroker:
    def __init__(self, domain: str, rtt: RttTable | None = None) -> None:
        self.domain = domain
        self.rtt = rtt or RttTable()

    def build_app(self) -> FastAPI:
        app = FastAPI(title=f"DomainBroker [{self.domain}]")

        @app.get("/rtt")
        def rtt() -> dict:
            return {"domain": self.domain, **self.rtt.to_json()}

        return app
