"""Broker knob defaults that the runner records in flags.json, in a module with no numeric imports (the runner
runs on a VM's host python, which has no numpy or scipy)."""

DEFAULT_MAX_ROUNDS = 10    # CBBA round cap (src.market.cbba)
DEFAULT_MAX_FACTOR = 20.0  # posted-price cap factor phi_max (src.market.pricing); deploy/tuned.yaml's posted_cap
DEFAULT_STALE_PEER_EPOCHS = 2  # a peer (or a central arm's VM) silent this many epochs is on no menu
SERVER_KEEP_ALIVE_S = 75   # uvicorn keep-alive, above httpx's 5 s pool expiry, so a client never sends on a closing connection
