"""Broker knob defaults that the runner records in flags.json, in a module with no numeric imports (the runner
runs on a VM's host python, which has no numpy or scipy)."""

DEFAULT_MAX_ROUNDS = 10    # CBBA round cap (src.market.cbba)
DEFAULT_MAX_FACTOR = 10.0  # posted-price cap factor (src.market.pricing)
