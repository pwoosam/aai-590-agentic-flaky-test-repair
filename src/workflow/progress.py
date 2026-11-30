"""Opt-in terminal progress, separate from benchmark artifacts."""

import logging
import sys
from contextlib import contextmanager

LOGGER = logging.getLogger(__name__)
LOGGER.propagate = False


@contextmanager
def show_progress(enabled: bool):
    if not enabled:
        yield
        return
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
    previous_level = LOGGER.level
    LOGGER.setLevel(logging.INFO)
    LOGGER.addHandler(handler)
    try:
        yield
    finally:
        LOGGER.removeHandler(handler)
        handler.close()
        LOGGER.setLevel(previous_level)


def progress(job: str, message: str, *args: object) -> None:
    LOGGER.info("[%s] " + message, job, *args)
