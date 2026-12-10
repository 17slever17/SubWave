"""Best-effort install marker; a crash before writing it can skip warmup."""

import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def _marker(location: Path) -> Path:
    return location.with_name(location.name + ".asr-warmup-pending")


def mark_pending(location: Path, model_id: str) -> None:
    try:
        _marker(location).write_text(model_id, encoding="utf-8")
    except OSError:
        logger.warning("Could not record ASR warmup marker for %s", location, exc_info=True)


def is_pending(location: Path, model_id: str) -> bool:
    try:
        return _marker(location).read_text(encoding="utf-8") == model_id
    except FileNotFoundError:
        return False
    except (OSError, UnicodeError):
        logger.warning("Could not read ASR warmup marker for %s", location, exc_info=True)
        return False


def clear_pending(location: Path) -> None:
    try:
        _marker(location).unlink(missing_ok=True)
    except OSError:
        logger.warning("Could not clear ASR warmup marker for %s", location, exc_info=True)
