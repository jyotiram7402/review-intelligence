import logging

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


def configure_logging(level: str | int = "INFO") -> None:
    resolved = level.upper() if isinstance(level, str) else level
    logging.basicConfig(level=resolved, format=LOG_FORMAT, force=True)
