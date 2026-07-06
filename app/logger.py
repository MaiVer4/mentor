import logging

LOG_FORMAT = (
    "%(asctime)s %(levelname)s [%(name)s] %(message)s"
)


def configure_logging(level: str | int = "INFO") -> None:
    logging.basicConfig(level=level, format=LOG_FORMAT)


def get_logger(name: str = "mentor_ia") -> logging.Logger:
    configure_logging()
    return logging.getLogger(name)
