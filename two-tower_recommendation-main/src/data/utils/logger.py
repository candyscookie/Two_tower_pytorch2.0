"""Centralized logging configuration for the Two-Tower Recommendation project."""

import logging
import sys
from pathlib import Path
from typing import Optional


def get_logger(name: str, level: Optional[str] = None) -> logging.Logger:
    """Get or create a logger with the specified name."""
    logger = logging.getLogger(name)

    if not logger.handlers:
        if level is None:
            from src import config

            level = getattr(config, "LOG_LEVEL", "INFO")

        numeric_level = getattr(logging, level.upper(), logging.INFO)
        logger.setLevel(numeric_level)

        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(numeric_level)

        formatter = logging.Formatter(
            "[%(asctime)s] %(name)s - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

        from src import config

        if getattr(config, "LOG_TO_FILE", False):
            log_file_path = getattr(config, "LOG_FILE_PATH", None)
            if log_file_path:
                log_file_path = Path(log_file_path)
                log_file_path.parent.mkdir(parents=True, exist_ok=True)

                file_handler = logging.FileHandler(log_file_path)
                file_handler.setLevel(logging.DEBUG)
                file_handler.setFormatter(formatter)
                logger.addHandler(file_handler)

        logger.propagate = False

    return logger
