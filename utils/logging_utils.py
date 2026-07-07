"""
Logging utilities for the MARL traffic control system.
Provides colored console output and file logging.
"""

import os
import sys
import logging
from datetime import datetime
from typing import Optional


# ANSI color codes for terminal output
COLORS = {
    "RESET": "\033[0m",
    "RED": "\033[91m",
    "GREEN": "\033[92m",
    "YELLOW": "\033[93m",
    "BLUE": "\033[94m",
    "MAGENTA": "\033[95m",
    "CYAN": "\033[96m",
    "BOLD": "\033[1m",
}


class ColoredFormatter(logging.Formatter):
    """Custom formatter with colored output for different log levels."""

    LEVEL_COLORS = {
        logging.DEBUG: COLORS["CYAN"],
        logging.INFO: COLORS["GREEN"],
        logging.WARNING: COLORS["YELLOW"],
        logging.ERROR: COLORS["RED"],
        logging.CRITICAL: COLORS["RED"] + COLORS["BOLD"],
    }

    def format(self, record):
        color = self.LEVEL_COLORS.get(record.levelno, COLORS["RESET"])
        record.levelname = f"{color}{record.levelname}{COLORS['RESET']}"
        record.msg = f"{color}{record.msg}{COLORS['RESET']}"
        return super().format(record)


def setup_logger(
    name: str = "marl_traffic",
    log_dir: Optional[str] = None,
    level: int = logging.INFO,
    console: bool = True,
    file_log: bool = True,
) -> logging.Logger:
    """
    Set up a logger with colored console and file output.
    
    Args:
        name: Logger name.
        log_dir: Directory for log files. Created if not exists.
        level: Logging level.
        console: Enable console logging.
        file_log: Enable file logging.
    
    Returns:
        Configured logger instance.
    """
    logger = logging.getLogger(name)
    
    # Avoid adding handlers multiple times
    if logger.handlers:
        return logger

    logger.setLevel(level)

    formatter = logging.Formatter(
        "[%(asctime)s] %(levelname)s - %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    if console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        colored_fmt = ColoredFormatter(
            "[%(asctime)s] %(levelname)s - %(message)s",
            datefmt="%H:%M:%S"
        )
        console_handler.setFormatter(colored_fmt)
        logger.addHandler(console_handler)

    if file_log and log_dir:
        os.makedirs(log_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = os.path.join(log_dir, f"{name}_{timestamp}.log")
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str = "marl_traffic") -> logging.Logger:
    """Get an existing logger or create a basic one."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        return setup_logger(name, console=True, file_log=False)
    return logger
