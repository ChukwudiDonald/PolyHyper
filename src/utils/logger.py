import os
from typing import Union
import logging
from accelerate.logging import get_logger as _acc_get_logger


_DEFAULT_LEVEL = os.getenv("ACCELERATE_LOG_LEVEL", "INFO")

_LOGGERS = set()

def get_logger(name: str, level: Union[str, int, None] = None) -> logging.Logger:
    lg = _acc_get_logger(name, log_level=(level or _DEFAULT_LEVEL))
    _LOGGERS.add(lg)
    return lg

