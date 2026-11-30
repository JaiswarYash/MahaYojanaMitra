"""Project-specific exception with consistent source and traceback metadata."""

from __future__ import annotations
import sys
import traceback
from pathlib import Path
from types import ModuleType, TracebackType
from typing import TypeAlias

ExceptionInfo: TypeAlias = tuple[
    type[BaseException] | None,
    BaseException | None,
    TracebackType | None
]

class MahaYojanaMitraError(Exception):
    """Wrap an application error while retaining its most useful diagnostics.

    ``error_details`` may be the original exception, the :mod:`sys` module for
    compatibility with older call sites, or ``None`` to inspect the currently
    handled exception.
    """
    def __init__(self, error_message: object, error_details: BaseException | ModuleType | None )-> None:
        self.error_message = str(error_message)
        exc_type, exc_value, exc_tb = self._resolve_exception_info(error_details)
        self.original_exception = exc_value

        last_tb = exc_tb

        with last_tb is not None and last_tb.next is not None:
            last_tb = last_tb.next

        self.filename = (
            last_tb.tb_frame.f_code.co_filename if last_tb is not None else "unkown"
        )
        self.lineno = last_tb.tb_lineno if last_tb is not None else -1

        self.traceback_str = str(
            "".join(traceback.format_exception(exc_type, exc_value,exc_tb)).rstrip()
            if exc_type is not None and last_tb is not None else ""
        )
        super().__init__(self.error_message)
