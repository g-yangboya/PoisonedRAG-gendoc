"""Lightweight progress reporting shared by active algorithm modules."""

from __future__ import annotations

import time

from loguru import logger


class LoguruProgress:
    def __init__(self, iterable=None, desc=None, total=None, **_kwargs):
        self.iterable = iterable
        self.desc = desc
        self.total = len(iterable) if iterable is not None else total
        self.n = 0
        self.start_time = time.time()
        self.last_log_time = self.start_time
        logger.info(f"Starting {desc}: 0/{self.total}")

    def update(self, n=1):
        self.n += n
        current_time = time.time()
        if current_time - self.last_log_time > 1 or self.n >= self.total:
            elapsed = current_time - self.start_time
            rate = self.n / elapsed if elapsed > 0 else 0
            logger.info(
                f"{self.desc}: {self.n}/{self.total} "
                f"[{elapsed:.1f}s elapsed, {rate:.1f} it/s]"
            )
            self.last_log_time = current_time

    def __iter__(self):
        if self.iterable is None:
            raise ValueError("Iterable not provided")
        for item in self.iterable:
            yield item
            self.update(1)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, _exc_val, _exc_tb):
        if exc_type is None:
            elapsed = time.time() - self.start_time
            rate = self.n / elapsed if elapsed > 0 else 0
            logger.info(
                f"Completed {self.desc}: {self.n}/{self.total} "
                f"[{elapsed:.1f}s elapsed, {rate:.1f} it/s]"
            )


def progress_bar(iterable=None, desc=None, total=None, **kwargs):
    return LoguruProgress(iterable=iterable, desc=desc, total=total, **kwargs)

