from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from types import TracebackType
from typing import Any


def _utc_timestamp() -> str:
    """
    Returns:
        str: Current UTC timestamp in ISO 8601 format.
    """
    return datetime.now(timezone.utc).isoformat()


class Logger:
    """Append run messages to the text log and stdout and record JSONL metrics."""

    def __init__(
        self,
        logfile: str | Path,
        metrics_file: str | Path,
        *,
        clear_metrics: bool = True,
    ) -> None:
        """
        Args:
            logfile (str | Path): Text log opened for appending.
            metrics_file (str | Path): JSONL metrics path.
            clear_metrics (bool): Truncate the metrics on a fresh run.
        """
        self._console = sys.stdout
        path = Path(logfile)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._log = path.open("a", encoding="utf-8")
        self.metrics_file = Path(metrics_file)
        self.metrics_file.parent.mkdir(parents=True, exist_ok=True)
        if clear_metrics:
            self.metrics_file.write_text("", encoding="utf-8")

    def _append_json(self, payload: dict[str, Any]) -> None:
        """
        Append a JSON record to the metrics file.

        Args:
            payload (dict[str, Any]): JSON-serializable fields with finite numbers.
        """

        with self.metrics_file.open("a", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, allow_nan=False)
            handle.write("\n")

    def log_metrics(self, metrics: dict[str, Any]) -> None:
        """
        Append metrics with a UTC timestamp.

        Args:
            metrics (dict[str, Any]): JSON-serializable metric fields.
        """

        self._append_json({**metrics, "timestamp": _utc_timestamp()})

    def log_config(self, config: dict[str, Any]) -> None:
        """
        Append a configuration record with a UTC timestamp.

        Args:
            config (dict[str, Any]): JSON-serializable configuration fields.
        """

        self._append_json({"type": "config", "timestamp": _utc_timestamp(), **config})

    def flush(self) -> None:
        """Flush the text log and console stream."""
        self._log.flush()
        self._console.flush()

    def write(self, message: str) -> None:
        """
        Args:
            message (str): Text to append to the run log and write verbatim to stdout.
        """
        self._log.write(message)
        self._console.write(message)

    def __enter__(self) -> "Logger":
        """
        Returns:
            Logger: This logger for use within a context manager.
        """

        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """
        Close the text log when leaving the context.

        Args:
            exc_type (type[BaseException] | None): Active exception type, if any.
            exc (BaseException | None): Active exception instance, if any.
            tb (TracebackType | None): Active traceback, if any.
        """

        self._log.close()
