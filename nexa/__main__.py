"""Start the local Nexa application with ``python -m nexa``."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
import sys

from .providers import ProviderConfig
from .web import create_server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--database",
        type=Path,
        help="SQLite path (default: ~/.nexa/nexa.sqlite3).",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=Path.home() / ".nexa" / "nexa.log",
        help="Diagnostic log path (default: ~/.nexa/nexa.log).",
    )
    args = parser.parse_args(argv)
    try:
        args.log_file.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(args.log_file, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        stream = os.fdopen(fd, "a", encoding="utf-8")
    except OSError as error:
        parser.error(f"Cannot open diagnostic log: {error}")
    handler = logging.StreamHandler(stream)
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s [%(threadName)s] %(name)s: %(message)s")
    )
    logger = logging.getLogger("nexa")
    previous_level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        try:
            config = ProviderConfig.from_env()
            server = create_server(
                port=args.port,
                database_path=args.database,
                config=config,
            )
        except (ValueError, OSError, RuntimeError) as error:
            logger.error("Server startup failed; error_type=%s", type(error).__name__)
            parser.error(str(error))
        print(f"Nexa is ready at http://127.0.0.1:{server.server_port}")
        print(f"Provider: {config.provider} ({config.model}); database is local SQLite.")
        print(f"Diagnostic log: {args.log_file}")
        logger.info("Server started; provider=%s", config.provider)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nStopping Nexa.")
        finally:
            logger.info("Server stopping")
            server.server_close()
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous_level)
        handler.close()
        stream.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
