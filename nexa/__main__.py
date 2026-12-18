"""Start the local Nexa application with ``python -m nexa``."""

from __future__ import annotations

import argparse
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
    args = parser.parse_args(argv)
    try:
        config = ProviderConfig.from_env()
        server = create_server(
            port=args.port,
            database_path=args.database,
            config=config,
        )
    except (ValueError, OSError, RuntimeError) as error:
        parser.error(str(error))
    print(f"Nexa is ready at http://127.0.0.1:{server.server_port}")
    print(f"Provider: {config.provider} ({config.model}); database is local SQLite.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Nexa.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
