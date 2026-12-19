"""Start the local Nexa application with ``python -m nexa``."""

# Explanation for readers new to Python (kept as comments because the docstring
# above is reused verbatim as the --help description via ``__doc__``):
#
# * A file ending in ``.py`` is a "module". A folder containing ``__init__.py``
#   is a "package" (here, ``nexa``). Naming a file ``__main__.py`` makes the
#   package runnable: ``python -m nexa`` (``-m`` means "run as a module")
#   executes this file.
# * This module is the command-line entry point. It parses options, opens a
#   private diagnostic log file, builds the loopback-only web server from
#   ``nexa/web.py``, and serves requests until the user presses Ctrl+C.
# * The text in triple quotes directly under a module/class/function header is
#   a "docstring": documentation that Python keeps available at runtime.

# Python executes "from __future__ import annotations" specially: it makes type
# hints (the ``: int`` / ``-> None`` notes on code) be stored as plain text
# rather than evaluated at runtime. It lets newer type-hint syntax such as
# ``list[str] | None`` work on older Python 3.10-era interpreters and has no
# other effect on behavior. It must be the first statement after the docstring.
from __future__ import annotations

# "import x" makes a module from Python's standard library available as ``x``.
# argparse: parses command-line options such as --port.
import argparse
# logging: the standard library's logging framework (diagnostic messages).
import logging
# os: operating-system services; used here for low-level, permissioned file open.
import os
# "from x import Y" imports one name Y directly from module x.
# Path: object-oriented file-system paths (safer than joining strings).
from pathlib import Path
# sys: interpreter services; used here for the process exit code.
import sys

# A leading dot means "relative to this package" (the ``nexa`` package), so
# these import sibling files nexa/providers.py and nexa/web.py.
from .providers import ProviderConfig
from .web import create_server


# "def" defines a function. Type hints after the colon describe expected types
# and are documentation only; Python does not enforce them at runtime.
# ``argv: list[str] | None = None`` reads: "argv is a list of strings or None,
# and defaults to None when the caller passes nothing". ``-> int`` means the
# function returns an integer (the process exit code, 0 meaning success).
def main(argv: list[str] | None = None) -> int:
    """Parse command-line options, start the Nexa server, and run it.

    ``argv`` lets tests pass fake command-line arguments; when it is ``None``,
    argparse reads the real ones from ``sys.argv``. Returns the exit code.
    """
    # ArgumentParser builds the --help text and validates the command line.
    # ``description=__doc__`` reuses this module's docstring (see top of file).
    parser = argparse.ArgumentParser(description=__doc__)
    # ``type=int`` converts the text to an integer and rejects non-numbers.
    # Port 8000 is the default. web.create_server validates the range later.
    parser.add_argument("--port", type=int, default=8000)
    # ``type=Path`` converts the text into a Path object. No default is given,
    # so ``args.database`` is None when omitted; the web layer then falls back
    # to ~/.nexa/nexa.sqlite3. All user data stays in this local SQLite file.
    parser.add_argument(
        "--database",
        type=Path,
        help="SQLite path (default: ~/.nexa/nexa.sqlite3).",
    )
    # Note: argparse turns "--log-file" into the attribute ``args.log_file``
    # (dashes become underscores). ``Path.home() / ".nexa" / "nexa.log"`` uses
    # the ``/`` operator, which Path overloads to join path segments.
    parser.add_argument(
        "--log-file",
        type=Path,
        default=Path.home() / ".nexa" / "nexa.log",
        help="Diagnostic log path (default: ~/.nexa/nexa.log).",
    )
    # Reads the command line. If an option is invalid, argparse prints an error
    # and exits the process itself. ``args`` is an object holding the values.
    args = parser.parse_args(argv)
    # try/except is Python's error handling: run the "try" block, and if it
    # raises an exception of the named type, jump to the matching "except".
    # OSError is the base class for file-system and operating-system failures.
    try:
        # Create the log directory if missing; ``parents=True`` also creates
        # parent folders and ``exist_ok=True`` means "already exists" is fine.
        args.log_file.parent.mkdir(parents=True, exist_ok=True)
        # Open the log with explicit flags: write-only, create if missing,
        # append. 0o600 is an octal permission mask (owner read/write only) so
        # other local users cannot read the log. ``fd`` is a low-level file
        # descriptor (an integer handle). Privacy: the log must never contain
        # user content; only categories and counts are recorded.
        fd = os.open(args.log_file, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        # Wrap the descriptor in a normal Python text file object.
        stream = os.fdopen(fd, "a", encoding="utf-8")
    except OSError as error:
        # "f-strings" (strings starting with f) substitute {expressions}
        # directly into the text. parser.error prints the message and exits
        # with status 2, so execution never continues past this line.
        parser.error(f"Cannot open diagnostic log: {error}")
    # A handler decides where log records go; here, into the file stream above.
    handler = logging.StreamHandler(stream)
    # The format string uses %-placeholders filled in per record: time, level,
    # thread name, logger name, and message.
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s [%(threadName)s] %(name)s: %(message)s")
    )
    # Loggers form a tree by dotted name. Handling "nexa" also captures child
    # loggers such as "nexa.web" (created with ``logging.getLogger(__name__)``).
    logger = logging.getLogger("nexa")
    # Remember the old level so it can be restored on shutdown (this keeps
    # repeated calls, such as in tests, from leaking logging configuration).
    previous_level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    # Outer try/finally: the "finally" block at the bottom always runs, even
    # after errors or Ctrl+C, guaranteeing the log handler and file are closed.
    try:
        # Inner try: catch configuration/startup problems and report them
        # cleanly instead of showing a long stack trace.
        try:
            # Read provider settings (provider name, model, API key, ...) from
            # environment variables, so secrets are never stored in the code.
            config = ProviderConfig.from_env()
            # Keyword arguments (name=value) make the call self-describing.
            # create_server binds ONLY to the loopback address 127.0.0.1, so
            # the app is unreachable from other machines on the network.
            server = create_server(
                port=args.port,
                database_path=args.database,
                config=config,
            )
        # A tuple of exception types catches any of them. ``as error`` binds
        # the caught exception object to the name ``error``.
        except (ValueError, OSError, RuntimeError) as error:
            # %s is filled by the extra argument. Only the exception TYPE name
            # is logged, not its message, to avoid leaking sensitive content.
            logger.error("Server startup failed; error_type=%s", type(error).__name__)
            parser.error(str(error))
        # The server may have chosen the port itself (port 0 means "any free
        # port"), so print the actual one. The URL is always loopback.
        print(f"Nexa is ready at http://127.0.0.1:{server.server_port}")
        print(f"Provider: {config.provider} ({config.model}); database is local SQLite.")
        print(f"Diagnostic log: {args.log_file}")
        logger.info("Server started; provider=%s", config.provider)
        try:
            # Blocks here, handling HTTP requests, until interrupted.
            server.serve_forever()
        except KeyboardInterrupt:
            # KeyboardInterrupt is raised when the user presses Ctrl+C.
            print("\nStopping Nexa.")
        finally:
            # Always release the listening socket, however the loop ended.
            logger.info("Server stopping")
            server.server_close()
    finally:
        # Undo the logging setup and close the log file (cleanup).
        logger.removeHandler(handler)
        logger.setLevel(previous_level)
        handler.close()
        stream.close()
    return 0


# Every Python module has a built-in variable ``__name__``. It equals
# "__main__" only when the file is run directly (``python -m nexa``) and not
# when it is merely imported by other code such as tests. This guard prevents
# the server from starting on import.
if __name__ == "__main__":
    # sys.exit passes main()'s return value to the operating system as the
    # process exit status (0 = success).
    sys.exit(main())
