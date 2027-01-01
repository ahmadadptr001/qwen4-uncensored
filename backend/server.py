"""Start Qwen Uncensored and its Quick Tunnel with `python server.py`."""

import sys

if __name__ == "__main__":
    if sys.version_info < (3, 10):  # noqa: UP036 - runs before the 3.10-only imports
        sys.exit("Diperlukan Python 3.10 atau lebih baru.")

    # The launcher prepares its virtual environment before importing aiohttp.
    from launch import cli

    cli(["server", *sys.argv[1:]])
