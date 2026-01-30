from . import run
import asyncio


def main() -> None:
    """
    CLI entrypoint used by the `market-forecaster` script.

    This is a stdio MCP server, but we still support a small set of startup args
    (e.g. user/session identifier) that can be passed via the MCP client config.
    """
    import argparse
    import os

    parser = argparse.ArgumentParser(prog="market-forecaster")
    parser.add_argument(
        "--user-id",
        default=os.environ.get("MARKET_FORECASTER_USER_ID"),
        help="Optional user/session identifier for namespacing server state (also via MARKET_FORECASTER_USER_ID).",
    )

    # Be tolerant of unknown args so different launchers don't break the server.
    args, _unknown = parser.parse_known_args()

    if args.user_id:
        os.environ["MARKET_FORECASTER_USER_ID"] = str(args.user_id)

    asyncio.run(run.main(user_id=args.user_id))


__all__ = ["main"]