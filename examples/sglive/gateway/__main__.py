"""Start the gateway with command-line options: python -m gateway [options].

Each option sets the environment variable of the same meaning before the gateway is imported, so an option wins over
the variable and everything not given keeps working from the environment (python -m uvicorn gateway.server:app still
works). API keys stay in the environment (SOPHON_API_KEY, EXECUTOR_API_KEY, ANTHROPIC_API_KEY) so they do not show up
in the process list.
"""

from __future__ import annotations

import argparse
import os

# (option, environment variable, help)
OPTIONS = [
    (
        "--sophon-mode",
        "SOPHON_MODE",
        "front: Sophon is the voice; brain: Sophon is the voice and decides (no ASR, no router)",
    ),
    (
        "--front-ws",
        "FRONT_WS",
        "realtime WebSocket of the voice front, for example ws://<sophon-host>/v1/realtime",
    ),
    ("--sophon-voice", "SOPHON_VOICE", "voice name sent in session.update"),
    (
        "--sophon-voices",
        "SOPHON_VOICES",
        "voices the page offers, as name=label items separated by commas (default: the most used "
        "built-in voices of the hosted Sophon)",
    ),
    (
        "--sophon-announce",
        "SOPHON_ANNOUNCE",
        "what is said when a task ends: all (the executor's answer), smart (the answer only when it adds "
        "something, else Done.), quiet (as smart, but a repeat is not said at all)",
    ),
    (
        "--sophon-repeat-threshold",
        "SOPHON_REPEAT_THRESHOLD",
        "smart / quiet: the share of new words an answer needs to be said (0.5)",
    ),
    (
        "--sophon-decide-s",
        "SOPHON_DECIDE_S",
        "brain: seconds the executor stays paused after the user speaks (4)",
    ),
    (
        "--executor-base-url",
        "EXECUTOR_BASE_URL",
        "Chat Completions server of the router and the executor",
    ),
    (
        "--executor-model",
        "EXECUTOR_MODEL",
        "router model, and executor model unless --vision-model is given",
    ),
    (
        "--vision-model",
        "VISION_MODEL",
        "screenshot executor model; a claude-* name uses the Anthropic API",
    ),
    ("--asr-base-url", "ASR_BASE_URL", "ASR server"),
    ("--asr-model", "ASR_MODEL", "ASR model"),
    ("--start-url", "START_URL", "comma-separated: one browser tab per URL"),
]
FLAGS = [
    ("--desktop", "DESKTOP", "operate the Mac or Windows desktop instead of a browser"),
    ("--headed", "HEADED", "show the browser window"),
]


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m gateway", description=__doc__.splitlines()[0]
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8900)
    for option, variable, text in OPTIONS:
        choices = {
            "SOPHON_MODE": ["front", "brain"],
            "SOPHON_ANNOUNCE": ["all", "smart", "quiet"],
        }.get(variable)
        parser.add_argument(option, choices=choices, help=f"{text} [{variable}]")
    for option, variable, text in FLAGS:
        parser.add_argument(option, action="store_true", help=f"{text} [{variable}=1]")
    args = parser.parse_args(argv)
    if args.sophon_mode and not (
        args.front_ws or os.environ.get("FRONT_WS", "off").removeprefix("off")
    ):
        parser.error("--sophon-mode needs --front-ws (or FRONT_WS)")
    return args


def environment(args: argparse.Namespace) -> dict[str, str]:
    """The environment variables that the given options set."""
    values = {}
    for option, variable, _ in OPTIONS:
        value = getattr(args, option[2:].replace("-", "_"))
        if value is not None:
            values[variable] = value
    for option, variable, _ in FLAGS:
        if getattr(args, option[2:].replace("-", "_")):
            values[variable] = "1"
    return values


def main(argv: list[str] | None = None) -> None:
    args = parse(argv)
    os.environ.update(environment(args))

    import uvicorn
    from gateway.server import app

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
