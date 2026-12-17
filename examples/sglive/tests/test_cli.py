"""python -m gateway: command-line options map to the gateway's environment variables."""

import os
import unittest
from unittest.mock import patch

from gateway.__main__ import environment, parse


class CommandLineTest(unittest.TestCase):
    def test_options_set_their_variables(self) -> None:
        args = parse(
            [
                "--sophon-mode",
                "brain",
                "--front-ws",
                "ws://h:8961/v1/realtime",
                "--executor-model",
                "sophon-thinker",
                "--headed",
                "--port",
                "8960",
            ]
        )
        self.assertEqual(
            environment(args),
            {
                "SOPHON_MODE": "brain",
                "FRONT_WS": "ws://h:8961/v1/realtime",
                "EXECUTOR_MODEL": "sophon-thinker",
                "HEADED": "1",
            },
        )
        self.assertEqual((args.host, args.port), ("127.0.0.1", 8960))

    def test_no_options_leave_the_environment_alone(self) -> None:
        self.assertEqual(environment(parse([])), {})

    def test_mode_is_checked(self) -> None:
        with self.assertRaises(SystemExit), patch("sys.stderr"):
            parse(["--sophon-mode", "voice", "--front-ws", "ws://h/v1/realtime"])

    def test_mode_needs_a_front(self) -> None:
        with (
            patch.dict(os.environ, {"FRONT_WS": "off"}),
            self.assertRaises(SystemExit),
            patch("sys.stderr"),
        ):
            parse(["--sophon-mode", "front"])
        with patch.dict(os.environ, {"FRONT_WS": "ws://h/v1/realtime"}):
            self.assertEqual(
                environment(parse(["--sophon-mode", "front"])), {"SOPHON_MODE": "front"}
            )


if __name__ == "__main__":
    unittest.main()
