import io
import unittest
from unittest.mock import patch

import main


class DesktopCliTests(unittest.TestCase):
    def run_cli(self, args, stdout=None, stderr=None):
        with patch("sys.argv", ["AlphaGoStyleGomoku.exe", *args]), patch("sys.platform", "win32"), \
                patch("sys.stdout", stdout), patch("sys.stderr", stderr), \
                patch.object(main, "_show_cli_message") as dialog, patch.object(main, "GameApp") as app:
            try:
                main.main()
            except SystemExit as outcome:
                return outcome.code, dialog, app
        return None, dialog, app

    def test_windowed_help_uses_one_dialog(self):
        status, dialog, app = self.run_cli(["--help"])
        self.assertEqual(status, 0)
        dialog.assert_called_once()
        self.assertIn("Gomoku and Renju desktop", dialog.call_args.args[1])
        self.assertIn("--profile", dialog.call_args.args[1])
        app.assert_not_called()

    def test_windowed_validation_error_includes_usage_and_reason(self):
        status, dialog, app = self.run_cli(["--adjudication", "manual"])
        self.assertEqual(status, 2)
        dialog.assert_called_once()
        self.assertIn("usage:", dialog.call_args.args[1])
        self.assertIn("manual adjudication requires --rules renju", dialog.call_args.args[1])
        self.assertEqual(dialog.call_args.kwargs, {"error": True})
        app.assert_not_called()

    def test_console_help_and_parse_error_keep_standard_streams(self):
        for args, status, text, stream_index in (
            (["--help"], 0, "--provider", 0),
            (["--unexpected"], 2, "unrecognized arguments", 1),
        ):
            with self.subTest(args=args):
                streams = (io.StringIO(), io.StringIO())
                code, dialog, app = self.run_cli(args, *streams)
                self.assertEqual(code, status)
                self.assertIn(text, streams[stream_index].getvalue())
                dialog.assert_not_called()
                app.assert_not_called()

    def test_windowed_normal_launch_opens_the_game(self):
        status, dialog, app = self.run_cli([])
        self.assertIsNone(status)
        dialog.assert_not_called()
        app.assert_called_once()
        app.return_value.run.assert_called_once()
