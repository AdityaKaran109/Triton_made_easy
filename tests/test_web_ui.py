"""Tests for the optional local Web UI server and API handlers."""

from __future__ import annotations

import unittest
from pathlib import Path

from triton_easy.web_ui import (
    STATIC_INDEX,
    create_server,
    handle_bootstrap,
    handle_check,
    handle_install,
)


class TestWebUI(unittest.TestCase):
    def test_static_index_and_server_creation(self) -> None:
        self.assertTrue(STATIC_INDEX.is_file())
        html = STATIC_INDEX.read_text(encoding="utf-8")
        self.assertIn("Triton Made Easy", html)
        self.assertIn("/api/convert", html)

        server = create_server(host="127.0.0.1", port=0)
        try:
            self.assertGreater(server.server_address[1], 0)
        finally:
            server.server_close()

    def test_bootstrap_check_and_install_handlers(self) -> None:
        data = handle_bootstrap(Path.cwd())
        self.assertIn("RTX 5080", data["gpu_names"])
        self.assertIn("host", data)

        report = handle_check(
            {"gpu": "RTX 4090", "format": "yolov8", "backend": "auto", "precision": "fp16"}
        )
        self.assertEqual(report["target_gpu"], "RTX 4090")
        self.assertEqual(report["sm"], "sm_89")

        install = handle_install({"gpu": "A100", "format": "yolov8", "dry_run": True})
        self.assertFalse(install["executed"])
        self.assertTrue(len(install["commands"]) >= 3)


if __name__ == "__main__":
    unittest.main()
