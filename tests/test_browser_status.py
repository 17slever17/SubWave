import json
import errno
from unittest import mock
import socket
import unittest
from urllib import request as urllib_request
from urllib.error import HTTPError

from services.browser.status import (
    BrowserStatusServer,
    BrowserStatusStore,
    is_allowed_browser_origin,
)


def test_browser_extension_origin_is_allowed():
    assert is_allowed_browser_origin(
        "chrome-extension://abcdefghijklmnopabcdefghijklmnop"
    )


def test_bilibili_live_origin_is_exact():
    assert is_allowed_browser_origin("https://live.bilibili.com")
    assert is_allowed_browser_origin("https://www.bilibili.com")
    assert not is_allowed_browser_origin("http://www.bilibili.com")
    assert not is_allowed_browser_origin("https://www.bilibili.com.evil.example")
    assert not is_allowed_browser_origin("https://live.bilibili.com.evil.example")


class BrowserStatusStoreTests(unittest.TestCase):
    def test_unrelated_bind_error_is_not_masked(self):
        with mock.patch("services.browser.status.ThreadingHTTPServer", side_effect=OSError(errno.EINVAL, "bad bind")) as bind:
            with self.assertRaises(OSError):
                BrowserStatusServer().start()
            self.assertEqual(bind.call_count, 1)

    def test_occupied_port_falls_back_and_restart_retries_preference(self):
        with socket.socket() as occupied:
            occupied.bind(("127.0.0.1", 0))
            occupied.listen()
            preferred = occupied.getsockname()[1]
            server = BrowserStatusServer(port=preferred)
            try:
                server.start()
                self.assertNotEqual(server.port, preferred)
                with urllib_request.urlopen(f"http://127.0.0.1:{server.port}/overlay_subtitles", timeout=1) as response:
                    self.assertEqual(response.status, 200)
                port = server.port
                server.start()
                self.assertEqual(server.port, port)
            finally:
                server.stop()
        try:
            server.start()
            self.assertEqual(server.port, preferred)
        finally:
            server.stop()

    def test_bilibili_status_origin_boundary(self):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        server = BrowserStatusServer(port=port)
        server.start()
        try:
            payload = json.dumps({"tab_id": "bili", "host": "live.bilibili.com", "visible": True}).encode()
            for origin, expected in [("https://live.bilibili.com", 200), ("https://www.bilibili.com", 200), ("https://www.bilibili.com.evil.example", 403), ("https://live.bilibili.com.evil.example", 403)]:
                post = urllib_request.Request(
                    f"http://127.0.0.1:{port}/overlay_status", data=payload,
                    headers={"Content-Type": "application/json", "Origin": origin}, method="POST",
                )
                try:
                    with urllib_request.urlopen(post, timeout=1) as response:
                        code = response.status
                except HTTPError as error:
                    code = error.code
                self.assertEqual(code, expected)
        finally:
            server.stop()

    def test_overlay_preview_is_clamped_and_exposed(self):
        store = BrowserStatusStore()

        store.set_overlay_config(
            mode="browser",
            show_source=False,
            opacity=2.0,
            font_size=500,
            source_font_size=1,
        )

        self.assertEqual(
            store.overlay_config_snapshot(),
            {
                "mode": "browser",
                "show_source": False,
                "opacity": 1.0,
                "font_size": 96,
                "source_font_size": 8,
            },
        )

    def test_bridge_reports_recent_extension_status(self):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        server = BrowserStatusServer(port=port)
        server.start()
        try:
            payload = json.dumps({
                "tab_id": "health-test-tab",
                "host": "www.youtube.com",
                "redirected": True,
                "visible": True,
            }).encode("utf-8")
            post = urllib_request.Request(
                f"http://127.0.0.1:{port}/overlay_status",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib_request.urlopen(post, timeout=1):
                pass
            with urllib_request.urlopen(
                f"http://127.0.0.1:{port}/overlay_status",
                timeout=1,
            ) as response:
                status = json.loads(response.read().decode("utf-8"))

            self.assertTrue(status["connected"])
            self.assertEqual(status["host"], "www.youtube.com")
        finally:
            server.stop()


if __name__ == "__main__":
    unittest.main()
