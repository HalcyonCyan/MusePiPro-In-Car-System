import unittest
from unittest.mock import patch

import tests._path  # noqa: F401


class MapUiTests(unittest.TestCase):
    def test_map_config_reads_amap_environment(self):
        from voice_llm import ui

        with patch.dict(
            "os.environ",
            {"AMAP_JS_KEY": "test-key", "AMAP_SECURITY_CODE": "test-security"},
            clear=False,
        ):
            config = ui.get_map_config()

        self.assertEqual(config["amap_js_key"], "test-key")
        self.assertEqual(config["amap_security_code"], "test-security")
        self.assertTrue(config["configured"])

    def test_map_config_accepts_amap_web_key_alias(self):
        from voice_llm import ui

        with patch.dict("os.environ", {"AMAP_WEB_KEY": "web-key"}, clear=True):
            config = ui.get_map_config()

        self.assertEqual(config["amap_js_key"], "web-key")
        self.assertEqual(config["amap_security_code"], "")
        self.assertTrue(config["configured"])

    def test_home_page_contains_current_location_map(self):
        from voice_llm import ui

        client = ui.app.test_client()
        response = client.get("/")

        self.assertEqual(response.status_code, 200)
        html = response.get_data(as_text=True)
        self.assertIn('id="map"', html)
        self.assertIn("AMap.Geolocation", html)
        self.assertIn("当前位置", html)

    def test_home_page_explains_geolocation_permission_denied(self):
        from voice_llm import ui

        client = ui.app.test_client()
        response = client.get("/")

        self.assertEqual(response.status_code, 200)
        html = response.get_data(as_text=True)
        self.assertIn("请在浏览器中允许位置权限", html)
        self.assertIn("formatLocationError", html)


if __name__ == "__main__":
    unittest.main()
