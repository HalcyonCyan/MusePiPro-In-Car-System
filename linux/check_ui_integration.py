#!/usr/bin/env python3
"""Static integration checks for the Muse Pi Pro three-page UI.

This script is intentionally lightweight. It does not replace a board build,
but it catches accidental regressions in the page flow, worker-thread model,
AMap integration, ALSA music playback, and link flags.
"""

from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parent


def read(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8", errors="ignore")


def require(name: str, condition: bool, detail: str = "") -> bool:
    if condition:
        print(f"[OK] {name}")
        return True
    suffix = f" - {detail}" if detail else ""
    print(f"[FAIL] {name}{suffix}")
    return False


def contains(text: str, needle: str) -> bool:
    return needle in text


def main() -> int:
    cpp = read("integrated_app.cpp")
    mk = read("Makefile")
    deploy = read("deploy.ps1")
    setup_service = read("setup_board_service.ps1")
    env_check = read("board_ui_env_check.sh")
    env_example = read("integrated-app.env.example")
    service = read("integrated-app.service")
    flow = read("MUSE_PI_PRO_UI_FLOW.md")
    validation = read("BOARD_UI_VALIDATION.md")
    amap = read("AMAP_API_USAGE.md")
    old_music_demo = "MUSIC" + "_DEMO"
    old_music_var = "g_music" + "_demo"
    old_map_vendor_en1 = "Bai" + "du"
    old_map_vendor_en2 = "bai" + "du"
    old_map_vendor_cn = "\u767e" + "\u5ea6"

    checks = []

    checks.append(require("page enum has MUSIC/NAV/CAMERA",
                          all(s in cpp for s in [
                              "PAGE_MUSIC = 0",
                              "PAGE_NAV = 1",
                              "PAGE_CAMERA = 2",
                              "PAGE_COUNT = 3",
                          ])))
    checks.append(require("default page is camera",
                          "static std::atomic<int> g_page{PAGE_CAMERA};" in cpp))
    checks.append(require("render_app dispatches all pages",
                          all(s in cpp for s in [
                              "render_music_page(drm, fps);",
                              "render_nav_page(drm, fps);",
                              "render_camera_page(drm, cam_buf, cam_idx, dets, fps, yolo_ok, policy);",
                          ])))
    checks.append(require("touch swipe changes pages",
                          "step_page(dx < 0 ? 1 : -1);" in cpp))
    checks.append(require("keyboard fallback changes pages",
                          "else if (ch == '[') step_page(-1);" in cpp and
                          "else if (ch == ']') step_page(1);" in cpp))
    checks.append(require("non-camera page disables NPU and gates camera/JPEG",
                          all(s in cpp for s in [
                              "if (page != PAGE_CAMERA)",
                              "policy.camera_on = video_clients;",
                              "policy.yolo_on = false;",
                              "policy.jpeg_on = video_clients;",
                              "policy.idle_sleep_us = g_ui_non_camera_sleep_us;",
                          ])))
    checks.append(require("UI timing can be tuned at runtime",
                          all(s in cpp for s in [
                              'env_int_clamped("UI_NON_CAMERA_FPS", 30, 10, 60)',
                              'env_int_clamped("UI_LOCK_FPS", 5, 1, 30)',
                              'env_int_clamped("UI_PARK_FPS", 50, 10, 60)',
                              "configure_ui_timing_from_env();",
                          ])))
    checks.append(require("safety snapshot can wake camera",
                          "if (safety_snapshot_pending())" in cpp and
                          "policy.camera_on = true;" in cpp))

    checks.append(require("music worker is created and joined",
                          "pthread_create(&music_tid, NULL, music_thread, NULL);" in cpp and
                          "pthread_join(music_tid, NULL);" in cpp))
    checks.append(require("music scans board music dir, pre-decodes formats, and plays via ALSA",
                          all(s in cpp for s in [
                              'getenv("MUSIC_DIR")',
                              '"/home/srtp/\\xE9\\x9F\\xB3\\xE4\\xB9\\x90"',
                              'getenv("MUSIC_CACHE_DIR")',
                              "/tmp/device_music_cache",
                              "MUSIC_RETRY_FAILED",
                              "music_retry_failed_decodes",
                              ".fail",
                              "music_is_supported",
                              'ext == ".mp3"',
                              'ext == ".flac"',
                              'ext == ".ogg"',
                              'ext == ".m4a"',
                              'ext == ".aac"',
                              "decode_audio_to_wav",
                              "ffmpeg -nostdin",
                              "mpg123 -q -w",
                              "flac -f -d",
                              "snd_pcm_open(&pcm, dev, SND_PCM_STREAM_PLAYBACK, 0)",
                              "wav_open_pcm16",
                          ])))
    checks.append(require("music demo constants removed",
                          old_music_demo not in cpp and old_music_var not in cpp))

    checks.append(require("AMap worker uses convert and static map",
                          all(s in cpp for s in [
                              "amap_convert_gps_to_gcj",
                              "restapi.amap.com/v3/assistant/coordinate/convert",
                              "restapi.amap.com/v3/staticmap",
                              "cv::imread(out_path, cv::IMREAD_COLOR)",
                          ])))
    checks.append(require("AMap refresh timing can be tuned at runtime",
                          all(s in cpp for s in [
                              'env_int_clamped("AMAP_REFRESH_SEC", 15, 5, 120)',
                              'env_double_clamped("AMAP_MOVE_THRESHOLD", 0.0008',
                              "configure_map_timing_from_env();",
                              "now - last_fetch < g_amap_refresh_sec",
                              "g_amap_move_threshold",
                          ])))
    checks.append(require("AMap static map request stays within API limits",
                          all(s in cpp for s in [
                              "AMAP_STATIC_MAX_ZOOM = 17",
                              "AMAP_STATIC_MAX_SIZE = 1024",
                              "clamp_nav_zoom",
                              "std::min(AMAP_STATIC_MAX_SIZE",
                          ]) and "g_nav_zoom.store(clamp_nav_zoom(zoom + 1)" in cpp))
    checks.append(require("map work is outside render loop",
                          "static void *map_thread(void *)" in cpp and
                          "pthread_create(&map_tid, NULL, map_thread, NULL);" in cpp))
    checks.append(require("navigation render copies cached map snapshot",
                          "cv::Mat nav_map;" in cpp and
                          "nav_map = g_nav_map_bgr;" in cpp and
                          "draw_bgr_image(fb, w, h, pitch, map_x, map_y, nav_map);" in cpp))

    checks.append(require("Makefile links ALSA and OpenCV calib3d",
                          "-lasound" in mk and "-lopencv_calib3d" in mk))
    checks.append(require("deploy script links ALSA and OpenCV calib3d",
                          "-lasound" in deploy and "-lopencv_calib3d" in deploy))
    checks.append(require("board environment check covers music, decoder tools, ALSA, AMap, and build flags",
                          all(s in env_check for s in [
                              "/home/srtp/音乐",
                              "MUSIC_CACHE_DIR",
                              "SERVICE_ENV_FILE",
                              "loaded service environment",
                              "AMAP_WEB_KEY is still a placeholder",
                              "ffmpeg",
                              "mpg123",
                              "flac",
                              "/proc/asound/cards",
                              "aplay -l",
                              "AMAP_WEB_KEY",
                              "wget",
                              "UI_NON_CAMERA_FPS is in range",
                              "AMAP_REFRESH_SEC is in range",
                              "AMAP_MOVE_THRESHOLD is in range",
                              "-lasound",
                              "-lopencv_calib3d",
                          ])))
    checks.append(require("Makefile exposes board environment check",
                          "check-ui-env:" in mk and "sh board_ui_env_check.sh" in mk))
    checks.append(require("deploy uploads board validation assets",
                          all(s in deploy for s in [
                              "integrated-app.env.example",
                              "board_ui_env_check.sh",
                              "BOARD_UI_VALIDATION.md",
                              "MUSE_PI_PRO_UI_FLOW.md",
                              "AMAP_API_USAGE.md",
                          ])))
    checks.append(require("service setup installs runtime environment template",
                          "integrated-app.env.example" in setup_service and
                          "/etc/default/integrated-app.example" in setup_service and
                          all(s in env_example for s in [
                              "AMAP_WEB_KEY=your_amap_web_service_key",
                              "MUSIC_DIR=/home/srtp/音乐",
                              "UI_NON_CAMERA_FPS=30",
                              "AMAP_REFRESH_SEC=15",
                          ])))
    checks.append(require("systemd service can load runtime environment",
                          "EnvironmentFile=-/etc/default/integrated-app" in service))

    checks.append(require("runtime status exposes page and resource policy",
                          '\\"page\\":\\"%s\\"' in cpp and
                          "CAM:%s YOLO:%s JPG:%s" in cpp and
                          "Sleep:%dus" in cpp))
    checks.append(require("board validation checklist exists",
                          "Board UI Validation Checklist" in validation and
                          "UI_NON_CAMERA_FPS=30" in validation and
                          "AMAP_REFRESH_SEC=30" in validation))
    checks.append(require("flow doc references validation checklist",
                          "BOARD_UI_VALIDATION.md" in flow))
    checks.append(require("AMap docs use Web Service key",
                          "Web Service key" in amap and
                          "restapi.amap.com/v3/staticmap" in amap))
    checks.append(require("no legacy map vendor references in current docs/code",
                          not re.search(
                              "|".join([old_map_vendor_en1, old_map_vendor_en2, old_map_vendor_cn]),
                              "\n".join([cpp, flow, validation, amap]),
                          )))

    return 0 if all(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
