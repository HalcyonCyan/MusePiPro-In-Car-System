/*
 * integrated_app.cpp - 集成摄像头(YOLO) + GPS + IMU 车机系统
 *
 * 编译:
 *   g++ -o integrated_app integrated_app.cpp gps.c imu.c ws_server.cpp -std=c++17 \
 *       -I/home/srtp/spacemit_ai/components/model_zoo/vision/include \
 *       -I/usr/include/opencv4 \
 *       -I/usr/include/drm \
 *       -L/home/srtp/spacemit_ai/output/staging/lib \
 *       -lvision -lopencv_core -lopencv_imgproc -lopencv_dnn -lopencv_imgcodecs \
 *       -lonnxruntime -lspacemit_ep -lyaml-cpp -ldrm -lpthread -lm \
 *       -Wl,-rpath,/home/srtp/spacemit_ai/output/staging/lib
 *
 * 运行: sudo ./integrated_app
 *       sudo ./integrated_app --list       # 只列出显示设备
 *
 * 按键:
 *   1 - 驻车模式  2 - 行车模式  3 - 倒车模式  q/ESC - 退出
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <errno.h>
#include <signal.h>
#include <stdint.h>
#include <poll.h>
#include <time.h>
#include <math.h>
#include <ctype.h>
#include <dirent.h>
#include <limits.h>
#include <termios.h>
#include <pthread.h>
#include <mutex>
#include <atomic>
#include <algorithm>
#include <array>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>
#include <linux/input.h>
#include <linux/i2c.h>

#include <linux/videodev2.h>
#include <xf86drm.h>
#include <xf86drmMode.h>

#include <opencv2/opencv.hpp>
#include <alsa/asoundlib.h>
// Bianbu GCC on RISC-V may define __riscv_zfh while still not accepting
// the __fp16 type used by this ONNX Runtime header. Use its portable path.
#if defined(__riscv) && defined(__riscv_zfh)
#undef __riscv_zfh
#endif
#include <onnxruntime_cxx_api.h>
#include "spacemit_ort_env.h"
#include "sensors.h"
#include "ws_server.h"

// ============================================================================
// ONNX Runtime + NPU 全局对象
// ============================================================================
static Ort::Env ort_env(ORT_LOGGING_LEVEL_WARNING, "yolo");
static std::unique_ptr<Ort::Session> yolo_session;
static std::string yolo_input_name, yolo_output_name;

// ============================================================================
// 配置
// ============================================================================
#define CAM_DEV     "/dev/video20"
#define USB_CAM_VENDOR  "2757"
#define USB_CAM_PRODUCT "3020"
#define CAM_W       640
#define CAM_H       480
#define GPS_DEV     "/dev/ttyS2"
#define I2C_DEV     "/dev/i2c-3"
#define IR_TEMP_DEFAULT_ADDR 0x5A
#define IR_TEMP_REG_AMBIENT  0x06
#define IR_TEMP_REG_OBJECT1  0x07
#define UI_BG       0xFF1E1E1E  // 深色背景
#define UI_PANEL    0xFF2D2D2D  // 面板背景
#define UI_ACCENT   0xFF0078D7  // 蓝色强调
#define UI_GREEN    0xFF4CAF50  // 绿色
#define UI_RED      0xFFF44336  // 红色
#define UI_YELLOW   0xFFFFEB3B  // 黄色
#define UI_TEXT     0xFFFFFFFF  // 白色文字
#define UI_GRAY     0xFF888888  // 灰色文字

// ============================================================================
// 嵌入式 8x16 位图字体 (ASCII 0x20-0x7E)
// ============================================================================
#include "font_8x16.h"

// ============================================================================
// 全局状态
// ============================================================================
static volatile int g_running = 1;
enum VehicleMode {
    MODE_PARK = 0,
    MODE_DRIVE = 1,
    MODE_REVERSE = 2,
    MODE_LOCK = 3,
    MODE_COUNT = 4
};

static std::atomic<int> g_mode{MODE_PARK};
static const char *g_mode_names[] = {"PARK", "DRIVE", "REVERSE", "LOCK"};
static uint32_t g_mode_colors[] = {UI_GREEN, UI_ACCENT, UI_RED, UI_GRAY};

enum AppPage {
    PAGE_MUSIC = 0,
    PAGE_VIDEO = 1,
    PAGE_NAV = 2,
    PAGE_CAMERA = 3,
    PAGE_COUNT = 4
};

static std::atomic<int> g_page{PAGE_CAMERA};
static const char *g_page_names[] = {"MUSIC", "VIDEO", "NAV", "CAMERA"};

enum PowerProfile {
    POWER_PERFORMANCE = 0,
    POWER_BALANCED = 1,
    POWER_ECO = 2
};
static std::atomic<int> g_power_profile{POWER_BALANCED};

static std::atomic<bool> g_music_playing{false};
static std::atomic<int64_t> g_music_last_toggle_ms{0};
static std::atomic<int> g_music_track{0};
static std::atomic<int> g_music_volume{60};
static std::atomic<int> g_music_track_count{0};
static std::atomic<int> g_music_restart_request{0};
static std::atomic<int> g_music_played_ms{0};
static std::atomic<int> g_music_duration_ms{0};
static std::atomic<int> g_music_seek_request{0};
static std::atomic<int> g_music_seek_ms{0};
static std::atomic<int> g_music_repeat_mode{0};
static std::atomic<int> g_music_playlist_active{0};
static std::string g_music_status = "Music: scanning";
enum MusicRepeatMode {
    MUSIC_SEQUENCE = 0,
    MUSIC_REPEAT_ONE = 1,
    MUSIC_REPEAT_ALL = 2
};
struct MusicTrack {
    std::string source_path;
    std::string play_path;
    std::string title;
    std::string cover_path;  // 同名封面图，例如 song.wav -> song.jpg
    bool needs_decode = false;
};
static std::vector<MusicTrack> g_music_tracks;
static std::mutex g_music_mutex;

static std::atomic<bool> g_video_playing{false};
static std::atomic<int64_t> g_video_last_toggle_ms{0};
static std::atomic<int> g_video_track{0};
static std::atomic<int> g_video_track_count{0};
static std::atomic<int> g_video_restart_request{0};
static std::atomic<int> g_video_played_ms{0};
static std::atomic<int> g_video_duration_ms{0};
static std::atomic<int> g_video_seek_ms{0};
static std::atomic<bool> g_video_audio_active{false};
static std::string g_video_status = "Video: scanning";
struct VideoTrack {
    std::string source_path;
    std::string title;
};
static std::vector<VideoTrack> g_video_tracks;
static std::mutex g_video_mutex;
static std::mutex g_video_frame_mutex;
static cv::Mat g_video_frame_bgr;

static std::atomic<int> g_nav_zoom{15};
static std::atomic<int> g_nav_refresh_request{0};
static std::mutex g_nav_map_mutex;
static cv::Mat g_nav_map_bgr;
static unsigned long long g_nav_map_generation = 0;
static bool g_nav_map_has_route_path = false;
static bool g_nav_map_has_amap_overlay = false;
static cv::Mat g_nav_layer_argb;
static bool g_nav_layer_dirty = true;
static bool g_nav_layer_signature_valid = false;
static unsigned long long g_nav_layer_map_generation = 0;
static int g_nav_layer_zoom = 0;
static double g_nav_layer_center_lat = 0.0;
static double g_nav_layer_center_lon = 0.0;
static std::string g_nav_layer_route_polyline;
static bool g_nav_layer_route_valid = false;
static bool g_nav_layer_map_has_route_path = false;
static bool g_nav_layer_map_has_amap_overlay = false;
static std::string g_nav_status = "Map: waiting";
static std::string g_nav_route_status = "Default destination";
static std::string g_nav_route_polyline;
static std::string g_nav_dest_name = "Default destination";
static std::string g_nav_dest_address;
static std::string g_nav_dest_poi_id;
static double g_nav_dest_lat = 0.0;
static double g_nav_dest_lon = 0.0;
static bool g_nav_dynamic_dest_valid = false;
static double g_nav_route_distance_m = 0.0;
static double g_nav_route_duration_s = 0.0;
static bool g_nav_route_valid = false;
static bool g_nav_gcj_center_valid = false;
static double g_nav_gcj_center_lat = 0.0;
static double g_nav_gcj_center_lon = 0.0;
static bool g_nav_vehicle_gcj_valid = false;
static double g_nav_vehicle_gcj_lat = 0.0;
static double g_nav_vehicle_gcj_lon = 0.0;
static bool g_nav_dest_gcj_valid = false;
static double g_nav_dest_gcj_lat = 0.0;
static double g_nav_dest_gcj_lon = 0.0;
static bool g_nav_user_panned = false;
static int g_nav_drag_offset_x = 0;
static int g_nav_drag_offset_y = 0;
static double g_nav_zoom_preview_scale = 1.0;
static bool g_nav_dragging = false;
static int64_t g_nav_drag_last_ms = 0;
static std::atomic<int64_t> g_nav_fetch_not_before_ms{0};
static std::atomic<int> g_nav_fetch_count{0};
static std::atomic<int> g_nav_fetch_fail_count{0};
static const int AMAP_STATIC_MIN_ZOOM = 3;
static const int AMAP_STATIC_MAX_ZOOM = 17;
static const int AMAP_STATIC_MAX_SIZE = 1024;
static const char *DEFAULT_AMAP_WEB_KEY = "4b01f985b406741b8d91b20e8fe2197e";
static const double DEFAULT_AMAP_DEST_LAT = 39.9271517;
static const double DEFAULT_AMAP_DEST_LON = 116.3912345;

struct VisionPolicy {
    bool camera_on;
    bool yolo_on;
    bool jpeg_on;
    int yolo_interval_frames;
    int jpeg_interval_frames;
    int idle_sleep_us;
};

static std::atomic<int> g_perf_ui_fps{0};
static std::atomic<int> g_perf_yolo_fps{0};
static std::atomic<int> g_perf_jpeg_fps{0};
static std::atomic<int> g_perf_yolo_total{0};
static std::atomic<int> g_perf_jpeg_total{0};
static std::atomic<int> g_perf_camera_on{0};
static std::atomic<int> g_perf_yolo_on{0};
static std::atomic<int> g_perf_jpeg_on{0};
static std::atomic<int> g_perf_video_clients{0};
static std::atomic<int> g_perf_idle_sleep_us{0};
static std::atomic<int> g_perf_yolo_interval{0};
static std::atomic<int> g_perf_jpeg_interval{0};
static std::atomic<int> g_perf_auto_power_enabled{1};
static std::atomic<int> g_perf_auto_power_active{0};
static std::atomic<int> g_perf_auto_power_reason{1};
static std::atomic<int> g_auto_power_enabled{1};
static std::atomic<int> g_adas_risk_level{0};

static int g_ui_non_camera_sleep_us = 33333; // 30 FPS default for MUSIC/other pages
static int g_ui_nav_sleep_us = 83333;        // 12 FPS default for NAV
static int g_ui_nav_drag_sleep_us = 16666;   // 60 FPS while dragging NAV map
static int g_nav_drag_fast_hold_ms = 1600;
static int g_nav_fetch_defer_ms = 450;
static int g_ui_lock_sleep_us = 200000;      // 5 FPS default for low-power LOCK
static int g_ui_park_sleep_us = 20000;       // 50 FPS default for PARK camera UI
static int g_vision_reverse_yolo_interval = 3;
static int g_vision_reverse_jpeg_interval = 2;
static int g_vision_drive_yolo_interval = 8;
static int g_vision_drive_jpeg_interval = 4;
static int g_vision_park_jpeg_interval = 6;
static int g_vision_background_jpeg_interval = 6;
static int g_auto_drive_safe_yolo_multiplier = 2;
static int g_auto_drive_safe_jpeg_multiplier = 2;
static int g_music_scan_interval_sec = 15;
static int g_music_idle_sleep_us = 250000;
static int g_music_pause_sleep_us = 200000;
static int g_music_chunk_frames = 2048;
static int g_video_scan_interval_sec = 15;
static int g_video_idle_sleep_us = 250000;
static int g_amap_refresh_sec = 15;
static double g_amap_move_threshold = 0.0008;
static int g_nav_preload_px = 120;
static int g_nav_staticmap_polyline_max_chars = 3000;
static bool g_nav_staticmap_enabled = true;
static bool g_nav_staticmap_paths_enabled = true;
static int g_gps_stale_sec = 8;
static int g_netloc_refresh_sec = 15;
static bool g_trip_enabled = true;
static double g_trip_min_distance_m = 3.0;
static int g_trip_log_interval_sec = 5;
static std::string g_trip_log_file;
static int g_ir_temp_addr = IR_TEMP_DEFAULT_ADDR;
static double g_ir_temp_alarm_c = 55.0;
static int g_ir_temp_lock_poll_ms = 500;
static int g_ir_temp_normal_poll_ms = 2000;
static bool g_lower_uart_enabled = true;
static int g_lower_uart_baud = 115200;
static int g_lower_uart_stale_sec = 2;
static double g_lower_uart_max_primary_m = 3.0;
static double g_lower_stop_distance_m = 1.0;
static bool g_alert_enabled = true;
static int g_alert_min_risk = 2;
static int g_alert_cooldown_ms = 3000;
static int g_alert_beep_ms = 120;
static int g_alert_poll_ms = 100;
static bool g_alert_terminal_bell = true;
static std::string g_alert_gpio_value_path;
static bool g_imu_safety_enabled = true;
static int g_imu_confirm_frames = 5;
static int g_imu_confirm_ms = 350;
static double g_imu_filter_alpha = 0.22;
static double g_imu_spike_accel_delta_g = 2.2;
static double g_imu_spike_angle_delta_deg = 40.0;
static double g_imu_slope_pitch_deg = 28.0;
static double g_imu_slope_roll_deg = 18.0;
static double g_imu_tilt_warning_deg = 42.0;
static double g_imu_rollover_deg = 62.0;
static double g_imu_impact_total_g = 3.2;
static double g_imu_impact_delta_g = 1.6;
static double g_imu_hard_brake_g = 0.95;
static double g_imu_sharp_turn_yaw_dps = 150.0;
static bool g_sos_enabled = true;
static int g_sos_countdown_sec = 10;
static int g_sos_poll_ms = 200;
static bool g_sos_upload_enabled = false;
static int g_sos_upload_timeout_sec = 5;
static int g_sos_upload_max_retries = 3;
static int g_sos_upload_retry_sec = 5;
static std::string g_sos_webhook_url;

static int current_mode() {
    int mode = g_mode.load(std::memory_order_relaxed);
    if (mode < 0 || mode >= MODE_COUNT) return MODE_PARK;
    return mode;
}

static void set_mode(int mode) {
    if (mode >= 0 && mode < MODE_COUNT) {
        g_mode.store(mode, std::memory_order_relaxed);
        // 切换驻车/行车/倒车/锁车时，回到 CAMERA 主车机画面。
        g_page.store(PAGE_CAMERA, std::memory_order_relaxed);
    }
}

static int64_t media_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

static int64_t media_now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000 + ts.tv_nsec / 1000;
}

static bool media_toggle_allowed(std::atomic<int64_t> *last_toggle_ms,
                                 const char *name) {
    int64_t now = media_now_ms();
    int64_t last = last_toggle_ms->load(std::memory_order_relaxed);
    if (last > 0 && now >= last && now - last < 450) {
        printf("[MEDIA] %s toggle ignored dt=%lldms\n",
               name, (long long)(now - last));
        return false;
    }
    last_toggle_ms->store(now, std::memory_order_relaxed);
    return true;
}

static int current_page() {
    int page = g_page.load(std::memory_order_relaxed);
    if (page < 0 || page >= PAGE_COUNT) return PAGE_CAMERA;
    return page;
}

static void start_music_playback(void) {
    // 任何来源触发音乐播放时，都进入 MUSIC 页面。
    // 包括触摸切页、键盘/WS/语音助手触发的 music_play/music_next/music_prev。
    g_page.store(PAGE_MUSIC, std::memory_order_relaxed);
    if (g_music_track_count.load(std::memory_order_relaxed) <= 0)
        return;
    g_video_playing.store(false, std::memory_order_relaxed);
    g_video_restart_request.fetch_add(1, std::memory_order_relaxed);
    g_music_playing.store(true, std::memory_order_relaxed);
    printf("[MEDIA] music play\n");
}

static void pause_music_playback(void) {
    g_music_seek_ms.store(g_music_played_ms.load(std::memory_order_relaxed),
                          std::memory_order_relaxed);
    g_music_playing.store(false, std::memory_order_relaxed);
    g_music_restart_request.fetch_add(1, std::memory_order_relaxed);
    printf("[MEDIA] music pause at %d ms\n",
           g_music_played_ms.load(std::memory_order_relaxed));
}

static void toggle_music_playback(void) {
    if (g_music_track_count.load(std::memory_order_relaxed) <= 0)
        return;
    if (!media_toggle_allowed(&g_music_last_toggle_ms, "music"))
        return;
    if (g_music_playing.load(std::memory_order_relaxed))
        pause_music_playback();
    else
        start_music_playback();
}

static void start_video_playback(void) {
    // 任何来源触发视频播放时，都进入 VIDEO 页面。
    // 包括触摸切页、键盘/WS/语音助手触发的 video_play/video_next/video_prev。
    g_page.store(PAGE_VIDEO, std::memory_order_relaxed);
    if (g_video_track_count.load(std::memory_order_relaxed) <= 0)
        return;
    g_music_playing.store(false, std::memory_order_relaxed);
    g_music_restart_request.fetch_add(1, std::memory_order_relaxed);
    g_video_playing.store(true, std::memory_order_relaxed);
    printf("[MEDIA] video play\n");
}

static void pause_video_playback(void) {
    g_video_seek_ms.store(g_video_played_ms.load(std::memory_order_relaxed),
                          std::memory_order_relaxed);
    g_video_playing.store(false, std::memory_order_relaxed);
    g_video_restart_request.fetch_add(1, std::memory_order_relaxed);
    printf("[MEDIA] video pause at %d ms\n",
           g_video_played_ms.load(std::memory_order_relaxed));
}

static void toggle_video_playback(void) {
    if (g_video_track_count.load(std::memory_order_relaxed) <= 0)
        return;
    if (!media_toggle_allowed(&g_video_last_toggle_ms, "video"))
        return;
    if (g_video_playing.load(std::memory_order_relaxed))
        pause_video_playback();
    else
        start_video_playback();
}

static void set_page(int page) {
    if (page < 0) page = 0;
    if (page >= PAGE_COUNT) page = PAGE_COUNT - 1;

    int old_page = current_page();
    g_page.store(page, std::memory_order_relaxed);

    // 切入音乐页：自动播放音乐，停止视频
    if (page == PAGE_MUSIC && old_page != PAGE_MUSIC) {
        if (page == PAGE_MUSIC && old_page != PAGE_MUSIC &&
            g_music_track_count.load(std::memory_order_relaxed) > 0) {
            start_music_playback();
            printf("[AUTO] enter MUSIC -> play\n");
        }
    }

    // 切入视频页：自动播放视频，停止音乐
    if (page == PAGE_VIDEO && old_page != PAGE_VIDEO) {
        if (page == PAGE_VIDEO && old_page != PAGE_VIDEO &&
            g_video_track_count.load(std::memory_order_relaxed) > 0) {
            start_video_playback();
            printf("[AUTO] enter VIDEO -> play\n");
        }
    }
}

static void step_page(int delta) {
    set_page(current_page() + delta);
}

static const char *power_profile_name(int profile) {
    switch (profile) {
        case POWER_PERFORMANCE: return "PERFORMANCE";
        case POWER_BALANCED: return "BALANCED";
        case POWER_ECO: return "ECO";
        default: return "BALANCED";
    }
}

static int parse_power_profile(const char *value, int fallback) {
    if (!value || !value[0])
        return fallback;
    if (strcasecmp(value, "PERFORMANCE") == 0 ||
        strcasecmp(value, "PERF") == 0 ||
        strcmp(value, "0") == 0)
        return POWER_PERFORMANCE;
    if (strcasecmp(value, "BALANCED") == 0 ||
        strcasecmp(value, "BALANCE") == 0 ||
        strcmp(value, "1") == 0)
        return POWER_BALANCED;
    if (strcasecmp(value, "ECO") == 0 ||
        strcasecmp(value, "LOW_POWER") == 0 ||
        strcmp(value, "2") == 0)
        return POWER_ECO;
    return fallback;
}

static int power_scaled_interval(int base_interval) {
    if (base_interval <= 0)
        return base_interval;
    int profile = g_power_profile.load(std::memory_order_relaxed);
    if (profile == POWER_PERFORMANCE)
        return std::max(1, (base_interval + 1) / 2);
    if (profile == POWER_ECO)
        return std::min(240, base_interval * 2);
    return base_interval;
}

enum AutoPowerReason {
    AUTO_POWER_DISABLED = 0,
    AUTO_POWER_NORMAL = 1,
    AUTO_POWER_ADAS_SAFE = 2
};

static const char *auto_power_reason_name(int reason) {
    switch (reason) {
        case AUTO_POWER_DISABLED: return "DISABLED";
        case AUTO_POWER_ADAS_SAFE: return "ADAS_SAFE";
        case AUTO_POWER_NORMAL:
        default: return "NORMAL";
    }
}

static bool auto_drive_safe_active(int mode) {
    if (!g_auto_power_enabled.load(std::memory_order_relaxed))
        return false;
    return mode == MODE_DRIVE &&
           g_adas_risk_level.load(std::memory_order_relaxed) == 0;
}

static int auto_scaled_interval(int base_interval, bool active, int multiplier) {
    int interval = power_scaled_interval(base_interval);
    if (!active || multiplier <= 1 || interval <= 0)
        return interval;
    return std::min(240, interval * multiplier);
}

static void set_power_profile(int profile) {
    if (profile < POWER_PERFORMANCE)
        profile = POWER_PERFORMANCE;
    if (profile > POWER_ECO)
        profile = POWER_ECO;
    g_power_profile.store(profile, std::memory_order_relaxed);
}

static int clamp_nav_zoom(int zoom) {
    return std::max(AMAP_STATIC_MIN_ZOOM,
                    std::min(AMAP_STATIC_MAX_ZOOM, zoom));
}

static bool is_safe_url_token(const char *s) {
    if (!s || !s[0]) return false;
    for (const char *p = s; *p; p++) {
        unsigned char c = (unsigned char)*p;
        if (!(isalnum(c) || c == '_' || c == '-')) return false;
    }
    return true;
}

static const char *amap_web_key(void) {
    const char *env_key = getenv("AMAP_WEB_KEY");
    if (is_safe_url_token(env_key)) return env_key;
    return DEFAULT_AMAP_WEB_KEY;
}

static int env_int_clamped(const char *name, int fallback, int min_value, int max_value) {
    const char *value = getenv(name);
    if (!value || !value[0]) return fallback;
    char *end = NULL;
    long parsed = strtol(value, &end, 10);
    if (end == value) return fallback;
    if (parsed < min_value) parsed = min_value;
    if (parsed > max_value) parsed = max_value;
    return (int)parsed;
}

static double env_double_clamped(const char *name, double fallback,
                                 double min_value, double max_value) {
    const char *value = getenv(name);
    if (!value || !value[0]) return fallback;
    char *end = NULL;
    double parsed = strtod(value, &end);
    if (end == value || !isfinite(parsed)) return fallback;
    if (parsed < min_value) parsed = min_value;
    if (parsed > max_value) parsed = max_value;
    return parsed;
}

static int env_int_auto_clamped(const char *name, int fallback, int min_value, int max_value) {
    const char *value = getenv(name);
    if (!value || !value[0]) return fallback;
    char *end = NULL;
    long parsed = strtol(value, &end, 0);
    if (end == value) return fallback;
    if (parsed < min_value) parsed = min_value;
    if (parsed > max_value) parsed = max_value;
    return (int)parsed;
}

static bool env_bool(const char *name, bool fallback) {
    const char *value = getenv(name);
    if (!value || !value[0]) return fallback;
    if (strcmp(value, "0") == 0 ||
        strcasecmp(value, "false") == 0 ||
        strcasecmp(value, "no") == 0 ||
        strcasecmp(value, "off") == 0)
        return false;
    return true;
}

static int sleep_us_from_fps(int fps) {
    if (fps <= 0) return 0;
    return std::max(0, 1000000 / fps);
}

static void configure_ui_timing_from_env(void) {
    int non_camera_fps = env_int_clamped("UI_NON_CAMERA_FPS", 30, 10, 60);
    int nav_fps = env_int_clamped("UI_NAV_FPS", 12, 5, 30);
    int nav_drag_fps = env_int_clamped("UI_NAV_DRAG_FPS", 60, 10, 60);
    int lock_fps = env_int_clamped("UI_LOCK_FPS", 5, 1, 30);
    int park_fps = env_int_clamped("UI_PARK_FPS", 50, 10, 60);
    g_nav_drag_fast_hold_ms = env_int_clamped("NAV_DRAG_FAST_HOLD_MS", 1600, 300, 5000);

    g_ui_non_camera_sleep_us = sleep_us_from_fps(non_camera_fps);
    g_ui_nav_sleep_us = sleep_us_from_fps(nav_fps);
    g_ui_nav_drag_sleep_us = sleep_us_from_fps(nav_drag_fps);
    g_ui_lock_sleep_us = sleep_us_from_fps(lock_fps);
    g_ui_park_sleep_us = sleep_us_from_fps(park_fps);

    printf("  UI timing: non-camera=%dfps nav=%dfps nav_drag=%dfps hold=%dms lock=%dfps park=%dfps\n",
           non_camera_fps, nav_fps, nav_drag_fps, g_nav_drag_fast_hold_ms,
           lock_fps, park_fps);
}

static void configure_power_profile_from_env(void) {
    int profile = parse_power_profile(getenv("POWER_PROFILE"), POWER_BALANCED);
    set_power_profile(profile);
    printf("  Power profile: %s\n",
           power_profile_name(g_power_profile.load(std::memory_order_relaxed)));
}

static void configure_auto_power_from_env(void) {
    bool enabled = env_bool("AUTO_POWER_ENABLE", true);
    g_auto_power_enabled.store(enabled ? 1 : 0, std::memory_order_relaxed);
    g_auto_drive_safe_yolo_multiplier =
        env_int_clamped("AUTO_POWER_DRIVE_SAFE_YOLO_MULT", 2, 1, 8);
    g_auto_drive_safe_jpeg_multiplier =
        env_int_clamped("AUTO_POWER_DRIVE_SAFE_JPEG_MULT", 2, 1, 8);
    printf("  Auto power: %s drive_safe_yolo_x%d drive_safe_jpeg_x%d\n",
           enabled ? "enabled" : "disabled",
           g_auto_drive_safe_yolo_multiplier,
           g_auto_drive_safe_jpeg_multiplier);
}

static void configure_vision_policy_from_env(void) {
    g_vision_reverse_yolo_interval =
        env_int_clamped("VISION_REVERSE_YOLO_INTERVAL", 3, 1, 60);
    g_vision_reverse_jpeg_interval =
        env_int_clamped("VISION_REVERSE_JPEG_INTERVAL", 2, 1, 60);
    g_vision_drive_yolo_interval =
        env_int_clamped("VISION_DRIVE_YOLO_INTERVAL", 8, 1, 60);
    g_vision_drive_jpeg_interval =
        env_int_clamped("VISION_DRIVE_JPEG_INTERVAL", 4, 1, 60);
    g_vision_park_jpeg_interval =
        env_int_clamped("VISION_PARK_JPEG_INTERVAL", 6, 1, 120);
    g_vision_background_jpeg_interval =
        env_int_clamped("VISION_BACKGROUND_JPEG_INTERVAL", 6, 1, 120);

    printf("  Vision policy: drive(yolo=%d jpeg=%d) reverse(yolo=%d jpeg=%d) park_jpeg=%d bg_jpeg=%d\n",
           g_vision_drive_yolo_interval,
           g_vision_drive_jpeg_interval,
           g_vision_reverse_yolo_interval,
           g_vision_reverse_jpeg_interval,
           g_vision_park_jpeg_interval,
           g_vision_background_jpeg_interval);
}

static void configure_music_from_env(void) {
    g_music_scan_interval_sec = env_int_clamped("MUSIC_SCAN_INTERVAL_SEC", 15, 5, 300);
    g_music_idle_sleep_us = env_int_clamped("MUSIC_IDLE_SLEEP_MS", 250, 50, 2000) * 1000;
    g_music_pause_sleep_us = env_int_clamped("MUSIC_PAUSE_SLEEP_MS", 200, 50, 2000) * 1000;
    g_music_chunk_frames = env_int_clamped("MUSIC_CHUNK_FRAMES", 2048, 512, 8192);
    g_music_repeat_mode.store(env_int_clamped("MUSIC_REPEAT_MODE", MUSIC_REPEAT_ALL,
                                             MUSIC_SEQUENCE, MUSIC_REPEAT_ALL),
                              std::memory_order_relaxed);
    printf("  Music: scan=%ds idle=%dms pause=%dms chunk=%d frames mode=%d\n",
           g_music_scan_interval_sec,
           g_music_idle_sleep_us / 1000,
           g_music_pause_sleep_us / 1000,
           g_music_chunk_frames,
           g_music_repeat_mode.load(std::memory_order_relaxed));
    const char *playlist = getenv("MUSIC_PLAYLIST_FILE");
    if (playlist && playlist[0])
        printf("  Music playlist: %s\n", playlist);
}

static void configure_video_from_env(void) {
    g_video_scan_interval_sec = env_int_clamped("VIDEO_SCAN_INTERVAL_SEC", 15, 5, 300);
    g_video_idle_sleep_us = env_int_clamped("VIDEO_IDLE_SLEEP_MS", 250, 50, 2000) * 1000;
    printf("  Video: scan=%ds idle=%dms\n",
           g_video_scan_interval_sec, g_video_idle_sleep_us / 1000);
}

static void configure_map_timing_from_env(void) {
    g_amap_refresh_sec = env_int_clamped("AMAP_REFRESH_SEC", 15, 5, 120);
    g_amap_move_threshold = env_double_clamped("AMAP_MOVE_THRESHOLD", 0.0008,
                                               0.0001, 0.02);
    g_nav_preload_px = env_int_clamped("NAV_PRELOAD_PX", 120, 0, 512);
    g_nav_staticmap_polyline_max_chars =
        env_int_clamped("NAV_STATICMAP_POLYLINE_MAX_CHARS", 3000, 600, 3600);
    g_nav_fetch_defer_ms = env_int_clamped("NAV_FETCH_DEFER_MS", 450, 0, 3000);
    g_nav_staticmap_enabled = env_bool("NAV_STATICMAP_ENABLE", true);
    g_nav_staticmap_paths_enabled = env_bool("NAV_STATICMAP_PATHS_ENABLE", true);
    g_gps_stale_sec = env_int_clamped("GPS_STALE_SEC", 8, 2, 300);
    g_netloc_refresh_sec = env_int_clamped("NETLOC_REFRESH_SEC", 15, 5, 300);
    printf("  AMap/GPS timing: refresh=%ds move_threshold=%.5fdeg preload=%dpx path_chars=%d fetch_defer=%dms staticmap=%s static_paths=%s gps_stale=%ds netloc_refresh=%ds\n",
           g_amap_refresh_sec, g_amap_move_threshold, g_nav_preload_px,
           g_nav_staticmap_polyline_max_chars, g_nav_fetch_defer_ms,
           g_nav_staticmap_enabled ? "on" : "off",
           g_nav_staticmap_paths_enabled ? "on" : "off",
           g_gps_stale_sec, g_netloc_refresh_sec);
}

static void configure_trip_from_env(void) {
    g_trip_enabled = env_bool("TRIP_ENABLE", true);
    g_trip_min_distance_m = env_double_clamped("TRIP_MIN_DISTANCE_M", 3.0,
                                               0.5, 100.0);
    g_trip_log_interval_sec = env_int_clamped("TRIP_LOG_INTERVAL_SEC", 5, 1, 120);
    const char *log_file = getenv("TRIP_LOG_FILE");
    g_trip_log_file = (log_file && log_file[0]) ? log_file : "";
    printf("  Trip: %s min_distance=%.1fm log_interval=%ds log=%s\n",
           g_trip_enabled ? "enabled" : "disabled",
           g_trip_min_distance_m,
           g_trip_log_interval_sec,
           g_trip_log_file.empty() ? "-" : g_trip_log_file.c_str());
}

static void configure_ir_temp_from_env(void) {
    g_ir_temp_addr = env_int_auto_clamped("IR_TEMP_ADDR", IR_TEMP_DEFAULT_ADDR, 0x03, 0x77);
    g_ir_temp_alarm_c = env_double_clamped("IR_TEMP_ALARM_C", 55.0, 30.0, 120.0);
    g_ir_temp_lock_poll_ms = env_int_clamped("IR_TEMP_LOCK_POLL_MS", 500, 100, 5000);
    g_ir_temp_normal_poll_ms = env_int_clamped("IR_TEMP_NORMAL_POLL_MS", 2000, 500, 10000);
    printf("  IR temp: addr=0x%02X alarm=%.1fC lock_poll=%dms normal_poll=%dms\n",
           g_ir_temp_addr, g_ir_temp_alarm_c,
           g_ir_temp_lock_poll_ms, g_ir_temp_normal_poll_ms);
}

static void configure_lower_uart_from_env(void) {
    g_lower_uart_enabled = env_bool("LOWER_UART_ENABLE", true);
    g_lower_uart_baud = env_int_clamped("LOWER_UART_BAUD", 115200, 1200, 921600);
    g_lower_uart_stale_sec = env_int_clamped("LOWER_UART_STALE_SEC", 2, 1, 30);
    g_lower_uart_max_primary_m =
        env_double_clamped("LOWER_UART_MAX_PRIMARY_M", 3.0, 0.2, 20.0);
    g_lower_stop_distance_m =
        env_double_clamped("LOWER_STOP_DISTANCE_M", 1.0, 0.1, 5.0);
    const char *dev = getenv("LOWER_UART_DEV");
    printf("  Lower UART: %s dev=%s baud=%d primary<=%.1fm stop<=%.1fm stale=%ds\n",
           g_lower_uart_enabled ? "enabled" : "disabled",
           (dev && dev[0]) ? dev : "auto",
           g_lower_uart_baud,
           g_lower_uart_max_primary_m,
           g_lower_stop_distance_m,
           g_lower_uart_stale_sec);
}

static void configure_alert_from_env(void) {
    g_alert_enabled = env_bool("ALERT_ENABLE", true);
    g_alert_min_risk = env_int_clamped("ALERT_MIN_RISK", 2, 1, 2);
    g_alert_cooldown_ms = env_int_clamped("ALERT_COOLDOWN_MS", 3000, 500, 30000);
    g_alert_beep_ms = env_int_clamped("ALERT_BEEP_MS", 120, 20, 1000);
    g_alert_poll_ms = env_int_clamped("ALERT_POLL_MS", 100, 50, 1000);
    g_alert_terminal_bell = env_bool("ALERT_TERMINAL_BELL", true);
    const char *gpio_path = getenv("ALERT_GPIO_VALUE_PATH");
    g_alert_gpio_value_path = (gpio_path && gpio_path[0]) ? gpio_path : "";
    printf("  Alert: %s min_risk=%d cooldown=%dms beep=%dms gpio=%s\n",
           g_alert_enabled ? "enabled" : "disabled",
           g_alert_min_risk,
           g_alert_cooldown_ms,
           g_alert_beep_ms,
           g_alert_gpio_value_path.empty() ? "-" : g_alert_gpio_value_path.c_str());
}

static void configure_imu_safety_from_env(void) {
    g_imu_safety_enabled = env_bool("IMU_SAFETY_ENABLE", true);
    g_imu_confirm_frames = env_int_clamped("IMU_CONFIRM_FRAMES", 5, 1, 30);
    g_imu_confirm_ms = env_int_clamped("IMU_CONFIRM_MS", 350, 50, 5000);
    g_imu_filter_alpha =
        env_double_clamped("IMU_FILTER_ALPHA", 0.22, 0.05, 1.0);
    g_imu_spike_accel_delta_g =
        env_double_clamped("IMU_SPIKE_ACCEL_DELTA_G", 2.2, 0.5, 8.0);
    g_imu_spike_angle_delta_deg =
        env_double_clamped("IMU_SPIKE_ANGLE_DELTA_DEG", 40.0, 10.0, 180.0);
    g_imu_slope_pitch_deg =
        env_double_clamped("IMU_SLOPE_PITCH_DEG", 28.0, 5.0, 60.0);
    g_imu_slope_roll_deg =
        env_double_clamped("IMU_SLOPE_ROLL_DEG", 18.0, 5.0, 45.0);
    g_imu_tilt_warning_deg =
        env_double_clamped("IMU_TILT_WARNING_DEG", 42.0, 20.0, 80.0);
    g_imu_rollover_deg =
        env_double_clamped("IMU_ROLLOVER_DEG", 62.0, 35.0, 120.0);
    g_imu_impact_total_g =
        env_double_clamped("IMU_IMPACT_TOTAL_G", 3.2, 1.5, 10.0);
    g_imu_impact_delta_g =
        env_double_clamped("IMU_IMPACT_DELTA_G", 1.6, 0.5, 8.0);
    g_imu_hard_brake_g =
        env_double_clamped("IMU_HARD_BRAKE_G", 0.95, 0.3, 3.0);
    g_imu_sharp_turn_yaw_dps =
        env_double_clamped("IMU_SHARP_TURN_YAW_DPS", 150.0, 30.0, 500.0);
    printf("  IMU safety: %s filter=%.2f confirm=%d/%dms slope_pitch<=%.1f slope_roll<=%.1f tilt=%.1f rollover=%.1f\n",
           g_imu_safety_enabled ? "enabled" : "disabled",
           g_imu_filter_alpha,
           g_imu_confirm_frames,
           g_imu_confirm_ms,
           g_imu_slope_pitch_deg,
           g_imu_slope_roll_deg,
           g_imu_tilt_warning_deg,
           g_imu_rollover_deg);
}

static void configure_sos_from_env(void) {
    g_sos_enabled = env_bool("SOS_ENABLE", true);
    g_sos_countdown_sec = env_int_clamped("SOS_COUNTDOWN_SEC", 10, 3, 120);
    g_sos_poll_ms = env_int_clamped("SOS_POLL_MS", 200, 100, 2000);
    const char *url = getenv("SOS_WEBHOOK_URL");
    g_sos_webhook_url = (url && url[0]) ? url : "";
    g_sos_upload_enabled = env_bool("SOS_UPLOAD_ENABLE", !g_sos_webhook_url.empty());
    g_sos_upload_timeout_sec = env_int_clamped("SOS_UPLOAD_TIMEOUT_SEC", 5, 2, 30);
    g_sos_upload_max_retries = env_int_clamped("SOS_UPLOAD_MAX_RETRIES", 3, 0, 20);
    g_sos_upload_retry_sec = env_int_clamped("SOS_UPLOAD_RETRY_SEC", 5, 1, 300);
    printf("  SOS: %s countdown=%ds poll=%dms upload=%s retries=%d retry=%ds\n",
           g_sos_enabled ? "enabled" : "disabled",
           g_sos_countdown_sec,
           g_sos_poll_ms,
           (g_sos_upload_enabled && !g_sos_webhook_url.empty()) ? "enabled" : "disabled",
           g_sos_upload_max_retries,
           g_sos_upload_retry_sec);
}

static VisionPolicy get_vision_policy(int mode, bool video_clients) {
    bool drive_safe_auto = auto_drive_safe_active(mode);
    switch (mode) {
        case MODE_REVERSE:
            return {true, true, video_clients,
                    power_scaled_interval(g_vision_reverse_yolo_interval),
                    power_scaled_interval(g_vision_reverse_jpeg_interval), 0};
        case MODE_DRIVE:
            return {true, true, video_clients,
                    auto_scaled_interval(g_vision_drive_yolo_interval,
                                         drive_safe_auto,
                                         g_auto_drive_safe_yolo_multiplier),
                    auto_scaled_interval(g_vision_drive_jpeg_interval,
                                         drive_safe_auto,
                                         g_auto_drive_safe_jpeg_multiplier), 0};
        case MODE_LOCK:
            return {false, false, false, 0, 0, g_ui_lock_sleep_us};
        case MODE_PARK:
        default:
            return {true, false, video_clients, 0,
                    power_scaled_interval(g_vision_park_jpeg_interval),
                    g_ui_park_sleep_us};
    }
}

static GPS_Data g_gps = {0};
static time_t g_gps_last_update_ts = 0;
static IMU_Data g_imu = {0};
struct IRTempData {
    float object_c = 0.0f;
    float ambient_c = 0.0f;
    int valid = 0;
    int alarm = 0;
    time_t ts = 0;
};
static IRTempData g_ir_temp = {};
struct LowerUartData {
    float distance_m = 0.0f;
    float temp_c = 0.0f;
    float humidity_pct = 0.0f;
    bool distance_valid = false;
    bool temp_valid = false;
    bool humidity_valid = false;
    time_t ts = 0;
    unsigned int lines = 0;
    char dev[64] = {0};
    char last_line[128] = {0};
};
static LowerUartData g_lower_uart = {};
struct NetLoc { double lat, lon; int valid; };
static NetLoc g_netloc = {0};

struct LocationSnapshot {
    double lat = 0.0;
    double lon = 0.0;
    bool valid = false;
    bool gps_valid = false;
    bool gps_fresh = false;
    bool netloc_valid = false;
    int gps_age_sec = -1;
    const char *source = "NONE";
};

struct TripState {
    bool active = false;
    int points = 0;
    double start_lat = 0.0;
    double start_lon = 0.0;
    double last_lat = 0.0;
    double last_lon = 0.0;
    double total_distance_m = 0.0;
    double max_speed_kmh = 0.0;
    time_t start_ts = 0;
    time_t last_ts = 0;
    time_t last_log_ts = 0;
};
static std::mutex g_trip_mutex;
static TripState g_trip_state;

static int g_scr_w = 800, g_scr_h = 480;
static std::mutex g_sensor_mutex;
static WSServer g_ws;

static bool gps_is_fresh_locked(time_t now = time(NULL)) {
    if (!g_gps.valid || g_gps_last_update_ts <= 0)
        return false;
    return (now - g_gps_last_update_ts) <= g_gps_stale_sec;
}

static LocationSnapshot current_location_locked(time_t now = time(NULL)) {
    LocationSnapshot loc;
    loc.gps_valid = (g_gps.valid != 0);
    loc.gps_fresh = gps_is_fresh_locked(now);
    loc.netloc_valid = (g_netloc.valid != 0);
    if (g_gps_last_update_ts > 0)
        loc.gps_age_sec = (int)std::max((time_t)0, now - g_gps_last_update_ts);

    if (loc.gps_fresh) {
        loc.lat = g_gps.latitude;
        loc.lon = g_gps.longitude;
        loc.valid = true;
        loc.source = "GPS";
    } else if (loc.netloc_valid) {
        loc.lat = g_netloc.lat;
        loc.lon = g_netloc.lon;
        loc.valid = true;
        loc.source = "NET";
    }
    return loc;
}

// ============================================================================
// IMU safety event detection
// ============================================================================
struct SafetyEvent {
    bool active = false;
    bool acknowledged = false;
    bool snapshot_pending = false;
    bool snapshot_saved = false;
    bool sos_pending = false;
    bool sos_sent = false;
    bool sos_cancelled = false;
    bool sos_upload_pending = false;
    bool sos_upload_done = false;
    bool sos_upload_failed = false;
    time_t ts = 0;
    time_t last_trigger_ts = 0;
    time_t sos_deadline_ts = 0;
    time_t sos_sent_ts = 0;
    time_t sos_upload_ts = 0;
    time_t sos_upload_next_retry_ts = 0;
    int severity = 0;
    int sos_upload_attempts = 0;
    char type[32] = {0};
    char message[160] = {0};
    char sos_upload_status[96] = {0};
    char image_path[PATH_MAX] = {0};
    char meta_path[PATH_MAX] = {0};
    double lat = 0.0;
    double lon = 0.0;
    bool gps_valid = false;
    float speed = 0.0f;
    IMU_Data imu = {0};
};

struct SafetyEventSummary {
    time_t ts = 0;
    int severity = 0;
    bool gps_valid = false;
    bool snapshot_saved = false;
    bool sos_sent = false;
    bool sos_cancelled = false;
    bool sos_upload_done = false;
    bool sos_upload_failed = false;
    double lat = 0.0;
    double lon = 0.0;
    char type[32] = {0};
    char message[160] = {0};
    char snapshot[PATH_MAX] = {0};
    char sos_upload_status[96] = {0};
};

static std::string json_escape(const char *s);

static std::mutex g_safety_mutex;
static SafetyEvent g_safety_event;
static std::vector<SafetyEventSummary> g_safety_history;
static const size_t SAFETY_HISTORY_MAX = 5;

static const char *safety_event_dir(void) {
    const char *env = getenv("SAFETY_EVENT_DIR");
    return (env && env[0]) ? env : "events";
}

static void ensure_safety_event_dir(void) {
    const char *dir = safety_event_dir();
    if (mkdir(dir, 0755) < 0 && errno != EEXIST)
        fprintf(stderr, "Safety event: cannot create %s: %s\n", dir, strerror(errno));
}

static float hypot3f(float x, float y, float z) {
    return sqrtf(x * x + y * y + z * z);
}

static void format_event_paths(const char *type, time_t ts,
                               char *meta_path, size_t meta_len,
                               char *image_path, size_t image_len) {
    struct tm tmv;
    localtime_r(&ts, &tmv);
    char stamp[32];
    strftime(stamp, sizeof(stamp), "%Y%m%d_%H%M%S", &tmv);
    snprintf(meta_path, meta_len, "%s/event_%s_%s.txt", safety_event_dir(), stamp, type);
    snprintf(image_path, image_len, "%s/event_%s_%s.jpg", safety_event_dir(), stamp, type);
}

static void write_safety_event_meta(const SafetyEvent &ev, const char *snapshot_note) {
    FILE *fp = fopen(ev.meta_path, "w");
    if (!fp) {
        fprintf(stderr, "Safety event: cannot write %s: %s\n", ev.meta_path, strerror(errno));
        return;
    }

    char time_buf[64] = {0};
    struct tm tmv;
    localtime_r(&ev.ts, &tmv);
    strftime(time_buf, sizeof(time_buf), "%Y-%m-%d %H:%M:%S", &tmv);

    fprintf(fp, "type=%s\n", ev.type);
    fprintf(fp, "message=%s\n", ev.message);
    fprintf(fp, "severity=%d\n", ev.severity);
    fprintf(fp, "time=%s\n", time_buf);
    fprintf(fp, "timestamp=%ld\n", (long)ev.ts);
    fprintf(fp, "gps_valid=%d\n", ev.gps_valid ? 1 : 0);
    fprintf(fp, "lat=%.6f\n", ev.lat);
    fprintf(fp, "lon=%.6f\n", ev.lon);
    fprintf(fp, "speed_kmh=%.1f\n", ev.speed);
    fprintf(fp, "roll=%.2f\n", ev.imu.roll);
    fprintf(fp, "pitch=%.2f\n", ev.imu.pitch);
    fprintf(fp, "accel_g=%.3f,%.3f,%.3f\n", ev.imu.accel_x, ev.imu.accel_y, ev.imu.accel_z);
    fprintf(fp, "gyro_dps=%.1f,%.1f,%.1f\n", ev.imu.gyro_x, ev.imu.gyro_y, ev.imu.gyro_z);
    fprintf(fp, "snapshot=%s\n", snapshot_note ? snapshot_note : ev.image_path);
    fprintf(fp, "sos_pending=%d\n", ev.sos_pending ? 1 : 0);
    fprintf(fp, "sos_sent=%d\n", ev.sos_sent ? 1 : 0);
    fprintf(fp, "sos_cancelled=%d\n", ev.sos_cancelled ? 1 : 0);
    fprintf(fp, "sos_deadline_ts=%ld\n", (long)ev.sos_deadline_ts);
    fprintf(fp, "sos_sent_ts=%ld\n", (long)ev.sos_sent_ts);
    fprintf(fp, "sos_upload_pending=%d\n", ev.sos_upload_pending ? 1 : 0);
    fprintf(fp, "sos_upload_done=%d\n", ev.sos_upload_done ? 1 : 0);
    fprintf(fp, "sos_upload_failed=%d\n", ev.sos_upload_failed ? 1 : 0);
    fprintf(fp, "sos_upload_attempts=%d\n", ev.sos_upload_attempts);
    fprintf(fp, "sos_upload_ts=%ld\n", (long)ev.sos_upload_ts);
    fprintf(fp, "sos_upload_next_retry_ts=%ld\n", (long)ev.sos_upload_next_retry_ts);
    fprintf(fp, "sos_upload_status=%s\n", ev.sos_upload_status);
    fclose(fp);
}

static void upsert_safety_history_locked(const SafetyEvent &ev) {
    SafetyEventSummary item;
    item.ts = ev.ts;
    item.severity = ev.severity;
    item.gps_valid = ev.gps_valid;
    item.snapshot_saved = ev.snapshot_saved;
    item.sos_sent = ev.sos_sent;
    item.sos_cancelled = ev.sos_cancelled;
    item.sos_upload_done = ev.sos_upload_done;
    item.sos_upload_failed = ev.sos_upload_failed;
    item.lat = ev.lat;
    item.lon = ev.lon;
    snprintf(item.type, sizeof(item.type), "%s", ev.type);
    snprintf(item.message, sizeof(item.message), "%s", ev.message);
    snprintf(item.snapshot, sizeof(item.snapshot), "%s",
             ev.snapshot_saved ? ev.image_path : "");
    snprintf(item.sos_upload_status, sizeof(item.sos_upload_status), "%s",
             ev.sos_upload_status);

    for (auto it = g_safety_history.begin(); it != g_safety_history.end(); ++it) {
        if (it->ts == ev.ts) {
            *it = item;
            if (it != g_safety_history.begin()) {
                SafetyEventSummary moved = *it;
                g_safety_history.erase(it);
                g_safety_history.insert(g_safety_history.begin(), moved);
            }
            return;
        }
    }

    g_safety_history.insert(g_safety_history.begin(), item);
    if (g_safety_history.size() > SAFETY_HISTORY_MAX)
        g_safety_history.resize(SAFETY_HISTORY_MAX);
}

static std::string build_safety_history_json(const std::vector<SafetyEventSummary> &history) {
    std::string out = "[";
    for (size_t i = 0; i < history.size(); ++i) {
        const SafetyEventSummary &ev = history[i];
        if (i > 0)
            out += ",";
        out += "{";
        out += "\"type\":\"" + json_escape(ev.type) + "\",";
        out += "\"message\":\"" + json_escape(ev.message) + "\",";
        out += "\"severity\":" + std::to_string(ev.severity) + ",";
        out += "\"ts\":" + std::to_string((long)ev.ts) + ",";
        out += "\"gps_valid\":" + std::string(ev.gps_valid ? "true" : "false") + ",";
        out += "\"lat\":" + std::to_string(ev.lat) + ",";
        out += "\"lon\":" + std::to_string(ev.lon) + ",";
        out += "\"snapshot_saved\":" + std::string(ev.snapshot_saved ? "true" : "false") + ",";
        out += "\"snapshot\":\"" + json_escape(ev.snapshot) + "\",";
        out += "\"sos_sent\":" + std::string(ev.sos_sent ? "true" : "false") + ",";
        out += "\"sos_cancelled\":" + std::string(ev.sos_cancelled ? "true" : "false") + ",";
        out += "\"sos_upload_done\":" + std::string(ev.sos_upload_done ? "true" : "false") + ",";
        out += "\"sos_upload_failed\":" + std::string(ev.sos_upload_failed ? "true" : "false") + ",";
        out += "\"sos_upload_status\":\"" + json_escape(ev.sos_upload_status) + "\"";
        out += "}";
    }
    out += "]";
    return out;
}

static bool should_start_sos_for_event(const SafetyEvent &ev) {
    if (!g_sos_enabled)
        return false;
    return ev.severity >= 4;
}

static int safety_sos_remaining_sec(const SafetyEvent &ev) {
    if (!ev.sos_pending || ev.sos_sent || ev.sos_cancelled || ev.sos_deadline_ts <= 0)
        return 0;
    time_t now = time(NULL);
    if (ev.sos_deadline_ts <= now)
        return 0;
    return (int)(ev.sos_deadline_ts - now);
}

static void send_sos_now(const char *reason) {
    std::lock_guard<std::mutex> lock(g_safety_mutex);
    if (!g_safety_event.active || g_safety_event.sos_cancelled)
        return;

    g_safety_event.sos_pending = false;
    g_safety_event.sos_sent = true;
    g_safety_event.sos_sent_ts = time(NULL);
    g_safety_event.sos_upload_pending =
        g_sos_upload_enabled && !g_sos_webhook_url.empty();
    g_safety_event.sos_upload_done = false;
    g_safety_event.sos_upload_failed = false;
    g_safety_event.sos_upload_attempts = 0;
    g_safety_event.sos_upload_next_retry_ts = 0;
    snprintf(g_safety_event.sos_upload_status,
             sizeof(g_safety_event.sos_upload_status),
             "%s", g_safety_event.sos_upload_pending ? "queued" : "disabled");
    g_safety_event.acknowledged = false;
    write_safety_event_meta(g_safety_event, g_safety_event.snapshot_saved ?
                            g_safety_event.image_path : "pending");
    upsert_safety_history_locked(g_safety_event);
    printf("\n[SOS] sent (%s): type=%s lat=%.6f lon=%.6f snapshot=%s\n",
           reason ? reason : "manual",
           g_safety_event.type,
           g_safety_event.lat,
           g_safety_event.lon,
           g_safety_event.snapshot_saved ? g_safety_event.image_path : "pending");
}

static void cancel_sos_and_acknowledge(void) {
    std::lock_guard<std::mutex> lock(g_safety_mutex);
    if (!g_safety_event.active)
        return;
    g_safety_event.sos_pending = false;
    g_safety_event.sos_cancelled = true;
    g_safety_event.acknowledged = true;
    write_safety_event_meta(g_safety_event, g_safety_event.snapshot_saved ?
                            g_safety_event.image_path : "cancelled");
    upsert_safety_history_locked(g_safety_event);
    printf("\n[SOS] cancelled: type=%s\n", g_safety_event.type);
}

static void trigger_safety_event(const char *type, const char *message,
                                 int severity, const IMU_Data &imu) {
    time_t now = time(NULL);
    GPS_Data gps = {0};
    LocationSnapshot loc;
    {
        std::lock_guard<std::mutex> lock(g_sensor_mutex);
        gps = g_gps;
        loc = current_location_locked(now);
    }

    std::lock_guard<std::mutex> lock(g_safety_mutex);
    if (g_safety_event.active && now - g_safety_event.last_trigger_ts < 8 &&
        severity <= g_safety_event.severity) {
        return;
    }

    ensure_safety_event_dir();
    SafetyEvent ev;
    ev.active = true;
    ev.acknowledged = false;
    ev.snapshot_pending = true;
    ev.snapshot_saved = false;
    ev.ts = now;
    ev.last_trigger_ts = now;
    ev.severity = severity;
    snprintf(ev.type, sizeof(ev.type), "%s", type);
    snprintf(ev.message, sizeof(ev.message), "%s", message);
    ev.gps_valid = loc.gps_fresh;
    ev.lat = loc.valid ? loc.lat : 0.0;
    ev.lon = loc.valid ? loc.lon : 0.0;
    ev.speed = gps.speed;
    ev.imu = imu;
    format_event_paths(ev.type, ev.ts, ev.meta_path, sizeof(ev.meta_path),
                       ev.image_path, sizeof(ev.image_path));
    if (should_start_sos_for_event(ev)) {
        ev.sos_pending = true;
        ev.sos_deadline_ts = now + g_sos_countdown_sec;
    }
    write_safety_event_meta(ev, "pending");
    g_safety_event = ev;
    upsert_safety_history_locked(g_safety_event);

    printf("\n[SAFETY] %s: %s -> %s%s\n",
           ev.type, ev.message, ev.meta_path,
           ev.sos_pending ? " (SOS countdown)" : "");
}

static void evaluate_imu_safety_event(const IMU_Data &imu) {
    static bool have_prev = false;
    static IMU_Data prev = {0};
    static IMU_Data filtered = {0};
    static const char *pending_type = NULL;
    static char pending_message[160] = {0};
    static int pending_severity = 0;
    static int pending_frames = 0;
    static int64_t pending_first_ms = 0;
    static struct timespec prev_ts = {0, 0};

    if (!g_imu_safety_enabled || !imu.valid) return;

    struct timespec now_ts;
    clock_gettime(CLOCK_MONOTONIC, &now_ts);
    int64_t now_ms = (int64_t)now_ts.tv_sec * 1000 + now_ts.tv_nsec / 1000000;

    if (!have_prev) {
        prev = imu;
        filtered = imu;
        prev_ts = now_ts;
        have_prev = true;
        return;
    }

    float dt = (float)(now_ts.tv_sec - prev_ts.tv_sec) +
               (float)(now_ts.tv_nsec - prev_ts.tv_nsec) / 1000000000.0f;
    if (dt < 0.01f || dt > 1.0f) dt = 0.05f;

    float raw_accel_delta = hypot3f(imu.accel_x - prev.accel_x,
                                    imu.accel_y - prev.accel_y,
                                    imu.accel_z - prev.accel_z);
    float raw_angle_delta = std::max(fabsf(imu.roll - prev.roll),
                                     fabsf(imu.pitch - prev.pitch));
    float raw_total_accel = hypot3f(imu.accel_x, imu.accel_y, imu.accel_z);
    bool single_frame_spike =
        raw_accel_delta > (float)g_imu_spike_accel_delta_g ||
        raw_angle_delta > (float)g_imu_spike_angle_delta_deg ||
        raw_total_accel > 8.0f;
    if (single_frame_spike) {
        printf("\n[IMU] ignored one-frame spike: raw_delta=%.2fg angle_delta=%.1f total=%.2fg\n",
               raw_accel_delta, raw_angle_delta, raw_total_accel);
        prev = imu;
        prev_ts = now_ts;
        return;
    }

    float alpha = (float)g_imu_filter_alpha;
    filtered.accel_x = filtered.accel_x * (1.0f - alpha) + imu.accel_x * alpha;
    filtered.accel_y = filtered.accel_y * (1.0f - alpha) + imu.accel_y * alpha;
    filtered.accel_z = filtered.accel_z * (1.0f - alpha) + imu.accel_z * alpha;
    filtered.gyro_x = filtered.gyro_x * (1.0f - alpha) + imu.gyro_x * alpha;
    filtered.gyro_y = filtered.gyro_y * (1.0f - alpha) + imu.gyro_y * alpha;
    filtered.gyro_z = filtered.gyro_z * (1.0f - alpha) + imu.gyro_z * alpha;
    filtered.roll = filtered.roll * (1.0f - alpha) + imu.roll * alpha;
    filtered.pitch = filtered.pitch * (1.0f - alpha) + imu.pitch * alpha;
    filtered.yaw = imu.yaw;
    filtered.temperature = imu.temperature;
    filtered.valid = imu.valid;

    float total_accel = hypot3f(filtered.accel_x, filtered.accel_y, filtered.accel_z);
    float horizontal_accel = sqrtf(filtered.accel_x * filtered.accel_x +
                                   filtered.accel_y * filtered.accel_y);
    float accel_delta = hypot3f(imu.accel_x - prev.accel_x,
                                imu.accel_y - prev.accel_y,
                                imu.accel_z - prev.accel_z);
    float accel_jerk = accel_delta / dt;
    float yaw_rate = fabsf(filtered.gyro_z);
    float roll_abs = fabsf(filtered.roll);
    float pitch_abs = fabsf(filtered.pitch);
    bool calm_motion =
        total_accel > 0.75f && total_accel < 1.35f &&
        horizontal_accel < 0.55f &&
        yaw_rate < 45.0f &&
        fabsf(filtered.gyro_x) < 45.0f &&
        fabsf(filtered.gyro_y) < 45.0f;
    bool simple_slope =
        calm_motion &&
        pitch_abs <= (float)g_imu_slope_pitch_deg &&
        roll_abs <= (float)g_imu_slope_roll_deg;

    const char *type = NULL;
    const char *message = NULL;
    int severity = 0;
    char detail[160];

    if (simple_slope) {
        type = NULL;
    } else if (total_accel > (float)g_imu_impact_total_g ||
               (accel_delta > (float)g_imu_impact_delta_g && accel_jerk > 16.0f)) {
        type = "COLLISION";
        snprintf(detail, sizeof(detail), "Suspected accident: impact %.2fg, delta %.2fg, jerk %.1fg/s",
                 total_accel, accel_delta, accel_jerk);
        message = detail;
        severity = 4;
    } else if ((roll_abs > (float)g_imu_rollover_deg ||
                pitch_abs > (float)g_imu_rollover_deg) && !calm_motion) {
        type = "ROLLOVER";
        snprintf(detail, sizeof(detail), "Rollover risk: roll %.1f deg, pitch %.1f deg",
                 filtered.roll, filtered.pitch);
        message = detail;
        severity = 4;
    } else if ((roll_abs > (float)g_imu_tilt_warning_deg ||
                pitch_abs > (float)g_imu_tilt_warning_deg) && !calm_motion) {
        type = "TILT";
        snprintf(detail, sizeof(detail), "Vehicle tilt warning: roll %.1f deg, pitch %.1f deg",
                 filtered.roll, filtered.pitch);
        message = detail;
        severity = 3;
    } else if (yaw_rate > (float)g_imu_sharp_turn_yaw_dps ||
               (horizontal_accel > 0.75f && yaw_rate > 90.0f)) {
        type = "SHARP_TURN";
        snprintf(detail, sizeof(detail), "Sharp turn: yaw %.1f deg/s, lateral %.2fg",
                 filtered.gyro_z, horizontal_accel);
        message = detail;
        severity = 2;
    } else if (horizontal_accel > (float)g_imu_hard_brake_g ||
               (accel_delta > 1.10f && accel_jerk > 14.0f)) {
        type = "HARD_BRAKE";
        snprintf(detail, sizeof(detail), "Hard brake or acceleration shock: %.2fg, delta %.2fg",
                 horizontal_accel, accel_delta);
        message = detail;
        severity = 2;
    }

    if (!type) {
        pending_type = NULL;
        pending_message[0] = '\0';
        pending_severity = 0;
        pending_frames = 0;
        pending_first_ms = 0;
    } else {
        bool same_type = pending_type && strcmp(pending_type, type) == 0;
        if (!same_type) {
            pending_type = type;
            snprintf(pending_message, sizeof(pending_message), "%s", message ? message : "");
            pending_severity = severity;
            pending_frames = 1;
            pending_first_ms = now_ms;
        } else {
            pending_frames++;
            snprintf(pending_message, sizeof(pending_message), "%s", message ? message : "");
            pending_severity = std::max(pending_severity, severity);
        }

        if (pending_frames >= g_imu_confirm_frames &&
            now_ms - pending_first_ms >= g_imu_confirm_ms) {
            trigger_safety_event(pending_type, pending_message, pending_severity, filtered);
            pending_frames = 0;
            pending_first_ms = now_ms;
        }
    }

    prev = imu;
    prev_ts = now_ts;
}

static bool safety_alarm_active(void) {
    std::lock_guard<std::mutex> lock(g_safety_mutex);
    return g_safety_event.active && !g_safety_event.acknowledged;
}

static bool safety_snapshot_pending(void) {
    std::lock_guard<std::mutex> lock(g_safety_mutex);
    return g_safety_event.active && g_safety_event.snapshot_pending;
}

static void acknowledge_safety_alarm(void) {
    std::lock_guard<std::mutex> lock(g_safety_mutex);
    if (g_safety_event.active) {
        if (g_safety_event.sos_pending) {
            g_safety_event.sos_pending = false;
            g_safety_event.sos_cancelled = true;
            write_safety_event_meta(g_safety_event, g_safety_event.snapshot_saved ?
                                    g_safety_event.image_path : "cancelled");
        }
        g_safety_event.acknowledged = true;
        upsert_safety_history_locked(g_safety_event);
    }
}

// ============================================================================
// DRM 部分
// ============================================================================
struct drm_buf {
    uint32_t fb_id, handle;
    size_t pitch, size;
    uint8_t *map;
};

struct drm_dev {
    int fd;
    drmModeModeInfo mode;
    uint32_t conn_id, crtc_id;
    int w, h;
    struct drm_buf bufs[2];
    int front;
    drmModeCrtcPtr saved_crtc;
};

static const char *conn_type_name(int type) {
    switch (type) {
        case DRM_MODE_CONNECTOR_Unknown:     return "Unknown";
        case DRM_MODE_CONNECTOR_VGA:         return "VGA";
        case DRM_MODE_CONNECTOR_DVII:        return "DVI-I";
        case DRM_MODE_CONNECTOR_DVID:        return "DVI-D";
        case DRM_MODE_CONNECTOR_DVIA:        return "DVI-A";
        case DRM_MODE_CONNECTOR_Composite:   return "Composite";
        case DRM_MODE_CONNECTOR_SVIDEO:      return "SVIDEO";
        case DRM_MODE_CONNECTOR_LVDS:        return "LVDS";
        case DRM_MODE_CONNECTOR_Component:   return "Component";
        case DRM_MODE_CONNECTOR_9PinDIN:     return "9PinDIN";
        case DRM_MODE_CONNECTOR_DisplayPort: return "DP";
        case DRM_MODE_CONNECTOR_HDMIA:       return "HDMI-A";
        case DRM_MODE_CONNECTOR_HDMIB:       return "HDMI-B";
        case DRM_MODE_CONNECTOR_TV:          return "TV";
        case DRM_MODE_CONNECTOR_eDP:         return "eDP";
        case DRM_MODE_CONNECTOR_VIRTUAL:     return "Virtual";
        case DRM_MODE_CONNECTOR_DSI:         return "DSI";
        case DRM_MODE_CONNECTOR_DPI:         return "DPI";
        default:                             return "Other";
    }
}

static int drm_find_connector(struct drm_dev *drm) {
    drmModeResPtr res = drmModeGetResources(drm->fd);
    if (!res) { perror("drmModeGetResources"); return -1; }
    for (int i = 0; i < res->count_connectors; i++) {
        drmModeConnectorPtr conn = drmModeGetConnector(drm->fd, res->connectors[i]);
        if (!conn) continue;
        printf("  Connector %d: type=%s connected=%s modes=%d\n",
               conn->connector_id, conn_type_name(conn->connector_type),
               conn->connection == DRM_MODE_CONNECTED ? "yes" : "no",
               conn->count_modes);
        if (conn->connection == DRM_MODE_CONNECTED && conn->count_modes > 0) {
            drm->conn_id = conn->connector_id;
            drm->mode = conn->modes[0];
            drm->w = conn->modes[0].hdisplay;
            drm->h = conn->modes[0].vdisplay;
            if (conn->encoder_id) {
                drmModeEncoderPtr enc = drmModeGetEncoder(drm->fd, conn->encoder_id);
                if (enc) { drm->crtc_id = enc->crtc_id; drmModeFreeEncoder(enc); }
            }
            if (!drm->crtc_id && res->count_crtcs == 1) drm->crtc_id = res->crtcs[0];
            if (!drm->crtc_id) drm->crtc_id = res->crtcs[0];
            drmModeFreeConnector(conn);
            drmModeFreeResources(res);
            printf("  -> Use: %dx%d @%dHz CRTC=%u\n",
                   drm->w, drm->h, drm->mode.vrefresh, drm->crtc_id);
            return 0;
        }
        drmModeFreeConnector(conn);
    }
    drmModeFreeResources(res);
    return -1;
}

static int drm_create_fb(struct drm_dev *drm, struct drm_buf *buf) {
    struct drm_mode_create_dumb create = {0};
    create.width = drm->w; create.height = drm->h; create.bpp = 32;
    if (drmIoctl(drm->fd, DRM_IOCTL_MODE_CREATE_DUMB, &create) < 0) return -1;
    buf->handle = create.handle;
    buf->pitch = create.pitch;
    buf->size = create.size;
    struct drm_mode_map_dumb map = {0};
    map.handle = buf->handle;
    if (drmIoctl(drm->fd, DRM_IOCTL_MODE_MAP_DUMB, &map) < 0) return -1;
    buf->map = (uint8_t*)mmap(NULL, buf->size, PROT_READ|PROT_WRITE,
                               MAP_SHARED, drm->fd, map.offset);
    if (buf->map == MAP_FAILED) return -1;
    if (drmModeAddFB(drm->fd, drm->w, drm->h, 24, 32,
                     buf->pitch, buf->handle, &buf->fb_id) < 0) return -1;
    return 0;
}

static int drm_init(struct drm_dev *drm) {
    memset(drm, 0, sizeof(*drm));
    const char *cards[] = {"/dev/dri/card0", "/dev/dri/card1", "/dev/dri/card2", NULL};
    for (int c = 0; cards[c]; c++) {
        drm->fd = open(cards[c], O_RDWR);
        if (drm->fd < 0) continue;
        printf("  DRM: %s\n", cards[c]);
        if (drm_find_connector(drm) == 0) goto found;
        close(drm->fd);
    }
    fprintf(stderr, "No connected display\n"); return -1;
found:
    drmSetMaster(drm->fd);
    drm->saved_crtc = drmModeGetCrtc(drm->fd, drm->crtc_id);
    if (drm_create_fb(drm, &drm->bufs[0]) < 0 ||
        drm_create_fb(drm, &drm->bufs[1]) < 0) return -1;
    drm->front = 0;
    return 0;
}

static void drm_cleanup(struct drm_dev *drm) {
    drmDropMaster(drm->fd);
    if (drm->saved_crtc)
        drmModeSetCrtc(drm->fd, drm->saved_crtc->crtc_id,
                       drm->saved_crtc->buffer_id, 0, 0, &drm->conn_id, 1,
                       &drm->saved_crtc->mode);
    drmModeFreeCrtc(drm->saved_crtc);
    for (int i = 0; i < 2; i++) {
        if (drm->bufs[i].map) munmap(drm->bufs[i].map, drm->bufs[i].size);
        if (drm->bufs[i].fb_id) drmModeRmFB(drm->fd, drm->bufs[i].fb_id);
        if (drm->bufs[i].handle) {
            struct drm_mode_destroy_dumb d = {0};
            d.handle = drm->bufs[i].handle;
            drmIoctl(drm->fd, DRM_IOCTL_MODE_DESTROY_DUMB, &d);
        }
    }
    close(drm->fd);
}

static void drm_flip(struct drm_dev *drm, struct drm_buf *buf) {
    drmModeSetCrtc(drm->fd, drm->crtc_id, buf->fb_id, 0, 0,
                   &drm->conn_id, 1, &drm->mode);
}

// ============================================================================
// V4L2 摄像头
// ============================================================================
struct v4l2_ctx {
    int fd;
    struct buffer { void *start; size_t length; } bufs[4];
    int nbufs;
    bool streaming;
    char dev_path[PATH_MAX];
};

static bool read_sysfs_value(const char *path, char *buf, size_t len) {
    FILE *fp = fopen(path, "r");
    if (!fp) return false;
    bool ok = fgets(buf, len, fp) != NULL;
    fclose(fp);
    if (!ok) return false;
    buf[strcspn(buf, "\r\n")] = '\0';
    return true;
}

static bool sysfs_path_has_usb_id(const char *path, const char *vendor, const char *product) {
    char current[PATH_MAX];
    snprintf(current, sizeof(current), "%s", path);

    while (current[0]) {
        char vendor_path[PATH_MAX + 16], product_path[PATH_MAX + 16];
        char found_vendor[32], found_product[32];
        snprintf(vendor_path, sizeof(vendor_path), "%s/idVendor", current);
        snprintf(product_path, sizeof(product_path), "%s/idProduct", current);

        if (read_sysfs_value(vendor_path, found_vendor, sizeof(found_vendor)) &&
            read_sysfs_value(product_path, found_product, sizeof(found_product)) &&
            strcasecmp(found_vendor, vendor) == 0 &&
            strcasecmp(found_product, product) == 0) {
            return true;
        }

        char *slash = strrchr(current, '/');
        if (!slash || slash == current) break;
        *slash = '\0';
    }

    return false;
}

static bool v4l2_is_capture_device(const char *dev_path) {
    int fd = open(dev_path, O_RDWR | O_NONBLOCK);
    if (fd < 0) return false;

    struct v4l2_capability cap = {0};
    bool ok = false;
    if (ioctl(fd, VIDIOC_QUERYCAP, &cap) == 0) {
        uint32_t caps = cap.capabilities;
        if (cap.capabilities & V4L2_CAP_DEVICE_CAPS) caps = cap.device_caps;
        ok = (caps & V4L2_CAP_VIDEO_CAPTURE) != 0;
    }

    close(fd);
    return ok;
}

static const char *select_camera_device(void) {
    static char selected[PATH_MAX];
    const char *env_dev = getenv("CAM_DEV");
    if (env_dev && env_dev[0]) {
        snprintf(selected, sizeof(selected), "%s", env_dev);
        return selected;
    }

    DIR *dir = opendir("/sys/class/video4linux");
    if (dir) {
        struct dirent *entry;
        while ((entry = readdir(dir)) != NULL) {
            if (strncmp(entry->d_name, "video", 5) != 0) continue;

            char link_path[PATH_MAX], real_path[PATH_MAX], dev_path[PATH_MAX];
            snprintf(link_path, sizeof(link_path), "/sys/class/video4linux/%s/device", entry->d_name);
            if (!realpath(link_path, real_path)) continue;
            if (!sysfs_path_has_usb_id(real_path, USB_CAM_VENDOR, USB_CAM_PRODUCT)) continue;

            snprintf(dev_path, sizeof(dev_path), "/dev/%s", entry->d_name);
            if (!v4l2_is_capture_device(dev_path)) continue;

            snprintf(selected, sizeof(selected), "%s", dev_path);
            closedir(dir);
            return selected;
        }
        closedir(dir);
    }

    snprintf(selected, sizeof(selected), "%s", CAM_DEV);
    return selected;
}

static int v4l2_init(struct v4l2_ctx *cam) {
    memset(cam, 0, sizeof(*cam));
    const char *cam_dev = select_camera_device();
    snprintf(cam->dev_path, sizeof(cam->dev_path), "%s", cam_dev);
    printf("Camera device: %s\n", cam->dev_path);

    cam->fd = open(cam->dev_path, O_RDWR);
    if (cam->fd < 0) {
        fprintf(stderr, "open %s: %s\n", cam->dev_path, strerror(errno));
        return -1;
    }
    struct v4l2_format fmt = {0};
    fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    fmt.fmt.pix.width = CAM_W; fmt.fmt.pix.height = CAM_H;
    fmt.fmt.pix.pixelformat = V4L2_PIX_FMT_YUYV;
    fmt.fmt.pix.field = V4L2_FIELD_NONE;
    if (ioctl(cam->fd, VIDIOC_S_FMT, &fmt) < 0) return -1;
    struct v4l2_requestbuffers req = {0};
    req.count = 4; req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    req.memory = V4L2_MEMORY_MMAP;
    if (ioctl(cam->fd, VIDIOC_REQBUFS, &req) < 0) return -1;
    cam->nbufs = req.count;
    for (int i = 0; i < cam->nbufs; i++) {
        struct v4l2_buffer buf = {0};
        buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        buf.memory = V4L2_MEMORY_MMAP;
        buf.index = i;
        if (ioctl(cam->fd, VIDIOC_QUERYBUF, &buf) < 0) { perror("QUERYBUF"); return -1; }
        cam->bufs[i].length = buf.length;
        cam->bufs[i].start = mmap(NULL, buf.length, PROT_READ|PROT_WRITE,
                                   MAP_SHARED, cam->fd, buf.m.offset);
        if (cam->bufs[i].start == MAP_FAILED) { perror("mmap"); return -1; }
        if (ioctl(cam->fd, VIDIOC_QBUF, &buf) < 0) { perror("QBUF"); return -1; }
    }
    int type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (ioctl(cam->fd, VIDIOC_STREAMON, &type) < 0) { perror("STREAMON"); return -1; }
    cam->streaming = true;
    return 0;
}

static int v4l2_set_streaming(struct v4l2_ctx *cam, bool enable) {
    if (cam->streaming == enable) return 0;

    int type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (!enable) {
        if (ioctl(cam->fd, VIDIOC_STREAMOFF, &type) < 0) {
            perror("VIDIOC_STREAMOFF");
            return -1;
        }
        cam->streaming = false;
        return 0;
    }

    for (int i = 0; i < cam->nbufs; i++) {
        struct v4l2_buffer buf = {0};
        buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        buf.memory = V4L2_MEMORY_MMAP;
        buf.index = i;
        if (ioctl(cam->fd, VIDIOC_QBUF, &buf) < 0 && errno != EBUSY) {
            perror("VIDIOC_QBUF");
            return -1;
        }
    }
    if (ioctl(cam->fd, VIDIOC_STREAMON, &type) < 0) {
        perror("VIDIOC_STREAMON");
        return -1;
    }
    cam->streaming = true;
    return 0;
}

static int v4l2_dequeue(struct v4l2_ctx *cam) {
    struct v4l2_buffer buf = {0};
    buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    buf.memory = V4L2_MEMORY_MMAP;
    if (ioctl(cam->fd, VIDIOC_DQBUF, &buf) < 0) return -1;
    return buf.index;
}

static void v4l2_enqueue(struct v4l2_ctx *cam, int idx) {
    struct v4l2_buffer buf = {0};
    buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    buf.memory = V4L2_MEMORY_MMAP;
    buf.index = idx;
    ioctl(cam->fd, VIDIOC_QBUF, &buf);
}

// ============================================================================
// YUYV -> RGB 转换
// ============================================================================
static void yuyv_to_rgb(const uint8_t *src, int sw, int sh,
                         uint8_t *dst, int dw, int dh, int pitch) {
    for (int dy = 0; dy < dh; dy++) {
        int sy = dy * sh / dh;
        if (sy >= sh) sy = sh - 1;
        sy = (sy / 2) * 2;
        uint32_t *row = (uint32_t *)(dst + dy * pitch);
        for (int dx = 0; dx < dw; dx++) {
            int sx = dx * sw / dw;
            if (sx >= sw) sx = sw - 1;
            int src_idx = sy * sw * 2 + (sx / 2) * 4;
            uint8_t y0 = src[src_idx], u  = src[src_idx + 1];
            uint8_t y1 = src[src_idx + 2], v  = src[src_idx + 3];
            uint8_t y = (sx & 1) ? y1 : y0;
            int r = y + 1.402f * (v - 128);
            int g = y - 0.344f * (u - 128) - 0.714f * (v - 128);
            int b = y + 1.772f * (u - 128);
            if (r < 0) r = 0; if (r > 255) r = 255;
            if (g < 0) g = 0; if (g > 255) g = 255;
            if (b < 0) b = 0; if (b > 255) b = 255;
            row[dx] = (0xFF << 24) | (r << 16) | (g << 8) | b;
        }
    }
}

// ============================================================================
// YOLO 推理 + 画框
// ============================================================================
static cv::Mat yuyv_to_bgr(const uint8_t *yuyv, int w, int h) {
    cv::Mat bgr(h, w, CV_8UC3);
    for (int j = 0; j < h; j++) {
        for (int i = 0; i < w; i++) {
            int idx = j * w * 2 + (i / 2) * 4;
            uint8_t yv = (i & 1) ? yuyv[idx + 2] : yuyv[idx];
            int u = yuyv[idx + 1] - 128;
            int vc = yuyv[idx + 3] - 128;
            int r = yv + 1.402f * vc;
            int g = yv - 0.344f * u - 0.714f * vc;
            int bv = yv + 1.772f * u;
            auto &p = bgr.at<cv::Vec3b>(j, i);
            p[0] = std::clamp(bv, 0, 255);
            p[1] = std::clamp(g, 0, 255);
            p[2] = std::clamp(r, 0, 255);
        }
    }
    return bgr;
}

static void save_safety_snapshot_if_needed(const uint8_t *yuyv_data) {
    if (!yuyv_data) return;

    SafetyEvent ev;
    {
        std::lock_guard<std::mutex> lock(g_safety_mutex);
        if (!g_safety_event.active || !g_safety_event.snapshot_pending)
            return;
        ev = g_safety_event;
    }

    cv::Mat bgr = yuyv_to_bgr(yuyv_data, CAM_W, CAM_H);
    std::vector<uchar> jpeg;
    std::vector<int> params = {cv::IMWRITE_JPEG_QUALITY, 85};
    if (!cv::imencode(".jpg", bgr, jpeg, params))
        return;

    FILE *fp = fopen(ev.image_path, "wb");
    if (!fp) {
        fprintf(stderr, "Safety event: cannot write %s: %s\n", ev.image_path, strerror(errno));
        return;
    }
    fwrite(jpeg.data(), 1, jpeg.size(), fp);
    fclose(fp);

    {
        std::lock_guard<std::mutex> lock(g_safety_mutex);
        if (g_safety_event.ts == ev.ts) {
            g_safety_event.snapshot_pending = false;
            g_safety_event.snapshot_saved = true;
            write_safety_event_meta(g_safety_event, g_safety_event.image_path);
            upsert_safety_history_locked(g_safety_event);
        }
    }

    printf("\n[SAFETY] snapshot saved: %s\n", ev.image_path);
}

struct Detection {
    int x1, y1, x2, y2, label;
    float score;
    float distance_m = 0.0f;
    float ttc_s = 0.0f;
    float closing_speed_mps = 0.0f;
    bool has_distance = false;
    int distance_source = 0; // 0=none, 1=camera/opencv, 2=lower-uart
    bool has_ttc = false;
    int risk_level = 0; // 0=safe, 1=caution, 2=danger
};

struct AdasState {
    int risk_level = 0;
    int target_count = 0;
    bool reverse = false;
    bool has_target = false;
    char target_label[32] = {0};
    float nearest_distance_m = 0.0f;
    float ttc_s = 0.0f;
    time_t ts = 0;
};

static std::mutex g_adas_mutex;
static AdasState g_adas_state;

struct DistanceClassSpec {
    int label;
    const char *name;
    float real_size_m;
    bool use_height;
};

static constexpr DistanceClassSpec kDistanceSpecs[] = {
    {0, "person",     1.70f, true},
    {1, "bicycle",    1.70f, false},
    {2, "car",        1.80f, false},
    {3, "motorcycle", 0.80f, false},
    {5, "bus",        2.50f, false},
    {7, "truck",      2.50f, false},
};

static float g_distance_focal_px = 0.0f;
static float g_distance_focal_x = 0.0f;
static float g_distance_focal_y = 0.0f;
static std::atomic<bool> g_distance_ready{false};
static std::atomic<bool> g_camera_calibration_ready{false};
static cv::Mat g_camera_matrix;
static cv::Mat g_dist_coeffs;
static std::atomic<bool> g_calibration_pending{false};
static bool g_calibration_done = false;
static int g_calibration_label = 2;
static float g_calibration_distance_m = 0.0f;
static float g_calibration_size_m = 0.0f;
static bool g_calibration_use_height = false;

static const char *distance_calibration_path(void) {
    const char *env = getenv("DIST_CALIB_FILE");
    return (env && env[0]) ? env : "distance_calibration.conf";
}

static const char *camera_calibration_path(void) {
    const char *env = getenv("CAMERA_CALIB_FILE");
    return (env && env[0]) ? env : "camera_calibration.yml";
}

static const DistanceClassSpec *distance_spec_for_label(int label) {
    for (const auto &spec : kDistanceSpecs)
        if (spec.label == label) return &spec;
    return NULL;
}

static const char *detection_label_name(int label) {
    const DistanceClassSpec *spec = distance_spec_for_label(label);
    return spec ? spec->name : "obj";
}

static int parse_detection_label(const char *value, int fallback) {
    if (!value || !value[0]) return fallback;
    for (const auto &spec : kDistanceSpecs)
        if (strcasecmp(value, spec.name) == 0) return spec.label;
    char *end = NULL;
    long parsed = strtol(value, &end, 10);
    return (end && *end == '\0') ? (int)parsed : fallback;
}

static float detection_pixel_size(const Detection &d, bool use_height) {
    int pixels = use_height ? (d.y2 - d.y1) : (d.x2 - d.x1);
    return pixels > 0 ? (float)pixels : 0.0f;
}

static bool load_camera_calibration_from_file(const char *path) {
    cv::FileStorage fs(path, cv::FileStorage::READ);
    if (!fs.isOpened()) return false;

    cv::Mat camera_matrix, dist_coeffs;
    fs["camera_matrix"] >> camera_matrix;
    fs["distortion_coefficients"] >> dist_coeffs;
    fs.release();

    if (camera_matrix.empty() || camera_matrix.rows != 3 || camera_matrix.cols != 3) {
        fprintf(stderr, "Camera calibration: invalid camera_matrix in %s\n", path);
        return false;
    }

    camera_matrix.convertTo(g_camera_matrix, CV_64F);
    if (!dist_coeffs.empty())
        dist_coeffs.reshape(1, 1).convertTo(g_dist_coeffs, CV_64F);
    else
        g_dist_coeffs = cv::Mat::zeros(1, 5, CV_64F);

    g_distance_focal_x = (float)g_camera_matrix.at<double>(0, 0);
    g_distance_focal_y = (float)g_camera_matrix.at<double>(1, 1);
    g_distance_focal_px = (g_distance_focal_x + g_distance_focal_y) * 0.5f;
    bool ok = g_distance_focal_x > 1.0f && g_distance_focal_y > 1.0f;
    g_camera_calibration_ready.store(ok, std::memory_order_relaxed);
    g_distance_ready.store(ok, std::memory_order_relaxed);

    printf("  Camera calibration: %s fx=%.2f fy=%.2f (%s)\n",
           ok ? "OK" : "invalid", g_distance_focal_x, g_distance_focal_y, path);
    return ok;
}

static void load_camera_calibration(void) {
    const char *primary = camera_calibration_path();
    if (load_camera_calibration_from_file(primary)) return;

    const char *fallbacks[] = {
        "/home/srtp/device/camera_calibration.yml",
        "/home/srtp/spacemit_ai/main/camera_calibration.yml",
        NULL
    };
    for (int i = 0; fallbacks[i]; i++) {
        if (strcmp(primary, fallbacks[i]) == 0) continue;
        if (load_camera_calibration_from_file(fallbacks[i])) return;
    }

    printf("  Camera calibration: not found (%s)\n", primary);
}

static void load_distance_calibration(void) {
    const char *path = distance_calibration_path();
    FILE *fp = fopen(path, "r");
    if (!fp) {
        printf("  Distance: no calibration file (%s)\n", path);
        return;
    }

    char line[160];
    while (fgets(line, sizeof(line), fp)) {
        char *eq = strchr(line, '=');
        if (!eq) continue;
        *eq = '\0';
        char *key = line;
        char *value = eq + 1;
        value[strcspn(value, "\r\n")] = '\0';
        if (strcmp(key, "focal_px") == 0) {
            g_distance_focal_px = strtof(value, NULL);
        }
    }
    fclose(fp);

    bool ok = g_distance_focal_px > 1.0f;
    if (ok && g_distance_focal_x <= 1.0f) g_distance_focal_x = g_distance_focal_px;
    if (ok && g_distance_focal_y <= 1.0f) g_distance_focal_y = g_distance_focal_px;
    g_distance_ready.store(ok || g_distance_ready.load(std::memory_order_relaxed),
                           std::memory_order_relaxed);
    printf("  Distance: %s focal_px=%.2f\n",
           ok ? "OK" : "not calibrated", g_distance_focal_px);
}

static void configure_distance_calibration_from_env(void) {
    const char *dist = getenv("CALIB_DISTANCE_M");
    if (!dist || !dist[0]) return;

    g_calibration_distance_m = strtof(dist, NULL);
    if (g_calibration_distance_m <= 0.0f) {
        printf("  Distance calib: invalid CALIB_DISTANCE_M=%s\n", dist);
        return;
    }

    g_calibration_label = parse_detection_label(getenv("CALIB_LABEL"), 2);
    const DistanceClassSpec *spec = distance_spec_for_label(g_calibration_label);
    g_calibration_use_height = spec ? spec->use_height : false;
    g_calibration_size_m = spec ? spec->real_size_m : 0.0f;

    const char *size = getenv("CALIB_SIZE_M");
    if (size && size[0]) g_calibration_size_m = strtof(size, NULL);

    const char *axis = getenv("CALIB_AXIS");
    if (axis && axis[0]) {
        if (strcasecmp(axis, "height") == 0 || strcasecmp(axis, "h") == 0)
            g_calibration_use_height = true;
        else if (strcasecmp(axis, "width") == 0 || strcasecmp(axis, "w") == 0)
            g_calibration_use_height = false;
    }

    if (g_calibration_size_m <= 0.0f) {
        printf("  Distance calib: invalid object size\n");
        return;
    }

    g_calibration_pending.store(true, std::memory_order_relaxed);
    printf("  Distance calib: waiting for %s at %.2fm, real %s %.2fm\n",
           detection_label_name(g_calibration_label),
           g_calibration_distance_m,
           g_calibration_use_height ? "height" : "width",
           g_calibration_size_m);
}

static void save_distance_calibration(float focal_px, const Detection &det) {
    const char *path = distance_calibration_path();
    FILE *fp = fopen(path, "w");
    if (!fp) {
        fprintf(stderr, "Distance calib: cannot write %s: %s\n", path, strerror(errno));
        return;
    }

    fprintf(fp, "focal_px=%.4f\n", focal_px);
    fprintf(fp, "camera_usb=%s:%s\n", USB_CAM_VENDOR, USB_CAM_PRODUCT);
    fprintf(fp, "label=%s\n", detection_label_name(det.label));
    fprintf(fp, "calib_distance_m=%.4f\n", g_calibration_distance_m);
    fprintf(fp, "calib_size_m=%.4f\n", g_calibration_size_m);
    fprintf(fp, "calib_axis=%s\n", g_calibration_use_height ? "height" : "width");
    fclose(fp);
}

static void try_distance_calibration(const std::vector<Detection> &dets) {
    if (!g_calibration_pending.load(std::memory_order_relaxed) || g_calibration_done) return;

    const Detection *best = NULL;
    float best_score = 0.0f;
    for (const auto &det : dets) {
        if (det.label != g_calibration_label) continue;
        float px = detection_pixel_size(det, g_calibration_use_height);
        if (px < 20.0f) continue;
        if (!best || det.score > best_score) {
            best = &det;
            best_score = det.score;
        }
    }

    if (!best) return;

    float px = detection_pixel_size(*best, g_calibration_use_height);
    g_distance_focal_px = px * g_calibration_distance_m / g_calibration_size_m;
    g_distance_ready.store(g_distance_focal_px > 1.0f, std::memory_order_relaxed);
    g_calibration_done = true;
    g_calibration_pending.store(false, std::memory_order_relaxed);
    save_distance_calibration(g_distance_focal_px, *best);

    printf("\nDistance calib done: label=%s px=%.1f focal_px=%.2f -> %s\n",
           detection_label_name(best->label), px, g_distance_focal_px,
           distance_calibration_path());
}

static float estimate_distance_from_camera_calibration(const Detection &det,
                                                       const DistanceClassSpec *spec) {
    if (!g_camera_calibration_ready.load(std::memory_order_relaxed) ||
        g_camera_matrix.empty()) {
        return 0.0f;
    }

    std::vector<cv::Point2f> points(2);
    if (spec->use_height) {
        float cx = (det.x1 + det.x2) * 0.5f;
        points[0] = cv::Point2f(cx, (float)det.y1);
        points[1] = cv::Point2f(cx, (float)det.y2);
    } else {
        float cy = (det.y1 + det.y2) * 0.5f;
        points[0] = cv::Point2f((float)det.x1, cy);
        points[1] = cv::Point2f((float)det.x2, cy);
    }

    std::vector<cv::Point2f> normalized;
    try {
        cv::undistortPoints(points, normalized, g_camera_matrix, g_dist_coeffs);
    } catch (const cv::Exception &e) {
        fprintf(stderr, "Distance: undistortPoints failed: %s\n", e.what());
        return 0.0f;
    }

    if (normalized.size() != 2) return 0.0f;
    float span = spec->use_height ?
        fabsf(normalized[1].y - normalized[0].y) :
        fabsf(normalized[1].x - normalized[0].x);

    if (span <= 0.0001f) return 0.0f;
    return spec->real_size_m / span;
}

static bool lower_uart_distance_is_fresh(const LowerUartData &lower, time_t now) {
    return lower.distance_valid &&
           lower.ts > 0 &&
           now - lower.ts <= g_lower_uart_stale_sec;
}

static bool lower_uart_distance_is_primary(const LowerUartData &lower, time_t now) {
    return lower_uart_distance_is_fresh(lower, now) &&
           lower.distance_m > 0.0f &&
           lower.distance_m <= (float)g_lower_uart_max_primary_m;
}

static void estimate_detection_distances(std::vector<Detection> &dets) {
    bool camera_distance_ready = g_distance_ready.load(std::memory_order_relaxed);
    LowerUartData lower;
    {
        std::lock_guard<std::mutex> lock(g_sensor_mutex);
        lower = g_lower_uart;
    }
    time_t now = time(NULL);
    bool use_lower_distance = lower_uart_distance_is_primary(lower, now);

    for (auto &det : dets) {
        const DistanceClassSpec *spec = distance_spec_for_label(det.label);
        if (!spec) continue;

        float camera_distance = 0.0f;
        bool camera_has_distance = false;
        if (camera_distance_ready) {
            float calibrated_distance = estimate_distance_from_camera_calibration(det, spec);
            if (calibrated_distance > 0.0f) {
                camera_distance = calibrated_distance;
                camera_has_distance = camera_distance > 0.05f && camera_distance < 200.0f;
            } else {
                float px = detection_pixel_size(det, spec->use_height);
                float focal = spec->use_height ? g_distance_focal_y : g_distance_focal_x;
                if (focal <= 1.0f) focal = g_distance_focal_px;
                if (px > 1.0f && focal > 1.0f) {
                    camera_distance = focal * spec->real_size_m / px;
                    camera_has_distance = camera_distance > 0.05f && camera_distance < 200.0f;
                }
            }
        }

        if (det.label == 0 && use_lower_distance) {
            det.distance_m = lower.distance_m;
            det.has_distance = true;
            det.distance_source = 2;
        } else if (camera_has_distance) {
            det.distance_m = camera_distance;
            det.has_distance = true;
            det.distance_source = 1;
        }
    }
}

static const char *risk_level_name(int risk) {
    if (risk >= 2) return "DANGER";
    if (risk == 1) return "CAUTION";
    return "SAFE";
}

static uint32_t risk_level_color(int risk) {
    if (risk >= 2) return UI_RED;
    if (risk == 1) return UI_YELLOW;
    return UI_GREEN;
}

static void distance_thresholds_for_label(int label, bool reverse,
                                          float *caution_m, float *danger_m) {
    if (reverse) {
        *caution_m = 3.0f;
        *danger_m = 1.5f;
        return;
    }

    switch (label) {
        case 0:
            *caution_m = 8.0f; *danger_m = 4.0f; break;
        case 1:
        case 3:
            *caution_m = 10.0f; *danger_m = 5.0f; break;
        case 2:
            *caution_m = 12.0f; *danger_m = 6.0f; break;
        case 5:
        case 7:
            *caution_m = 16.0f; *danger_m = 8.0f; break;
        default:
            *caution_m = 10.0f; *danger_m = 5.0f; break;
    }
}

static bool detection_in_primary_risk_zone(const Detection &det, bool reverse) {
    float cx = (det.x1 + det.x2) * 0.5f / CAM_W;
    float cy = (det.y1 + det.y2) * 0.5f / CAM_H;
    if (reverse)
        return cx >= 0.12f && cx <= 0.88f && cy >= 0.20f;
    return cx >= 0.18f && cx <= 0.82f && cy >= 0.18f;
}

struct AdasTrack {
    int label = -1;
    float cx = 0.0f;
    float cy = 0.0f;
    float distance_m = 0.0f;
    struct timespec ts = {0, 0};
};

static float timespec_delta_s(const struct timespec &now,
                              const struct timespec &prev) {
    return (float)(now.tv_sec - prev.tv_sec) +
           (float)(now.tv_nsec - prev.tv_nsec) / 1000000000.0f;
}

static void update_detection_risk(std::vector<Detection> &dets, bool reverse) {
    static std::vector<AdasTrack> tracks;
    struct timespec now_ts;
    clock_gettime(CLOCK_MONOTONIC, &now_ts);

    AdasState state;
    state.reverse = reverse;
    state.ts = time(NULL);

    for (auto &det : dets) {
        if (!det.has_distance)
            continue;

        state.target_count++;
        float cx = (det.x1 + det.x2) * 0.5f;
        float cy = (det.y1 + det.y2) * 0.5f;
        int best = -1;
        float best_d2 = 120.0f * 120.0f;
        for (int i = 0; i < (int)tracks.size(); i++) {
            if (tracks[i].label != det.label)
                continue;
            float dx = tracks[i].cx - cx;
            float dy = tracks[i].cy - cy;
            float d2 = dx * dx + dy * dy;
            if (d2 < best_d2) {
                best = i;
                best_d2 = d2;
            }
        }

        if (best >= 0) {
            float dt = timespec_delta_s(now_ts, tracks[best].ts);
            if (dt >= 0.08f && dt <= 2.0f) {
                float closing = (tracks[best].distance_m - det.distance_m) / dt;
                if (closing > 0.5f) {
                    det.closing_speed_mps = closing;
                    det.ttc_s = det.distance_m / closing;
                    det.has_ttc = det.ttc_s > 0.0f && det.ttc_s < 30.0f;
                }
            }
        }

        float caution_m = 0.0f, danger_m = 0.0f;
        distance_thresholds_for_label(det.label, reverse, &caution_m, &danger_m);

        int risk = 0;
        if (det.distance_m <= danger_m)
            risk = 2;
        else if (det.distance_m <= caution_m)
            risk = 1;

        if (det.has_ttc) {
            if (det.ttc_s < 2.0f)
                risk = std::max(risk, 2);
            else if (det.ttc_s < 4.0f)
                risk = std::max(risk, 1);
        }

        if (!detection_in_primary_risk_zone(det, reverse) && risk > 0)
            risk--;
        det.risk_level = risk;

        bool better = !state.has_target ||
                      det.risk_level > state.risk_level ||
                      (det.risk_level == state.risk_level &&
                       det.distance_m < state.nearest_distance_m);
        if (better) {
            state.has_target = true;
            state.risk_level = det.risk_level;
            snprintf(state.target_label, sizeof(state.target_label), "%s",
                     detection_label_name(det.label));
            state.nearest_distance_m = det.distance_m;
            state.ttc_s = det.has_ttc ? det.ttc_s : 0.0f;
        }
    }

    std::vector<AdasTrack> next_tracks;
    next_tracks.reserve(dets.size());
    for (const auto &det : dets) {
        if (!det.has_distance)
            continue;
        AdasTrack tr;
        tr.label = det.label;
        tr.cx = (det.x1 + det.x2) * 0.5f;
        tr.cy = (det.y1 + det.y2) * 0.5f;
        tr.distance_m = det.distance_m;
        tr.ts = now_ts;
        next_tracks.push_back(tr);
        if (next_tracks.size() >= 32)
            break;
    }
    tracks.swap(next_tracks);

    {
        std::lock_guard<std::mutex> lock(g_adas_mutex);
        g_adas_state = state;
    }
    g_adas_risk_level.store(state.risk_level, std::memory_order_relaxed);
}

static void reset_adas_state(bool reverse) {
    AdasState state;
    state.reverse = reverse;
    state.ts = time(NULL);
    std::lock_guard<std::mutex> lock(g_adas_mutex);
    g_adas_state = state;
    g_adas_risk_level.store(0, std::memory_order_relaxed);
}

static int detection_group(int label) {
    if (label == 0) return 0;  // person
    if (label == 1 || label == 2 || label == 3 || label == 5 || label == 7)
        return 1;              // bicycle/car/motorcycle/bus/truck
    return label + 10;
}

static float detection_score_threshold(int label) {
    switch (label) {
        case 0: return 0.30f;          // person: fewer false alerts
        case 1:
        case 3: return 0.25f;          // bicycle/motorcycle are smaller and easier to miss
        case 2:
        case 5:
        case 7: return 0.35f;          // vehicle classes should be more stable
        default: return 0.40f;
    }
}

static float detection_iou(const Detection &a, const Detection &b) {
    int ix1 = std::max(a.x1, b.x1);
    int iy1 = std::max(a.y1, b.y1);
    int ix2 = std::min(a.x2, b.x2);
    int iy2 = std::min(a.y2, b.y2);
    int iw = std::max(0, ix2 - ix1);
    int ih = std::max(0, iy2 - iy1);
    float inter = (float)iw * ih;
    float area_a = (float)std::max(0, a.x2 - a.x1) * std::max(0, a.y2 - a.y1);
    float area_b = (float)std::max(0, b.x2 - b.x1) * std::max(0, b.y2 - b.y1);
    float denom = area_a + area_b - inter;
    return denom > 0.0f ? inter / denom : 0.0f;
}

static void suppress_duplicate_detections(std::vector<Detection> &dets) {
    constexpr float kNmsIouThreshold = 0.45f;
    constexpr size_t kMaxDetections = 64;

    dets.erase(std::remove_if(dets.begin(), dets.end(), [](const Detection &d) {
        return d.x2 <= d.x1 || d.y2 <= d.y1;
    }), dets.end());

    std::sort(dets.begin(), dets.end(), [](const Detection &a, const Detection &b) {
        return a.score > b.score;
    });

    std::vector<Detection> kept;
    kept.reserve(std::min(dets.size(), kMaxDetections));
    for (const Detection &det : dets) {
        bool duplicate = false;
        for (const Detection &prev : kept) {
            if (detection_group(det.label) == detection_group(prev.label) &&
                detection_iou(det, prev) > kNmsIouThreshold) {
                duplicate = true;
                break;
            }
        }
        if (!duplicate) {
            kept.push_back(det);
            if (kept.size() >= kMaxDetections) break;
        }
    }
    dets.swap(kept);
}

// YOLO 异步推理线程共享状态
static uint8_t yolo_frame_buf[CAM_W * CAM_H * 2];
static std::atomic<bool> yolo_frame_ready{false};
static std::mutex yolo_det_mutex;
static std::vector<Detection> yolo_detections;
static std::atomic<bool> yolo_ok_async{false};
static std::atomic<int> yolo_infer_count{0};

// ============================================================================
// 异步 JPEG 编码线程共享状态
// ============================================================================
static uint8_t jpeg_in_buf[CAM_W * CAM_H * 2];
static std::atomic<bool> jpeg_in_ready{false};
static uint8_t jpeg_out_buf[200000];
static int jpeg_out_len = 0;
static std::mutex jpeg_out_mutex;
static std::atomic<int> jpeg_encode_count{0};

static void draw_string(uint8_t *fb, int fw, int fh, int pitch,
                        int x, int y, const char *s,
                        uint32_t fg, uint32_t bg);
static int text_width(const char *s);

static void draw_detections(uint8_t *fb, int fw, int fh, int pitch,
                            int cam_x, int cam_y, int cam_w, int cam_h,
                            const std::vector<Detection> &dets) {
    for (auto &d : dets) {
        int x1 = cam_x + d.x1 * cam_w / CAM_W;
        int y1 = cam_y + d.y1 * cam_h / CAM_H;
        int x2 = cam_x + d.x2 * cam_w / CAM_W;
        int y2 = cam_y + d.y2 * cam_h / CAM_H;
        if (x1 < cam_x) x1 = cam_x; if (x2 > cam_x + cam_w) x2 = cam_x + cam_w;
        if (y1 < cam_y) y1 = cam_y; if (y2 > cam_y + cam_h) y2 = cam_y + cam_h;
        uint32_t color = risk_level_color(d.risk_level);
        int t = d.risk_level >= 2 ? 4 : (d.risk_level == 1 ? 3 : 2);
        for (int tt = 0; tt < t; tt++) {
            for (int x = x1; x <= x2; x++) {
                if (y1 + tt < fh) { ((uint32_t*)(fb + (y1+tt)*pitch))[x] = color; }
                if (y2 - tt >= 0)  { ((uint32_t*)(fb + (y2-tt)*pitch))[x] = color; }
            }
            for (int y = y1; y <= y2; y++) {
                if (x1+tt < fw) { ((uint32_t*)(fb + y*pitch))[x1+tt] = color; }
                if (x2-tt >= 0) { ((uint32_t*)(fb + y*pitch))[x2-tt] = color; }
            }
        }

        char label[96];
        if (d.has_distance && d.has_ttc) {
            if (d.distance_source == 2)
                snprintf(label, sizeof(label), "%s %.0f%% D:%.0fcm UART TTC%.1fs %s",
                         detection_label_name(d.label), d.score * 100.0f,
                         d.distance_m * 100.0f, d.ttc_s, risk_level_name(d.risk_level));
            else
                snprintf(label, sizeof(label), "%s %.0f%% CV:%.1fm TTC%.1fs %s",
                         detection_label_name(d.label), d.score * 100.0f,
                         d.distance_m, d.ttc_s, risk_level_name(d.risk_level));
        } else if (d.has_distance) {
            if (d.distance_source == 2)
                snprintf(label, sizeof(label), "%s %.0f%% D:%.0fcm UART %s",
                         detection_label_name(d.label), d.score * 100.0f,
                         d.distance_m * 100.0f, risk_level_name(d.risk_level));
            else
                snprintf(label, sizeof(label), "%s %.0f%% CV:%.1fm %s",
                         detection_label_name(d.label), d.score * 100.0f,
                         d.distance_m, risk_level_name(d.risk_level));
        } else {
            snprintf(label, sizeof(label), "%s %.0f%%",
                     detection_label_name(d.label), d.score * 100.0f);
        }
        int label_y = y1 - 18;
        if (label_y < cam_y) label_y = y1 + 4;
        int label_x = x1 + 2;
        if (label_x + text_width(label) > cam_x + cam_w)
            label_x = std::max(cam_x, cam_x + cam_w - text_width(label) - 2);
        draw_string(fb, fw, fh, pitch, label_x, label_y, label, color, 0xB0000000);
    }
}

// ============================================================================
// 位图字体渲染 (8x16)
// ============================================================================
struct ChineseGlyph16 {
    const char *utf8;
    uint16_t rows[16];
};

static const ChineseGlyph16 kChineseGlyphs[] = {
    { "\xE7\x96\x91", {0x0000, 0x0000, 0x0000, 0x0000, 0x4DFC, 0x7E98, 0x65F0, 0x7C60, 0x63FC, 0x7C6C, 0x59E8, 0xFDE0, 0x3178, 0x3BE0, 0x6BE0, 0x467C} },
    { "\xE4\xBC\xBC", {0x0000, 0x0000, 0x0000, 0x0000, 0x1818, 0x3618, 0x3798, 0x66D8, 0x66D8, 0xE610, 0xE690, 0x27B0, 0x2730, 0x2478, 0x20CC, 0x2108} },
    { "\xE4\xBA\x8B", {0x0000, 0x0000, 0x0000, 0x0000, 0x0300, 0xFFFC, 0x2318, 0x3FF8, 0x0300, 0x7FF8, 0x0318, 0xFFFC, 0x0318, 0x7FF8, 0x0318, 0x0F00} },
    { "\xE6\x95\x85", {0x0000, 0x0000, 0x0000, 0x0000, 0x18C0, 0x18C0, 0xFFFC, 0x1998, 0x1B98, 0x1A90, 0x7EF0, 0x46F0, 0x4660, 0x46F0, 0x7FF8, 0x4308} },
    { "\xE7\xB1\xBB", {0x0000, 0x0000, 0x0000, 0x0000, 0x3310, 0x1B70, 0x1B60, 0x7FF8, 0x0FE0, 0x7338, 0x0300, 0xFFFC, 0x0780, 0x0EC0, 0x1860, 0x6018} },
    { "\xE5\x9E\x8B", {0x0000, 0x0000, 0x0000, 0x0000, 0x7F58, 0x3658, 0x3658, 0xFF58, 0x6658, 0x6618, 0x4778, 0x0300, 0x7FF8, 0x0300, 0x0300, 0xFFFC} },
    { "\xE6\x98\xAF", {0x0000, 0x0000, 0x0000, 0x0000, 0x3FF0, 0x3030, 0x3FF0, 0x3030, 0x3FF0, 0x0000, 0xFFFC, 0x3300, 0x33F8, 0x7300, 0x7B00, 0x47FC} },
    { "\xE5\x90\xA6", {0x0000, 0x0000, 0x0000, 0x0000, 0x7FF8, 0x0700, 0x0F40, 0x3BB0, 0xC30C, 0x0000, 0x3FF0, 0x2010, 0x2010, 0x2010, 0x3FF0, 0x2010} },
    { "\xE6\x8A\xA5", {0x0000, 0x0000, 0x0000, 0x0000, 0x37F8, 0x3618, 0xFE18, 0x36F0, 0x3600, 0x37F8, 0x3E98, 0xF7F0, 0x36F0, 0x36F0, 0x37F8, 0x6688} },
    { "\xE8\xAD\xA6", {0x0000, 0x0000, 0x0000, 0x0000, 0x3440, 0xFFFC, 0x60D8, 0x7FF0, 0x2A70, 0xFEFC, 0x0100, 0x3FF0, 0x0000, 0x3FF0, 0x3030, 0x3FF0} },
    { "\xE5\xAE\x9A", {0x0000, 0x0000, 0x0000, 0x0000, 0x0300, 0x0300, 0x7FF8, 0x6018, 0x0000, 0x7FF8, 0x0300, 0x3300, 0x33F8, 0x3300, 0x6B00, 0x47FC} },
    { "\xE4\xBD\x8D", {0x0000, 0x0000, 0x0000, 0x0000, 0x18C0, 0x30C0, 0x37F8, 0x3000, 0x7618, 0x7638, 0xF330, 0xB330, 0x3330, 0x31E0, 0x3060, 0x3FFC} },
    { "\xE7\x85\xA7", {0x0000, 0x0000, 0x0000, 0x0000, 0x7FF8, 0x6C88, 0x6D88, 0x6F78, 0x7C00, 0x6DF8, 0x6D18, 0x6D18, 0x7DF8, 0x0000, 0x6D98, 0x76F8} },
    { "\xE7\x89\x87", {0x0000, 0x0000, 0x0000, 0x0000, 0x30C0, 0x30C0, 0x30C0, 0x3FFC, 0x3000, 0x3000, 0x3FE0, 0x3060, 0x3060, 0x2060, 0x6060, 0x4060} },
    { "\xE7\xAD\x89", {0x0000, 0x0000, 0x0000, 0x0000, 0x30E0, 0x7EFC, 0xD9B0, 0x4F10, 0x7FF8, 0x0300, 0xFFFC, 0x0060, 0x7FF8, 0x1860, 0x0860, 0x03C0} },
    { "\xE5\xBE\x85", {0x0000, 0x0000, 0x0000, 0x0000, 0x10C0, 0x30C0, 0x67F8, 0x40C0, 0x1FFC, 0x3000, 0x3030, 0x77FC, 0xB230, 0x3330, 0x3130, 0x30F0} },
    { "\xE5\xB7\xB2", {0x0000, 0x0000, 0x0000, 0x0000, 0x7FF0, 0x0030, 0x0030, 0x7030, 0x7030, 0x7FF0, 0x7000, 0x7008, 0x700C, 0x3018, 0x3018, 0x1FF0} },
    { "\xE4\xBF\x9D", {0x0000, 0x0000, 0x0000, 0x0000, 0x3000, 0x37F8, 0x3618, 0x6618, 0x67F8, 0xE0C0, 0xE0C0, 0x2FFC, 0x23E0, 0x26F0, 0x3CC8, 0x20C0} },
    { "\xE5\xAD\x98", {0x0000, 0x0000, 0x0000, 0x0C00, 0x0C00, 0xFFFC, 0x1800, 0x3000, 0x37F8, 0x7038, 0x7060, 0xBFFC, 0x30C0, 0x30C0, 0x30C0, 0x33C0} },
    { "\xE7\xBF\xBB", {0x0000, 0x0000, 0x0000, 0x0000, 0x7FF8, 0x5248, 0x7568, 0xFFD8, 0x7548, 0xDAD8, 0x7FF8, 0x5768, 0x7F68, 0x5648, 0x7E48, 0x47F8} },
    { "\xE6\xBB\x9A", {0x0000, 0x0000, 0x0000, 0x0000, 0x40C0, 0x6FFC, 0x3330, 0x4698, 0x6988, 0x2320, 0x07F8, 0x27D0, 0x6348, 0x6F78, 0x7BB0, 0x4308} },
    { "\xE4\xBF\xAF", {0x0000, 0x0000, 0x0000, 0x0000, 0x31C0, 0x30C0, 0x2FFC, 0x6D98, 0x6D18, 0xEF7C, 0xEF18, 0x2F58, 0x2D58, 0x2978, 0x2918, 0x3970} },
    { "\xE4\xBB\xB0", {0x0000, 0x0000, 0x0000, 0x0000, 0x1300, 0x37F8, 0x36D8, 0x26D8, 0x66D8, 0x66D8, 0xE6D8, 0xA6D8, 0x27D8, 0x26F8, 0x2CC0, 0x20C0} },
    { "\xE9\x80\x9F", {0x0000, 0x0000, 0x0000, 0x0000, 0x40C0, 0x6FF8, 0x30C0, 0x47F8, 0xE4D8, 0x24D8, 0x27F8, 0x21E0, 0x22F8, 0x2CC8, 0x7000, 0x5FF8} },
    { "\xE5\xBA\xA6", {0x0000, 0x0000, 0x0000, 0x0000, 0x0380, 0x7FFC, 0x6430, 0x7FF8, 0x6430, 0x67F0, 0x6000, 0x7FF0, 0x6630, 0x63E0, 0xC7F0, 0x7818} },
    { "\xE8\xA7\xA6", {0x0000, 0x0000, 0x0000, 0x0000, 0x3060, 0x7C60, 0x6DF8, 0xFFE8, 0x57E8, 0x57E8, 0x7FF8, 0x57E0, 0x7E78, 0x5668, 0xD7FC, 0x4C0C} },
    { "\xE6\x91\xB8", {0x0000, 0x0000, 0x0000, 0x0000, 0x2330, 0x2FFC, 0x2330, 0xFFF8, 0x2618, 0x27F8, 0x3E18, 0xE7F8, 0x20C0, 0x2FFC, 0x21E0, 0xEE1C} },
    { "\xE5\x8F\x96", {0x0000, 0x0000, 0x0000, 0x0000, 0xFFF8, 0x6598, 0x6598, 0x7C98, 0x64D8, 0x64D0, 0x7CF0, 0x6460, 0x6470, 0x7EF0, 0xE498, 0x0508} },
    { "\xE6\xB6\x88", {0x0000, 0x0000, 0x0000, 0x0000, 0x44C8, 0x6ED8, 0x36F0, 0x40C0, 0x6FF8, 0x3C18, 0x0FF8, 0x6C18, 0x6FF8, 0x6C18, 0x6C18, 0x4C78} },
};

static const ChineseGlyph16 *find_chinese_glyph(const char *s, int *bytes) {
    for (const auto &glyph : kChineseGlyphs) {
        int len = (int)strlen(glyph.utf8);
        if (strncmp(s, glyph.utf8, len) == 0) {
            *bytes = len;
            return &glyph;
        }
    }
    return NULL;
}

static int utf8_char_len(const char *s) {
    unsigned char c = (unsigned char)*s;
    if (c < 0x80) return 1;
    if ((c & 0xE0) == 0xC0) return 2;
    if ((c & 0xF0) == 0xE0) return 3;
    if ((c & 0xF8) == 0xF0) return 4;
    return 1;
}

static void draw_chinese_glyph(uint8_t *fb, int fw, int fh, int pitch,
                               int x, int y, const ChineseGlyph16 *glyph,
                               uint32_t fg, uint32_t bg) {
    for (int row = 0; row < 16 && y + row < fh; row++) {
        if (y + row < 0) continue;
        uint16_t bits = glyph->rows[row];
        uint32_t *line = (uint32_t *)(fb + (y + row) * pitch);
        for (int col = 0; col < 16 && x + col < fw; col++) {
            if (x + col < 0) continue;
            line[x + col] = (bits & (0x8000 >> col)) ? fg : bg;
        }
    }
}

static void draw_char(uint8_t *fb, int fw, int fh, int pitch,
                      int x, int y, char ch, uint32_t fg, uint32_t bg) {
    if (ch < 32 || ch > 126) ch = ' ';
    int idx = ch - 32;
    for (int row = 0; row < 16 && y + row < fh; row++) {
        if (y + row < 0) continue;
        uint8_t bits = font8x16[idx][row];
        uint32_t *line = (uint32_t *)(fb + (y + row) * pitch);
        for (int col = 0; col < 8 && x + col < fw; col++) {
            if (x + col < 0) continue;
            line[x + col] = (bits & (0x80 >> col)) ? fg : bg;
        }
    }
}

static void draw_string(uint8_t *fb, int fw, int fh, int pitch,
                        int x, int y, const char *s,
                        uint32_t fg, uint32_t bg) {
    while (*s) {
        if (*s == '\n') { x = 0; y += 20; }
        else {
            int bytes = 0;
            const ChineseGlyph16 *glyph = find_chinese_glyph(s, &bytes);
            if (glyph) {
                draw_chinese_glyph(fb, fw, fh, pitch, x, y, glyph, fg, bg);
                x += 18;
                s += bytes;
                continue;
            }
            draw_char(fb, fw, fh, pitch, x, y, *s, fg, bg);
            x += 9;
            s += utf8_char_len(s);
            continue;
        }
        s++;
    }
}

static int text_width(const char *s) {
    int w = 0;
    while (*s) {
        if (*s != '\n') {
            int bytes = 0;
            const ChineseGlyph16 *glyph = find_chinese_glyph(s, &bytes);
            if (glyph) {
                w += 18;
                s += bytes;
                continue;
            }
            w += 9;
        }
        s += utf8_char_len(s);
    }
    return w;
}

// ============================================================================
// UI 渲染函数
// ============================================================================

static void fill_rect(uint8_t *fb, int pitch, int x, int y, int w, int h,
                      uint32_t color) {
    for (int row = y; row < y + h; row++) {
        uint32_t *line = (uint32_t *)(fb + row * pitch);
        for (int col = x; col < x + w; col++)
            line[col] = color;
    }
}

static void fill_rect_clipped(uint8_t *fb, int fw, int fh, int pitch,
                              int x, int y, int w, int h, uint32_t color) {
    if (w <= 0 || h <= 0) return;
    int x0 = std::max(0, x);
    int y0 = std::max(0, y);
    int x1 = std::min(fw, x + w);
    int y1 = std::min(fh, y + h);
    if (x0 >= x1 || y0 >= y1) return;
    for (int row = y0; row < y1; row++) {
        uint32_t *line = (uint32_t *)(fb + row * pitch);
        for (int col = x0; col < x1; col++)
            line[col] = color;
    }
}

static int line_clip_code(double x, double y,
                          double min_x, double min_y,
                          double max_x, double max_y) {
    int code = 0;
    if (x < min_x) code |= 1;
    else if (x > max_x) code |= 2;
    if (y < min_y) code |= 4;
    else if (y > max_y) code |= 8;
    return code;
}

static bool clip_line_to_rect(double *x0, double *y0, double *x1, double *y1,
                              double min_x, double min_y,
                              double max_x, double max_y) {
    int code0 = line_clip_code(*x0, *y0, min_x, min_y, max_x, max_y);
    int code1 = line_clip_code(*x1, *y1, min_x, min_y, max_x, max_y);
    while (true) {
        if (!(code0 | code1)) return true;
        if (code0 & code1) return false;

        int out_code = code0 ? code0 : code1;
        double x = 0.0, y = 0.0;
        if (out_code & 8) {
            x = *x0 + (*x1 - *x0) * (max_y - *y0) / (*y1 - *y0);
            y = max_y;
        } else if (out_code & 4) {
            x = *x0 + (*x1 - *x0) * (min_y - *y0) / (*y1 - *y0);
            y = min_y;
        } else if (out_code & 2) {
            y = *y0 + (*y1 - *y0) * (max_x - *x0) / (*x1 - *x0);
            x = max_x;
        } else {
            y = *y0 + (*y1 - *y0) * (min_x - *x0) / (*x1 - *x0);
            x = min_x;
        }

        if (out_code == code0) {
            *x0 = x;
            *y0 = y;
            code0 = line_clip_code(*x0, *y0, min_x, min_y, max_x, max_y);
        } else {
            *x1 = x;
            *y1 = y;
            code1 = line_clip_code(*x1, *y1, min_x, min_y, max_x, max_y);
        }
    }
}

static void draw_thick_line_clipped(uint8_t *fb, int fw, int fh, int pitch,
                                    int clip_x, int clip_y, int clip_w, int clip_h,
                                    double x0, double y0, double x1, double y1,
                                    uint32_t color, int thickness) {
    if (clip_w <= 0 || clip_h <= 0 || thickness <= 0) return;
    double pad = std::max(1, thickness);
    double min_x = clip_x - pad;
    double min_y = clip_y - pad;
    double max_x = clip_x + clip_w - 1 + pad;
    double max_y = clip_y + clip_h - 1 + pad;
    if (!clip_line_to_rect(&x0, &y0, &x1, &y1, min_x, min_y, max_x, max_y))
        return;

    int ix0 = (int)lround(x0);
    int iy0 = (int)lround(y0);
    int ix1 = (int)lround(x1);
    int iy1 = (int)lround(y1);
    int dx = abs(ix1 - ix0);
    int sx = ix0 < ix1 ? 1 : -1;
    int dy = -abs(iy1 - iy0);
    int sy = iy0 < iy1 ? 1 : -1;
    int err = dx + dy;
    int radius = std::max(0, thickness / 2);

    while (true) {
        fill_rect_clipped(fb, fw, fh, pitch,
                          ix0 - radius, iy0 - radius,
                          radius * 2 + 1, radius * 2 + 1, color);
        if (ix0 == ix1 && iy0 == iy1) break;
        int e2 = 2 * err;
        if (e2 >= dy) {
            err += dy;
            ix0 += sx;
        }
        if (e2 <= dx) {
            err += dx;
            iy0 += sy;
        }
    }
}

static void draw_rect_border(uint8_t *fb, int pitch, int x, int y, int w, int h,
                             uint32_t color, int t) {
    for (int tt = 0; tt < t; tt++) {
        for (int cx = x; cx < x + w; cx++) {
            ((uint32_t*)(fb + (y+tt)*pitch))[cx] = color;
            ((uint32_t*)(fb + (y+h-1-tt)*pitch))[cx] = color;
        }
        for (int cy = y; cy < y + h; cy++) {
            ((uint32_t*)(fb + cy*pitch))[x+tt] = color;
            ((uint32_t*)(fb + cy*pitch))[x+w-1-tt] = color;
        }
    }
}

static void draw_button(uint8_t *fb, int fw, int fh, int pitch,
                        int x, int y, int w, int h,
                        const char *label, bool active,
                        uint32_t accent) {
    uint32_t bg = active ? accent : UI_PANEL;
    uint32_t border = active ? accent : UI_GRAY;
    fill_rect(fb, pitch, x, y, w, h, bg);
    draw_rect_border(fb, pitch, x, y, w, h, border, 2);
    int tw = text_width(label);
    int tx = x + (w - tw) / 2;
    int ty = y + (h - 16) / 2;
    draw_string(fb, fw, fh, pitch, tx, ty, label, UI_TEXT, bg);
}

struct ButtonRects { int start_x, btn_y, btn_w, btn_h, btn_gap; };
static ButtonRects get_button_rects(int scr_w, int scr_h) {
    int btn_y = scr_h - 40, btn_h = 36;
    int btn_gap = 4;
    int btn_w = (scr_w - 20 - btn_gap * (MODE_COUNT - 1)) / MODE_COUNT;
    int total_w = btn_w * MODE_COUNT + btn_gap * (MODE_COUNT - 1);
    return { (scr_w - total_w) / 2, btn_y, btn_w, btn_h, btn_gap };
}

struct Rect { int x, y, w, h; };

static bool point_in_rect(int x, int y, const Rect &r) {
    return x >= r.x && x < r.x + r.w && y >= r.y && y < r.y + r.h;
}

static int64_t touch_now_ms(void) {
    return media_now_ms();
}

static int progress_ms_from_x(int x, const Rect &r, int duration_ms) {
    if (duration_ms <= 0 || r.w <= 0)
        return 0;
    int rel = std::max(0, std::min(r.w, x - r.x));
    return (int)((int64_t)duration_ms * rel / r.w);
}

static Rect get_alarm_button_rect(int scr_w, int scr_h) {
    int bw = std::min(190, scr_w / 2 - 36);
    int bh = 48;
    return {scr_w / 2 - bw - 8, scr_h / 2 + 52, bw, bh};
}

static Rect get_sos_send_button_rect(int scr_w, int scr_h) {
    int bw = std::min(190, scr_w / 2 - 36);
    int bh = 48;
    return {scr_w / 2 + 8, scr_h / 2 + 52, bw, bh};
}

struct MusicRects {
    Rect progress, prev, play, next, vol_down, vol_up, mode;
};

static MusicRects get_music_rects(int scr_w, int scr_h) {
    int art = std::min(scr_h - 160, 250);
    int info_x = 28 + art + 28;
    int bar_w = std::max(120, scr_w - info_x - 32);
    int btn_y = 254;
    int vol_y = std::min(scr_h - 104, btn_y + 62);
    return {
        {info_x, 198, bar_w, 24},
        {info_x, btn_y, 86, 42},
        {info_x + 100, btn_y, 86, 42},
        {info_x + 200, btn_y, 86, 42},
        {info_x, vol_y, 86, 38},
        {info_x + 100, vol_y, 86, 38},
        {info_x + 200, vol_y, 86, 38}
    };
}

struct VideoRects {
    Rect progress, prev, play, next;
};

static VideoRects get_video_rects(int scr_w, int scr_h) {
    // 视频页只保留：顶部名称、视频、进度条、三个控制按钮和底部分页点。
    // 控件整体尽量下移，为视频画面释放更多垂直空间。
    int btn_y = scr_h - 84;
    int x = scr_w / 2 - 143;
    return {
        {16, btn_y - 36, scr_w - 32, 24},
        {x, btn_y, 86, 42},
        {x + 100, btn_y, 86, 42},
        {x + 200, btn_y, 86, 42}
    };
}

struct NavRects {
    Rect zoom_out, refresh, zoom_in;
};

static Rect get_nav_map_rect(int scr_w, int scr_h) {
    return {18, 58, scr_w - 36, scr_h - 136};
}

static NavRects get_nav_rects(int scr_w, int scr_h) {
    int y = scr_h - 112;
    int x = scr_w - 296;
    return {
        {x, y, 86, 38},
        {x + 100, y, 86, 38},
        {x + 200, y, 86, 38}
    };
}

static void draw_safety_alarm_overlay(uint8_t *fb, int fw, int fh, int pitch) {
    SafetyEvent ev;
    {
        std::lock_guard<std::mutex> lock(g_safety_mutex);
        if (!g_safety_event.active || g_safety_event.acknowledged)
            return;
        ev = g_safety_event;
    }

    int box_w = std::min(520, fw - 48);
    int box_h = 220;
    int x = fw / 2 - box_w / 2;
    int y = fh / 2 - box_h / 2 - 8;
    uint32_t panel = 0xEE240000;

    fill_rect(fb, pitch, x, y, box_w, box_h, panel);
    draw_rect_border(fb, pitch, x, y, box_w, box_h, UI_RED, 5);

    const char *title = "疑似事故";
    draw_string(fb, fw, fh, pitch, fw / 2 - text_width(title) / 2, y + 18,
                title, UI_RED, panel);

    char line[160];
    snprintf(line, sizeof(line), "类型:事故");
    draw_string(fb, fw, fh, pitch, fw / 2 - text_width(line) / 2, y + 46,
                line, UI_TEXT, panel);

    snprintf(line, sizeof(line), "是否报警? 定位:%s 照片:%s",
             ev.gps_valid ? "是" : "否",
             ev.snapshot_saved ? "已保存" : "等待");
    draw_string(fb, fw, fh, pitch, fw / 2 - text_width(line) / 2, y + 70,
                line, UI_YELLOW, panel);

    snprintf(line, sizeof(line), "翻滚 %.1f 俯仰 %.1f 速度 %.1fkm/h",
             ev.imu.roll, ev.imu.pitch, ev.speed);
    draw_string(fb, fw, fh, pitch, fw / 2 - text_width(line) / 2, y + 94,
                line, UI_TEXT, panel);

    if (ev.sos_sent) {
        snprintf(line, sizeof(line), "SOS 已发送 %ld", (long)ev.sos_sent_ts);
    } else if (ev.sos_cancelled) {
        snprintf(line, sizeof(line), "SOS 已取消");
    } else if (ev.sos_pending) {
        snprintf(line, sizeof(line), "SOS 倒计时: %d 秒", safety_sos_remaining_sec(ev));
    } else {
        snprintf(line, sizeof(line), "SOS: 未启用/低级别事件");
    }
    draw_string(fb, fw, fh, pitch, fw / 2 - text_width(line) / 2, y + 118,
                line, ev.sos_sent ? UI_RED : UI_YELLOW, panel);

    Rect cancel = get_alarm_button_rect(fw, fh);
    fill_rect(fb, pitch, cancel.x, cancel.y, cancel.w, cancel.h, UI_PANEL);
    draw_rect_border(fb, pitch, cancel.x, cancel.y, cancel.w, cancel.h, UI_TEXT, 3);
    const char *cancel_btn = ev.sos_pending ? "取消SOS" : "确认";
    draw_string(fb, fw, fh, pitch,
                cancel.x + cancel.w / 2 - text_width(cancel_btn) / 2,
                cancel.y + cancel.h / 2 - 8,
                cancel_btn, UI_TEXT, UI_PANEL);

    Rect send = get_sos_send_button_rect(fw, fh);
    bool can_send = ev.sos_pending && !ev.sos_sent && !ev.sos_cancelled;
    uint32_t send_bg = can_send ? UI_RED : UI_GRAY;
    fill_rect(fb, pitch, send.x, send.y, send.w, send.h, send_bg);
    draw_rect_border(fb, pitch, send.x, send.y, send.w, send.h, UI_TEXT, 3);
    const char *send_btn = ev.sos_sent ? "已发送" : "发送SOS";
    draw_string(fb, fw, fh, pitch,
                send.x + send.w / 2 - text_width(send_btn) / 2,
                send.y + send.h / 2 - 8,
                send_btn, UI_TEXT, send_bg);
}

// 反向引导线（倒车模式用）
static void draw_parking_guide(uint8_t *fb, int fw, int fh, int pitch,
                               int cx, int cy, int cw, int ch) {
    uint32_t col = 0x80FFFF00; // 半透明黄
    int bw = cw / 4;
    int bx1 = cx + cw/2 - bw/2;
    int bx2 = cx + cw/2 + bw/2;
    int by = cy + ch - 30;
    // 两条平行线
    for (int yy = cy + ch/2; yy < by; yy++) {
        int shrink = (yy - cy - ch/2) * bw / 2 / (ch/2);
        int lx = cx + cw/2 - bw/2 + shrink;
        int rx = cx + cw/2 + bw/2 - shrink;
        if (lx >= cx && lx < cx + cw)
            ((uint32_t*)(fb + yy * pitch))[lx] = col;
        if (rx >= cx && rx < cx + cw)
            ((uint32_t*)(fb + yy * pitch))[rx] = col;
    }
    // 底边横线
    for (int xx = bx1; xx <= bx2; xx++)
        ((uint32_t*)(fb + by * pitch))[xx] = col;
}

static void render_camera_page(struct drm_dev *drm, uint8_t *cam_buf,
                               int cam_idx, const std::vector<Detection> &dets,
                               int fps, bool yolo_ok, const VisionPolicy &policy) {
    uint8_t *fb = drm->bufs[drm->front ^ 1].map; // 后台 buffer
    int w = drm->w, h = drm->h, pitch = drm->bufs[0].pitch;
    int mode = current_mode();
    AdasState adas;
    {
        std::lock_guard<std::mutex> lock(g_adas_mutex);
        adas = g_adas_state;
    }

    TripState trip;
    {
        std::lock_guard<std::mutex> lock(g_trip_mutex);
        trip = g_trip_state;
    }

    // 清屏 (深色背景)
    fill_rect(fb, pitch, 0, 0, w, h, UI_BG);

    // ========== 顶部状态栏 ==========
    int top_h = 40;
    fill_rect(fb, pitch, 0, 0, w, top_h, 0xFF1A1A2E);
    // 模式名称
    char mode_text[64];
    snprintf(mode_text, sizeof(mode_text), "[%s]", g_mode_names[mode]);
    draw_string(fb, w, h, pitch, 12, 12, mode_text, g_mode_colors[mode], 0xFF1A1A2E);
    // GPS 状态
    {
        std::lock_guard<std::mutex> lock(g_sensor_mutex);
        LocationSnapshot loc = current_location_locked(time(NULL));
        char gps_status[64];
        if (loc.gps_fresh)
            snprintf(gps_status, sizeof(gps_status), "GPS:%d sat %.1fkm/h",
                     g_gps.satellites, g_gps.speed);
        else if (loc.netloc_valid)
            snprintf(gps_status, sizeof(gps_status), "NET API loc");
        else
            snprintf(gps_status, sizeof(gps_status), "GPS: searching...");
        draw_string(fb, w, h, pitch, w - text_width(gps_status) - 12, 12,
                    gps_status, loc.gps_fresh ? UI_GREEN : UI_YELLOW, 0xFF1A1A2E);
    }
    // 时间
    time_t now = time(NULL);
    struct tm *tm = localtime(&now);
    char time_str[32];
    snprintf(time_str, sizeof(time_str), "%02d:%02d:%02d",
             tm->tm_hour, tm->tm_min, tm->tm_sec);
    draw_string(fb, w, h, pitch, w/2 - text_width(time_str)/2, 12,
                time_str, UI_TEXT, 0xFF1A1A2E);

    // ========== 摄像头画面区域 ==========
    int cam_area_y = top_h + 4;
    int cam_area_h = h - top_h - 4 - 140 - 8; // 顶部 + 底部面板 + 按钮
    int cam_area_w = w - 8;
    int cam_disp_w, cam_disp_h, cam_off_x, cam_off_y;

    // 居中显示摄像头画面 (保持 4:3 比例)
    float aspect = (float)CAM_W / CAM_H;
    cam_disp_w = cam_area_w;
    cam_disp_h = (int)(cam_disp_w / aspect);
    if (cam_disp_h > cam_area_h) {
        cam_disp_h = cam_area_h;
        cam_disp_w = (int)(cam_disp_h * aspect);
    }
    cam_off_x = (cam_area_w - cam_disp_w) / 2 + 4;
    cam_off_y = cam_area_y + (cam_area_h - cam_disp_h) / 2;

    // 摄像头边框
    uint32_t cam_border = adas.risk_level > 0 ?
        risk_level_color(adas.risk_level) : g_mode_colors[mode];
    draw_rect_border(fb, pitch, cam_off_x - 2, cam_off_y - 2,
                     cam_disp_w + 4, cam_disp_h + 4, cam_border,
                     adas.risk_level >= 2 ? 4 : 2);

    // 转换并显示摄像头画面
    if (policy.camera_on && cam_buf && cam_idx >= 0)
        yuyv_to_rgb(cam_buf, CAM_W, CAM_H, fb + cam_off_y * pitch + cam_off_x * 4,
                    cam_disp_w, cam_disp_h, pitch);
    else {
        fill_rect(fb, pitch, cam_off_x, cam_off_y, cam_disp_w, cam_disp_h, 0xFF000000);
        const char *camera_msg = (mode == MODE_LOCK) ? "LOCK MODE" : "CAMERA SLEEP";
        draw_string(fb, w, h, pitch,
                    cam_off_x + cam_disp_w / 2 - text_width(camera_msg) / 2,
                    cam_off_y + cam_disp_h / 2 - 8,
                    camera_msg, mode == MODE_LOCK ? UI_GRAY : UI_YELLOW, 0xFF000000);
    }

    // YOLO 检测框
    if (policy.yolo_on)
        draw_detections(fb, w, h, pitch, cam_off_x, cam_off_y, cam_disp_w, cam_disp_h, dets);

    // 倒车引导线
    if (mode == MODE_REVERSE)
        draw_parking_guide(fb, w, h, pitch, cam_off_x, cam_off_y, cam_disp_w, cam_disp_h);

    // FPS + YOLO 状态
    char info[96];
    snprintf(info, sizeof(info), "%d FPS  CAM:%s YOLO:%s DIST:%s",
             fps,
             policy.camera_on ? "ON" : "OFF",
             policy.yolo_on ? (yolo_ok ? "ON" : "--") : "SLEEP",
             g_distance_ready.load(std::memory_order_relaxed) ? "OK" :
             (g_calibration_pending.load(std::memory_order_relaxed) ? "CAL" : "--"));
    draw_string(fb, w, h, pitch, cam_off_x + 4, cam_off_y + 4,
                info, UI_GREEN, 0x80000000);

    char adas_line[128];
    if (adas.has_target) {
        if (adas.ttc_s > 0.0f)
            snprintf(adas_line, sizeof(adas_line), "%s %s %.1fm TTC %.1fs",
                     mode == MODE_REVERSE ? "REVERSE" : "ADAS",
                     risk_level_name(adas.risk_level),
                     adas.nearest_distance_m, adas.ttc_s);
        else
            snprintf(adas_line, sizeof(adas_line), "%s %s %s %.1fm",
                     mode == MODE_REVERSE ? "REVERSE" : "ADAS",
                     risk_level_name(adas.risk_level),
                     adas.target_label, adas.nearest_distance_m);
    } else {
        snprintf(adas_line, sizeof(adas_line), "%s SAFE  targets:%d",
                 mode == MODE_REVERSE ? "REVERSE" : "ADAS",
                 adas.target_count);
    }
    int adas_w = std::min(cam_disp_w - 8, text_width(adas_line) + 12);
    int adas_x = std::max(cam_off_x + 4, cam_off_x + cam_disp_w - adas_w - 4);
    adas_w = std::min(adas_w, w - adas_x - 4);
    fill_rect(fb, pitch, adas_x, cam_off_y + 30, adas_w, 24, 0xB0000000);
    draw_string(fb, w, h, pitch, adas_x + 6, cam_off_y + 34,
                adas_line, risk_level_color(adas.risk_level), 0xB0000000);

    bool brake_stop = false;
    float brake_distance_m = 0.0f;
    for (const auto &det : dets) {
        if (det.label != 0 || !det.has_distance)
            continue;
        if (det.distance_m <= (float)g_lower_stop_distance_m) {
            if (!brake_stop || det.distance_m < brake_distance_m) {
                brake_stop = true;
                brake_distance_m = det.distance_m;
            }
        }
    }
    if (brake_stop) {
        int warn_w = std::min(420, cam_disp_w - 24);
        int warn_h = 76;
        int warn_x = cam_off_x + (cam_disp_w - warn_w) / 2;
        int warn_y = cam_off_y + 58;
        fill_rect(fb, pitch, warn_x, warn_y, warn_w, warn_h, 0xE0180000);
        draw_rect_border(fb, pitch, warn_x, warn_y, warn_w, warn_h, UI_RED, 4);
        const char *stop_title = "PERSON TOO CLOSE";
        draw_string(fb, w, h, pitch,
                    warn_x + warn_w / 2 - text_width(stop_title) / 2,
                    warn_y + 12, stop_title, UI_YELLOW, 0xE0180000);
        char stop_line[96];
        snprintf(stop_line, sizeof(stop_line), "BRAKE STOP  DIST %.0fcm",
                 brake_distance_m * 100.0f);
        draw_string(fb, w, h, pitch,
                    warn_x + warn_w / 2 - text_width(stop_line) / 2,
                    warn_y + 40, stop_line, UI_TEXT, 0xE0180000);
    }

    // ========== 底部传感器数据面板 ==========
    int panel_y = h - 140;
    int panel_h = 96;
    int panel_w = (w - 12) / 2;

    // GPS 面板
    int gps_panel_x = 4;
    fill_rect(fb, pitch, gps_panel_x, panel_y, panel_w, panel_h, UI_PANEL);
    draw_rect_border(fb, pitch, gps_panel_x, panel_y, panel_w, panel_h, UI_GRAY, 1);
    draw_string(fb, w, h, pitch, gps_panel_x + 8, panel_y + 4,
                "GPS DATA", UI_ACCENT, UI_PANEL);
    {
        std::lock_guard<std::mutex> lock(g_sensor_mutex);
        LocationSnapshot loc = current_location_locked(time(NULL));
        char line[128];
        if (loc.gps_fresh) {
            snprintf(line, sizeof(line), "Lat: %.6f", g_gps.latitude);
            draw_string(fb, w, h, pitch, gps_panel_x + 8, panel_y + 24, line, UI_TEXT, UI_PANEL);
            snprintf(line, sizeof(line), "Lon: %.6f", g_gps.longitude);
            draw_string(fb, w, h, pitch, gps_panel_x + 8, panel_y + 44, line, UI_TEXT, UI_PANEL);
            snprintf(line, sizeof(line), "Speed: %.1f km/h  Alt: %.0fm", g_gps.speed, g_gps.altitude);
            draw_string(fb, w, h, pitch, gps_panel_x + 8, panel_y + 64, line, UI_TEXT, UI_PANEL);
            snprintf(line, sizeof(line), "Sat: %d  Fix: %s", g_gps.satellites,
                     g_gps.fix_quality >= 1 ? "OK" : "---");
            draw_string(fb, w, h, pitch, gps_panel_x + panel_w/2, panel_y + 24,
                        line, UI_GRAY, UI_PANEL);
        } else if (loc.netloc_valid) {
            draw_string(fb, w, h, pitch, gps_panel_x + 8, panel_y + 24,
                        "[Network API Location]", UI_YELLOW, UI_PANEL);
            snprintf(line, sizeof(line), "Lat: %.4f", loc.lat);
            draw_string(fb, w, h, pitch, gps_panel_x + 8, panel_y + 44, line, UI_TEXT, UI_PANEL);
            snprintf(line, sizeof(line), "Lon: %.4f", loc.lon);
            draw_string(fb, w, h, pitch, gps_panel_x + 8, panel_y + 64, line, UI_TEXT, UI_PANEL);
            snprintf(line, sizeof(line), "GPS age:%ds", loc.gps_age_sec < 0 ? 0 : loc.gps_age_sec);
            draw_string(fb, w, h, pitch, gps_panel_x + panel_w/2, panel_y + 44,
                        line, UI_GRAY, UI_PANEL);
        } else {
            snprintf(line, sizeof(line), "Waiting for GPS lock... (sat:%d)",
                     g_gps.satellites);
            draw_string(fb, w, h, pitch, gps_panel_x + 8, panel_y + 24,
                        line, UI_YELLOW, UI_PANEL);
        }
    }

    // IMU 面板
    int imu_panel_x = w - panel_w - 4;
    fill_rect(fb, pitch, imu_panel_x, panel_y, panel_w, panel_h, UI_PANEL);
    draw_rect_border(fb, pitch, imu_panel_x, panel_y, panel_w, panel_h, UI_GRAY, 1);
    draw_string(fb, w, h, pitch, imu_panel_x + 8, panel_y + 4,
                "SENSOR DATA", UI_ACCENT, UI_PANEL);
    {
        std::lock_guard<std::mutex> lock(g_sensor_mutex);
        char line[128];
        bool lower_fresh = g_lower_uart.ts > 0 &&
                           time(NULL) - g_lower_uart.ts <= g_lower_uart_stale_sec;
        if (lower_fresh && g_lower_uart.distance_valid) {
            snprintf(line, sizeof(line), "UART Dist: %.0fcm",
                     g_lower_uart.distance_m * 100.0f);
            draw_string(fb, w, h, pitch, imu_panel_x + 8, panel_y + 24,
                        line,
                        g_lower_uart.distance_m <= (float)g_lower_stop_distance_m ? UI_RED :
                        (g_lower_uart.distance_m <= (float)g_lower_uart_max_primary_m ? UI_GREEN : UI_YELLOW),
                        UI_PANEL);
        } else {
            draw_string(fb, w, h, pitch, imu_panel_x + 8, panel_y + 24,
                        "UART: waiting...", UI_YELLOW, UI_PANEL);
        }
        if (lower_fresh && (g_lower_uart.temp_valid || g_lower_uart.humidity_valid)) {
            char temp_part[40];
            char hum_part[40];
            if (g_lower_uart.temp_valid)
                snprintf(temp_part, sizeof(temp_part), "%.1fC", g_lower_uart.temp_c);
            else
                snprintf(temp_part, sizeof(temp_part), "--C");
            if (g_lower_uart.humidity_valid)
                snprintf(hum_part, sizeof(hum_part), "%.0f%%", g_lower_uart.humidity_pct);
            else
                snprintf(hum_part, sizeof(hum_part), "--%%");
            snprintf(line, sizeof(line), "Temp:%s  Hum:%s", temp_part, hum_part);
            draw_string(fb, w, h, pitch, imu_panel_x + panel_w / 2, panel_y + 24,
                        line, UI_TEXT, UI_PANEL);
        }
        if (g_imu.valid) {
            snprintf(line, sizeof(line), "Roll: %+7.1fdeg  Pitch: %+7.1fdeg",
                     g_imu.roll, g_imu.pitch);
            draw_string(fb, w, h, pitch, imu_panel_x + 8, panel_y + 44, line, UI_TEXT, UI_PANEL);
            snprintf(line, sizeof(line), "Accel: %.2f %.2f %.2f g",
                     g_imu.accel_x, g_imu.accel_y, g_imu.accel_z);
            draw_string(fb, w, h, pitch, imu_panel_x + 8, panel_y + 64, line, UI_TEXT, UI_PANEL);
            snprintf(line, sizeof(line), "Gyro: %.1f %.1f %.1f deg/s",
                     g_imu.gyro_x, g_imu.gyro_y, g_imu.gyro_z);
            draw_string(fb, w, h, pitch, imu_panel_x + panel_w / 2, panel_y + 44,
                        line, UI_GRAY, UI_PANEL);
            snprintf(line, sizeof(line), "Temp: %.1fC", g_imu.temperature);
            draw_string(fb, w, h, pitch, imu_panel_x + panel_w / 2, panel_y + 64,
                        line, UI_GRAY, UI_PANEL);
        } else {
            draw_string(fb, w, h, pitch, imu_panel_x + 8, panel_y + 44,
                        "IMU: waiting...", UI_YELLOW, UI_PANEL);
        }
    }

    // ========== 底部模式选择按钮 ==========
    auto br = get_button_rects(w, h);
    for (int i = 0; i < MODE_COUNT; i++) {
        int x = br.start_x + (br.btn_w + br.btn_gap) * i;
        draw_button(fb, w, h, pitch, x, br.btn_y, br.btn_w, br.btn_h,
                    g_mode_names[i], mode == i, g_mode_colors[i]);
    }

    // 底部提示
    char hint[64];
    snprintf(hint, sizeof(hint), "q: Quit");
    draw_string(fb, w, h, pitch, w - text_width(hint) - 8, br.btn_y + 10,
                hint, UI_GRAY, UI_BG);

    draw_safety_alarm_overlay(fb, w, h, pitch);
}

static void draw_page_title(uint8_t *fb, int w, int h, int pitch,
                            const char *title, uint32_t accent) {
    fill_rect(fb, pitch, 0, 0, w, 40, 0xFF1A1A2E);
    draw_string(fb, w, h, pitch, 12, 12, title, accent, 0xFF1A1A2E);

    time_t now = time(NULL);
    struct tm *tm = localtime(&now);
    char time_str[32];
    snprintf(time_str, sizeof(time_str), "%02d:%02d:%02d",
             tm->tm_hour, tm->tm_min, tm->tm_sec);
    draw_string(fb, w, h, pitch, w / 2 - text_width(time_str) / 2, 12,
                time_str, UI_TEXT, 0xFF1A1A2E);

    char pages[96];
    snprintf(pages, sizeof(pages), "%s | %s | %s | %s",
             g_page_names[PAGE_MUSIC], g_page_names[PAGE_VIDEO],
             g_page_names[PAGE_NAV], g_page_names[PAGE_CAMERA]);
    draw_string(fb, w, h, pitch, w - text_width(pages) - 12, 12,
                pages, UI_GRAY, 0xFF1A1A2E);
}

static void draw_page_footer(uint8_t *fb, int w, int h, int pitch) {
    int dot_y = h - 24;
    int dot_w = 56;
    int gap = 10;
    int total = PAGE_COUNT * dot_w + (PAGE_COUNT - 1) * gap;
    int x = (w - total) / 2;
    int page = current_page();
    for (int i = 0; i < PAGE_COUNT; i++) {
        uint32_t color = (i == page) ? UI_ACCENT : UI_GRAY;
        fill_rect(fb, pitch, x + i * (dot_w + gap), dot_y, dot_w, 5, color);
    }
}

static void draw_bgr_image(uint8_t *fb, int fw, int fh, int pitch,
                           int dst_x, int dst_y, const cv::Mat &bgr) {
    if (bgr.empty() || bgr.type() != CV_8UC3) return;
    int draw_w = std::min(bgr.cols, fw - dst_x);
    int draw_h = std::min(bgr.rows, fh - dst_y);
    if (draw_w <= 0 || draw_h <= 0) return;

    for (int y = 0; y < draw_h; y++) {
        const uint8_t *src = bgr.ptr<uint8_t>(y);
        uint32_t *dst = (uint32_t *)(fb + (dst_y + y) * pitch) + dst_x;
        for (int x = 0; x < draw_w; x++) {
            uint8_t b = src[x * 3 + 0];
            uint8_t g = src[x * 3 + 1];
            uint8_t r = src[x * 3 + 2];
            dst[x] = 0xFF000000 | ((uint32_t)r << 16) | ((uint32_t)g << 8) | b;
        }
    }
}

static void draw_bgr_image_clipped(uint8_t *fb, int fw, int fh, int pitch,
                                   int dst_x, int dst_y, const cv::Mat &bgr,
                                   int clip_x, int clip_y, int clip_w, int clip_h) {
    if (bgr.empty() || bgr.type() != CV_8UC3) return;
    int x0 = std::max(dst_x, clip_x);
    int y0 = std::max(dst_y, clip_y);
    int x1 = std::min({dst_x + bgr.cols, clip_x + clip_w, fw});
    int y1 = std::min({dst_y + bgr.rows, clip_y + clip_h, fh});
    if (x1 <= x0 || y1 <= y0) return;

    for (int y = y0; y < y1; y++) {
        int src_y = y - dst_y;
        const uint8_t *src = bgr.ptr<uint8_t>(src_y);
        uint32_t *dst = (uint32_t *)(fb + y * pitch) + x0;
        for (int x = x0; x < x1; x++) {
            int src_x = x - dst_x;
            uint8_t b = src[src_x * 3 + 0];
            uint8_t g = src[src_x * 3 + 1];
            uint8_t r = src[src_x * 3 + 2];
            *dst++ = 0xFF000000 | ((uint32_t)r << 16) | ((uint32_t)g << 8) | b;
        }
    }
}

static void draw_argb_image_clipped(uint8_t *fb, int fw, int fh, int pitch,
                                    int dst_x, int dst_y, const cv::Mat &argb,
                                    int clip_x, int clip_y, int clip_w, int clip_h) {
    if (argb.empty() || argb.type() != CV_8UC4) return;
    int x0 = std::max(dst_x, clip_x);
    int y0 = std::max(dst_y, clip_y);
    int x1 = std::min({dst_x + argb.cols, clip_x + clip_w, fw});
    int y1 = std::min({dst_y + argb.rows, clip_y + clip_h, fh});
    if (x1 <= x0 || y1 <= y0) return;

    for (int y = y0; y < y1; y++) {
        int src_y = y - dst_y;
        const uint32_t *src = (const uint32_t *)(argb.ptr<uint8_t>(src_y));
        uint32_t *dst = (uint32_t *)(fb + y * pitch) + x0;
        memcpy(dst, src + (x0 - dst_x), (size_t)(x1 - x0) * sizeof(uint32_t));
    }
}

static void draw_argb_image_scaled_center_clipped(uint8_t *fb, int fw, int fh, int pitch,
                                                  int dst_center_x, int dst_center_y,
                                                  const cv::Mat &argb, double scale,
                                                  int clip_x, int clip_y,
                                                  int clip_w, int clip_h) {
    if (argb.empty() || argb.type() != CV_8UC4 || scale <= 0.05) return;
    int draw_w = std::max(1, (int)lround(argb.cols * scale));
    int draw_h = std::max(1, (int)lround(argb.rows * scale));
    int dst_x = dst_center_x - draw_w / 2;
    int dst_y = dst_center_y - draw_h / 2;
    int x0 = std::max(dst_x, clip_x);
    int y0 = std::max(dst_y, clip_y);
    int x1 = std::min({dst_x + draw_w, clip_x + clip_w, fw});
    int y1 = std::min({dst_y + draw_h, clip_y + clip_h, fh});
    if (x1 <= x0 || y1 <= y0) return;

    for (int y = y0; y < y1; y++) {
        int rel_y = y - dst_y;
        int src_y = std::min(argb.rows - 1,
                             std::max(0, (int)floor(rel_y / scale)));
        const uint32_t *src = (const uint32_t *)(argb.ptr<uint8_t>(src_y));
        uint32_t *dst = (uint32_t *)(fb + y * pitch) + x0;
        for (int x = x0; x < x1; x++) {
            int rel_x = x - dst_x;
            int src_x = std::min(argb.cols - 1,
                                 std::max(0, (int)floor(rel_x / scale)));
            *dst++ = src[src_x];
        }
    }
}

static cv::Mat resize_bgr_cover(const cv::Mat &src, int dst_w, int dst_h) {
    if (src.empty() || dst_w <= 0 || dst_h <= 0)
        return cv::Mat();

    // cover 模式：保持比例放大并居中裁剪，完整填满封面区域。
    double scale = std::max((double)dst_w / std::max(1, src.cols),
                            (double)dst_h / std::max(1, src.rows));
    int scaled_w = std::max(dst_w, (int)ceil(src.cols * scale));
    int scaled_h = std::max(dst_h, (int)ceil(src.rows * scale));
    cv::Mat resized;
    cv::resize(src, resized, cv::Size(scaled_w, scaled_h),
               0.0, 0.0, cv::INTER_AREA);

    int crop_x = std::max(0, (scaled_w - dst_w) / 2);
    int crop_y = std::max(0, (scaled_h - dst_h) / 2);
    return resized(cv::Rect(crop_x, crop_y, dst_w, dst_h)).clone();
}

static const char *music_dir_path() {
    const char *env = getenv("MUSIC_DIR");
    return (env && env[0]) ? env : "/home/srtp/\xE9\x9F\xB3\xE4\xB9\x90";
}

static const char *music_playlist_file_path() {
    const char *env = getenv("MUSIC_PLAYLIST_FILE");
    return (env && env[0]) ? env : "";
}

static std::string music_basename(const std::string &path) {
    size_t pos = path.find_last_of("/\\");
    return (pos == std::string::npos) ? path : path.substr(pos + 1);
}

static std::string music_dirname(const std::string &path) {
    size_t pos = path.find_last_of("/\\");
    if (pos == std::string::npos)
        return music_dir_path();
    if (pos == 0)
        return "/";
    return path.substr(0, pos);
}

static bool music_path_is_absolute(const std::string &path) {
    return !path.empty() && path[0] == '/';
}

static std::string music_join_path(const std::string &base, const std::string &name) {
    if (base.empty() || base == "/")
        return "/" + name;
    if (!base.empty() && (base.back() == '/' || base.back() == '\\'))
        return base + name;
    return base + "/" + name;
}

static std::string path_without_extension(const std::string &path) {
    size_t slash = path.find_last_of("/\\");
    size_t dot = path.find_last_of('.');
    if (dot == std::string::npos ||
        (slash != std::string::npos && dot < slash + 1))
        return path;
    return path.substr(0, dot);
}

static bool regular_file_exists(const std::string &path) {
    struct stat st;
    return stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0;
}

static std::string find_music_cover_path(const std::string &source_path,
                                         const std::string &title) {
    // 首选与音频文件完全同名的图片：
    //   song.wav -> song.jpg / song.jpeg / song.png / song.bmp / song.webp
    // 播放列表给出了自定义标题时，也会尝试“标题.jpg”。
    std::vector<std::string> roots;
    roots.push_back(path_without_extension(source_path));

    std::string title_name = music_basename(title);
    title_name = path_without_extension(title_name);
    if (!title_name.empty()) {
        std::string title_root = music_join_path(music_dirname(source_path), title_name);
        if (title_root != roots.front())
            roots.push_back(title_root);
    }

    static const char *extensions[] = {
        ".jpg", ".jpeg", ".png", ".bmp", ".webp",
        ".JPG", ".JPEG", ".PNG", ".BMP", ".WEBP"
    };
    for (const std::string &root : roots) {
        for (const char *ext : extensions) {
            std::string candidate = root + ext;
            if (regular_file_exists(candidate))
                return candidate;
        }
    }

    // 没有同名图片时，允许目录内使用通用封面名称作为后备。
    const std::string dir = music_dirname(source_path);
    static const char *fallbacks[] = {
        "cover.jpg", "cover.png", "folder.jpg", "folder.png",
        "Cover.jpg", "Cover.png", "Folder.jpg", "Folder.png"
    };
    for (const char *name : fallbacks) {
        std::string candidate = music_join_path(dir, name);
        if (regular_file_exists(candidate))
            return candidate;
    }
    return "";
}

static std::string trim_ascii(const std::string &text) {
    size_t begin = 0;
    while (begin < text.size() &&
           (text[begin] == ' ' || text[begin] == '\t' ||
            text[begin] == '\r' || text[begin] == '\n'))
        begin++;
    size_t end = text.size();
    while (end > begin &&
           (text[end - 1] == ' ' || text[end - 1] == '\t' ||
            text[end - 1] == '\r' || text[end - 1] == '\n'))
        end--;
    return text.substr(begin, end - begin);
}

static std::string music_ext_lower(const char *name) {
    if (!name) return "";
    const char *dot = strrchr(name, '.');
    if (!dot) return "";
    std::string ext(dot);
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return (char)tolower(c); });
    return ext;
}

static bool music_is_supported(const char *name) {
    std::string ext = music_ext_lower(name);
    return ext == ".wav";
}

static bool music_is_wav_path(const std::string &path) {
    return music_ext_lower(path.c_str()) == ".wav";
}

static unsigned long long music_hash_path(const std::string &path) {
    unsigned long long hash = 1469598103934665603ULL;
    for (unsigned char c : path) {
        hash ^= c;
        hash *= 1099511628211ULL;
    }
    struct stat st;
    if (stat(path.c_str(), &st) == 0) {
        unsigned long long parts[] = {
            (unsigned long long)st.st_size,
            (unsigned long long)st.st_mtime
        };
        for (unsigned long long part : parts) {
            for (int i = 0; i < 8; i++) {
                hash ^= (part >> (i * 8)) & 0xFF;
                hash *= 1099511628211ULL;
            }
        }
    }
    return hash;
}

static std::string shell_quote(const std::string &value) {
    std::string out = "'";
    for (char c : value) {
        if (c == '\'')
            out += "'\\''";
        else
            out += c;
    }
    out += "'";
    return out;
}

static bool file_exists_nonempty(const std::string &path) {
    struct stat st;
    return stat(path.c_str(), &st) == 0 && st.st_size > 44;
}

static void set_music_status(const std::string &status) {
    std::lock_guard<std::mutex> lock(g_music_mutex);
    g_music_status = status;
}

static std::string get_music_status_text() {
    std::lock_guard<std::mutex> lock(g_music_mutex);
    return g_music_status;
}

static std::string get_music_track_title(int idx) {
    std::lock_guard<std::mutex> lock(g_music_mutex);
    if (idx < 0 || idx >= (int)g_music_tracks.size())
        return "No supported music";
    return g_music_tracks[idx].title;
}

static std::string build_music_tracks_json(int limit) {
    std::lock_guard<std::mutex> lock(g_music_mutex);
    std::string out = "[";
    int count = std::min((int)g_music_tracks.size(), std::max(0, limit));
    for (int i = 0; i < count; i++) {
        if (i > 0)
            out += ",";
        out += "{";
        out += "\"index\":" + std::to_string(i) + ",";
        out += "\"title\":\"" + json_escape(g_music_tracks[i].title.c_str()) + "\",";
        out += "\"cached\":" +
               std::string(g_music_tracks[i].needs_decode ? "false" : "true");
        out += "}";
    }
    out += "]";
    return out;
}

static const char *music_repeat_mode_name(int mode) {
    switch (mode) {
        case MUSIC_SEQUENCE: return "SEQUENCE";
        case MUSIC_REPEAT_ONE: return "REPEAT_ONE";
        case MUSIC_REPEAT_ALL: return "REPEAT_ALL";
        default: return "REPEAT_ALL";
    }
}

static const char *music_repeat_mode_label(int mode) {
    switch (mode) {
        case MUSIC_SEQUENCE: return "SEQ";
        case MUSIC_REPEAT_ONE: return "ONE";
        case MUSIC_REPEAT_ALL: return "ALL";
        default: return "ALL";
    }
}

static bool advance_music_after_eof(int track, int count) {
    if (count <= 0)
        return false;
    int mode = g_music_repeat_mode.load(std::memory_order_relaxed);
    if (mode == MUSIC_REPEAT_ONE) {
        g_music_restart_request.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    if (mode == MUSIC_SEQUENCE && track + 1 >= count) {
        g_music_playing.store(false, std::memory_order_relaxed);
        g_music_played_ms.store(g_music_duration_ms.load(std::memory_order_relaxed),
                                std::memory_order_relaxed);
        set_music_status("Music: ended");
        return false;
    }
    g_music_track.store((track + 1) % count, std::memory_order_relaxed);
    g_music_restart_request.fetch_add(1, std::memory_order_relaxed);
    return true;
}

static void music_select_delta(int delta) {
    int count = g_music_track_count.load(std::memory_order_relaxed);
    if (count <= 0)
        return;
    int track = g_music_track.load(std::memory_order_relaxed);
    if (track < 0 || track >= count)
        track = 0;
    g_music_track.store((track + count + delta) % count, std::memory_order_relaxed);
    g_music_played_ms.store(0, std::memory_order_relaxed);
    g_music_seek_ms.store(0, std::memory_order_relaxed);
    g_music_restart_request.fetch_add(1, std::memory_order_relaxed);
}

static void music_set_track_index(int track) {
    int count = g_music_track_count.load(std::memory_order_relaxed);
    if (count <= 0)
        return;
    if (track < 0)
        track = 0;
    if (track >= count)
        track = count - 1;
    g_music_track.store(track, std::memory_order_relaxed);
    g_music_played_ms.store(0, std::memory_order_relaxed);
    g_music_seek_ms.store(0, std::memory_order_relaxed);
    g_music_restart_request.fetch_add(1, std::memory_order_relaxed);
}

static void music_seek_to_ms(int ms) {
    int duration = g_music_duration_ms.load(std::memory_order_relaxed);
    if (duration > 0)
        ms = std::max(0, std::min(duration - 1, ms));
    else
        ms = std::max(0, ms);
    g_music_seek_ms.store(ms, std::memory_order_relaxed);
    g_music_seek_request.fetch_add(1, std::memory_order_relaxed);
    g_music_played_ms.store(ms, std::memory_order_relaxed);
}

static void music_set_volume(int volume) {
    g_music_volume.store(std::max(0, std::min(100, volume)),
                         std::memory_order_relaxed);
}

static void music_set_repeat_mode(int mode) {
    g_music_repeat_mode.store(std::max((int)MUSIC_SEQUENCE,
                                       std::min((int)MUSIC_REPEAT_ALL, mode)),
                              std::memory_order_relaxed);
}

static bool get_music_track_copy(int idx, MusicTrack *track) {
    std::lock_guard<std::mutex> lock(g_music_mutex);
    if (!track || idx < 0 || idx >= (int)g_music_tracks.size())
        return false;
    *track = g_music_tracks[idx];
    return true;
}

static std::string fit_text_to_width(const std::string &text, int max_px) {
    if (max_px <= 0 || text_width(text.c_str()) <= max_px)
        return text;
    std::string out;
    const char *p = text.c_str();
    while (*p) {
        int len = utf8_char_len(p);
        std::string next = out + std::string(p, len) + "...";
        if (text_width(next.c_str()) > max_px)
            break;
        out.append(p, len);
        p += len;
    }
    return out.empty() ? "..." : out + "...";
}

static bool is_pcm16_wav_file(const std::string &path);

static bool build_music_track(const std::string &source_path,
                              const std::string &title_override,
                              MusicTrack *track) {
    if (!track || !music_is_supported(source_path.c_str()))
        return false;
    struct stat st;
    if (stat(source_path.c_str(), &st) != 0 || !S_ISREG(st.st_mode))
        return false;

    MusicTrack item;
    item.source_path = source_path;
    item.title = title_override.empty() ?
        music_basename(source_path) : title_override;
    item.cover_path = find_music_cover_path(source_path, item.title);

    if (!music_is_wav_path(source_path) || !is_pcm16_wav_file(source_path))
        return false;

    item.play_path = source_path;
    item.needs_decode = false;
    *track = item;
    return true;
}

static bool scan_music_playlist_tracks(std::vector<MusicTrack> *tracks,
                                       std::string *status) {
    const char *playlist_path_c = music_playlist_file_path();
    if (!playlist_path_c || !playlist_path_c[0])
        return false;

    std::string playlist_path(playlist_path_c);
    FILE *fp = fopen(playlist_path.c_str(), "r");
    if (!fp) {
        if (status) *status = "Music: playlist open failed";
        return true;
    }

    std::string base_dir = music_dirname(playlist_path);
    std::string next_title;
    char line_buf[PATH_MAX * 2];
    while (fgets(line_buf, sizeof(line_buf), fp)) {
        std::string line = trim_ascii(line_buf);
        if (line.empty())
            continue;
        if (line.rfind("#EXTINF:", 0) == 0) {
            size_t comma = line.find(',');
            if (comma != std::string::npos)
                next_title = trim_ascii(line.substr(comma + 1));
            continue;
        }
        if (line[0] == '#')
            continue;

        std::string source_path =
            music_path_is_absolute(line) ? line : music_join_path(base_dir, line);
        bool duplicate = false;
        for (const auto &track : *tracks) {
            if (track.source_path == source_path) {
                duplicate = true;
                break;
            }
        }
        if (!duplicate) {
            MusicTrack track;
            if (build_music_track(source_path, next_title, &track))
                tracks->push_back(track);
        }
        next_title.clear();
    }
    fclose(fp);

    if (status)
        *status = tracks->empty() ? "Music: playlist empty" : "Music: playlist ready";
    return true;
}

static void scan_music_tracks() {
    std::vector<MusicTrack> tracks;
    std::string playlist_status;
    bool playlist_active = scan_music_playlist_tracks(&tracks, &playlist_status);
    if (!playlist_active) {
        const char *dir_path = music_dir_path();
        DIR *dir = opendir(dir_path);
        if (dir) {
            struct dirent *ent;
            while ((ent = readdir(dir)) != NULL) {
                if (!music_is_supported(ent->d_name)) continue;
                char path[PATH_MAX];
                snprintf(path, sizeof(path), "%s/%s", dir_path, ent->d_name);
                MusicTrack track;
                if (build_music_track(path, "", &track))
                    tracks.push_back(track);
            }
            closedir(dir);
        }
        std::sort(tracks.begin(), tracks.end(),
                  [](const MusicTrack &a, const MusicTrack &b) {
                      return a.title < b.title;
                  });
    }

    int count = 0;
    {
        std::lock_guard<std::mutex> lock(g_music_mutex);
        g_music_tracks.swap(tracks);
        if (g_music_tracks.empty())
            g_music_status = playlist_active ?
                playlist_status : "Music: put audio in MUSIC_DIR";
        else if (g_music_status == "Music: scanning" ||
                 g_music_status == "Music: put audio in MUSIC_DIR" ||
                 g_music_status == "Music: playlist open failed" ||
                 g_music_status == "Music: playlist empty" ||
                 g_music_status == "Music: playlist ready" ||
                 g_music_status == "Music: unsupported audio" ||
                 g_music_status.rfind("Music: ALSA ", 0) == 0)
            g_music_status = playlist_active ? playlist_status : "Music: ready";
        count = (int)g_music_tracks.size();
    }

    g_music_playlist_active.store(playlist_active ? 1 : 0,
                                  std::memory_order_relaxed);
    g_music_track_count.store(count, std::memory_order_relaxed);
    int track = g_music_track.load(std::memory_order_relaxed);
    if (count <= 0) {
        g_music_track.store(0, std::memory_order_relaxed);
        g_music_played_ms.store(0, std::memory_order_relaxed);
        g_music_duration_ms.store(0, std::memory_order_relaxed);
    } else if (track < 0 || track >= count) {
        g_music_track.store(0, std::memory_order_relaxed);
        g_music_restart_request.fetch_add(1, std::memory_order_relaxed);
    }
}

static bool read_exact(FILE *fp, void *buf, size_t len) {
    return fread(buf, 1, len, fp) == len;
}

static uint16_t le16(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static uint32_t le32(const uint8_t *p) {
    return (uint32_t)p[0] |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

struct WavInfo {
    FILE *fp = NULL;
    int channels = 0;
    int sample_rate = 0;
    int bits_per_sample = 0;
    int block_align = 0;
    uint32_t data_bytes = 0;
    long data_offset = 0;
};

static void wav_close(WavInfo *wav) {
    if (wav && wav->fp) {
        fclose(wav->fp);
        wav->fp = NULL;
    }
}

static bool wav_open_pcm16(const char *path, WavInfo *wav, std::string *error) {
    memset(wav, 0, sizeof(*wav));
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        if (error) *error = "open failed";
        return false;
    }

    uint8_t hdr[12];
    if (!read_exact(fp, hdr, sizeof(hdr)) ||
        memcmp(hdr, "RIFF", 4) != 0 ||
        memcmp(hdr + 8, "WAVE", 4) != 0) {
        fclose(fp);
        if (error) *error = "not RIFF/WAVE";
        return false;
    }

    bool have_fmt = false;
    bool have_data = false;
    long data_offset = 0;
    uint16_t audio_format = 0;

    while (!feof(fp)) {
        uint8_t chunk[8];
        if (!read_exact(fp, chunk, sizeof(chunk))) break;
        uint32_t chunk_size = le32(chunk + 4);
        long chunk_start = ftell(fp);

        if (memcmp(chunk, "fmt ", 4) == 0) {
            std::vector<uint8_t> fmt(chunk_size);
            if (!read_exact(fp, fmt.data(), chunk_size)) break;
            if (chunk_size >= 16) {
                audio_format = le16(fmt.data() + 0);
                wav->channels = le16(fmt.data() + 2);
                wav->sample_rate = (int)le32(fmt.data() + 4);
                wav->block_align = le16(fmt.data() + 12);
                wav->bits_per_sample = le16(fmt.data() + 14);
                have_fmt = true;
            }
        } else if (memcmp(chunk, "data", 4) == 0) {
            data_offset = ftell(fp);
            wav->data_bytes = chunk_size;
            have_data = true;
            fseek(fp, chunk_size, SEEK_CUR);
        } else {
            fseek(fp, chunk_size, SEEK_CUR);
        }

        if (chunk_size & 1)
            fseek(fp, 1, SEEK_CUR);
        if (ftell(fp) < chunk_start)
            break;
    }

    if (!have_fmt || !have_data || audio_format != 1 ||
        wav->bits_per_sample != 16 ||
        wav->channels < 1 || wav->channels > 2 ||
        wav->sample_rate <= 0 || wav->block_align != wav->channels * 2 ||
        data_offset <= 0) {
        fclose(fp);
        if (error) *error = "need PCM 16-bit mono/stereo WAV";
        return false;
    }

    fseek(fp, data_offset, SEEK_SET);
    wav->fp = fp;
    wav->data_offset = data_offset;
    return true;
}

static bool is_pcm16_wav_file(const std::string &path) {
    WavInfo wav;
    std::string error;
    if (!wav_open_pcm16(path.c_str(), &wav, &error))
        return false;
    wav_close(&wav);
    return true;
}

static bool prepare_music_track_for_playback(int idx, std::string *play_path) {
    MusicTrack track;
    if (!get_music_track_copy(idx, &track))
        return false;

    if (play_path) *play_path = track.play_path;
    return !track.play_path.empty();
}

enum MusicPlayResult {
    MUSIC_PLAY_EOF,
    MUSIC_PLAY_RESTART,
    MUSIC_PLAY_ERROR
};

typedef bool (*PlaybackStopFn)(int restart_id);
typedef bool (*PlaybackPauseFn)(void);
typedef void (*PlaybackProgressFn)(int played_ms, int duration_ms);
typedef void (*PlaybackStatusFn)(const std::string &status);

static bool music_restart_changed(int restart_id) {
    return g_music_restart_request.load(std::memory_order_relaxed) != restart_id;
}

static bool music_pause_requested(void) {
    return !g_music_playing.load(std::memory_order_relaxed);
}

static void music_progress_update(int played_ms, int duration_ms) {
    g_music_played_ms.store(played_ms, std::memory_order_relaxed);
    g_music_duration_ms.store(duration_ms, std::memory_order_relaxed);
}

static void music_status_update(const std::string &status) {
    set_music_status(status);
    printf("\n%s\n", status.c_str());
}

static MusicPlayResult play_wav_file_common(const std::string &path,
                                            int restart_id,
                                            const char *status_prefix,
                                            PlaybackStopFn stop_requested,
                                            PlaybackPauseFn pause_requested,
                                            PlaybackProgressFn progress_update,
                                            PlaybackStatusFn status_update,
                                            int start_ms,
                                            std::atomic<int> *seek_request,
                                            std::atomic<int> *seek_ms,
                                            std::atomic<int> *volume_percent) {
    WavInfo wav;
    std::string error;
    if (!wav_open_pcm16(path.c_str(), &wav, &error)) {
        status_update(std::string(status_prefix) + ": " + error);
        progress_update(0, 0);
        sleep(1);
        return MUSIC_PLAY_ERROR;
    }

    int total_ms = (wav.data_bytes / wav.block_align) * 1000 / wav.sample_rate;
    progress_update(0, total_ms);

    const char *dev = getenv("AUDIO_DEV");
    if (!dev || !dev[0]) dev = "plughw:CARD=Device,DEV=0";

    snd_pcm_t *pcm = NULL;
    int rc = -EBUSY;
    int open_retries = env_int_clamped("AUDIO_OPEN_RETRIES", 30, 0, 200);
    int open_retry_ms = env_int_clamped("AUDIO_OPEN_RETRY_MS", 200, 20, 2000);
    for (int attempt = 0; attempt <= open_retries && g_running; ++attempt) {
        if (stop_requested(restart_id)) {
            wav_close(&wav);
            return MUSIC_PLAY_RESTART;
        }
        rc = snd_pcm_open(&pcm, dev, SND_PCM_STREAM_PLAYBACK, 0);
        if (rc >= 0)
            break;
        if (rc != -EBUSY || attempt >= open_retries)
            break;
        if (attempt == 0) {
            printf("\n%s: ALSA device busy, waiting for %s\n",
                   status_prefix, dev);
            status_update(std::string(status_prefix) + ": ALSA busy, waiting");
        }
        usleep((useconds_t)open_retry_ms * 1000);
    }
    if (rc < 0) {
        wav_close(&wav);
        status_update(std::string(status_prefix) + ": ALSA open failed: " + snd_strerror(rc));
        sleep(1);
        return MUSIC_PLAY_ERROR;
    }

    rc = snd_pcm_set_params(pcm, SND_PCM_FORMAT_S16_LE,
                            SND_PCM_ACCESS_RW_INTERLEAVED,
                            wav.channels, wav.sample_rate,
                            1, 300000);
    if (rc < 0) {
        snd_pcm_close(pcm);
        wav_close(&wav);
        status_update(std::string(status_prefix) + ": ALSA format failed: " + snd_strerror(rc));
        sleep(1);
        return MUSIC_PLAY_ERROR;
    }

    const int frame_bytes = wav.block_align;
    int chunk_frames = std::max(512, g_music_chunk_frames);
    std::vector<int16_t> samples(chunk_frames * wav.channels);
    uint32_t bytes_left = wav.data_bytes;
    int played_frames = 0;
    int seek_seen = seek_request ? seek_request->load(std::memory_order_relaxed) : 0;
    int total_frames = wav.data_bytes / wav.block_align;

    auto apply_seek = [&](int ms) {
        if (ms < 0) ms = 0;
        if (total_ms > 0 && ms >= total_ms)
            ms = total_ms - 1;
        int frame = (int)((int64_t)ms * wav.sample_rate / 1000);
        frame = std::max(0, std::min(total_frames, frame));
        long offset = wav.data_offset + (long)frame * wav.block_align;
        if (fseek(wav.fp, offset, SEEK_SET) == 0) {
            played_frames = frame;
            bytes_left = wav.data_bytes - (uint32_t)(frame * wav.block_align);
            progress_update(played_frames * 1000 / wav.sample_rate, total_ms);
        }
    };

    if (start_ms > 0)
        apply_seek(start_ms);

    status_update(std::string(status_prefix) + ": playing");

    while (g_running && bytes_left > 0) {
        if (stop_requested(restart_id)) {
            snd_pcm_drop(pcm);
            snd_pcm_close(pcm);
            wav_close(&wav);
            return MUSIC_PLAY_RESTART;
        }

        if (seek_request) {
            int current_seek = seek_request->load(std::memory_order_relaxed);
            if (current_seek != seek_seen) {
                seek_seen = current_seek;
                apply_seek(seek_ms ? seek_ms->load(std::memory_order_relaxed) : 0);
                snd_pcm_drop(pcm);
                snd_pcm_prepare(pcm);
            }
        }

        if (pause_requested()) {
            rc = snd_pcm_pause(pcm, 1);
            if (rc < 0)
                printf("\n%s: ALSA pause unsupported: %s\n", status_prefix, snd_strerror(rc));
            status_update(std::string(status_prefix) + ": paused");
            while (g_running && pause_requested()) {
                if (stop_requested(restart_id)) {
                    if (rc == 0)
                        snd_pcm_pause(pcm, 0);
                    snd_pcm_drop(pcm);
                    snd_pcm_close(pcm);
                    wav_close(&wav);
                    return MUSIC_PLAY_RESTART;
                }
                if (seek_request) {
                    int current_seek = seek_request->load(std::memory_order_relaxed);
                    if (current_seek != seek_seen) {
                        seek_seen = current_seek;
                        apply_seek(seek_ms ? seek_ms->load(std::memory_order_relaxed) : 0);
                    }
                }
                usleep(g_music_pause_sleep_us);
            }
            if (rc == 0)
                snd_pcm_pause(pcm, 0);
            status_update(std::string(status_prefix) + ": playing");
        }

        chunk_frames = std::max(512, g_music_chunk_frames);
        if ((int)samples.size() != chunk_frames * wav.channels)
            samples.assign(chunk_frames * wav.channels, 0);
        size_t want = std::min<uint32_t>((uint32_t)(samples.size() * sizeof(int16_t)), bytes_left);
        want -= want % frame_bytes;
        if (want == 0) break;
        size_t got = fread(samples.data(), 1, want, wav.fp);
        got -= got % frame_bytes;
        if (got == 0) break;
        bytes_left -= (uint32_t)got;

        int volume = volume_percent ?
            std::max(0, std::min(100, volume_percent->load(std::memory_order_relaxed))) :
            100;
        int sample_count = (int)(got / sizeof(int16_t));
        if (volume < 100) {
            for (int i = 0; i < sample_count; i++)
                samples[i] = (int16_t)((int)samples[i] * volume / 100);
        }

        int frames = (int)(got / frame_bytes);
        int offset = 0;
        while (frames > 0 && g_running) {
            snd_pcm_sframes_t written = snd_pcm_writei(pcm,
                samples.data() + offset * wav.channels, frames);
            if (written == -EPIPE) {
                snd_pcm_prepare(pcm);
                continue;
            }
            if (written < 0) {
                status_update(std::string(status_prefix) + ": ALSA write failed: " + snd_strerror((int)written));
                snd_pcm_prepare(pcm);
                break;
            }
            frames -= (int)written;
            offset += (int)written;
            played_frames += (int)written;
            progress_update(played_frames * 1000 / wav.sample_rate, total_ms);
        }
    }

    snd_pcm_drain(pcm);
    snd_pcm_close(pcm);
    wav_close(&wav);
    status_update(std::string(status_prefix) + ": ended");
    return MUSIC_PLAY_EOF;
}

static MusicPlayResult play_wav_file(const std::string &path, int restart_id) {
    int start_ms = 0;
    int played_ms = g_music_played_ms.load(std::memory_order_relaxed);
    int duration_ms = g_music_duration_ms.load(std::memory_order_relaxed);
    if (played_ms > 0 && (duration_ms <= 0 || played_ms < duration_ms))
        start_ms = played_ms;
    return play_wav_file_common(path, restart_id, "Music",
                                music_restart_changed,
                                music_pause_requested,
                                music_progress_update,
                                music_status_update,
                                start_ms,
                                &g_music_seek_request,
                                &g_music_seek_ms,
                                &g_music_volume);
}

static void *music_thread(void *) {
    scan_music_tracks();
    time_t last_scan = time(NULL);

    while (g_running) {
        time_t now = time(NULL);
        if (current_mode() != MODE_LOCK &&
            now - last_scan >= g_music_scan_interval_sec) {
            scan_music_tracks();
            last_scan = now;
        }

        int count = g_music_track_count.load(std::memory_order_relaxed);
        if (count <= 0) {
            g_music_playing.store(false, std::memory_order_relaxed);
            usleep(g_music_idle_sleep_us);
            continue;
        }

        if (!g_music_playing.load(std::memory_order_relaxed)) {
            usleep(current_mode() == MODE_LOCK ? g_music_idle_sleep_us : g_music_pause_sleep_us);
            continue;
        }

        int track = g_music_track.load(std::memory_order_relaxed);
        if (track < 0 || track >= count) {
            g_music_track.store(0, std::memory_order_relaxed);
            track = 0;
        }

        std::string path;
        if (!prepare_music_track_for_playback(track, &path) || path.empty()) {
            int new_count = g_music_track_count.load(std::memory_order_relaxed);
            if (new_count > 1) {
                g_music_track.store((track + 1) % new_count, std::memory_order_relaxed);
                g_music_restart_request.fetch_add(1, std::memory_order_relaxed);
            } else {
                g_music_playing.store(false, std::memory_order_relaxed);
            }
            usleep(g_music_idle_sleep_us);
            continue;
        }

        int restart_id = g_music_restart_request.load(std::memory_order_relaxed);
        MusicPlayResult result = play_wav_file(path, restart_id);
        if (result == MUSIC_PLAY_EOF && g_running &&
            g_music_playing.load(std::memory_order_relaxed)) {
            int new_count = g_music_track_count.load(std::memory_order_relaxed);
            advance_music_after_eof(track, new_count);
        } else if (result == MUSIC_PLAY_ERROR) {
            g_music_playing.store(false, std::memory_order_relaxed);
        }
    }
    return NULL;
}

static const char *video_dir_path() {
    const char *env = getenv("VIDEO_DIR");
    return (env && env[0]) ? env : "/home/srtp/\xE8\xA7\x86\xE9\xA2\x91";
}

static std::string video_ext_lower(const char *name) {
    return music_ext_lower(name);
}

static bool video_is_supported(const char *name) {
    return video_ext_lower(name) == ".mp4";
}

static void set_video_status(const std::string &status) {
    std::lock_guard<std::mutex> lock(g_video_mutex);
    g_video_status = status;
}

static std::string get_video_status_text() {
    std::lock_guard<std::mutex> lock(g_video_mutex);
    return g_video_status;
}

static std::string get_video_track_title(int idx) {
    std::lock_guard<std::mutex> lock(g_video_mutex);
    if (idx < 0 || idx >= (int)g_video_tracks.size())
        return "No supported video";
    return g_video_tracks[idx].title;
}

static bool get_video_track_copy(int idx, VideoTrack *track) {
    std::lock_guard<std::mutex> lock(g_video_mutex);
    if (!track || idx < 0 || idx >= (int)g_video_tracks.size())
        return false;
    *track = g_video_tracks[idx];
    return true;
}

static std::string build_video_tracks_json(int limit) {
    std::lock_guard<std::mutex> lock(g_video_mutex);
    std::string out = "[";
    int count = std::min((int)g_video_tracks.size(), std::max(0, limit));
    for (int i = 0; i < count; i++) {
        if (i > 0)
            out += ",";
        out += "{";
        out += "\"index\":" + std::to_string(i) + ",";
        out += "\"title\":\"" + json_escape(g_video_tracks[i].title.c_str()) + "\"";
        out += "}";
    }
    out += "]";
    return out;
}

static void scan_video_tracks() {
    std::vector<VideoTrack> tracks;
    const char *dir_path = video_dir_path();
    DIR *dir = opendir(dir_path);
    if (dir) {
        struct dirent *ent;
        while ((ent = readdir(dir)) != NULL) {
            if (!video_is_supported(ent->d_name)) continue;
            char path[PATH_MAX];
            snprintf(path, sizeof(path), "%s/%s", dir_path, ent->d_name);
            struct stat st;
            if (stat(path, &st) != 0 || !S_ISREG(st.st_mode))
                continue;
            VideoTrack track;
            track.source_path = path;
            track.title = music_basename(path);
            tracks.push_back(track);
        }
        closedir(dir);
    }
    std::sort(tracks.begin(), tracks.end(),
              [](const VideoTrack &a, const VideoTrack &b) {
                  return a.title < b.title;
              });

    int count = 0;
    {
        std::lock_guard<std::mutex> lock(g_video_mutex);
        g_video_tracks.swap(tracks);
        if (g_video_tracks.empty())
            g_video_status = "Video: put MP4 in VIDEO_DIR";
        else if (g_video_status == "Video: scanning" ||
                 g_video_status == "Video: put MP4 in VIDEO_DIR")
            g_video_status = "Video: ready";
        count = (int)g_video_tracks.size();
    }
    g_video_track_count.store(count, std::memory_order_relaxed);
    int track = g_video_track.load(std::memory_order_relaxed);
    if (count <= 0) {
        g_video_track.store(0, std::memory_order_relaxed);
        g_video_playing.store(false, std::memory_order_relaxed);
        g_video_played_ms.store(0, std::memory_order_relaxed);
        g_video_duration_ms.store(0, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lock(g_video_frame_mutex);
        g_video_frame_bgr.release();
    } else if (track < 0 || track >= count) {
        g_video_track.store(0, std::memory_order_relaxed);
        g_video_restart_request.fetch_add(1, std::memory_order_relaxed);
    }
}

static void video_select_delta(int delta) {
    int count = g_video_track_count.load(std::memory_order_relaxed);
    if (count <= 0)
        return;
    int track = g_video_track.load(std::memory_order_relaxed);
    if (track < 0 || track >= count)
        track = 0;
    g_video_track.store((track + count + delta) % count, std::memory_order_relaxed);
    g_video_seek_ms.store(0, std::memory_order_relaxed);
    g_video_restart_request.fetch_add(1, std::memory_order_relaxed);
}

static void video_set_track_index(int track) {
    int count = g_video_track_count.load(std::memory_order_relaxed);
    if (count <= 0)
        return;
    if (track < 0)
        track = 0;
    if (track >= count)
        track = count - 1;
    g_video_track.store(track, std::memory_order_relaxed);
    g_video_seek_ms.store(0, std::memory_order_relaxed);
    g_video_restart_request.fetch_add(1, std::memory_order_relaxed);
}

static void video_seek_to_ms(int ms) {
    int duration = g_video_duration_ms.load(std::memory_order_relaxed);
    if (duration > 0)
        ms = std::max(0, std::min(duration - 1, ms));
    else
        ms = std::max(0, ms);
    g_video_seek_ms.store(ms, std::memory_order_relaxed);
    g_video_played_ms.store(ms, std::memory_order_relaxed);
    if (g_video_playing.load(std::memory_order_relaxed)) {
        g_music_playing.store(false, std::memory_order_relaxed);
        g_music_restart_request.fetch_add(1, std::memory_order_relaxed);
        g_video_restart_request.fetch_add(1, std::memory_order_relaxed);
    }
}

static std::string video_audio_cache_path_for(const std::string &source_path) {
    char name[64];
    snprintf(name, sizeof(name), "device_video_%016llx.wav", music_hash_path(source_path));
    return std::string("/tmp/") + name;
}

static bool decode_video_audio_to_wav(const std::string &source_path,
                                      const std::string &wav_path) {
    std::string tmp_path = wav_path + ".tmp";
    unlink(tmp_path.c_str());
    std::string src = shell_quote(source_path);
    std::string tmp = shell_quote(tmp_path);
    std::string cmd = "ffmpeg -nostdin -hide_banner -loglevel error -y -i " +
                      src + " -vn -ac 2 -ar 44100 -acodec pcm_s16le -f wav " + tmp;
    int rc = system(cmd.c_str());
    if (rc == 0 && is_pcm16_wav_file(tmp_path) &&
        rename(tmp_path.c_str(), wav_path.c_str()) == 0)
        return true;
    unlink(tmp_path.c_str());
    return false;
}

static bool prepare_video_audio(const std::string &source_path, std::string *wav_path) {
    std::string path = video_audio_cache_path_for(source_path);
    if (file_exists_nonempty(path) && is_pcm16_wav_file(path)) {
        if (wav_path) *wav_path = path;
        return true;
    }
    set_video_status("Video: decoding audio");
    if (!decode_video_audio_to_wav(source_path, path)) {
        set_video_status("Video: audio decode failed");
        printf("\nVideo: audio decode failed for %s\n", source_path.c_str());
        return false;
    }
    if (wav_path) *wav_path = path;
    return true;
}

static bool video_audio_stop_requested(int restart_id) {
    return !g_video_playing.load(std::memory_order_relaxed) ||
           g_video_restart_request.load(std::memory_order_relaxed) != restart_id;
}

static bool video_audio_pause_requested(void) {
    return false;
}

static void video_audio_progress_update(int played_ms, int duration_ms) {
    (void)played_ms;
    if (duration_ms > 0 && g_video_duration_ms.load(std::memory_order_relaxed) <= 0)
        g_video_duration_ms.store(duration_ms, std::memory_order_relaxed);
}

static void video_audio_status_update(const std::string &status) {
    printf("\n%s\n", status.c_str());
    if (status.find("failed") != std::string::npos ||
        status.find("unsupported") != std::string::npos)
        set_video_status(status);
}

struct VideoAudioArgs {
    std::string wav_path;
    int restart_id = 0;
    int start_ms = 0;
};

static void *video_audio_thread(void *arg) {
    std::unique_ptr<VideoAudioArgs> args((VideoAudioArgs *)arg);
    g_video_audio_active.store(true, std::memory_order_relaxed);
    play_wav_file_common(args->wav_path, args->restart_id, "Video audio",
                         video_audio_stop_requested,
                         video_audio_pause_requested,
                         video_audio_progress_update,
                         video_audio_status_update,
                         args->start_ms,
                         NULL,
                         NULL,
                         &g_music_volume);
    g_video_audio_active.store(false, std::memory_order_relaxed);
    return NULL;
}

static void *video_thread(void *) {
    scan_video_tracks();
    time_t last_scan = time(NULL);

    while (g_running) {
        time_t now = time(NULL);
        if (current_mode() != MODE_LOCK &&
            now - last_scan >= g_video_scan_interval_sec) {
            scan_video_tracks();
            last_scan = now;
        }

        int count = g_video_track_count.load(std::memory_order_relaxed);
        if (count <= 0) {
            usleep(g_video_idle_sleep_us);
            continue;
        }
        if (!g_video_playing.load(std::memory_order_relaxed)) {
            usleep(g_video_idle_sleep_us);
            continue;
        }

        int track_idx = g_video_track.load(std::memory_order_relaxed);
        if (track_idx < 0 || track_idx >= count) {
            g_video_track.store(0, std::memory_order_relaxed);
            track_idx = 0;
        }
        VideoTrack track;
        if (!get_video_track_copy(track_idx, &track)) {
            usleep(g_video_idle_sleep_us);
            continue;
        }

        g_music_playing.store(false, std::memory_order_relaxed);
        int restart_id = g_video_restart_request.load(std::memory_order_relaxed);
        cv::VideoCapture cap(track.source_path);
        if (!cap.isOpened()) {
            set_video_status("Video: open failed");
            printf("\nVideo: open failed: %s\n", track.source_path.c_str());
            g_video_playing.store(false, std::memory_order_relaxed);
            usleep(g_video_idle_sleep_us);
            continue;
        }

        double fps = cap.get(cv::CAP_PROP_FPS);
        if (!isfinite(fps) || fps < 1.0 || fps > 120.0)
            fps = 30.0;
        double frame_count = cap.get(cv::CAP_PROP_FRAME_COUNT);
        int duration_ms = 0;
        if (isfinite(frame_count) && frame_count > 0.0)
            duration_ms = (int)(frame_count * 1000.0 / fps);
        g_video_duration_ms.store(duration_ms, std::memory_order_relaxed);
        int start_ms = g_video_seek_ms.load(std::memory_order_relaxed);
        if (duration_ms > 0)
            start_ms = std::max(0, std::min(duration_ms - 1, start_ms));
        else
            start_ms = std::max(0, start_ms);
        if (start_ms > 0)
            cap.set(cv::CAP_PROP_POS_MSEC, (double)start_ms);
        g_video_played_ms.store(start_ms, std::memory_order_relaxed);

        std::string audio_wav;
        pthread_t audio_tid = 0;
        if (prepare_video_audio(track.source_path, &audio_wav) && !audio_wav.empty()) {
            VideoAudioArgs *args = new VideoAudioArgs();
            args->wav_path = audio_wav;
            args->restart_id = restart_id;
            args->start_ms = start_ms;
            if (pthread_create(&audio_tid, NULL, video_audio_thread, args) != 0) {
                delete args;
                audio_tid = 0;
                set_video_status("Video: audio thread failed");
            }
        }

        set_video_status("Video: playing");
        int frame_sleep_us = std::max(1000, (int)(1000000.0 / fps));
        int fallback_played_ms = start_ms;
        cv::Mat frame;
        while (g_running &&
               g_video_playing.load(std::memory_order_relaxed) &&
               g_video_restart_request.load(std::memory_order_relaxed) == restart_id) {
            if (!cap.read(frame) || frame.empty()) {
                set_video_status("Video: ended");
                g_video_seek_ms.store(0, std::memory_order_relaxed);
                g_video_playing.store(false, std::memory_order_relaxed);
                break;
            }
            {
                std::lock_guard<std::mutex> lock(g_video_frame_mutex);
                g_video_frame_bgr = frame.clone();
            }
            double pos_ms = cap.get(cv::CAP_PROP_POS_MSEC);
            if (isfinite(pos_ms) && pos_ms >= 0.0)
                g_video_played_ms.store((int)pos_ms, std::memory_order_relaxed);
            else {
                fallback_played_ms += frame_sleep_us / 1000;
                g_video_played_ms.store(fallback_played_ms, std::memory_order_relaxed);
            }
            usleep(frame_sleep_us);
        }

        if (audio_tid)
            pthread_join(audio_tid, NULL);
        cap.release();
    }
    return NULL;
}

static void render_music_page(struct drm_dev *drm, int fps) {
    uint8_t *fb = drm->bufs[drm->front ^ 1].map;
    int w = drm->w, h = drm->h, pitch = drm->bufs[0].pitch;

    fill_rect(fb, pitch, 0, 0, w, h, UI_BG);
    draw_page_title(fb, w, h, pitch, "[MUSIC]", UI_GREEN);

    int art = std::min(h - 160, 250);
    int art_x = 28;
    int art_y = 68;
    fill_rect(fb, pitch, art_x, art_y, art, art, 0xFF101820);

    int count = g_music_track_count.load(std::memory_order_relaxed);
    int track = g_music_track.load(std::memory_order_relaxed);
    if (track < 0 || track >= count) track = 0;
    bool playing = g_music_playing.load(std::memory_order_relaxed);
    int volume = g_music_volume.load(std::memory_order_relaxed);
    int played_ms = g_music_played_ms.load(std::memory_order_relaxed);
    int duration_ms = g_music_duration_ms.load(std::memory_order_relaxed);
    int repeat_mode = g_music_repeat_mode.load(std::memory_order_relaxed);

    MusicTrack current_track;
    bool have_track = get_music_track_copy(track, &current_track);

    // 封面只在曲目或尺寸变化时重新读取、缩放，避免 UI 每帧访问磁盘。
    static std::string cached_cover_path;
    static int cached_cover_size = 0;
    static cv::Mat cached_cover_bgr;
    std::string cover_path = have_track ? current_track.cover_path : "";
    if (cover_path != cached_cover_path || art != cached_cover_size) {
        cached_cover_path = cover_path;
        cached_cover_size = art;
        cached_cover_bgr.release();
        if (!cover_path.empty()) {
            cv::Mat original = cv::imread(cover_path, cv::IMREAD_COLOR);
            if (!original.empty())
                cached_cover_bgr = resize_bgr_cover(original, art, art);
        }
    }

    if (!cached_cover_bgr.empty()) {
        draw_bgr_image(fb, w, h, pitch, art_x, art_y, cached_cover_bgr);
    } else {
        draw_string(fb, w, h, pitch,
                    art_x + art / 2 - text_width("AUDIO") / 2,
                    art_y + art / 2 - 8,
                    "AUDIO", UI_GREEN, 0xFF101820);
    }
    draw_rect_border(fb, pitch, art_x, art_y, art, art, UI_GREEN, 3);

    int info_x = art_x + art + 28;
    std::string title = have_track ? current_track.title : "No supported music";
    std::string music_status = get_music_status_text();
    int text_max_w = std::max(80, w - info_x - 32);
    title = fit_text_to_width(title, text_max_w - text_width("Track: "));
    music_status = fit_text_to_width(music_status, text_max_w);
    char line[128];
    snprintf(line, sizeof(line), "Track: %s", title.c_str());
    draw_string(fb, w, h, pitch, info_x, 82, line, UI_TEXT, UI_BG);
    snprintf(line, sizeof(line), "State: %s", playing ? "PLAYING" : "PAUSED");
    draw_string(fb, w, h, pitch, info_x, 110, line,
                playing ? UI_GREEN : UI_GRAY, UI_BG);
    snprintf(line, sizeof(line), "Volume: %d%%  Tracks:%d  Mode:%s",
             volume, count, music_repeat_mode_label(repeat_mode));
    draw_string(fb, w, h, pitch, info_x, 138, line, UI_GRAY, UI_BG);
    draw_string(fb, w, h, pitch, info_x, 166,
                music_status.c_str(), UI_YELLOW, UI_BG);

    MusicRects mr = get_music_rects(w, h);
    int bar_x = mr.progress.x;
    int bar_y = mr.progress.y + 8;
    int bar_w = mr.progress.w;
    int progress_w = 0;
    if (duration_ms > 0)
        progress_w = std::min(bar_w, std::max(0, bar_w * played_ms / duration_ms));
    fill_rect(fb, pitch, bar_x, bar_y, bar_w, 8, 0xFF444444);
    fill_rect(fb, pitch, bar_x, bar_y, progress_w, 8, UI_GREEN);
    snprintf(line, sizeof(line), "%02d:%02d / %02d:%02d",
             played_ms / 60000, (played_ms / 1000) % 60,
             duration_ms / 60000, (duration_ms / 1000) % 60);
    draw_string(fb, w, h, pitch, bar_x, bar_y + 18, line, UI_GRAY, UI_BG);

    draw_button(fb, w, h, pitch, mr.prev.x, mr.prev.y, mr.prev.w, mr.prev.h,
                "PREV", false, UI_GREEN);
    draw_button(fb, w, h, pitch, mr.play.x, mr.play.y, mr.play.w, mr.play.h,
                playing ? "PAUSE" : "PLAY", playing, UI_GREEN);
    draw_button(fb, w, h, pitch, mr.next.x, mr.next.y, mr.next.w, mr.next.h,
                "NEXT", false, UI_GREEN);
    draw_button(fb, w, h, pitch, mr.vol_down.x, mr.vol_down.y,
                mr.vol_down.w, mr.vol_down.h, "VOL-", false, UI_GREEN);
    draw_button(fb, w, h, pitch, mr.vol_up.x, mr.vol_up.y,
                mr.vol_up.w, mr.vol_up.h, "VOL+", false, UI_GREEN);
    draw_button(fb, w, h, pitch, mr.mode.x, mr.mode.y, mr.mode.w, mr.mode.h,
                music_repeat_mode_label(repeat_mode),
                repeat_mode != MUSIC_SEQUENCE, UI_GREEN);

    char status[96];
    snprintf(status, sizeof(status), "%d FPS  swipe left/right to switch pages", fps);
    draw_string(fb, w, h, pitch, 18, h - 58, status, UI_GRAY, UI_BG);
    draw_page_footer(fb, w, h, pitch);
    draw_safety_alarm_overlay(fb, w, h, pitch);
}

static void render_video_page(struct drm_dev *drm, int fps) {
    (void)fps;
    uint8_t *fb = drm->bufs[drm->front ^ 1].map;
    int w = drm->w, h = drm->h, pitch = drm->bufs[0].pitch;

    fill_rect(fb, pitch, 0, 0, w, h, UI_BG);

    int count = g_video_track_count.load(std::memory_order_relaxed);
    int track = g_video_track.load(std::memory_order_relaxed);
    if (track < 0 || track >= count) track = 0;
    bool playing = g_video_playing.load(std::memory_order_relaxed);
    int played_ms = g_video_played_ms.load(std::memory_order_relaxed);
    int duration_ms = g_video_duration_ms.load(std::memory_order_relaxed);
    std::string title = get_video_track_title(track);

    // 顶部只显示当前视频名称，不再显示页名、时钟、状态、音频状态和 FPS。
    fill_rect(fb, pitch, 0, 0, w, 36, 0xFF1A1A2E);
    title = path_without_extension(title);
    title = fit_text_to_width(title, w - 32);
    draw_string(fb, w, h, pitch,
                (w - text_width(title.c_str())) / 2, 10,
                title.c_str(), UI_TEXT, 0xFF1A1A2E);

    VideoRects vr = get_video_rects(w, h);
    int video_x = 10;
    int video_y = 40;
    int video_w = w - 20;
    int video_h = std::max(120, vr.progress.y - video_y - 8);
    fill_rect(fb, pitch, video_x, video_y, video_w, video_h, 0xFF000000);

    cv::Mat frame;
    {
        std::lock_guard<std::mutex> lock(g_video_frame_mutex);
        if (!g_video_frame_bgr.empty())
            frame = g_video_frame_bgr.clone();
    }
    if (!frame.empty()) {
        // contain 模式：保持原始比例，在不裁剪视频内容的前提下放到最大。
        int draw_w = video_w;
        int draw_h = video_h;
        double src_aspect = (double)frame.cols / std::max(1, frame.rows);
        double dst_aspect = (double)video_w / std::max(1, video_h);
        if (src_aspect > dst_aspect)
            draw_h = std::max(1, (int)(video_w / src_aspect));
        else
            draw_w = std::max(1, (int)(video_h * src_aspect));
        int draw_x = video_x + (video_w - draw_w) / 2;
        int draw_y = video_y + (video_h - draw_h) / 2;
        cv::Mat resized;
        cv::resize(frame, resized, cv::Size(draw_w, draw_h),
                   0.0, 0.0, cv::INTER_LINEAR);
        draw_bgr_image(fb, w, h, pitch, draw_x, draw_y, resized);
    }
    draw_rect_border(fb, pitch, video_x, video_y, video_w, video_h,
                     UI_ACCENT, 1);

    // 视频下方仅保留进度条，不绘制时间、状态或提示文字。
    int bar_x = vr.progress.x;
    int bar_y = vr.progress.y + 8;
    int bar_w = vr.progress.w;
    int progress_w = 0;
    if (duration_ms > 0)
        progress_w = std::min(bar_w,
                              std::max(0, bar_w * played_ms / duration_ms));
    fill_rect(fb, pitch, bar_x, bar_y, bar_w, 8, 0xFF444444);
    fill_rect(fb, pitch, bar_x, bar_y, progress_w, 8, UI_ACCENT);

    draw_button(fb, w, h, pitch, vr.prev.x, vr.prev.y, vr.prev.w, vr.prev.h,
                "PREV", false, UI_ACCENT);
    draw_button(fb, w, h, pitch, vr.play.x, vr.play.y, vr.play.w, vr.play.h,
                playing ? "PAUSE" : "PLAY", playing, UI_ACCENT);
    draw_button(fb, w, h, pitch, vr.next.x, vr.next.y, vr.next.w, vr.next.h,
                "NEXT", false, UI_ACCENT);

    draw_page_footer(fb, w, h, pitch);
    draw_safety_alarm_overlay(fb, w, h, pitch);
}

static double nav_world_px_for_zoom(int zoom);
static void nav_latlon_to_world(double lat, double lon, int zoom,
                                double *x, double *y);
static std::string nav_make_direct_polyline(double origin_lat, double origin_lon,
                                            double dest_lat, double dest_lon);

static bool nav_parse_polyline_point(const char **cursor,
                                     double *lat, double *lon) {
    if (!cursor || !*cursor) return false;
    const char *p = *cursor;
    while (*p == ';' || isspace((unsigned char)*p)) p++;
    if (!*p) {
        *cursor = p;
        return false;
    }

    char *end = NULL;
    double parsed_lon = strtod(p, &end);
    if (end == p || *end != ',') {
        *cursor = p + 1;
        return false;
    }
    p = end + 1;
    double parsed_lat = strtod(p, &end);
    if (end == p) {
        *cursor = p + 1;
        return false;
    }

    *lat = parsed_lat;
    *lon = parsed_lon;
    *cursor = end;
    return fabs(parsed_lat) <= 90.0 && fabs(parsed_lon) <= 180.0;
}

static void nav_visual_center_for_drag(double center_lat, double center_lon,
                                       int drag_offset_x, int drag_offset_y,
                                       bool dragging,
                                       double *visual_lat,
                                       double *visual_lon);

static void draw_nav_route_overlay(uint8_t *fb, int fw, int fh, int pitch,
                                   int map_x, int map_y, int map_w, int map_h,
                                   int drag_offset_x, int drag_offset_y,
                                   double center_lat, double center_lon,
                                   const std::string &polyline) {
    if (polyline.empty() || map_w <= 0 || map_h <= 0)
        return;

    int zoom = clamp_nav_zoom(g_nav_zoom.load(std::memory_order_relaxed));
    double center_x = 0.0, center_y = 0.0;
    nav_latlon_to_world(center_lat, center_lon, zoom, &center_x, &center_y);
    double world = nav_world_px_for_zoom(zoom);

    const char *cursor = polyline.c_str();
    bool have_prev = false;
    double prev_x = 0.0, prev_y = 0.0;
    int drawn_segments = 0;

    while (*cursor && drawn_segments < 1400) {
        double lat = 0.0, lon = 0.0;
        if (!nav_parse_polyline_point(&cursor, &lat, &lon))
            continue;

        double world_x = 0.0, world_y = 0.0;
        nav_latlon_to_world(lat, lon, zoom, &world_x, &world_y);
        double dx = world_x - center_x;
        if (dx > world / 2.0) dx -= world;
        if (dx < -world / 2.0) dx += world;
        double sx = map_x + map_w / 2.0 + dx + drag_offset_x;
        double sy = map_y + map_h / 2.0 + (world_y - center_y) + drag_offset_y;

        if (have_prev) {
            draw_thick_line_clipped(fb, fw, fh, pitch, map_x, map_y, map_w, map_h,
                                    prev_x, prev_y, sx, sy, 0xD0000000, 9);
            draw_thick_line_clipped(fb, fw, fh, pitch, map_x, map_y, map_w, map_h,
                                    prev_x, prev_y, sx, sy, 0xFF009DFF, 5);
            drawn_segments++;
        }
        prev_x = sx;
        prev_y = sy;
        have_prev = true;
    }
}

static bool nav_project_to_screen(double lat, double lon,
                                  double center_lat, double center_lon,
                                  int map_x, int map_y, int map_w, int map_h,
                                  int drag_offset_x, int drag_offset_y,
                                  double *sx, double *sy) {
    int zoom = clamp_nav_zoom(g_nav_zoom.load(std::memory_order_relaxed));
    double center_x = 0.0, center_y = 0.0;
    double world_x = 0.0, world_y = 0.0;
    nav_latlon_to_world(center_lat, center_lon, zoom, &center_x, &center_y);
    nav_latlon_to_world(lat, lon, zoom, &world_x, &world_y);
    double world = nav_world_px_for_zoom(zoom);
    double dx = world_x - center_x;
    if (dx > world / 2.0) dx -= world;
    if (dx < -world / 2.0) dx += world;
    *sx = map_x + map_w / 2.0 + dx + drag_offset_x;
    *sy = map_y + map_h / 2.0 + (world_y - center_y) + drag_offset_y;
    return *sx >= map_x - 32 && *sx <= map_x + map_w + 32 &&
           *sy >= map_y - 32 && *sy <= map_y + map_h + 32;
}

static void draw_nav_marker(uint8_t *fb, int fw, int fh, int pitch,
                            int map_x, int map_y, int map_w, int map_h,
                            double sx, double sy,
                            uint32_t color, const char *label) {
    int x = (int)lround(sx);
    int y = (int)lround(sy);
    fill_rect_clipped(fb, fw, fh, pitch, x - 7, y - 7, 15, 15, 0xD0000000);
    fill_rect_clipped(fb, fw, fh, pitch, x - 5, y - 5, 11, 11, color);
    if (x - 7 >= map_x && x + 7 < map_x + map_w &&
        y - 7 >= map_y && y + 7 < map_y + map_h) {
        draw_rect_border(fb, pitch, x - 7, y - 7, 15, 15, UI_TEXT, 1);
    }
    if (label && label[0]) {
        int lx = std::max(map_x + 4, std::min(map_x + map_w - text_width(label) - 6, x + 10));
        int ly = std::max(map_y + 4, std::min(map_y + map_h - 20, y - 8));
        fill_rect(fb, pitch, lx - 3, ly - 2,
                  std::min(map_w, text_width(label) + 6), 20, 0xB0000000);
        draw_string(fb, fw, fh, pitch, lx, ly, label, color, 0xB0000000);
    }
}

static void draw_nav_offline_grid(uint8_t *fb, int fw, int fh, int pitch,
                                  int map_x, int map_y, int map_w, int map_h,
                                  double center_lat, double center_lon) {
    fill_rect(fb, pitch, map_x, map_y, map_w, map_h, 0xFF14212A);
    for (int x = map_x + 32; x < map_x + map_w; x += 64)
        fill_rect(fb, pitch, x, map_y + 1, 1, map_h - 2, 0xFF263846);
    for (int y = map_y + 32; y < map_y + map_h; y += 64)
        fill_rect(fb, pitch, map_x + 1, y, map_w - 2, 1, 0xFF263846);
    for (int x = map_x + 64; x < map_x + map_w; x += 192)
        fill_rect(fb, pitch, x, map_y + 1, 2, map_h - 2, 0xFF324B5C);
    for (int y = map_y + 64; y < map_y + map_h; y += 192)
        fill_rect(fb, pitch, map_x + 1, y, map_w - 2, 2, 0xFF324B5C);

    char center[128];
    snprintf(center, sizeof(center), "OFFLINE MAP  GCJ %.5f, %.5f",
             center_lat, center_lon);
    draw_string(fb, fw, fh, pitch, map_x + 20, map_y + map_h - 26,
                center, UI_GRAY, 0xFF14212A);
}

static const char *nav_tile_dir_path(void) {
    const char *env = getenv("NAV_TILE_DIR");
    return (env && env[0]) ? env : "/home/srtp/spacemit_ai/main/map_tiles";
}

static std::string nav_join_tile_path(const char *dir, int z, int x, int y,
                                      const char *ext) {
    char path[PATH_MAX];
    snprintf(path, sizeof(path), "%s/%d/%d/%d.%s", dir, z, x, y, ext);
    return std::string(path);
}

static const cv::Mat &nav_load_tile_cached(const std::string &path) {
    static std::unordered_map<std::string, cv::Mat> cache;
    auto it = cache.find(path);
    if (it != cache.end())
        return it->second;

    if (cache.size() > 512)
        cache.clear();

    cv::Mat img = cv::imread(path, cv::IMREAD_COLOR);
    auto inserted = cache.emplace(path, img);
    return inserted.first->second;
}

static bool nav_find_tile_path(int z, int x, int y, std::string *path) {
    const char *dir = nav_tile_dir_path();
    static const char *exts[] = {"png", "jpg", "jpeg", NULL};
    for (int i = 0; exts[i]; i++) {
        std::string candidate = nav_join_tile_path(dir, z, x, y, exts[i]);
        struct stat st;
        if (stat(candidate.c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
            *path = candidate;
            return true;
        }
    }
    return false;
}

static int draw_nav_offline_tiles(uint8_t *fb, int fw, int fh, int pitch,
                                  int map_x, int map_y, int map_w, int map_h,
                                  int drag_offset_x, int drag_offset_y,
                                  double center_lat, double center_lon) {
    int zoom = clamp_nav_zoom(g_nav_zoom.load(std::memory_order_relaxed));
    double center_x = 0.0, center_y = 0.0;
    nav_latlon_to_world(center_lat, center_lon, zoom, &center_x, &center_y);

    const int tile_px = 256;
    int tile_count = 1 << zoom;
    int start_x = (int)floor((center_x - map_w / 2.0 - drag_offset_x) / tile_px) - 1;
    int end_x = (int)floor((center_x + map_w / 2.0 - drag_offset_x) / tile_px) + 1;
    int start_y = (int)floor((center_y - map_h / 2.0 - drag_offset_y) / tile_px) - 1;
    int end_y = (int)floor((center_y + map_h / 2.0 - drag_offset_y) / tile_px) + 1;

    int drawn = 0;
    for (int ty = start_y; ty <= end_y; ty++) {
        if (ty < 0 || ty >= tile_count)
            continue;
        for (int tx = start_x; tx <= end_x; tx++) {
            int wrapped_tx = tx;
            while (wrapped_tx < 0) wrapped_tx += tile_count;
            while (wrapped_tx >= tile_count) wrapped_tx -= tile_count;

            std::string path;
            if (!nav_find_tile_path(zoom, wrapped_tx, ty, &path))
                continue;

            const cv::Mat &tile = nav_load_tile_cached(path);
            if (tile.empty())
                continue;

            int screen_x = (int)lround(map_x + map_w / 2.0 +
                                       tx * tile_px - center_x + drag_offset_x);
            int screen_y = (int)lround(map_y + map_h / 2.0 +
                                       ty * tile_px - center_y + drag_offset_y);
            draw_bgr_image_clipped(fb, fw, fh, pitch, screen_x, screen_y,
                                   tile, map_x, map_y, map_w, map_h);
            drawn++;
        }
    }
    return drawn;
}

static void render_nav_page(struct drm_dev *drm, int fps) {
    uint8_t *fb = drm->bufs[drm->front ^ 1].map;
    int w = drm->w, h = drm->h, pitch = drm->bufs[0].pitch;

    Rect map_rect = get_nav_map_rect(w, h);
    int map_x = map_rect.x;
    int map_y = map_rect.y;
    int map_w = map_rect.w;
    int map_h = map_rect.h;
    cv::Mat nav_map;
    cv::Mat nav_layer;
    unsigned long long nav_map_generation = 0;
    bool nav_map_has_route_path = false;
    bool nav_map_has_amap_overlay = false;
    bool nav_layer_dirty = false;
    int drag_offset_x = 0;
    int drag_offset_y = 0;
    double zoom_preview_scale = 1.0;
    bool dragging = false;
    bool gcj_center_valid = false;
    double gcj_center_lat = 0.0;
    double gcj_center_lon = 0.0;
    bool vehicle_gcj_valid = false;
    double vehicle_gcj_lat = 0.0;
    double vehicle_gcj_lon = 0.0;
    bool dest_gcj_valid = false;
    double dest_gcj_lat = 0.0;
    double dest_gcj_lon = 0.0;
    std::string route_polyline;
    double route_distance_m = 0.0;
    double route_duration_s = 0.0;
    bool route_valid = false;
    bool has_map = false;
    {
        std::lock_guard<std::mutex> lock(g_nav_map_mutex);
        nav_map = g_nav_map_bgr;
        nav_layer = g_nav_layer_argb;
        nav_map_generation = g_nav_map_generation;
        nav_map_has_route_path = g_nav_map_has_route_path;
        nav_map_has_amap_overlay = g_nav_map_has_amap_overlay;
        nav_layer_dirty = g_nav_layer_dirty;
        drag_offset_x = g_nav_drag_offset_x;
        drag_offset_y = g_nav_drag_offset_y;
        zoom_preview_scale = g_nav_zoom_preview_scale;
        dragging = g_nav_dragging;
        gcj_center_valid = g_nav_gcj_center_valid;
        gcj_center_lat = g_nav_gcj_center_lat;
        gcj_center_lon = g_nav_gcj_center_lon;
        vehicle_gcj_valid = g_nav_vehicle_gcj_valid;
        vehicle_gcj_lat = g_nav_vehicle_gcj_lat;
        vehicle_gcj_lon = g_nav_vehicle_gcj_lon;
        dest_gcj_valid = g_nav_dest_gcj_valid;
        dest_gcj_lat = g_nav_dest_gcj_lat;
        dest_gcj_lon = g_nav_dest_gcj_lon;
        route_polyline = g_nav_route_polyline;
        route_distance_m = g_nav_route_distance_m;
        route_duration_s = g_nav_route_duration_s;
        route_valid = g_nav_route_valid;
    }
    int render_zoom = clamp_nav_zoom(g_nav_zoom.load(std::memory_order_relaxed));
    bool allow_local_overlay = !g_nav_staticmap_enabled;
    bool lightweight_drag_frame =
        dragging &&
        !nav_map.empty() &&
        !nav_layer.empty() &&
        nav_layer.type() == CV_8UC4 &&
        nav_layer.cols == nav_map.cols &&
        nav_layer.rows == nav_map.rows;

    if (!lightweight_drag_frame) {
        fill_rect(fb, pitch, 0, 0, w, h, UI_BG);
        draw_page_title(fb, w, h, pitch, "[NAV]", UI_ACCENT);
    }
    fill_rect(fb, pitch, map_x, map_y, map_w, map_h, 0xFF18222A);
    draw_rect_border(fb, pitch, map_x, map_y, map_w, map_h, UI_ACCENT, 3);

    double visual_center_lat = gcj_center_lat;
    double visual_center_lon = gcj_center_lon;
    if (gcj_center_valid) {
        nav_visual_center_for_drag(gcj_center_lat, gcj_center_lon,
                                   drag_offset_x, drag_offset_y, dragging,
                                   &visual_center_lat, &visual_center_lon);
    }
    bool overlay_drawn_in_layer = false;
    if (!nav_map.empty()) {
        int crop_x = std::max(0, (nav_map.cols - map_w) / 2);
        int crop_y = std::max(0, (nav_map.rows - map_h) / 2);
        bool layer_matches_map =
            !nav_layer.empty() &&
            nav_layer.type() == CV_8UC4 &&
            nav_layer.cols == nav_map.cols &&
            nav_layer.rows == nav_map.rows;
        bool layer_signature_matches = false;
        {
            std::lock_guard<std::mutex> lock(g_nav_map_mutex);
            layer_signature_matches =
                g_nav_layer_signature_valid &&
                g_nav_layer_map_generation == nav_map_generation &&
                g_nav_layer_zoom == render_zoom &&
                fabs(g_nav_layer_center_lat - gcj_center_lat) < 0.000001 &&
                fabs(g_nav_layer_center_lon - gcj_center_lon) < 0.000001 &&
                g_nav_layer_route_valid == route_valid &&
                g_nav_layer_route_polyline == route_polyline &&
                g_nav_layer_map_has_route_path == nav_map_has_route_path &&
                g_nav_layer_map_has_amap_overlay == nav_map_has_amap_overlay;
        }
        bool can_use_cached_layer =
            layer_matches_map &&
            ((layer_signature_matches && !nav_layer_dirty) || dragging);

        if (!can_use_cached_layer) {
            cv::Mat layer(nav_map.rows, nav_map.cols, CV_8UC4);
            fill_rect(layer.data, (int)layer.step, 0, 0,
                      layer.cols, layer.rows, 0xFF18222A);
            draw_bgr_image_clipped(layer.data, layer.cols, layer.rows, (int)layer.step,
                                   0, 0, nav_map, 0, 0, layer.cols, layer.rows);

            if (allow_local_overlay &&
                route_valid && gcj_center_valid && !route_polyline.empty() &&
                !nav_map_has_route_path) {
                draw_nav_route_overlay(layer.data, layer.cols, layer.rows, (int)layer.step,
                                       0, 0, layer.cols, layer.rows,
                                       0, 0, gcj_center_lat, gcj_center_lon,
                                       route_polyline);
            }

            if (allow_local_overlay && gcj_center_valid) {
                double sx = 0.0, sy = 0.0;
                if (!route_valid && vehicle_gcj_valid && dest_gcj_valid) {
                    std::string direct = nav_make_direct_polyline(vehicle_gcj_lat, vehicle_gcj_lon,
                                                                  dest_gcj_lat, dest_gcj_lon);
                    draw_nav_route_overlay(layer.data, layer.cols, layer.rows, (int)layer.step,
                                           0, 0, layer.cols, layer.rows,
                                           0, 0, gcj_center_lat, gcj_center_lon,
                                           direct);
                }
                if (dest_gcj_valid &&
                    nav_project_to_screen(dest_gcj_lat, dest_gcj_lon,
                                          gcj_center_lat, gcj_center_lon,
                                          0, 0, layer.cols, layer.rows,
                                          0, 0, &sx, &sy)) {
                    draw_nav_marker(layer.data, layer.cols, layer.rows, (int)layer.step,
                                    0, 0, layer.cols, layer.rows,
                                    sx, sy, UI_GREEN, "DEST");
                }
                if (vehicle_gcj_valid &&
                    nav_project_to_screen(vehicle_gcj_lat, vehicle_gcj_lon,
                                          gcj_center_lat, gcj_center_lon,
                                          0, 0, layer.cols, layer.rows,
                                          0, 0, &sx, &sy)) {
                    draw_nav_marker(layer.data, layer.cols, layer.rows, (int)layer.step,
                                    0, 0, layer.cols, layer.rows,
                                    sx, sy, UI_RED, "CAR");
                }
            }
            {
                std::lock_guard<std::mutex> lock(g_nav_map_mutex);
                g_nav_layer_argb = layer;
                g_nav_layer_dirty = false;
                g_nav_layer_signature_valid = true;
                g_nav_layer_map_generation = nav_map_generation;
                g_nav_layer_zoom = render_zoom;
                g_nav_layer_center_lat = gcj_center_lat;
                g_nav_layer_center_lon = gcj_center_lon;
                g_nav_layer_route_polyline = route_polyline;
                g_nav_layer_route_valid = route_valid;
                g_nav_layer_map_has_route_path = nav_map_has_route_path;
                g_nav_layer_map_has_amap_overlay = nav_map_has_amap_overlay;
                nav_layer = g_nav_layer_argb;
            }
        }

        if (!nav_layer.empty() &&
            nav_layer.cols == nav_map.cols &&
            nav_layer.rows == nav_map.rows) {
            if (fabs(zoom_preview_scale - 1.0) > 0.001) {
                draw_argb_image_scaled_center_clipped(
                    fb, w, h, pitch,
                    map_x + map_w / 2 + drag_offset_x,
                    map_y + map_h / 2 + drag_offset_y,
                    nav_layer, zoom_preview_scale,
                    map_x, map_y, map_w, map_h);
            } else {
                draw_argb_image_clipped(fb, w, h, pitch,
                                        map_x - crop_x + drag_offset_x,
                                        map_y - crop_y + drag_offset_y,
                                        nav_layer, map_x, map_y, map_w, map_h);
            }
            overlay_drawn_in_layer = true;
        } else {
            draw_bgr_image_clipped(fb, w, h, pitch,
                                   map_x - crop_x + drag_offset_x,
                                   map_y - crop_y + drag_offset_y,
                                   nav_map, map_x, map_y, map_w, map_h);
        }
        has_map = true;
    }

    if (!has_map && gcj_center_valid) {
        for (int x = map_x + 40; x < map_x + map_w; x += 80)
            fill_rect(fb, pitch, x, map_y + 1, 1, map_h - 2, 0xFF263846);
        for (int y = map_y + 40; y < map_y + map_h; y += 60)
            fill_rect(fb, pitch, map_x + 1, y, map_w - 2, 1, 0xFF263846);
        draw_string(fb, w, h, pitch, map_x + 20, map_y + 18,
                    "Loading AMap image", UI_TEXT, 0xFF18222A);
    } else if (!has_map) {
        for (int x = map_x + 40; x < map_x + map_w; x += 80)
            fill_rect(fb, pitch, x, map_y + 1, 1, map_h - 2, 0xFF263846);
        for (int y = map_y + 40; y < map_y + map_h; y += 60)
            fill_rect(fb, pitch, map_x + 1, y, map_w - 2, 1, 0xFF263846);
        draw_string(fb, w, h, pitch, map_x + 20, map_y + 18,
                    "AMap static map", UI_TEXT, 0xFF18222A);
    }

    if (allow_local_overlay &&
        !overlay_drawn_in_layer &&
        route_valid && gcj_center_valid && !route_polyline.empty() &&
        (!has_map || !nav_map_has_route_path)) {
        draw_nav_route_overlay(fb, w, h, pitch, map_x, map_y, map_w, map_h,
                               drag_offset_x, drag_offset_y,
                               visual_center_lat, visual_center_lon,
                               route_polyline);
    }

    if (allow_local_overlay && !overlay_drawn_in_layer && gcj_center_valid) {
        double sx = 0.0, sy = 0.0;
        if (!route_valid && vehicle_gcj_valid && dest_gcj_valid) {
            std::string direct = nav_make_direct_polyline(vehicle_gcj_lat, vehicle_gcj_lon,
                                                          dest_gcj_lat, dest_gcj_lon);
            draw_nav_route_overlay(fb, w, h, pitch, map_x, map_y, map_w, map_h,
                                   drag_offset_x, drag_offset_y,
                                   visual_center_lat, visual_center_lon,
                                   direct);
        }
        if (dest_gcj_valid &&
            nav_project_to_screen(dest_gcj_lat, dest_gcj_lon,
                                  visual_center_lat, visual_center_lon,
                                  map_x, map_y, map_w, map_h,
                                  drag_offset_x, drag_offset_y, &sx, &sy)) {
            draw_nav_marker(fb, w, h, pitch, map_x, map_y, map_w, map_h,
                            sx, sy, UI_GREEN, "DEST");
        }
        if (vehicle_gcj_valid &&
            nav_project_to_screen(vehicle_gcj_lat, vehicle_gcj_lon,
                                  visual_center_lat, visual_center_lon,
                                  map_x, map_y, map_w, map_h,
                                  drag_offset_x, drag_offset_y, &sx, &sy)) {
            draw_nav_marker(fb, w, h, pitch, map_x, map_y, map_w, map_h,
                            sx, sy, UI_RED, "CAR");
        }
    }

    char nav_line[160];
    if (route_distance_m > 0.0) {
        double eta_min = route_duration_s > 1.0
                             ? route_duration_s / 60.0
                             : std::max(1.0, route_distance_m / (35.0 * 1000.0 / 3600.0) / 60.0);
        if (route_distance_m < 1000.0) {
            snprintf(nav_line, sizeof(nav_line), "%.0f m  ETA %.0f min",
                     route_distance_m, eta_min);
        } else {
            snprintf(nav_line, sizeof(nav_line), "%.1f km  ETA %.0f min",
                     route_distance_m / 1000.0, eta_min);
        }
    } else if (dest_gcj_valid) {
        snprintf(nav_line, sizeof(nav_line), "Planning route");
    } else {
        snprintf(nav_line, sizeof(nav_line), "Set destination");
    }
    fill_rect(fb, pitch, map_x + 8, map_y + 8,
              std::min(map_w - 16, text_width(nav_line) + 12), 24, 0xC0000000);
    draw_string(fb, w, h, pitch, map_x + 14, map_y + 12,
                nav_line, route_distance_m > 0.0 ? UI_GREEN : UI_YELLOW, 0xC0000000);

    if (!lightweight_drag_frame) {
    GPS_Data gps = {0};
    LocationSnapshot loc;
    {
        std::lock_guard<std::mutex> lock(g_sensor_mutex);
        gps = g_gps;
        loc = current_location_locked(time(NULL));
    }

    char line[128];
    if (loc.gps_fresh) {
        snprintf(line, sizeof(line), "GPS %.6f, %.6f  %.1f km/h  sat:%d",
                 gps.latitude, gps.longitude, gps.speed, gps.satellites);
    } else if (loc.netloc_valid) {
        snprintf(line, sizeof(line), "NET/API %.6f, %.6f  GPS age:%ds",
                 loc.lat, loc.lon, loc.gps_age_sec < 0 ? 0 : loc.gps_age_sec);
    } else {
        snprintf(line, sizeof(line), "Location: waiting for GPS / network");
    }
    draw_string(fb, w, h, pitch, 18, h - 82, line, UI_TEXT, UI_BG);
    TripState trip;
    {
        std::lock_guard<std::mutex> lock(g_trip_mutex);
        trip = g_trip_state;
    }
    snprintf(line, sizeof(line), "Trip %.1f km  pts:%d  vmax:%.1f km/h",
             trip.total_distance_m / 1000.0,
             trip.points,
             trip.max_speed_kmh);
    draw_string(fb, w, h, pitch, 18, h - 104, line,
                trip.active ? UI_GREEN : UI_GRAY, UI_BG);

    char status[96];
    snprintf(status, sizeof(status), "%d FPS  camera/yolo parked on nav page", fps);
    draw_string(fb, w, h, pitch, 18, h - 58, status, UI_GRAY, UI_BG);
    NavRects nr = get_nav_rects(w, h);
    draw_button(fb, w, h, pitch, nr.zoom_out.x, nr.zoom_out.y, nr.zoom_out.w, nr.zoom_out.h,
                "ZOOM-", false, UI_ACCENT);
    draw_button(fb, w, h, pitch, nr.refresh.x, nr.refresh.y, nr.refresh.w, nr.refresh.h,
                "CENTER", false, UI_ACCENT);
    draw_button(fb, w, h, pitch, nr.zoom_in.x, nr.zoom_in.y, nr.zoom_in.w, nr.zoom_in.h,
                "ZOOM+", false, UI_ACCENT);
    draw_page_footer(fb, w, h, pitch);
    }
    draw_safety_alarm_overlay(fb, w, h, pitch);
}

static void render_app(struct drm_dev *drm, uint8_t *cam_buf,
                       int cam_idx, const std::vector<Detection> &dets,
                       int fps, bool yolo_ok, const VisionPolicy &policy) {
    switch (current_page()) {
        case PAGE_MUSIC:
            render_music_page(drm, fps);
            break;
        case PAGE_VIDEO:
            render_video_page(drm, fps);
            break;
        case PAGE_NAV:
            render_nav_page(drm, fps);
            break;
        case PAGE_CAMERA:
        default:
            render_camera_page(drm, cam_buf, cam_idx, dets, fps, yolo_ok, policy);
            break;
    }
}

// ============================================================================
// GPS 线程
// ============================================================================
static double deg_to_rad(double deg) {
    return deg * 3.14159265358979323846 / 180.0;
}

static double haversine_m(double lat1, double lon1, double lat2, double lon2) {
    const double earth_m = 6371000.0;
    double dlat = deg_to_rad(lat2 - lat1);
    double dlon = deg_to_rad(lon2 - lon1);
    double a = sin(dlat / 2.0) * sin(dlat / 2.0) +
               cos(deg_to_rad(lat1)) * cos(deg_to_rad(lat2)) *
               sin(dlon / 2.0) * sin(dlon / 2.0);
    double c = 2.0 * atan2(sqrt(a), sqrt(std::max(0.0, 1.0 - a)));
    return earth_m * c;
}

static void append_trip_log_point(const TripState &trip, const GPS_Data &gps) {
    if (g_trip_log_file.empty())
        return;
    FILE *fp = fopen(g_trip_log_file.c_str(), "a+");
    if (!fp)
        return;
    fseek(fp, 0, SEEK_END);
    if (ftell(fp) == 0)
        fprintf(fp, "timestamp,lat,lon,speed_kmh,alt_m,total_distance_m,points\n");
    fprintf(fp, "%ld,%.7f,%.7f,%.2f,%.1f,%.2f,%d\n",
            (long)trip.last_ts,
            gps.latitude,
            gps.longitude,
            gps.speed,
            gps.altitude,
            trip.total_distance_m,
            trip.points);
    fclose(fp);
}

static void reset_trip_state(void) {
    std::lock_guard<std::mutex> lock(g_trip_mutex);
    g_trip_state = TripState();
}

static void update_trip_from_gps(const GPS_Data &gps) {
    if (!g_trip_enabled || !gps.valid)
        return;
    time_t now = time(NULL);
    bool should_log = false;
    TripState log_trip;
    {
        std::lock_guard<std::mutex> lock(g_trip_mutex);
        if (!g_trip_state.active) {
            g_trip_state.active = true;
            g_trip_state.points = 1;
            g_trip_state.start_lat = gps.latitude;
            g_trip_state.start_lon = gps.longitude;
            g_trip_state.last_lat = gps.latitude;
            g_trip_state.last_lon = gps.longitude;
            g_trip_state.start_ts = now;
            g_trip_state.last_ts = now;
            g_trip_state.max_speed_kmh = std::max(0.0, (double)gps.speed);
            g_trip_state.last_log_ts = now;
            log_trip = g_trip_state;
            should_log = true;
        } else {
            g_trip_state.max_speed_kmh =
                std::max(g_trip_state.max_speed_kmh, std::max(0.0, (double)gps.speed));
            double delta_m = haversine_m(g_trip_state.last_lat, g_trip_state.last_lon,
                                         gps.latitude, gps.longitude);
            if (delta_m < g_trip_min_distance_m)
                return;

            g_trip_state.total_distance_m += delta_m;
            g_trip_state.last_lat = gps.latitude;
            g_trip_state.last_lon = gps.longitude;
            g_trip_state.last_ts = now;
            g_trip_state.points++;
            if (now - g_trip_state.last_log_ts >= g_trip_log_interval_sec) {
                g_trip_state.last_log_ts = now;
                log_trip = g_trip_state;
                should_log = true;
            }
        }
    }
    if (should_log)
        append_trip_log_point(log_trip, gps);
}

static void *gps_thread(void *arg) {
    int fd = gps_init(GPS_DEV);
    if (fd < 0) {
        fprintf(stderr, "[GPS] init failed\n");
        return NULL;
    }
    while (g_running) {
        if (current_mode() == MODE_LOCK) {
            usleep(200000);
            continue;
        }
        GPS_Data data = {0};
        if (gps_read(fd, &data) == 0) {
            {
                std::lock_guard<std::mutex> lock(g_sensor_mutex);
                g_gps = data;
                g_gps_last_update_ts = time(NULL);
            }
            update_trip_from_gps(data);
        }
        usleep(10000); // 10ms
    }
    gps_close(fd);
    return NULL;
}

// ============================================================================
// IMU 线程
// ============================================================================
static void *imu_thread(void *arg) {
    int fd = imu_init(I2C_DEV);
    if (fd < 0) {
        fprintf(stderr, "[IMU] init failed\n");
        return NULL;
    }
    while (g_running) {
        bool low_power = current_mode() == MODE_LOCK;
        IMU_Data data = {0};
        if (imu_read(fd, &data) == 0) {
            {
                std::lock_guard<std::mutex> lock(g_sensor_mutex);
                g_imu = data;
            }
            evaluate_imu_safety_event(data);
        }
        usleep(low_power ? 200000 : 50000); // 5 Hz in LOCK, 20 Hz otherwise
    }
    imu_close(fd);
    return NULL;
}

// ============================================================================
// 网络定位线程 (IP geolocation fallback)
// ============================================================================
// ============================================================================
// IR temperature thread (MLX90614/GY-906 compatible SMBus sensor)
// ============================================================================
static int ir_temp_init(const char *dev_path) {
    int fd = open(dev_path, O_RDWR);
    if (fd < 0) {
        fprintf(stderr, "[IR_TEMP] open %s failed: %s\n", dev_path, strerror(errno));
        return -1;
    }
    if (ioctl(fd, I2C_SLAVE, g_ir_temp_addr) < 0) {
        fprintf(stderr, "[IR_TEMP] set addr 0x%02X failed: %s\n",
                g_ir_temp_addr, strerror(errno));
        close(fd);
        return -1;
    }
    return fd;
}

static int ir_temp_read_word(int fd, uint8_t reg, uint16_t *word) {
    uint8_t out = reg;
    uint8_t in[3] = {0};
    struct i2c_msg msgs[2];
    memset(msgs, 0, sizeof(msgs));
    msgs[0].addr = (uint16_t)g_ir_temp_addr;
    msgs[0].flags = 0;
    msgs[0].len = 1;
    msgs[0].buf = &out;
    msgs[1].addr = (uint16_t)g_ir_temp_addr;
    msgs[1].flags = I2C_M_RD;
    msgs[1].len = sizeof(in);
    msgs[1].buf = in;

    struct i2c_rdwr_ioctl_data data;
    data.msgs = msgs;
    data.nmsgs = 2;
    if (ioctl(fd, I2C_RDWR, &data) < 0)
        return -1;

    uint16_t raw = (uint16_t)in[0] | ((uint16_t)in[1] << 8);
    if (raw == 0 || raw == 0xFFFF)
        return -1;
    *word = raw;
    return 0;
}

static float ir_temp_raw_to_c(uint16_t raw) {
    return (float)((double)raw * 0.02 - 273.15);
}

static int ir_temp_read(int fd, IRTempData *out) {
    uint16_t object_raw = 0;
    uint16_t ambient_raw = 0;
    if (ir_temp_read_word(fd, IR_TEMP_REG_OBJECT1, &object_raw) < 0)
        return -1;
    if (ir_temp_read_word(fd, IR_TEMP_REG_AMBIENT, &ambient_raw) < 0)
        return -1;

    out->object_c = ir_temp_raw_to_c(object_raw);
    out->ambient_c = ir_temp_raw_to_c(ambient_raw);
    if (!isfinite(out->object_c) || !isfinite(out->ambient_c))
        return -1;
    out->valid = 1;
    out->alarm = out->object_c >= (float)g_ir_temp_alarm_c ? 1 : 0;
    out->ts = time(NULL);
    return 0;
}

static void evaluate_ir_temp_safety_event(const IRTempData &ir) {
    if (!ir.valid || !ir.alarm || current_mode() != MODE_LOCK)
        return;

    IMU_Data imu = {0};
    {
        std::lock_guard<std::mutex> lock(g_sensor_mutex);
        imu = g_imu;
    }

    char detail[160];
    snprintf(detail, sizeof(detail),
             "Lock mode IR temperature alarm: object %.1fC, ambient %.1fC",
             ir.object_c, ir.ambient_c);
    trigger_safety_event("IR_OVERHEAT", detail, 3, imu);
}

static void *ir_temp_thread(void *) {
    const char *dev = getenv("IR_TEMP_DEV");
    const char *dev_path = (dev && dev[0]) ? dev : I2C_DEV;
    int fd = ir_temp_init(dev_path);
    if (fd < 0) {
        fprintf(stderr, "[IR_TEMP] init failed, sensor disabled\n");
        return NULL;
    }

    printf("[IR_TEMP] ready on %s addr=0x%02X\n", dev_path, g_ir_temp_addr);
    while (g_running) {
        bool lock_mode = current_mode() == MODE_LOCK;
        IRTempData data = {};
        if (ir_temp_read(fd, &data) == 0) {
            {
                std::lock_guard<std::mutex> lock(g_sensor_mutex);
                g_ir_temp = data;
            }
            evaluate_ir_temp_safety_event(data);
        }
        usleep((lock_mode ? g_ir_temp_lock_poll_ms : g_ir_temp_normal_poll_ms) * 1000);
    }
    close(fd);
    return NULL;
}

static speed_t lower_uart_baud_to_speed(int baud) {
    switch (baud) {
        case 1200: return B1200;
        case 2400: return B2400;
        case 4800: return B4800;
        case 9600: return B9600;
        case 19200: return B19200;
        case 38400: return B38400;
        case 57600: return B57600;
        case 115200: return B115200;
        case 230400: return B230400;
        case 460800: return B460800;
        case 921600: return B921600;
        default: return B115200;
    }
}

static bool lower_uart_candidate_exists(const char *path) {
    struct stat st;
    return path && path[0] && stat(path, &st) == 0 && S_ISCHR(st.st_mode);
}

static const char *lower_uart_select_device(void) {
    static char selected[PATH_MAX];
    const char *env = getenv("LOWER_UART_DEV");
    if (env && env[0]) {
        snprintf(selected, sizeof(selected), "%s", env);
        return selected;
    }

    DIR *serial_dir = opendir("/dev/serial/by-id");
    if (serial_dir) {
        struct dirent *entry;
        while ((entry = readdir(serial_dir)) != NULL) {
            if (entry->d_name[0] == '.')
                continue;
            char candidate[PATH_MAX];
            snprintf(candidate, sizeof(candidate),
                     "/dev/serial/by-id/%s", entry->d_name);
            if (lower_uart_candidate_exists(candidate)) {
                snprintf(selected, sizeof(selected), "%s", candidate);
                closedir(serial_dir);
                return selected;
            }
        }
        closedir(serial_dir);
    }

    static const char *candidates[] = {
        "/dev/ttyUSB0", "/dev/ttyUSB1", "/dev/ttyUSB2",
        "/dev/ttyACM0", "/dev/ttyACM1", "/dev/ttyACM2",
        NULL
    };
    for (int i = 0; candidates[i]; i++) {
        if (lower_uart_candidate_exists(candidates[i])) {
            snprintf(selected, sizeof(selected), "%s", candidates[i]);
            return selected;
        }
    }
    snprintf(selected, sizeof(selected), "%s", "/dev/ttyUSB0");
    return selected;
}

static int lower_uart_open(const char *path) {
    int fd = open(path, O_RDWR | O_NOCTTY | O_NONBLOCK);
    if (fd < 0)
        return -1;

    struct termios tio;
    memset(&tio, 0, sizeof(tio));
    if (tcgetattr(fd, &tio) == 0) {
        cfmakeraw(&tio);
        speed_t speed = lower_uart_baud_to_speed(g_lower_uart_baud);
        cfsetispeed(&tio, speed);
        cfsetospeed(&tio, speed);
        tio.c_cflag |= CLOCAL | CREAD;
#ifdef CRTSCTS
        tio.c_cflag &= ~CRTSCTS;
#endif
        tio.c_cflag &= ~CSTOPB;
        tio.c_cflag &= ~PARENB;
        tio.c_cflag &= ~CSIZE;
        tio.c_cflag |= CS8;
        tio.c_cc[VMIN] = 0;
        tio.c_cc[VTIME] = 1;
        tcsetattr(fd, TCSANOW, &tio);
        tcflush(fd, TCIOFLUSH);
    }
    return fd;
}

static const char *lower_uart_find_key_ci(const char *haystack,
                                          const char *needle) {
    if (!haystack || !needle || !needle[0])
        return NULL;
    size_t needle_len = strlen(needle);
    for (const char *p = haystack; *p; p++) {
        size_t i = 0;
        while (i < needle_len &&
               p[i] &&
               tolower((unsigned char)p[i]) ==
               tolower((unsigned char)needle[i])) {
            i++;
        }
        if (i == needle_len)
            return p;
    }
    return NULL;
}

static bool lower_uart_parse_number_after_key(const char *line,
                                              const char *key,
                                              float *value,
                                              const char **end_out) {
    const char *p = line;
    size_t key_len = strlen(key);
    while ((p = lower_uart_find_key_ci(p, key)) != NULL) {
        bool left_ok = (p == line) || !isalnum((unsigned char)p[-1]);
        bool right_ok = !isalnum((unsigned char)p[key_len]);
        if (left_ok && right_ok) {
            const char *v = p + key_len;
            while (*v && (*v == ' ' || *v == '\t' || *v == ':' || *v == '=')) v++;
            char *end = NULL;
            float parsed = strtof(v, &end);
            if (end != v && isfinite(parsed)) {
                *value = parsed;
                if (end_out) *end_out = end;
                return true;
            }
        }
        p += key_len;
    }
    return false;
}

static float lower_uart_distance_value_to_m(float value, const char *unit_hint) {
    if (!isfinite(value))
        return 0.0f;
    if (unit_hint) {
        while (*unit_hint == ' ' || *unit_hint == '\t') unit_hint++;
        if (strncasecmp(unit_hint, "mm", 2) == 0)
            return value / 1000.0f;
        if (strncasecmp(unit_hint, "cm", 2) == 0)
            return value / 100.0f;
        if (strncasecmp(unit_hint, "m", 1) == 0)
            return value;
    }
    return value > 10.0f ? value / 100.0f : value;
}

static bool lower_uart_collect_numbers(const char *line,
                                       float *values,
                                       int max_values,
                                       int *count) {
    int n = 0;
    const char *p = line;
    while (*p && n < max_values) {
        if (*p == '-' || *p == '+' || *p == '.' || isdigit((unsigned char)*p)) {
            char *end = NULL;
            float parsed = strtof(p, &end);
            if (end != p && isfinite(parsed)) {
                values[n++] = parsed;
                p = end;
                continue;
            }
        }
        p++;
    }
    *count = n;
    return n > 0;
}

static bool lower_uart_parse_line(const char *line, LowerUartData *out) {
    if (!line || !out)
        return false;

    bool any = false;
    float value = 0.0f;
    const char *end = NULL;
    if (lower_uart_parse_number_after_key(line, "distance", &value, &end) ||
        lower_uart_parse_number_after_key(line, "dist", &value, &end) ||
        lower_uart_parse_number_after_key(line, "dis", &value, &end) ||
        lower_uart_parse_number_after_key(line, "range", &value, &end) ||
        lower_uart_parse_number_after_key(line, "d", &value, &end)) {
        out->distance_m = lower_uart_distance_value_to_m(value, end);
        out->distance_valid = out->distance_m >= 0.0f && out->distance_m < 50.0f;
        any = true;
    }

    if (lower_uart_parse_number_after_key(line, "temperature", &value, NULL) ||
        lower_uart_parse_number_after_key(line, "temp", &value, NULL) ||
        lower_uart_parse_number_after_key(line, "t", &value, NULL)) {
        out->temp_c = value;
        out->temp_valid = value > -40.0f && value < 125.0f;
        any = true;
    }

    if (lower_uart_parse_number_after_key(line, "humidity", &value, NULL) ||
        lower_uart_parse_number_after_key(line, "hum", &value, NULL) ||
        lower_uart_parse_number_after_key(line, "rh", &value, NULL) ||
        lower_uart_parse_number_after_key(line, "h", &value, NULL)) {
        out->humidity_pct = value;
        out->humidity_valid = value >= 0.0f && value <= 100.0f;
        any = true;
    }

    if (!any) {
        float values[4] = {0};
        int count = 0;
        if (lower_uart_collect_numbers(line, values, 4, &count)) {
            out->distance_m = lower_uart_distance_value_to_m(values[0], NULL);
            out->distance_valid = out->distance_m >= 0.0f && out->distance_m < 50.0f;
            if (count >= 2) {
                out->temp_c = values[1];
                out->temp_valid = values[1] > -40.0f && values[1] < 125.0f;
            }
            if (count >= 3) {
                out->humidity_pct = values[2];
                out->humidity_valid = values[2] >= 0.0f && values[2] <= 100.0f;
            }
            any = true;
        }
    }

    if (!any)
        return false;

    out->ts = time(NULL);
    out->lines++;
    snprintf(out->last_line, sizeof(out->last_line), "%s", line);
    return true;
}

static void lower_uart_publish_line(const char *dev_path, const char *line) {
    LowerUartData parsed;
    {
        std::lock_guard<std::mutex> lock(g_sensor_mutex);
        parsed = g_lower_uart;
    }
    if (!lower_uart_parse_line(line, &parsed))
        return;
    snprintf(parsed.dev, sizeof(parsed.dev), "%s", dev_path ? dev_path : "");
    {
        std::lock_guard<std::mutex> lock(g_sensor_mutex);
        g_lower_uart = parsed;
    }
}

static void *lower_uart_thread(void *) {
    if (!g_lower_uart_enabled)
        return NULL;

    const char *dev_path = lower_uart_select_device();
    int fd = -1;
    char line[256];
    int line_len = 0;

    while (g_running) {
        if (fd < 0) {
            dev_path = lower_uart_select_device();
            fd = lower_uart_open(dev_path);
            if (fd < 0) {
                fprintf(stderr, "[LOWER_UART] open %s failed: %s\n",
                        dev_path, strerror(errno));
                sleep(2);
                continue;
            }
            printf("[LOWER_UART] ready on %s baud=%d\n",
                   dev_path, g_lower_uart_baud);
            line_len = 0;
        }

        char buf[128];
        ssize_t n = read(fd, buf, sizeof(buf));
        if (n > 0) {
            for (ssize_t i = 0; i < n; i++) {
                char c = buf[i];
                if (c == '\r' || c == '\n') {
                    if (line_len > 0) {
                        line[line_len] = '\0';
                        lower_uart_publish_line(dev_path, line);
                        line_len = 0;
                    }
                } else if (line_len < (int)sizeof(line) - 1) {
                    line[line_len++] = c;
                } else {
                    line_len = 0;
                }
            }
        } else if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
            fprintf(stderr, "[LOWER_UART] read %s failed: %s\n",
                    dev_path, strerror(errno));
            close(fd);
            fd = -1;
            sleep(1);
        } else {
            usleep(20000);
        }
    }

    if (fd >= 0)
        close(fd);
    return NULL;
}

static void *netloc_thread(void *) {
    while (g_running) {
        if (current_mode() == MODE_LOCK) {
            sleep(1);
            continue;
        }
        {
            std::lock_guard<std::mutex> lock(g_sensor_mutex);
            if (gps_is_fresh_locked(time(NULL))) {
                sleep(2);
                continue;
            }
        }
        FILE *fp = popen("wget -q -T 5 -O- 'http://ip-api.com/json/?fields=lat,lon,status' 2>/dev/null", "r");
        if (fp) {
            char buf[256] = {0};
            if (fgets(buf, sizeof(buf), fp)) {
                if (strstr(buf, "\"success\"")) {
                    double lat = 0, lon = 0;
                    char *p = strstr(buf, "\"lat\"");
                    if (p) lat = atof(p + 6);
                    p = strstr(buf, "\"lon\"");
                    if (p) lon = atof(p + 6);
                    std::lock_guard<std::mutex> lock(g_sensor_mutex);
                    g_netloc.lat = lat;
                    g_netloc.lon = lon;
                    g_netloc.valid = 1;
                }
            }
            pclose(fp);
        }
        // 每 60 秒更新一次
        for (int i = 0; i < g_netloc_refresh_sec && g_running; i++) sleep(1);
    }
    return NULL;
}

// ============================================================================
// 键盘输入线程 (非阻塞)
// ============================================================================
static void set_nav_status(const char *status) {
    std::lock_guard<std::mutex> lock(g_nav_map_mutex);
    g_nav_status = status ? status : "";
}

static const char *nav_destination_file_path(void) {
    const char *env = getenv("NAV_DEST_FILE");
    return (env && env[0]) ? env : "/home/srtp/spacemit_ai/main/nav_destination.txt";
}

static std::string nav_trim(const std::string &s) {
    size_t start = 0;
    while (start < s.size() && isspace((unsigned char)s[start])) start++;
    size_t end = s.size();
    while (end > start && isspace((unsigned char)s[end - 1])) end--;
    return s.substr(start, end - start);
}

static std::string nav_persist_clean_value(const std::string &s) {
    std::string out = s;
    for (char &c : out) {
        if (c == '\r' || c == '\n')
            c = ' ';
    }
    return out;
}

static bool save_nav_destination_file(double lat, double lon,
                                      const std::string &name,
                                      const std::string &address,
                                      const std::string &poi_id) {
    const char *path = nav_destination_file_path();
    FILE *fp = fopen(path, "w");
    if (!fp) {
        fprintf(stderr, "NAV: cannot save destination %s: %s\n",
                path, strerror(errno));
        return false;
    }
    fprintf(fp, "lat=%.8f\n", lat);
    fprintf(fp, "lon=%.8f\n", lon);
    fprintf(fp, "name=%s\n", nav_persist_clean_value(name).c_str());
    fprintf(fp, "address=%s\n", nav_persist_clean_value(address).c_str());
    fprintf(fp, "poi_id=%s\n", nav_persist_clean_value(poi_id).c_str());
    fclose(fp);
    return true;
}

static bool load_nav_destination_file(void) {
    const char *path = nav_destination_file_path();
    FILE *fp = fopen(path, "r");
    if (!fp)
        return false;

    double lat = 0.0, lon = 0.0;
    bool have_lat = false, have_lon = false;
    std::string name;
    std::string address;
    std::string poi_id;
    char line[1024];
    while (fgets(line, sizeof(line), fp)) {
        std::string text(line);
        size_t eq = text.find('=');
        if (eq == std::string::npos)
            continue;
        std::string key = nav_trim(text.substr(0, eq));
        std::string value = nav_trim(text.substr(eq + 1));
        if (key == "lat") {
            char *end = NULL;
            double parsed = strtod(value.c_str(), &end);
            if (end != value.c_str() && fabs(parsed) <= 90.0) {
                lat = parsed;
                have_lat = true;
            }
        } else if (key == "lon") {
            char *end = NULL;
            double parsed = strtod(value.c_str(), &end);
            if (end != value.c_str() && fabs(parsed) <= 180.0) {
                lon = parsed;
                have_lon = true;
            }
        } else if (key == "name") {
            name = value;
        } else if (key == "address") {
            address = value;
        } else if (key == "poi_id") {
            poi_id = value;
        }
    }
    fclose(fp);

    if (!have_lat || !have_lon)
        return false;

    {
        std::lock_guard<std::mutex> lock(g_nav_map_mutex);
        g_nav_dest_lat = lat;
        g_nav_dest_lon = lon;
        g_nav_dest_name = name.empty() ? "Saved destination" : name;
        g_nav_dest_address = address;
        g_nav_dest_poi_id = poi_id;
        g_nav_dynamic_dest_valid = true;
        g_nav_route_valid = false;
        g_nav_route_polyline.clear();
        g_nav_route_distance_m = 0.0;
        g_nav_route_duration_s = 0.0;
        g_nav_route_status = "Restored destination";
        g_nav_gcj_center_valid = false;
        g_nav_map_has_route_path = false;
        g_nav_map_has_amap_overlay = false;
        g_nav_layer_signature_valid = false;
        g_nav_layer_dirty = true;
        g_nav_user_panned = false;
        g_nav_dragging = false;
        g_nav_drag_offset_x = 0;
        g_nav_drag_offset_y = 0;
        g_nav_status = "Map: restored destination";
    }
    printf("  NAV: restored destination %s (%.6f, %.6f) from %s\n",
           name.empty() ? "Saved destination" : name.c_str(), lat, lon, path);
    return true;
}

static void set_nav_destination(double lat, double lon,
                                const char *name,
                                const char *address,
                                const char *poi_id) {
    if (fabs(lat) > 90.0 || fabs(lon) > 180.0)
        return;
    std::string save_name;
    std::string save_address;
    std::string save_poi_id;
    {
        std::lock_guard<std::mutex> lock(g_nav_map_mutex);
        g_nav_dest_lat = lat;
        g_nav_dest_lon = lon;
        g_nav_dest_name = (name && name[0]) ? name : "Selected destination";
        g_nav_dest_address = address ? address : "";
        g_nav_dest_poi_id = poi_id ? poi_id : "";
        save_name = g_nav_dest_name;
        save_address = g_nav_dest_address;
        save_poi_id = g_nav_dest_poi_id;
        g_nav_dynamic_dest_valid = true;
        g_nav_route_valid = false;
        g_nav_route_polyline.clear();
        g_nav_route_distance_m = 0.0;
        g_nav_route_duration_s = 0.0;
        g_nav_route_status = "Destination selected";
        g_nav_gcj_center_valid = false;
        g_nav_map_has_route_path = false;
        g_nav_map_has_amap_overlay = false;
        g_nav_layer_signature_valid = false;
        g_nav_layer_dirty = true;
        g_nav_user_panned = false;
        g_nav_dragging = false;
        g_nav_drag_offset_x = 0;
        g_nav_drag_offset_y = 0;
        g_nav_status = "Map: destination selected";
    }
    save_nav_destination_file(lat, lon, save_name, save_address, save_poi_id);
    g_page.store(PAGE_NAV, std::memory_order_relaxed);
    g_nav_refresh_request.fetch_add(1, std::memory_order_relaxed);
}

static bool get_nav_destination(double *lat, double *lon) {
    {
        std::lock_guard<std::mutex> lock(g_nav_map_mutex);
        if (g_nav_dynamic_dest_valid) {
            *lat = g_nav_dest_lat;
            *lon = g_nav_dest_lon;
            return true;
        }
    }

    const char *lat_s = getenv("AMAP_DEST_LAT");
    const char *lon_s = getenv("AMAP_DEST_LON");
    if (!lat_s || !lon_s || !lat_s[0] || !lon_s[0]) {
        *lat = DEFAULT_AMAP_DEST_LAT;
        *lon = DEFAULT_AMAP_DEST_LON;
        return true;
    }

    char *lat_end = NULL;
    char *lon_end = NULL;
    double parsed_lat = strtod(lat_s, &lat_end);
    double parsed_lon = strtod(lon_s, &lon_end);
    if (lat_end == lat_s || lon_end == lon_s) return false;
    if (fabs(parsed_lat) > 90.0 || fabs(parsed_lon) > 180.0) return false;

    *lat = parsed_lat;
    *lon = parsed_lon;
    return true;
}

static bool json_get_string_field(const std::string &json,
                                  const char *field,
                                  std::string *value,
                                  size_t start_pos = 0) {
    std::string key = std::string("\"") + field + "\"";
    size_t pos = json.find(key, start_pos);
    if (pos == std::string::npos) return false;
    pos = json.find(':', pos + key.size());
    if (pos == std::string::npos) return false;
    pos = json.find('"', pos + 1);
    if (pos == std::string::npos) return false;
    size_t end = json.find('"', pos + 1);
    if (end == std::string::npos) return false;
    *value = json.substr(pos + 1, end - pos - 1);
    return true;
}

static std::string compact_polyline_for_url(const std::string &polyline,
                                            size_t max_len) {
    if (polyline.size() <= max_len) return polyline;

    std::vector<std::pair<double, double>> points;
    const char *cursor = polyline.c_str();
    while (*cursor) {
        double lat = 0.0, lon = 0.0;
        if (nav_parse_polyline_point(&cursor, &lat, &lon))
            points.emplace_back(lat, lon);
    }
    if (points.size() <= 2) return polyline;

    auto build_sampled = [&points](size_t keep) {
        std::string out;
        size_t last_idx = (size_t)-1;
        char point[64];
        keep = std::max<size_t>(2, std::min(keep, points.size()));
        for (size_t i = 0; i < keep; i++) {
            size_t idx = (keep == 1)
                             ? 0
                             : (size_t)llround((double)i * (double)(points.size() - 1) /
                                               (double)(keep - 1));
            if (idx >= points.size()) idx = points.size() - 1;
            if (idx == last_idx) continue;
            last_idx = idx;
            snprintf(point, sizeof(point), "%.6f,%.6f",
                     points[idx].second, points[idx].first);
            if (!out.empty()) out.push_back(';');
            out += point;
        }
        return out;
    };

    size_t keep = std::max<size_t>(2, std::min(points.size(), max_len / 22));
    while (keep >= 2) {
        std::string sampled = build_sampled(keep);
        if (sampled.size() <= max_len || keep == 2)
            return sampled;
        keep = std::max<size_t>(2, keep * 9 / 10);
    }
    return build_sampled(2);
}

static double nav_haversine_m_gcj(double lat1, double lon1,
                                  double lat2, double lon2) {
    return haversine_m(lat1, lon1, lat2, lon2);
}

static std::string nav_make_direct_polyline(double origin_lat, double origin_lon,
                                            double dest_lat, double dest_lon) {
    char buf[160];
    snprintf(buf, sizeof(buf), "%.6f,%.6f;%.6f,%.6f",
             origin_lon, origin_lat, dest_lon, dest_lat);
    return std::string(buf);
}

static void nav_append_endpoint_to_polyline(std::string *polyline,
                                            double dest_lat, double dest_lon) {
    if (!polyline || polyline->empty())
        return;

    const char *cursor = polyline->c_str();
    double last_lat = 0.0, last_lon = 0.0;
    bool have_last = false;
    while (*cursor) {
        double lat = 0.0, lon = 0.0;
        if (nav_parse_polyline_point(&cursor, &lat, &lon)) {
            last_lat = lat;
            last_lon = lon;
            have_last = true;
        }
    }

    if (!have_last ||
        nav_haversine_m_gcj(last_lat, last_lon, dest_lat, dest_lon) > 20.0) {
        char endpoint[80];
        snprintf(endpoint, sizeof(endpoint), ";%.6f,%.6f", dest_lon, dest_lat);
        *polyline += endpoint;
    }
}

static bool get_nav_center(double *lat, double *lon, bool *valid) {
    std::lock_guard<std::mutex> lock(g_sensor_mutex);
    LocationSnapshot loc = current_location_locked(time(NULL));
    if (loc.valid) {
        *lat = loc.lat;
        *lon = loc.lon;
        *valid = true;
        return true;
    }
    *lat = 0.0;
    *lon = 0.0;
    *valid = false;
    return false;
}

static bool get_nav_gcj_center(double *lat, double *lon, bool *valid) {
    {
        std::lock_guard<std::mutex> lock(g_nav_map_mutex);
        if (g_nav_gcj_center_valid) {
            *lat = g_nav_gcj_center_lat;
            *lon = g_nav_gcj_center_lon;
            *valid = true;
            return true;
        }
    }
    *lat = 0.0;
    *lon = 0.0;
    *valid = false;
    return false;
}

static bool nav_drag_recent(void) {
    int64_t now = media_now_ms();
    std::lock_guard<std::mutex> lock(g_nav_map_mutex);
    return g_nav_dragging ||
           (g_nav_drag_last_ms > 0 && now - g_nav_drag_last_ms < g_nav_drag_fast_hold_ms);
}

static void nav_set_drag_offset(int dx, int dy) {
    std::lock_guard<std::mutex> lock(g_nav_map_mutex);
    g_nav_dragging = true;
    g_nav_drag_offset_x = dx;
    g_nav_drag_offset_y = dy;
    g_nav_drag_last_ms = media_now_ms();
}

static void nav_get_drag_offset(int *dx, int *dy) {
    std::lock_guard<std::mutex> lock(g_nav_map_mutex);
    *dx = g_nav_drag_offset_x;
    *dy = g_nav_drag_offset_y;
}

static void nav_cancel_drag(void) {
    std::lock_guard<std::mutex> lock(g_nav_map_mutex);
    g_nav_dragging = false;
    g_nav_drag_offset_x = 0;
    g_nav_drag_offset_y = 0;
    g_nav_drag_last_ms = media_now_ms();
}

static double nav_wrapped_lon(double lon) {
    while (lon > 180.0) lon -= 360.0;
    while (lon < -180.0) lon += 360.0;
    return lon;
}

static double nav_clamped_mercator_lat(double lat) {
    return std::max(-85.05112878, std::min(85.05112878, lat));
}

static bool nav_coord_in_china(double lat, double lon) {
    return lon >= 72.004 && lon <= 137.8347 &&
           lat >= 0.8293 && lat <= 55.8271;
}

static double nav_gcj_transform_lat(double x, double y) {
    double ret = -100.0 + 2.0 * x + 3.0 * y + 0.2 * y * y +
                 0.1 * x * y + 0.2 * sqrt(fabs(x));
    ret += (20.0 * sin(6.0 * x * M_PI) + 20.0 * sin(2.0 * x * M_PI)) * 2.0 / 3.0;
    ret += (20.0 * sin(y * M_PI) + 40.0 * sin(y / 3.0 * M_PI)) * 2.0 / 3.0;
    ret += (160.0 * sin(y / 12.0 * M_PI) + 320.0 * sin(y * M_PI / 30.0)) * 2.0 / 3.0;
    return ret;
}

static double nav_gcj_transform_lon(double x, double y) {
    double ret = 300.0 + x + 2.0 * y + 0.1 * x * x +
                 0.1 * x * y + 0.1 * sqrt(fabs(x));
    ret += (20.0 * sin(6.0 * x * M_PI) + 20.0 * sin(2.0 * x * M_PI)) * 2.0 / 3.0;
    ret += (20.0 * sin(x * M_PI) + 40.0 * sin(x / 3.0 * M_PI)) * 2.0 / 3.0;
    ret += (150.0 * sin(x / 12.0 * M_PI) + 300.0 * sin(x / 30.0 * M_PI)) * 2.0 / 3.0;
    return ret;
}

static void nav_wgs84_to_gcj02(double lat, double lon,
                               double *gcj_lat, double *gcj_lon) {
    if (!nav_coord_in_china(lat, lon)) {
        *gcj_lat = lat;
        *gcj_lon = lon;
        return;
    }
    const double a = 6378245.0;
    const double ee = 0.00669342162296594323;
    double dlat = nav_gcj_transform_lat(lon - 105.0, lat - 35.0);
    double dlon = nav_gcj_transform_lon(lon - 105.0, lat - 35.0);
    double radlat = lat / 180.0 * M_PI;
    double magic = sin(radlat);
    magic = 1.0 - ee * magic * magic;
    double sqrtmagic = sqrt(magic);
    dlat = (dlat * 180.0) / ((a * (1.0 - ee)) / (magic * sqrtmagic) * M_PI);
    dlon = (dlon * 180.0) / (a / sqrtmagic * cos(radlat) * M_PI);
    *gcj_lat = lat + dlat;
    *gcj_lon = lon + dlon;
}

static double nav_world_px_for_zoom(int zoom) {
    return 256.0 * pow(2.0, (double)clamp_nav_zoom(zoom));
}

static void nav_latlon_to_world(double lat, double lon, int zoom,
                                double *x, double *y) {
    double world = nav_world_px_for_zoom(zoom);
    double clamped_lat = nav_clamped_mercator_lat(lat);
    double sin_lat = sin(clamped_lat * 3.14159265358979323846 / 180.0);
    *x = (nav_wrapped_lon(lon) + 180.0) / 360.0 * world;
    *y = (0.5 - log((1.0 + sin_lat) / (1.0 - sin_lat)) /
          (4.0 * 3.14159265358979323846)) * world;
}

static void nav_world_to_latlon(double x, double y, int zoom,
                                double *lat, double *lon) {
    double world = nav_world_px_for_zoom(zoom);
    while (x < 0.0) x += world;
    while (x >= world) x -= world;
    y = std::max(0.0, std::min(world, y));
    *lon = nav_wrapped_lon(x / world * 360.0 - 180.0);
    double n = 3.14159265358979323846 - 2.0 * 3.14159265358979323846 * y / world;
    *lat = 180.0 / 3.14159265358979323846 * atan(0.5 * (exp(n) - exp(-n)));
}

static bool nav_fit_two_points(double lat1, double lon1,
                               double lat2, double lon2,
                               int view_w, int view_h,
                               int *fit_zoom,
                               double *fit_center_lat,
                               double *fit_center_lon) {
    if (!fit_zoom || !fit_center_lat || !fit_center_lon ||
        view_w <= 0 || view_h <= 0)
        return false;

    int chosen_zoom = AMAP_STATIC_MIN_ZOOM;
    double chosen_cx = 0.0, chosen_cy = 0.0;
    for (int zoom = AMAP_STATIC_MAX_ZOOM; zoom >= AMAP_STATIC_MIN_ZOOM; zoom--) {
        double x1 = 0.0, y1 = 0.0, x2 = 0.0, y2 = 0.0;
        nav_latlon_to_world(lat1, lon1, zoom, &x1, &y1);
        nav_latlon_to_world(lat2, lon2, zoom, &x2, &y2);
        double world = nav_world_px_for_zoom(zoom);
        if (fabs(x2 - x1) > world / 2.0) {
            if (x1 < x2) x1 += world;
            else x2 += world;
        }
        double min_x = std::min(x1, x2);
        double max_x = std::max(x1, x2);
        double min_y = std::min(y1, y2);
        double max_y = std::max(y1, y2);
        double route_w = std::max(32.0, max_x - min_x);
        double route_h = std::max(32.0, max_y - min_y);
        chosen_zoom = zoom;
        chosen_cx = (min_x + max_x) / 2.0;
        chosen_cy = (min_y + max_y) / 2.0;
        if (route_w <= view_w * 0.72 && route_h <= view_h * 0.62)
            break;
    }

    *fit_zoom = clamp_nav_zoom(chosen_zoom);
    nav_world_to_latlon(chosen_cx, chosen_cy, *fit_zoom,
                        fit_center_lat, fit_center_lon);
    return true;
}

static void nav_commit_drag(int display_dx, int display_dy,
                            int center_delta_dx, int center_delta_dy) {
    double base_lat = 0.0;
    double base_lon = 0.0;
    bool base_valid = false;
    get_nav_gcj_center(&base_lat, &base_lon, &base_valid);
    if (!base_valid) {
        nav_cancel_drag();
        return;
    }

    int zoom = clamp_nav_zoom(g_nav_zoom.load(std::memory_order_relaxed));
    double world_x = 0.0, world_y = 0.0;
    nav_latlon_to_world(base_lat, base_lon, zoom, &world_x, &world_y);
    world_x -= center_delta_dx;
    world_y -= center_delta_dy;
    double new_lat = 0.0, new_lon = 0.0;
    nav_world_to_latlon(world_x, world_y, zoom, &new_lat, &new_lon);

    {
        std::lock_guard<std::mutex> lock(g_nav_map_mutex);
        g_nav_gcj_center_valid = true;
        g_nav_gcj_center_lat = new_lat;
        g_nav_gcj_center_lon = new_lon;
        g_nav_user_panned = true;
        g_nav_dragging = false;
        g_nav_drag_offset_x = display_dx;
        g_nav_drag_offset_y = display_dy;
        g_nav_layer_dirty = false;
        g_nav_drag_last_ms = media_now_ms();
        g_nav_status = "Map: loading";
    }
    g_nav_fetch_not_before_ms.store(media_now_ms() + g_nav_fetch_defer_ms,
                                    std::memory_order_relaxed);
    g_nav_refresh_request.fetch_add(1, std::memory_order_relaxed);
}

static void nav_visual_center_for_drag(double center_lat, double center_lon,
                                       int drag_offset_x, int drag_offset_y,
                                       bool dragging,
                                       double *visual_lat,
                                       double *visual_lon) {
    *visual_lat = center_lat;
    *visual_lon = center_lon;
    if (dragging || (drag_offset_x == 0 && drag_offset_y == 0))
        return;

    int zoom = clamp_nav_zoom(g_nav_zoom.load(std::memory_order_relaxed));
    double world_x = 0.0, world_y = 0.0;
    nav_latlon_to_world(center_lat, center_lon, zoom, &world_x, &world_y);
    world_x += drag_offset_x;
    world_y += drag_offset_y;
    nav_world_to_latlon(world_x, world_y, zoom, visual_lat, visual_lon);
}

static void nav_recenter_to_vehicle(void) {
    {
        std::lock_guard<std::mutex> lock(g_nav_map_mutex);
        g_nav_gcj_center_valid = false;
        g_nav_user_panned = false;
        g_nav_dragging = false;
        g_nav_drag_offset_x = 0;
        g_nav_drag_offset_y = 0;
        g_nav_zoom_preview_scale = 1.0;
        g_nav_layer_dirty = true;
        g_nav_drag_last_ms = media_now_ms();
        g_nav_status = "Map: recenter";
    }
    g_nav_refresh_request.fetch_add(1, std::memory_order_relaxed);
}

static void nav_change_zoom(int delta) {
    int old_zoom = clamp_nav_zoom(g_nav_zoom.load(std::memory_order_relaxed));
    int new_zoom = clamp_nav_zoom(old_zoom + delta);
    if (new_zoom == old_zoom) return;

    g_nav_zoom.store(new_zoom, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lock(g_nav_map_mutex);
        g_nav_user_panned = true;
        g_nav_dragging = false;
        g_nav_drag_offset_x = 0;
        g_nav_drag_offset_y = 0;
        g_nav_zoom_preview_scale *= pow(2.0, (double)(new_zoom - old_zoom));
        g_nav_zoom_preview_scale = std::max(0.25, std::min(4.0, g_nav_zoom_preview_scale));
        g_nav_layer_dirty = false;
        g_nav_drag_last_ms = media_now_ms();
        g_nav_status = "Map: zoom loading";
    }
    g_nav_fetch_not_before_ms.store(media_now_ms() + g_nav_fetch_defer_ms,
                                    std::memory_order_relaxed);
    g_nav_refresh_request.fetch_add(1, std::memory_order_relaxed);
}

static bool amap_convert_gps_to_gcj(const char *ak,
                                    double in_lat, double in_lon,
                                    double *out_lat, double *out_lon) {
    if (!is_safe_url_token(ak)) return false;

    char cmd[1024];
    snprintf(cmd, sizeof(cmd),
             "wget -q -T 5 -O- 'https://restapi.amap.com/v3/assistant/coordinate/convert?key=%s&locations=%.6f,%.6f&coordsys=gps' 2>/dev/null",
             ak, in_lon, in_lat);

    FILE *fp = popen(cmd, "r");
    if (!fp) return false;

    char buf[1024] = {0};
    bool ok = false;
    if (fgets(buf, sizeof(buf), fp)) {
        char *p = strstr(buf, "\"locations\"");
        if (p) {
            p = strchr(p, ':');
            if (p) {
                p = strchr(p, '"');
                if (p) {
                    p++;
                    char *end = strchr(p, '"');
                    if (end) {
                        *end = '\0';
                        double lon = 0.0, lat = 0.0;
                        if (sscanf(p, "%lf,%lf", &lon, &lat) == 2) {
                            *out_lon = lon;
                            *out_lat = lat;
                            ok = true;
                        }
                    }
                }
            }
        }
    }
    pclose(fp);
    return ok;
}

static bool amap_fetch_driving_route(const char *ak,
                                     double origin_lat, double origin_lon,
                                     double dest_lat, double dest_lon,
                                     std::string *polyline,
                                     double *distance_m,
                                     double *duration_s) {
    if (!is_safe_url_token(ak)) return false;

    char cmd[2048];
    snprintf(cmd, sizeof(cmd),
             "wget -q -T 8 -O- 'https://restapi.amap.com/v3/direction/driving?key=%s&origin=%.6f,%.6f&destination=%.6f,%.6f&extensions=all' 2>/dev/null",
             ak, origin_lon, origin_lat, dest_lon, dest_lat);

    FILE *fp = popen(cmd, "r");
    if (!fp) return false;

    std::string body;
    char chunk[2048];
    while (fgets(chunk, sizeof(chunk), fp) && body.size() < 65536) {
        body += chunk;
    }
    pclose(fp);

    if (body.find("\"status\":\"1\"") == std::string::npos) {
        return false;
    }

    std::string field;
    if (json_get_string_field(body, "distance", &field))
        *distance_m = atof(field.c_str());
    if (json_get_string_field(body, "duration", &field))
        *duration_s = atof(field.c_str());

    std::string merged;
    size_t pos = 0;
    while (json_get_string_field(body, "polyline", &field, pos)) {
        size_t found = body.find("\"polyline\"", pos);
        pos = (found == std::string::npos) ? body.size() : found + 10;
        if (field.empty()) continue;
        if (!merged.empty()) merged.push_back(';');
        merged += field;
        if (merged.size() > 12000) break;
    }

    if (merged.empty()) return false;
    *polyline = compact_polyline_for_url(merged, 8000);
    return true;
}

static void *map_thread(void *) {
    const char *ak = amap_web_key();
    if (!is_safe_url_token(ak))
        set_nav_status("Map: set AMAP_WEB_KEY");

    int last_refresh = g_nav_refresh_request.load(std::memory_order_relaxed);
    bool last_route_valid = false;
    bool last_route_dest_known = false;
    double last_route_dest_lat = 0.0;
    double last_route_dest_lon = 0.0;
    bool last_route_origin_known = false;
    double last_route_origin_lat = 0.0;
    double last_route_origin_lon = 0.0;
    std::string last_route_poi_id;
    bool last_static_valid = false;
    int last_static_zoom = -1;
    int last_static_w = 0;
    int last_static_h = 0;
    double last_static_center_lat = 0.0;
    double last_static_center_lon = 0.0;
    double last_static_dest_lat = 0.0;
    double last_static_dest_lon = 0.0;
    std::string last_static_polyline;

    while (g_running) {
        int refresh = g_nav_refresh_request.load(std::memory_order_relaxed);
        int zoom = clamp_nav_zoom(g_nav_zoom.load(std::memory_order_relaxed));
        bool forced = refresh != last_refresh;
        bool active = current_page() == PAGE_NAV || forced;
        if (!active) {
            usleep(300000);
            continue;
        }
        if (forced)
            last_refresh = refresh;

        ak = amap_web_key();

        double vehicle_lat = 0.0, vehicle_lon = 0.0;
        bool vehicle_valid = false;
        get_nav_center(&vehicle_lat, &vehicle_lon, &vehicle_valid);
        if (!vehicle_valid) {
            set_nav_status("Map: waiting for location");
            sleep(1);
            continue;
        }
        double vehicle_gcj_lat = vehicle_lat;
        double vehicle_gcj_lon = vehicle_lon;
        nav_wgs84_to_gcj02(vehicle_lat, vehicle_lon,
                           &vehicle_gcj_lat, &vehicle_gcj_lon);
        double map_vehicle_lat = vehicle_gcj_lat;
        double map_vehicle_lon = vehicle_gcj_lon;

        int view_w = std::max(160, g_scr_w - 36);
        int view_h = std::max(120, g_scr_h - 136);
        int map_w = std::min(AMAP_STATIC_MAX_SIZE,
                             std::max(view_w, view_w + g_nav_preload_px * 2));
        int map_h = std::min(AMAP_STATIC_MAX_SIZE,
                             std::max(view_h, view_h + g_nav_preload_px * 2));

        double dest_lat = 0.0;
        double dest_lon = 0.0;
        bool has_dest = get_nav_destination(&dest_lat, &dest_lon);
        std::string dest_name;
        std::string dest_poi_id;
        {
            std::lock_guard<std::mutex> lock(g_nav_map_mutex);
            dest_name = g_nav_dest_name;
            dest_poi_id = g_nav_dest_poi_id;
        }
        double map_center_lat = map_vehicle_lat;
        double map_center_lon = map_vehicle_lon;

        {
            std::lock_guard<std::mutex> lock(g_nav_map_mutex);
            g_nav_vehicle_gcj_valid = true;
            g_nav_vehicle_gcj_lat = map_vehicle_lat;
            g_nav_vehicle_gcj_lon = map_vehicle_lon;
            if (!g_nav_gcj_center_valid) {
                g_nav_gcj_center_valid = true;
                g_nav_gcj_center_lat = map_vehicle_lat;
                g_nav_gcj_center_lon = map_vehicle_lon;
            }
            map_center_lat = g_nav_gcj_center_lat;
            map_center_lon = g_nav_gcj_center_lon;
            if (!g_nav_staticmap_enabled) {
                g_nav_map_bgr.release();
                g_nav_map_generation++;
                g_nav_map_has_route_path = false;
                g_nav_map_has_amap_overlay = false;
                g_nav_layer_signature_valid = false;
            }
        }

        if (has_dest) {
            // Destinations selected by AMap POI search are already GCJ-02.
            // Do not convert them again, or the route will miss the actual target.
            double map_dest_lat = dest_lat;
            double map_dest_lon = dest_lon;
            bool dest_changed =
                !last_route_dest_known ||
                fabs(map_dest_lat - last_route_dest_lat) > 0.000001 ||
                fabs(map_dest_lon - last_route_dest_lon) > 0.000001 ||
                dest_poi_id != last_route_poi_id;
            bool origin_changed =
                !last_route_origin_known ||
                fabs(map_vehicle_lat - last_route_origin_lat) > g_amap_move_threshold ||
                fabs(map_vehicle_lon - last_route_origin_lon) > g_amap_move_threshold;
            bool need_route = dest_changed || origin_changed;
            std::string route_polyline;
            double route_distance_m = 0.0;
            double route_duration_s = 0.0;
            bool route_valid = false;
            if (!need_route) {
                std::lock_guard<std::mutex> lock(g_nav_map_mutex);
                route_valid = g_nav_route_valid;
                route_polyline = g_nav_route_polyline;
                route_distance_m = g_nav_route_distance_m;
                route_duration_s = g_nav_route_duration_s;
                if (!route_valid || route_polyline.empty()) {
                    need_route = true;
                    printf("[NAV] route cache empty for unchanged destination, replanning\n");
                }
            }

            if (need_route) {
                if (!is_safe_url_token(ak)) {
                    route_valid = false;
                    route_polyline = nav_make_direct_polyline(map_vehicle_lat, map_vehicle_lon,
                                                              map_dest_lat, map_dest_lon);
                    route_distance_m = haversine_m(map_vehicle_lat, map_vehicle_lon,
                                                   map_dest_lat, map_dest_lon);
                    set_nav_status("Map: offline, set AMAP_WEB_KEY for route");
                } else {
                    set_nav_status("Map: fetching route once");
                    printf("[NAV] fetching AMap route origin=%.6f,%.6f dest=%.6f,%.6f name=%s\n",
                           map_vehicle_lat, map_vehicle_lon, map_dest_lat, map_dest_lon,
                           dest_name.c_str());
                    route_valid = amap_fetch_driving_route(ak,
                                                           map_vehicle_lat, map_vehicle_lon,
                                                           map_dest_lat, map_dest_lon,
                                                           &route_polyline,
                                                           &route_distance_m,
                                                           &route_duration_s);
                    if (route_valid) {
                        nav_append_endpoint_to_polyline(&route_polyline,
                                                        map_dest_lat, map_dest_lon);
                        g_nav_fetch_count.fetch_add(1, std::memory_order_relaxed);
                        printf("[NAV] route ok distance=%.0fm duration=%.0fs polyline_chars=%zu\n",
                               route_distance_m, route_duration_s, route_polyline.size());
                    } else {
                        g_nav_fetch_fail_count.fetch_add(1, std::memory_order_relaxed);
                        route_polyline = nav_make_direct_polyline(map_vehicle_lat, map_vehicle_lon,
                                                                  map_dest_lat, map_dest_lon);
                        route_distance_m = haversine_m(map_vehicle_lat, map_vehicle_lon,
                                                       map_dest_lat, map_dest_lon);
                        route_valid = true;
                        route_duration_s = 0.0;
                        printf("[NAV] route failed, using direct fallback distance=%.0fm\n",
                               route_distance_m);
                    }
                }
            }

            {
                std::lock_guard<std::mutex> lock(g_nav_map_mutex);
                bool layer_dirty_needed = false;
                if (!g_nav_user_panned && !g_nav_dragging) {
                    int fit_zoom = zoom;
                    double fit_center_lat = map_center_lat;
                    double fit_center_lon = map_center_lon;
                    if (nav_fit_two_points(map_vehicle_lat, map_vehicle_lon,
                                           map_dest_lat, map_dest_lon,
                                           view_w, view_h,
                                           &fit_zoom,
                                           &fit_center_lat,
                                           &fit_center_lon)) {
                        zoom = fit_zoom;
                        g_nav_zoom.store(zoom, std::memory_order_relaxed);
                        map_center_lat = fit_center_lat;
                        map_center_lon = fit_center_lon;
                        g_nav_gcj_center_valid = true;
                        g_nav_gcj_center_lat = fit_center_lat;
                        g_nav_gcj_center_lon = fit_center_lon;
                        g_nav_drag_offset_x = 0;
                        g_nav_drag_offset_y = 0;
                        layer_dirty_needed = true;
                    }
                }
                std::string next_polyline = route_valid ? route_polyline : "";
                if (!route_valid && !route_polyline.empty())
                    next_polyline = route_polyline;
                layer_dirty_needed =
                    layer_dirty_needed ||
                    !g_nav_dest_gcj_valid ||
                    fabs(g_nav_dest_gcj_lat - map_dest_lat) > 0.000001 ||
                    fabs(g_nav_dest_gcj_lon - map_dest_lon) > 0.000001 ||
                    g_nav_route_valid != route_valid ||
                    g_nav_route_polyline != next_polyline;
                g_nav_dest_lat = dest_lat;
                g_nav_dest_lon = dest_lon;
                g_nav_dest_gcj_valid = true;
                g_nav_dest_gcj_lat = map_dest_lat;
                g_nav_dest_gcj_lon = map_dest_lon;
                g_nav_route_polyline = next_polyline;
                g_nav_route_distance_m = route_distance_m;
                g_nav_route_duration_s = route_valid ? route_duration_s : 0.0;
                g_nav_route_valid = route_valid;
                g_nav_route_status = route_valid
                    ? (dest_name.empty() ? std::string("Driving") : dest_name)
                    : "Direct fallback";
                g_nav_status = g_nav_staticmap_enabled ? "Map: route cached" : "Map: offline route cached";
                if (layer_dirty_needed)
                    g_nav_layer_dirty = true;
            }
            last_route_valid = route_valid;
            last_route_dest_known = true;
            last_route_dest_lat = map_dest_lat;
            last_route_dest_lon = map_dest_lon;
            last_route_origin_known = true;
            last_route_origin_lat = map_vehicle_lat;
            last_route_origin_lon = map_vehicle_lon;
            last_route_poi_id = dest_poi_id;
        } else {
            std::lock_guard<std::mutex> lock(g_nav_map_mutex);
            g_nav_route_valid = false;
            g_nav_route_polyline.clear();
            g_nav_route_distance_m = 0.0;
            g_nav_route_duration_s = 0.0;
            g_nav_route_status = "No destination";
            g_nav_dest_gcj_valid = false;
            g_nav_status = "Map: offline";
            g_nav_map_has_route_path = false;
            g_nav_map_has_amap_overlay = false;
            g_nav_layer_dirty = true;
            last_route_valid = false;
            last_route_dest_known = false;
            last_route_origin_known = false;
            last_route_poi_id.clear();
        }

        if (!g_nav_staticmap_enabled) {
            last_static_valid = false;
            usleep(forced ? 100000 : 500000);
            continue;
        }

        std::string route_polyline;
        bool route_valid = false;
        {
            std::lock_guard<std::mutex> lock(g_nav_map_mutex);
            route_polyline = g_nav_route_polyline;
            route_valid = g_nav_route_valid;
            if (g_nav_gcj_center_valid) {
                map_center_lat = g_nav_gcj_center_lat;
                map_center_lon = g_nav_gcj_center_lon;
            }
        }

        bool static_unchanged =
            !forced &&
            last_static_valid &&
            last_static_zoom == zoom &&
            last_static_w == map_w &&
            last_static_h == map_h &&
            fabs(last_static_center_lat - map_center_lat) < 0.000001 &&
            fabs(last_static_center_lon - map_center_lon) < 0.000001 &&
            fabs(last_static_dest_lat - dest_lat) < 0.000001 &&
            fabs(last_static_dest_lon - dest_lon) < 0.000001 &&
            last_static_polyline == route_polyline;
        if (static_unchanged) {
            usleep(500000);
            continue;
        }

        int64_t fetch_not_before = g_nav_fetch_not_before_ms.load(std::memory_order_relaxed);
        int64_t now_ms = media_now_ms();
        if (fetch_not_before > now_ms) {
            set_nav_status("Map: waiting gesture");
            int64_t wait_ms = std::min<int64_t>(200, fetch_not_before - now_ms);
            usleep((useconds_t)(wait_ms * 1000));
            continue;
        }

        std::string paths_param;
        if (g_nav_staticmap_paths_enabled && route_valid && !route_polyline.empty()) {
            paths_param = "&paths=14,0x0066FF,1,,:";
            paths_param += compact_polyline_for_url(
                route_polyline,
                (size_t)g_nav_staticmap_polyline_max_chars);
        }
        std::string markers_param;
        if (vehicle_valid) {
            char marker[256];
            snprintf(marker, sizeof(marker),
                     "&markers=mid,0xFF3030,C:%.6f,%.6f",
                     map_vehicle_lon, map_vehicle_lat);
            markers_param = marker;
            if (has_dest) {
                snprintf(marker, sizeof(marker),
                         "%%7Cmid,0x00AA00,D:%.6f,%.6f",
                         dest_lon, dest_lat);
                markers_param += marker;
            }
        }
        std::string overlay_param = paths_param + markers_param;
        bool request_has_route_path = !paths_param.empty();
        bool request_has_amap_overlay = !overlay_param.empty();
        char url[4096];
        int url_len = snprintf(url, sizeof(url),
                               "https://restapi.amap.com/v3/staticmap?key=%s&location=%.6f,%.6f&zoom=%d&size=%d*%d%s",
                               ak, map_center_lon, map_center_lat, zoom, map_w, map_h,
                               overlay_param.c_str());
        if (url_len < 0 || url_len >= (int)sizeof(url)) {
            printf("[NAV] staticmap url too long (%d), shrinking route path\n", url_len);
            if (g_nav_staticmap_paths_enabled && route_valid && !route_polyline.empty()) {
                paths_param = "&paths=14,0x0066FF,1,,:";
                paths_param += compact_polyline_for_url(route_polyline, 1800);
                overlay_param = paths_param + markers_param;
                request_has_route_path = !paths_param.empty();
                request_has_amap_overlay = !overlay_param.empty();
                url_len = snprintf(url, sizeof(url),
                                   "https://restapi.amap.com/v3/staticmap?key=%s&location=%.6f,%.6f&zoom=%d&size=%d*%d%s",
                                   ak, map_center_lon, map_center_lat, zoom, map_w, map_h,
                                   overlay_param.c_str());
            }
            if (url_len < 0 || url_len >= (int)sizeof(url)) {
                paths_param.clear();
                overlay_param = markers_param;
                request_has_route_path = false;
                request_has_amap_overlay = !overlay_param.empty();
                url_len = snprintf(url, sizeof(url),
                                   "https://restapi.amap.com/v3/staticmap?key=%s&location=%.6f,%.6f&zoom=%d&size=%d*%d%s",
                                   ak, map_center_lon, map_center_lat, zoom, map_w, map_h,
                                   overlay_param.c_str());
            }
        }

        char out_path[PATH_MAX];
        snprintf(out_path, sizeof(out_path), "/tmp/device_amap_map_%d.png", (int)getpid());
        char cmd[8192];
        snprintf(cmd, sizeof(cmd), "wget -q -T 5 -O '%s' '%s'", out_path, url);

        set_nav_status("Map: fetching static");
        printf("[NAV] fetching AMap staticmap zoom=%d size=%dx%d url_len=%d route_path=%s overlay=%s\n",
               zoom, map_w, map_h, url_len,
               request_has_route_path ? "yes" : "no",
               request_has_amap_overlay ? "yes" : "no");
        int rc = system(cmd);
        bool retried_without_path = false;
        if (rc != 0 && !paths_param.empty()) {
            printf("[NAV] staticmap with route failed rc=%d, retrying markers only\n", rc);
            paths_param.clear();
            overlay_param = markers_param;
            request_has_route_path = false;
            request_has_amap_overlay = !overlay_param.empty();
            snprintf(url, sizeof(url),
                     "https://restapi.amap.com/v3/staticmap?key=%s&location=%.6f,%.6f&zoom=%d&size=%d*%d%s",
                     ak, map_center_lon, map_center_lat, zoom, map_w, map_h,
                     overlay_param.c_str());
            snprintf(cmd, sizeof(cmd), "wget -q -T 5 -O '%s' '%s'", out_path, url);
            set_nav_status("Map: retry static markers");
            rc = system(cmd);
            retried_without_path = true;
        }
        if (rc != 0) {
            g_nav_fetch_fail_count.fetch_add(1, std::memory_order_relaxed);
            set_nav_status("Map: fetch failed");
            printf("[NAV] staticmap fetch failed rc=%d\n", rc);
            sleep(2);
            continue;
        }

        cv::Mat img = cv::imread(out_path, cv::IMREAD_COLOR);
        if (img.empty() && !paths_param.empty() && !retried_without_path) {
            printf("[NAV] staticmap decode failed with route, retrying markers only\n");
            paths_param.clear();
            overlay_param = markers_param;
            request_has_route_path = false;
            request_has_amap_overlay = !overlay_param.empty();
            snprintf(url, sizeof(url),
                     "https://restapi.amap.com/v3/staticmap?key=%s&location=%.6f,%.6f&zoom=%d&size=%d*%d%s",
                     ak, map_center_lon, map_center_lat, zoom, map_w, map_h,
                     overlay_param.c_str());
            snprintf(cmd, sizeof(cmd), "wget -q -T 5 -O '%s' '%s'", out_path, url);
            set_nav_status("Map: retry static markers");
            if (system(cmd) == 0)
                img = cv::imread(out_path, cv::IMREAD_COLOR);
        }
        unlink(out_path);
        if (img.empty()) {
            g_nav_fetch_fail_count.fetch_add(1, std::memory_order_relaxed);
            set_nav_status("Map: decode failed");
            printf("[NAV] staticmap decode failed\n");
            sleep(2);
            continue;
        }
        if (img.cols != map_w || img.rows != map_h)
            cv::resize(img, img, cv::Size(map_w, map_h), 0, 0, cv::INTER_AREA);

        if (g_nav_refresh_request.load(std::memory_order_relaxed) != refresh) {
            set_nav_status("Map: stale ignored");
            continue;
        }

        {
            std::lock_guard<std::mutex> lock(g_nav_map_mutex);
            g_nav_map_bgr = img;
            g_nav_map_generation++;
            g_nav_map_has_route_path = request_has_route_path;
            g_nav_map_has_amap_overlay = request_has_amap_overlay;
            g_nav_status = "Map: cached";
            if (!g_nav_dragging) {
                g_nav_drag_offset_x = 0;
                g_nav_drag_offset_y = 0;
            }
            g_nav_zoom_preview_scale = 1.0;
            g_nav_layer_dirty = true;
        }
        g_nav_fetch_count.fetch_add(1, std::memory_order_relaxed);
        printf("[NAV] staticmap ok generation=%llu route_path=%s image=%dx%d\n",
               g_nav_map_generation,
               request_has_route_path ? "yes" : "no",
               map_w, map_h);
        last_refresh = refresh;
        last_static_valid = true;
        last_static_zoom = zoom;
        last_static_w = map_w;
        last_static_h = map_h;
        last_static_center_lat = map_center_lat;
        last_static_center_lon = map_center_lon;
        last_static_dest_lat = dest_lat;
        last_static_dest_lon = dest_lon;
        last_static_polyline = route_polyline;
    }
    return NULL;
}

static void *kb_thread(void *arg) {
    struct termios oldt, newt;
    bool term_ok = (tcgetattr(STDIN_FILENO, &oldt) == 0);
    if (term_ok) {
        newt = oldt;
        newt.c_lflag &= ~(ICANON | ECHO);
        tcsetattr(STDIN_FILENO, TCSANOW, &newt);
    }
    int old_flags = fcntl(STDIN_FILENO, F_GETFL, 0);
    if (old_flags >= 0)
        fcntl(STDIN_FILENO, F_SETFL, old_flags | O_NONBLOCK);

    while (g_running) {
        struct pollfd pfd = { .fd = STDIN_FILENO, .events = POLLIN };
        if (poll(&pfd, 1, 200) <= 0)
            continue;

        char ch = 0;
        if (read(STDIN_FILENO, &ch, 1) != 1)
            continue;

        if (ch == '1') set_mode(MODE_PARK);
        else if (ch == '2') set_mode(MODE_DRIVE);
        else if (ch == '3') set_mode(MODE_REVERSE);
        else if (ch == '4') set_mode(MODE_LOCK);
        else if (ch == '[') step_page(-1);
        else if (ch == ']') step_page(1);
        else if (ch == 'a' || ch == 'A') acknowledge_safety_alarm();
        else if (ch == 's' || ch == 'S') send_sos_now("keyboard");
        else if (ch == 'q' || ch == 27) g_running = 0; // q or ESC
    }

    if (old_flags >= 0)
        fcntl(STDIN_FILENO, F_SETFL, old_flags);
    if (term_ok)
        tcsetattr(STDIN_FILENO, TCSANOW, &oldt);
    return NULL;
}

// ============================================================================
// 触摸屏输入线程
// ============================================================================
static void *touch_thread(void *) {
    int ts_fd = -1;
    for (int i = 0; i < 32; i++) {
        char path[32];
        snprintf(path, sizeof(path), "/dev/input/event%d", i);
        int fd = open(path, O_RDONLY);
        if (fd < 0) continue;
        char name[128] = {0};
        if (ioctl(fd, EVIOCGNAME(sizeof(name)), name) >= 0) {
            char lower[128];
            for (int j = 0; name[j]; j++) lower[j] = (name[j] >= 'A' && name[j] <= 'Z') ? name[j] + 32 : name[j];
            lower[strlen(name)] = 0;
            if (strstr(lower, "touch") || strstr(lower, "fts_ts") || strstr(lower, "ft5x") || strstr(lower, "goodix") ||
                strstr(lower, "tsc")    || strstr(lower, "edt")   || strstr(lower, "ili9341")) {
                ts_fd = fd;
                printf("  Touch: %s (%s)\n", path, name);
                break;
            }
        }
        close(fd);
    }
    if (ts_fd < 0) { printf("  Touch: not found (keyboard only)\n"); return NULL; }

    // 获取触摸分辨率用于坐标映射（MT 协议使用 ABS_MT_POSITION_*）
    struct input_absinfo abs_x, abs_y;
    int x_min = 0, x_max = 4095, y_min = 0, y_max = 4095;
    if (ioctl(ts_fd, EVIOCGABS(ABS_MT_POSITION_X), &abs_x) == 0) { x_min = abs_x.minimum; x_max = abs_x.maximum; }
    if (ioctl(ts_fd, EVIOCGABS(ABS_MT_POSITION_Y), &abs_y) == 0) { y_min = abs_y.minimum; y_max = abs_y.maximum; }

    struct input_event ev;
    int touch_x = 0, touch_y = 0, slot = 0;
    int tracking_ids[32];  // 每个 MT slot 的 tracking ID
    std::fill(tracking_ids, tracking_ids + 32, -1);
    bool touch_active = false;
    int down_x = 0, down_y = 0, last_x = 0, last_y = 0;
    bool have_down = false;
    bool tap_reported = false;
    bool nav_pan_candidate = false;
    bool nav_pan_active = false;
    int nav_pan_start_offset_x = 0;
    int nav_pan_start_offset_y = 0;
    int nav_pan_dx = 0;
    int nav_pan_dy = 0;
    int nav_pan_delta_x = 0;
    int nav_pan_delta_y = 0;
    int last_tap_page = -1;
    int last_tap_x = -10000;
    int last_tap_y = -10000;
    int64_t last_tap_ms = 0;
    auto raw_to_screen_x = [&] (int raw) -> int {
        if (x_max == x_min) return 0;
        return (raw - x_min) * g_scr_w / (x_max - x_min);
    };
    auto raw_to_screen_y = [&] (int raw) -> int {
        if (y_max == y_min) return 0;
        return (raw - y_min) * g_scr_h / (y_max - y_min);
    };
    auto nav_pan_allowed_at = [&] (int sx, int sy) -> bool {
        if (current_page() != PAGE_NAV) return false;
        NavRects nr = get_nav_rects(g_scr_w, g_scr_h);
        if (point_in_rect(sx, sy, nr.zoom_out) ||
            point_in_rect(sx, sy, nr.refresh) ||
            point_in_rect(sx, sy, nr.zoom_in))
            return false;
        return point_in_rect(sx, sy, get_nav_map_rect(g_scr_w, g_scr_h));
    };

    while (g_running) {
        struct pollfd pfd = { .fd = ts_fd, .events = POLLIN };
        if (poll(&pfd, 1, 200) <= 0) continue;
        if (read(ts_fd, &ev, sizeof(ev)) != (int)sizeof(ev)) continue;

        bool tap = false;

        if (ev.type == EV_ABS) {
            if (ev.code == ABS_X || ev.code == ABS_MT_POSITION_X) touch_x = ev.value;
            else if (ev.code == ABS_Y || ev.code == ABS_MT_POSITION_Y) touch_y = ev.value;
            else if (ev.code == ABS_MT_SLOT) {
                if (ev.value >= 0 && ev.value < (int)(sizeof(tracking_ids) / sizeof(tracking_ids[0])))
                    slot = ev.value;
            } else if (ev.code == ABS_MT_TRACKING_ID) {
                if (slot >= 0 && slot < (int)(sizeof(tracking_ids) / sizeof(tracking_ids[0])))
                    tracking_ids[slot] = ev.value;
            }
        }

        if (ev.type == EV_KEY && ev.code == BTN_TOUCH && ev.value == 1) {
            down_x = last_x = touch_x;
            down_y = last_y = touch_y;
            have_down = true;
            tap_reported = false;
            nav_pan_candidate = nav_pan_allowed_at(raw_to_screen_x(down_x),
                                                   raw_to_screen_y(down_y));
            nav_pan_active = false;
            nav_get_drag_offset(&nav_pan_start_offset_x, &nav_pan_start_offset_y);
            nav_pan_dx = nav_pan_start_offset_x;
            nav_pan_dy = nav_pan_start_offset_y;
            nav_pan_delta_x = nav_pan_delta_y = 0;
        } else if (ev.type == EV_KEY && ev.code == BTN_TOUCH && ev.value == 0) {
            last_x = touch_x;
            last_y = touch_y;
            if (nav_pan_active) {
                nav_commit_drag(nav_pan_dx, nav_pan_dy,
                                nav_pan_delta_x, nav_pan_delta_y);
                tap_reported = true;
                nav_pan_active = false;
                nav_pan_candidate = false;
            }
            if (!tap_reported)
                tap = true;
        }

        if (ev.type == EV_SYN && ev.code == SYN_REPORT) {
            bool any = false;
            for (int s = 0; s < 32; s++)
                if (tracking_ids[s] >= 0) { any = true; break; }
            // tracking ID 从有效变为全部无效 → 抬起
            if (any && !touch_active) {
                down_x = touch_x;
                down_y = touch_y;
                have_down = true;
                tap_reported = false;
                nav_pan_candidate = nav_pan_allowed_at(raw_to_screen_x(down_x),
                                                       raw_to_screen_y(down_y));
                nav_pan_active = false;
                nav_get_drag_offset(&nav_pan_start_offset_x, &nav_pan_start_offset_y);
                nav_pan_dx = nav_pan_start_offset_x;
                nav_pan_dy = nav_pan_start_offset_y;
                nav_pan_delta_x = nav_pan_delta_y = 0;
            }
            if (any) {
                last_x = touch_x;
                last_y = touch_y;
                if (nav_pan_candidate && have_down) {
                    int down_sx = raw_to_screen_x(down_x);
                    int down_sy = raw_to_screen_y(down_y);
                    int cur_sx = raw_to_screen_x(last_x);
                    int cur_sy = raw_to_screen_y(last_y);
                    nav_pan_delta_x = cur_sx - down_sx;
                    nav_pan_delta_y = cur_sy - down_sy;
                    nav_pan_dx = nav_pan_start_offset_x + nav_pan_delta_x;
                    nav_pan_dy = nav_pan_start_offset_y + nav_pan_delta_y;
                    if (nav_pan_active ||
                        abs(nav_pan_delta_x) + abs(nav_pan_delta_y) >= 8) {
                        nav_pan_active = true;
                        tap_reported = true;
                        nav_set_drag_offset(nav_pan_dx, nav_pan_dy);
                    }
                }
            }
            if (!any && touch_active) {
                last_x = touch_x;
                last_y = touch_y;
                if (nav_pan_active) {
                    nav_commit_drag(nav_pan_dx, nav_pan_dy,
                                    nav_pan_delta_x, nav_pan_delta_y);
                    tap_reported = true;
                    nav_pan_active = false;
                    nav_pan_candidate = false;
                }
                if (!tap_reported)
                    tap = true;
            }
            touch_active = any;
        }

        int sx = 0;
        if (tap) {
            if (x_max == x_min || y_max == y_min) {
                have_down = false;
                continue;
            }
            // 映射到屏幕坐标
            sx = raw_to_screen_x(touch_x);
            int sy = raw_to_screen_y(touch_y);
            int down_sx = sx, down_sy = sy, last_sx = sx, last_sy = sy;
            if (have_down) {
                down_sx = raw_to_screen_x(down_x);
                down_sy = raw_to_screen_y(down_y);
                last_sx = raw_to_screen_x(last_x);
                last_sy = raw_to_screen_y(last_y);
            }
            int dx = last_sx - down_sx;
            int dy = last_sy - down_sy;
            if (abs(dx) >= g_scr_w * 18 / 100 && abs(dx) >= abs(dy) * 3 / 2) {
                step_page(dx < 0 ? 1 : -1);
                have_down = false;
                continue;
            }
            int hit_sx = have_down ? last_sx : sx;
            int hit_sy = have_down ? last_sy : sy;
            have_down = false;
            tap_reported = true;
            int page_at_tap = current_page();
            int64_t tap_ms = touch_now_ms();
            int dist = abs(hit_sx - last_tap_x) + abs(hit_sy - last_tap_y);
            if (page_at_tap == last_tap_page &&
                tap_ms - last_tap_ms >= 0 &&
                tap_ms - last_tap_ms < 250 &&
                dist < 28) {
                printf("[TOUCH] duplicate ignored page=%d x=%d y=%d dt=%lldms\n",
                       page_at_tap, hit_sx, hit_sy,
                       (long long)(tap_ms - last_tap_ms));
                continue;
            }
            last_tap_page = page_at_tap;
            last_tap_x = hit_sx;
            last_tap_y = hit_sy;
            last_tap_ms = tap_ms;
            Rect alarm = get_alarm_button_rect(g_scr_w, g_scr_h);
            Rect sos_send = get_sos_send_button_rect(g_scr_w, g_scr_h);
            if (safety_alarm_active()) {
                if (point_in_rect(hit_sx, hit_sy, sos_send)) {
                    send_sos_now("touch");
                    continue;
                }
                if (point_in_rect(hit_sx, hit_sy, alarm)) {
                    acknowledge_safety_alarm();
                    continue;
                }
            }
            if (current_page() == PAGE_MUSIC) {
                MusicRects mr = get_music_rects(g_scr_w, g_scr_h);
                if (point_in_rect(hit_sx, hit_sy, mr.progress)) {
                    int duration = g_music_duration_ms.load(std::memory_order_relaxed);
                    music_seek_to_ms(progress_ms_from_x(hit_sx, mr.progress, duration));
                    continue;
                }
                if (point_in_rect(hit_sx, hit_sy, mr.prev)) {
                    printf("[TOUCH] music prev x=%d y=%d\n", hit_sx, hit_sy);
                    music_select_delta(-1);
                    start_music_playback();
                    continue;
                }
                if (point_in_rect(hit_sx, hit_sy, mr.play)) {
                    printf("[TOUCH] music play x=%d y=%d\n", hit_sx, hit_sy);
                    toggle_music_playback();
                    continue;
                }
                if (point_in_rect(hit_sx, hit_sy, mr.next)) {
                    printf("[TOUCH] music next x=%d y=%d\n", hit_sx, hit_sy);
                    music_select_delta(1);
                    start_music_playback();
                    continue;
                }
                if (point_in_rect(hit_sx, hit_sy, mr.vol_down)) {
                    int volume = g_music_volume.load(std::memory_order_relaxed);
                    music_set_volume(volume - 5);
                    continue;
                }
                if (point_in_rect(hit_sx, hit_sy, mr.vol_up)) {
                    int volume = g_music_volume.load(std::memory_order_relaxed);
                    music_set_volume(volume + 5);
                    continue;
                }
                if (point_in_rect(hit_sx, hit_sy, mr.mode)) {
                    int mode = g_music_repeat_mode.load(std::memory_order_relaxed);
                    music_set_repeat_mode((mode + 1) % 3);
                    continue;
                }
            }
            if (current_page() == PAGE_VIDEO) {
                VideoRects vr = get_video_rects(g_scr_w, g_scr_h);
                if (point_in_rect(hit_sx, hit_sy, vr.progress)) {
                    int duration = g_video_duration_ms.load(std::memory_order_relaxed);
                    video_seek_to_ms(progress_ms_from_x(hit_sx, vr.progress, duration));
                    continue;
                }
                if (point_in_rect(hit_sx, hit_sy, vr.prev)) {
                    printf("[TOUCH] video prev x=%d y=%d\n", hit_sx, hit_sy);
                    video_select_delta(-1);
                    start_video_playback();
                    continue;
                }
                if (point_in_rect(hit_sx, hit_sy, vr.play)) {
                    printf("[TOUCH] video play x=%d y=%d\n", hit_sx, hit_sy);
                    toggle_video_playback();
                    continue;
                }
                if (point_in_rect(hit_sx, hit_sy, vr.next)) {
                    printf("[TOUCH] video next x=%d y=%d\n", hit_sx, hit_sy);
                    video_select_delta(1);
                    start_video_playback();
                    continue;
                }
            }
            if (current_page() == PAGE_NAV) {
                NavRects nr = get_nav_rects(g_scr_w, g_scr_h);
                if (point_in_rect(hit_sx, hit_sy, nr.zoom_out)) {
                    nav_change_zoom(-1);
                    continue;
                }
                if (point_in_rect(hit_sx, hit_sy, nr.refresh)) {
                    nav_recenter_to_vehicle();
                    continue;
                }
                if (point_in_rect(hit_sx, hit_sy, nr.zoom_in)) {
                    nav_change_zoom(1);
                    continue;
                }
            }
            auto br = get_button_rects(g_scr_w, g_scr_h);
            if (current_page() == PAGE_CAMERA &&
                hit_sy >= br.btn_y && hit_sy <= br.btn_y + br.btn_h) {
                for (int i = 0; i < MODE_COUNT; i++) {
                    int x1 = br.start_x + (br.btn_w + br.btn_gap) * i;
                    int x2 = x1 + br.btn_w;
                    if (hit_sx >= x1 && hit_sx < x2) {
                        set_mode(i);
                        break;
                    }
                }
            }
        }
    }
    close(ts_fd);
    return NULL;
}

// ============================================================================
// WebSocket 辅助函数
// ============================================================================

static bool has_ws_clients(WSServer *ws) {
    for (int i = 0; i < WS_MAX_CLIENTS; i++)
        if (ws->clients[i].active && ws->clients[i].handshaken) return true;
    return false;
}

static bool has_video_clients(WSServer *ws) {
    for (int i = 0; i < WS_MAX_CLIENTS; i++)
        if (ws->clients[i].active && ws->clients[i].handshaken && !ws->clients[i].state_only) return true;
    return false;
}

static void send_vehicle_state(WSServer *ws) {
    if (!has_ws_clients(ws)) return;

    char json[32768];
    double glat = 0, glon = 0;
    float gspeed = 0, galt = 0;
    int gsat = 0, gfix = 0;
    bool gps_valid = false, netloc_valid = false;
    bool gps_fresh = false;
    int gps_age_sec = -1;
    const char *location_source = "NONE";

    {
        std::lock_guard<std::mutex> lock(g_sensor_mutex);
        LocationSnapshot loc = current_location_locked(time(NULL));
        gps_valid = loc.gps_fresh;
        gps_fresh = loc.gps_fresh;
        netloc_valid = loc.netloc_valid && !loc.gps_fresh;
        gps_age_sec = loc.gps_age_sec;
        location_source = loc.source;
        glat = loc.valid ? loc.lat : 0.0;
        glon = loc.valid ? loc.lon : 0.0;
        gspeed = g_gps.speed;
        galt = g_gps.altitude;
        gsat = g_gps.satellites;
        gfix = g_gps.fix_quality;
    }

    IMU_Data imu;
    IRTempData ir;
    LowerUartData lower;
    {
        std::lock_guard<std::mutex> lock(g_sensor_mutex);
        imu = g_imu;
        ir = g_ir_temp;
        lower = g_lower_uart;
    }

    SafetyEvent sev;
    std::vector<SafetyEventSummary> safety_history;
    {
        std::lock_guard<std::mutex> lock(g_safety_mutex);
        sev = g_safety_event;
        safety_history = g_safety_history;
    }

    AdasState adas;
    {
        std::lock_guard<std::mutex> lock(g_adas_mutex);
        adas = g_adas_state;
    }

    TripState trip;
    {
        std::lock_guard<std::mutex> lock(g_trip_mutex);
        trip = g_trip_state;
    }

    std::string nav_route_polyline;
    std::string nav_route_status;
    std::string nav_dest_name;
    std::string nav_dest_address;
    std::string nav_dest_poi_id;
    double nav_dest_lat = 0.0;
    double nav_dest_lon = 0.0;
    double nav_route_distance_m = 0.0;
    double nav_route_duration_s = 0.0;
    bool nav_route_valid = false;
    bool nav_dynamic_dest_valid = false;
    {
        std::lock_guard<std::mutex> lock(g_nav_map_mutex);
        nav_route_polyline = g_nav_route_polyline;
        nav_route_status = g_nav_route_status;
        nav_dest_name = g_nav_dest_name;
        nav_dest_address = g_nav_dest_address;
        nav_dest_poi_id = g_nav_dest_poi_id;
        nav_dest_lat = g_nav_dest_lat;
        nav_dest_lon = g_nav_dest_lon;
        nav_route_distance_m = g_nav_route_distance_m;
        nav_route_duration_s = g_nav_route_duration_s;
        nav_route_valid = g_nav_route_valid;
        nav_dynamic_dest_valid = g_nav_dynamic_dest_valid;
    }

    std::string safety_history_json = build_safety_history_json(safety_history);
    std::string nav_route_polyline_json = json_escape(nav_route_polyline.c_str());
    std::string nav_route_status_json = json_escape(nav_route_status.c_str());
    std::string nav_dest_name_json = json_escape(nav_dest_name.c_str());
    std::string nav_dest_address_json = json_escape(nav_dest_address.c_str());
    std::string nav_dest_poi_id_json = json_escape(nav_dest_poi_id.c_str());
    std::string adas_target_json = json_escape(adas.target_label);
    std::string sev_type_json = json_escape(sev.type);
    std::string sev_message_json = json_escape(sev.message);
    std::string sev_snapshot_json = json_escape(sev.snapshot_saved ? sev.image_path : "");
    std::string sev_upload_status_json = json_escape(sev.sos_upload_status);
    time_t now_ts = time(NULL);
    int lower_age_sec = lower.ts > 0 ?
        (int)std::max((time_t)0, now_ts - lower.ts) : -1;
    bool lower_fresh = lower.ts > 0 && lower_age_sec <= g_lower_uart_stale_sec;
    std::string lower_dev_json = json_escape(lower.dev);
    int music_count = g_music_track_count.load(std::memory_order_relaxed);
    int music_track = g_music_track.load(std::memory_order_relaxed);
    if (music_track < 0 || music_track >= music_count)
        music_track = 0;
    bool music_playing = g_music_playing.load(std::memory_order_relaxed);
    int music_volume = g_music_volume.load(std::memory_order_relaxed);
    int music_played_ms = g_music_played_ms.load(std::memory_order_relaxed);
    int music_duration_ms = g_music_duration_ms.load(std::memory_order_relaxed);
    int music_repeat_mode = g_music_repeat_mode.load(std::memory_order_relaxed);
    bool music_playlist_active =
        g_music_playlist_active.load(std::memory_order_relaxed) != 0;
    std::string music_title_json = json_escape(get_music_track_title(music_track).c_str());
    std::string music_status_json = json_escape(get_music_status_text().c_str());
    std::string music_tracks_json = build_music_tracks_json(12);
    int video_count = g_video_track_count.load(std::memory_order_relaxed);
    int video_track = g_video_track.load(std::memory_order_relaxed);
    if (video_track < 0 || video_track >= video_count)
        video_track = 0;
    bool video_playing = g_video_playing.load(std::memory_order_relaxed);
    int video_played_ms = g_video_played_ms.load(std::memory_order_relaxed);
    int video_duration_ms = g_video_duration_ms.load(std::memory_order_relaxed);
    bool video_audio_active =
        g_video_audio_active.load(std::memory_order_relaxed) != 0;
    std::string video_title_json = json_escape(get_video_track_title(video_track).c_str());
    std::string video_status_json = json_escape(get_video_status_text().c_str());
    std::string video_tracks_json = build_video_tracks_json(12);
    int perf_ui_fps = g_perf_ui_fps.load(std::memory_order_relaxed);
    int perf_yolo_fps = g_perf_yolo_fps.load(std::memory_order_relaxed);
    int perf_jpeg_fps = g_perf_jpeg_fps.load(std::memory_order_relaxed);
    int perf_yolo_total = g_perf_yolo_total.load(std::memory_order_relaxed);
    int perf_jpeg_total = g_perf_jpeg_total.load(std::memory_order_relaxed);
    bool perf_camera_on = g_perf_camera_on.load(std::memory_order_relaxed) != 0;
    bool perf_yolo_on = g_perf_yolo_on.load(std::memory_order_relaxed) != 0;
    bool perf_jpeg_on = g_perf_jpeg_on.load(std::memory_order_relaxed) != 0;
    bool perf_video_clients = g_perf_video_clients.load(std::memory_order_relaxed) != 0;
    int perf_idle_sleep_us = g_perf_idle_sleep_us.load(std::memory_order_relaxed);
    int perf_yolo_interval = g_perf_yolo_interval.load(std::memory_order_relaxed);
    int perf_jpeg_interval = g_perf_jpeg_interval.load(std::memory_order_relaxed);
    bool perf_auto_power_enabled =
        g_perf_auto_power_enabled.load(std::memory_order_relaxed) != 0;
    bool perf_auto_power_active =
        g_perf_auto_power_active.load(std::memory_order_relaxed) != 0;
    int perf_auto_power_reason =
        g_perf_auto_power_reason.load(std::memory_order_relaxed);
    int power_profile = g_power_profile.load(std::memory_order_relaxed);

    int n = snprintf(json, sizeof(json),
        "{"
        "\"mode\":\"%s\","
        "\"page\":\"%s\","
        "\"mode_labels\":[\"PARK\",\"DRIVE\",\"REVERSE\",\"LOCK\"],"
        "\"ts\":%ld,"
        "\"runtime\":{"
          "\"ui_fps\":%d,"
          "\"yolo_fps\":%d,"
          "\"jpeg_fps\":%d,"
          "\"yolo_total\":%d,"
          "\"jpeg_total\":%d,"
          "\"camera_on\":%s,"
          "\"yolo_on\":%s,"
          "\"jpeg_on\":%s,"
          "\"video_clients\":%s,"
          "\"idle_sleep_us\":%d,"
          "\"yolo_interval\":%d,"
          "\"jpeg_interval\":%d,"
          "\"auto_power\":%s,"
          "\"auto_power_active\":%s,"
          "\"policy_reason\":\"%s\","
          "\"power_profile\":\"%s\","
          "\"power_profile_level\":%d"
        "},"
        "\"music\":{"
          "\"playing\":%s,"
          "\"track_index\":%d,"
          "\"track_count\":%d,"
          "\"title\":\"%s\","
          "\"volume\":%d,"
          "\"played_ms\":%d,"
          "\"duration_ms\":%d,"
          "\"repeat_mode\":%d,"
          "\"repeat\":\"%s\","
          "\"playlist\":%s,"
          "\"status\":\"%s\","
          "\"tracks\":%s"
        "},"
        "\"video\":{"
          "\"playing\":%s,"
          "\"track_index\":%d,"
          "\"track_count\":%d,"
          "\"title\":\"%s\","
          "\"played_ms\":%d,"
          "\"duration_ms\":%d,"
          "\"audio\":%s,"
          "\"status\":\"%s\","
          "\"tracks\":%s"
        "},"
        "\"connection\":{\"rssi\":0,\"netloc\":%s},"
        "\"gps\":{"
          "\"lat\":%.6f,\"lon\":%.6f,"
          "\"speed\":%.1f,\"alt\":%.0f,"
          "\"satellites\":%d,\"fix_quality\":%d,"
          "\"valid\":%s,"
          "\"fresh\":%s,"
          "\"age_sec\":%d,"
          "\"source\":\"%s\""
        "},"
        "\"nav\":{"
          "\"route_valid\":%s,"
          "\"destination_set\":%s,"
          "\"dest_name\":\"%s\","
          "\"dest_address\":\"%s\","
          "\"dest_poi_id\":\"%s\","
          "\"dest_lat\":%.6f,"
          "\"dest_lon\":%.6f,"
          "\"distance_m\":%.1f,"
          "\"duration_s\":%.1f,"
          "\"status\":\"%s\","
          "\"polyline\":\"%s\""
        "},"
        "\"trip\":{"
          "\"enabled\":%s,"
          "\"active\":%s,"
          "\"points\":%d,"
          "\"distance_m\":%.1f,"
          "\"max_speed\":%.1f,"
          "\"start_ts\":%ld,"
          "\"last_ts\":%ld,"
          "\"start_lat\":%.6f,"
          "\"start_lon\":%.6f,"
          "\"last_lat\":%.6f,"
          "\"last_lon\":%.6f"
        "},"
        "\"imu\":{"
          "\"roll\":%.1f,\"pitch\":%.1f,\"yaw\":%.1f,"
          "\"accel_x\":%.3f,\"accel_y\":%.3f,\"accel_z\":%.3f,"
          "\"gyro_x\":%.1f,\"gyro_y\":%.1f,\"gyro_z\":%.1f,"
          "\"temp\":%.1f,\"valid\":%s"
        "},"
        "\"lower_uart\":{"
          "\"distance_m\":%.2f,"
          "\"temp_c\":%.1f,"
          "\"humidity_pct\":%.1f,"
          "\"distance_valid\":%s,"
          "\"temp_valid\":%s,"
          "\"humidity_valid\":%s,"
          "\"fresh\":%s,"
          "\"age_sec\":%d,"
          "\"lines\":%u,"
          "\"dev\":\"%s\""
        "},"
        "\"ir_temp\":{"
          "\"object_c\":%.1f,"
          "\"ambient_c\":%.1f,"
          "\"valid\":%s,"
          "\"alarm\":%s,"
          "\"threshold_c\":%.1f,"
          "\"ts\":%ld"
        "},"
        "\"adas\":{"
          "\"risk\":\"%s\","
          "\"risk_level\":%d,"
          "\"reverse\":%s,"
          "\"targets\":%d,"
          "\"has_target\":%s,"
          "\"target\":\"%s\","
          "\"distance_m\":%.1f,"
          "\"ttc_s\":%.1f,"
          "\"ts\":%ld"
        "},"
        "\"safety_event\":{"
          "\"active\":%s,"
          "\"acknowledged\":%s,"
          "\"suspected_accident\":%s,"
          "\"type\":\"%s\","
          "\"message\":\"%s\","
          "\"severity\":%d,"
          "\"ts\":%ld,"
          "\"gps_valid\":%s,"
          "\"lat\":%.6f,\"lon\":%.6f,"
          "\"snapshot_saved\":%s,"
          "\"snapshot\":\"%s\","
          "\"sos_pending\":%s,"
          "\"sos_sent\":%s,"
          "\"sos_cancelled\":%s,"
          "\"sos_remaining_sec\":%d,"
          "\"sos_deadline_ts\":%ld,"
          "\"sos_sent_ts\":%ld,"
          "\"sos_upload_pending\":%s,"
          "\"sos_upload_done\":%s,"
          "\"sos_upload_failed\":%s,"
          "\"sos_upload_attempts\":%d,"
          "\"sos_upload_status\":\"%s\","
          "\"sos_upload_ts\":%ld,"
          "\"sos_upload_next_retry_ts\":%ld"
        "},"
        "\"safety_events\":%s"
        "}",
        g_mode_names[current_mode()],
        g_page_names[current_page()],
        (long)now_ts,
        perf_ui_fps,
        perf_yolo_fps,
        perf_jpeg_fps,
        perf_yolo_total,
        perf_jpeg_total,
        perf_camera_on ? "true" : "false",
        perf_yolo_on ? "true" : "false",
        perf_jpeg_on ? "true" : "false",
        perf_video_clients ? "true" : "false",
        perf_idle_sleep_us,
        perf_yolo_interval,
        perf_jpeg_interval,
        perf_auto_power_enabled ? "true" : "false",
        perf_auto_power_active ? "true" : "false",
        auto_power_reason_name(perf_auto_power_reason),
        power_profile_name(power_profile),
        power_profile,
        music_playing ? "true" : "false",
        music_track,
        music_count,
        music_title_json.c_str(),
        music_volume,
        music_played_ms,
        music_duration_ms,
        music_repeat_mode,
        music_repeat_mode_name(music_repeat_mode),
        music_playlist_active ? "true" : "false",
        music_status_json.c_str(),
        music_tracks_json.c_str(),
        video_playing ? "true" : "false",
        video_track,
        video_count,
        video_title_json.c_str(),
        video_played_ms,
        video_duration_ms,
        video_audio_active ? "true" : "false",
        video_status_json.c_str(),
        video_tracks_json.c_str(),
        netloc_valid ? "true" : "false",
        glat, glon, gspeed, galt, gsat, gfix,
        gps_valid ? "true" : "false",
        gps_fresh ? "true" : "false",
        gps_age_sec,
        location_source,
        nav_route_valid ? "true" : "false",
        nav_dynamic_dest_valid ? "true" : "false",
        nav_dest_name_json.c_str(),
        nav_dest_address_json.c_str(),
        nav_dest_poi_id_json.c_str(),
        nav_dest_lat,
        nav_dest_lon,
        nav_route_distance_m,
        nav_route_duration_s,
        nav_route_status_json.c_str(),
        nav_route_polyline_json.c_str(),
        g_trip_enabled ? "true" : "false",
        trip.active ? "true" : "false",
        trip.points,
        trip.total_distance_m,
        trip.max_speed_kmh,
        (long)trip.start_ts,
        (long)trip.last_ts,
        trip.start_lat,
        trip.start_lon,
        trip.last_lat,
        trip.last_lon,
        imu.roll, imu.pitch, imu.yaw,
        imu.accel_x, imu.accel_y, imu.accel_z,
        imu.gyro_x, imu.gyro_y, imu.gyro_z,
        imu.temperature,
        imu.valid ? "true" : "false",
        lower.distance_m,
        lower.temp_c,
        lower.humidity_pct,
        lower.distance_valid ? "true" : "false",
        lower.temp_valid ? "true" : "false",
        lower.humidity_valid ? "true" : "false",
        lower_fresh ? "true" : "false",
        lower_age_sec,
        lower.lines,
        lower_dev_json.c_str(),
        ir.object_c,
        ir.ambient_c,
        ir.valid ? "true" : "false",
        ir.alarm ? "true" : "false",
        g_ir_temp_alarm_c,
        (long)ir.ts,
        risk_level_name(adas.risk_level),
        adas.risk_level,
        adas.reverse ? "true" : "false",
        adas.target_count,
        adas.has_target ? "true" : "false",
        adas_target_json.c_str(),
        adas.nearest_distance_m,
        adas.ttc_s,
        (long)adas.ts,
        sev.active ? "true" : "false",
        sev.acknowledged ? "true" : "false",
        (sev.active && !sev.acknowledged) ? "true" : "false",
        sev_type_json.c_str(),
        sev_message_json.c_str(),
        sev.severity,
        (long)sev.ts,
        sev.gps_valid ? "true" : "false",
        sev.lat, sev.lon,
        sev.snapshot_saved ? "true" : "false",
        sev_snapshot_json.c_str(),
        sev.sos_pending ? "true" : "false",
        sev.sos_sent ? "true" : "false",
        sev.sos_cancelled ? "true" : "false",
        safety_sos_remaining_sec(sev),
        (long)sev.sos_deadline_ts,
        (long)sev.sos_sent_ts,
        sev.sos_upload_pending ? "true" : "false",
        sev.sos_upload_done ? "true" : "false",
        sev.sos_upload_failed ? "true" : "false",
        sev.sos_upload_attempts,
        sev_upload_status_json.c_str(),
        (long)sev.sos_upload_ts,
        (long)sev.sos_upload_next_retry_ts,
        safety_history_json.c_str()
    );

    if (n > 0 && n < (int)sizeof(json))
        ws_broadcast_text(ws, json, n);
}

static bool ws_extract_int_value(const char *data, const char *key, int *out) {
    if (!data || !key || !out)
        return false;
    const char *p = strstr(data, key);
    if (!p)
        return false;
    p = strchr(p, ':');
    if (!p)
        return false;
    p++;
    while (*p == ' ' || *p == '"' || *p == '\t')
        p++;
    char *end = NULL;
    long value = strtol(p, &end, 10);
    if (end == p)
        return false;
    *out = (int)value;
    return true;
}

static bool ws_extract_double_value(const char *data, const char *key, double *out) {
    if (!data || !key || !out)
        return false;
    const char *p = strstr(data, key);
    if (!p)
        return false;
    p = strchr(p, ':');
    if (!p)
        return false;
    p++;
    while (*p == ' ' || *p == '"' || *p == '\t')
        p++;
    char *end = NULL;
    double value = strtod(p, &end);
    if (end == p || !isfinite(value))
        return false;
    *out = value;
    return true;
}

static void handle_ws_command(WSServer *ws, const char *data, int len) {
    if (!data || len <= 0) return;
    std::string payload(data, data + std::max(0, len));
    int client_idx = ws ? ws->last_client_index : -1;
    int preview_len = len < 220 ? len : 220;
    char preview[221];
    memcpy(preview, data, preview_len);
    preview[preview_len] = '\0';
    for (int i = 0; i < preview_len; ++i) {
        unsigned char ch = (unsigned char)preview[i];
        if (ch < 32 || ch == 127) preview[i] = ' ';
    }
    printf("[WS] command from client %d (%dB): %s%s\n",
           client_idx, len, preview, len > preview_len ? "..." : "");
    // Client command: {"cmd":"set_mode","value":"DRIVE"} or {"cmd":"ping"}
    if (strstr(data, "\"subscribe\"") && strstr(data, "\"state\"")) {
        int idx = ws->last_client_index;
        if (idx >= 0 && idx < WS_MAX_CLIENTS && ws->clients[idx].active) {
            ws->clients[idx].state_only = 1;
            printf("[WS] Client %d subscribed to state only\n", idx);
        }
    } else if (strstr(data, "\"set_auto_power\"")) {
        int numeric = 1;
        if (ws_extract_int_value(data, "\"value\"", &numeric)) {
            g_auto_power_enabled.store(numeric != 0, std::memory_order_relaxed);
        } else {
            const char *val = strstr(data, "\"value\"");
            if (!val) return;
            val = strchr(val + 7, '"');
            if (!val) return;
            val++;
            bool enabled = strncmp(val, "true", 4) == 0 ||
                           strncmp(val, "TRUE", 4) == 0 ||
                           strncmp(val, "on", 2) == 0 ||
                           strncmp(val, "ON", 2) == 0 ||
                           strncmp(val, "1", 1) == 0;
            g_auto_power_enabled.store(enabled ? 1 : 0, std::memory_order_relaxed);
        }
    } else if (strstr(data, "\"set_power_profile\"")) {
        const char *val = strstr(data, "\"value\"");
        int numeric = POWER_BALANCED;
        if (ws_extract_int_value(data, "\"value\"", &numeric)) {
            set_power_profile(numeric);
        } else {
            if (!val) return;
            val = strchr(val + 7, '"');
            if (!val) return;
            val++;
            set_power_profile(parse_power_profile(val, POWER_BALANCED));
        }
    } else if (strstr(data, "\"set_navigation_destination\"") ||
               strstr(data, "\"set_nav_destination\"")) {
        double lat = 0.0;
        double lon = 0.0;
        if (!ws_extract_double_value(data, "\"lat\"", &lat) ||
            !ws_extract_double_value(data, "\"lon\"", &lon))
            return;
        std::string name;
        std::string address;
        std::string poi_id;
        json_get_string_field(payload, "name", &name);
        json_get_string_field(payload, "address", &address);
        json_get_string_field(payload, "poi_id", &poi_id);
        printf("[WS] set_navigation_destination lat=%.6f lon=%.6f name=%s address=%s poi_id=%s\n",
               lat, lon, name.c_str(), address.c_str(), poi_id.c_str());
        set_nav_destination(lat, lon, name.c_str(), address.c_str(), poi_id.c_str());
        const char *ack = "{\"nav_destination_set\":true}";
        ws_broadcast_text(ws, ack, (int)strlen(ack));
    } else if (strstr(data, "\"set_mode\"")) {
        const char *val = strstr(data, "\"value\"");
        if (!val) return;
        val = strchr(val + 7, '"');
        if (!val) return;
        val++;
        if (strncmp(val, "PARK", 4) == 0) set_mode(MODE_PARK);
        else if (strncmp(val, "DRIVE", 5) == 0) set_mode(MODE_DRIVE);
        else if (strncmp(val, "REVERSE", 7) == 0) set_mode(MODE_REVERSE);
        else if (strncmp(val, "LOCK", 4) == 0) set_mode(MODE_LOCK);
    } else if (strstr(data, "\"send_sos\"")) {
        send_sos_now("websocket");
    } else if (strstr(data, "\"cancel_sos\"")) {
        cancel_sos_and_acknowledge();
    } else if (strstr(data, "\"reset_trip\"")) {
        reset_trip_state();
    } else if (strstr(data, "\"music_play\"")) {
        start_music_playback();
    } else if (strstr(data, "\"music_pause\"")) {
        pause_music_playback();
    } else if (strstr(data, "\"music_toggle\"")) {
        toggle_music_playback();
    } else if (strstr(data, "\"music_next\"")) {
        music_select_delta(1);
        start_music_playback();
    } else if (strstr(data, "\"music_prev\"")) {
        music_select_delta(-1);
        start_music_playback();
    } else if (strstr(data, "\"music_seek\"")) {
        int value = 0;
        if (ws_extract_int_value(data, "\"value\"", &value))
            music_seek_to_ms(value);
    } else if (strstr(data, "\"music_volume\"")) {
        int value = 0;
        if (ws_extract_int_value(data, "\"value\"", &value))
            music_set_volume(value);
    } else if (strstr(data, "\"music_repeat\"")) {
        int value = 0;
        if (ws_extract_int_value(data, "\"value\"", &value))
            music_set_repeat_mode(value);
    } else if (strstr(data, "\"music_track\"")) {
        int value = 0;
        if (ws_extract_int_value(data, "\"value\"", &value))
            music_set_track_index(value);
    } else if (strstr(data, "\"video_play\"")) {
        start_video_playback();
    } else if (strstr(data, "\"video_pause\"")) {
        pause_video_playback();
    } else if (strstr(data, "\"video_toggle\"")) {
        toggle_video_playback();
    } else if (strstr(data, "\"video_next\"")) {
        video_select_delta(1);
        start_video_playback();
    } else if (strstr(data, "\"video_prev\"")) {
        video_select_delta(-1);
        start_video_playback();
    } else if (strstr(data, "\"video_seek\"")) {
        int value = 0;
        if (ws_extract_int_value(data, "\"value\"", &value))
            video_seek_to_ms(value);
    } else if (strstr(data, "\"video_track\"")) {
        int value = 0;
        if (ws_extract_int_value(data, "\"value\"", &value))
            video_set_track_index(value);
    } else if (strstr(data, "\"ping\"")) {
        ws_broadcast_text(ws, "{\"pong\":1}", 9);
    }
}

static void send_jpeg_frame(WSServer *ws, const uint8_t *yuyv_data) {
    if (!has_ws_clients(ws)) return;

    cv::Mat bgr = yuyv_to_bgr(yuyv_data, CAM_W, CAM_H);
    std::vector<uchar> jpeg;
    std::vector<int> params = {cv::IMWRITE_JPEG_QUALITY, 70};
    if (!cv::imencode(".jpg", bgr, jpeg, params))
        return;

    uint32_t jpeg_len = jpeg.size();
    if (4 + jpeg_len > WS_SEND_BUF) {
        printf("[WS] JPEG frame too large (%u bytes)\n", jpeg_len);
        return;
    }

    // Prepend 4-byte big-endian length for Android parser
    ws->send_buf[0] = (jpeg_len >> 24) & 0xFF;
    ws->send_buf[1] = (jpeg_len >> 16) & 0xFF;
    ws->send_buf[2] = (jpeg_len >> 8) & 0xFF;
    ws->send_buf[3] = jpeg_len & 0xFF;
    memcpy(ws->send_buf + 4, jpeg.data(), jpeg_len);

    ws_broadcast_binary(ws, ws->send_buf, 4 + jpeg_len);
}

// ============================================================================
// YOLO 异步推理工作线程
// ============================================================================
static void *yolo_worker(void *) {
    while (g_running) {
        if (!yolo_frame_ready.load(std::memory_order_acquire)) {
            usleep(10000);
            continue;
        }

        // 先拷贝帧，再释放标志（避免主线程写入新数据覆盖）
        uint8_t frame_copy[CAM_W * CAM_H * 2];
        memcpy(frame_copy, yolo_frame_buf, sizeof(frame_copy));
        yolo_frame_ready.store(false, std::memory_order_release);

        try {
            // 预处理: letterbox
            cv::Mat bgr = yuyv_to_bgr(frame_copy, CAM_W, CAM_H);
            cv::Mat square(640, 640, CV_8UC3, cv::Scalar(114, 114, 114));
            bgr.copyTo(square(cv::Rect(0, 80, 640, 480)));
            cv::Mat blob = cv::dnn::blobFromImage(square, 1.0f/255.0f,
                cv::Size(), cv::Scalar(), true, false);

            // input tensor
            auto mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
            std::array<int64_t, 4> input_shape = {1, 3, 640, 640};
            Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
                mem_info, blob.ptr<float>(), blob.total(),
                input_shape.data(), input_shape.size());

            const char *input_names[] = {yolo_input_name.c_str()};

            // 获取所有 9 个输出名称
            {
                auto alloc = Ort::AllocatorWithDefaultOptions();
                int n = (int)yolo_session->GetOutputCount();
                static int names_printed = 0;
                std::vector<const char*> out_names(n);
                std::vector<std::string> out_name_strs(n);
                for (int i = 0; i < n; i++) {
                    out_name_strs[i] = yolo_session->GetOutputNameAllocated(i, alloc).get();
                    out_names[i] = out_name_strs[i].c_str();
                    if (!names_printed)
                        printf("[YOLO] output[%d] \"%s\"\n", i, out_names[i]);
                }
                names_printed = 1;

                // 推理（获取全部输出）
                auto output_tensors = yolo_session->Run(Ort::RunOptions{},
                    input_names, &input_tensor, 1,
                    out_names.data(), n);

                // 解析 3 个尺度的 DFL 输出
                std::vector<Detection> dets;
                int strides[] = {8, 16, 32};

                for (int s = 0; s < 3; s++) {
                    int idx_dist = s * 3;
                    int idx_cls  = s * 3 + 1;
                    int H, W;
                    if (s == 0) { H = W = 80; }
                    else if (s == 1) { H = W = 40; }
                    else { H = W = 20; }
                    int stride = strides[s];

                    float *dist = output_tensors[idx_dist].GetTensorMutableData<float>();
                    float *cls  = output_tensors[idx_cls].GetTensorMutableData<float>();
                    float *conf = output_tensors[idx_cls + 1].GetTensorMutableData<float>();

                    for (int row = 0; row < H; row++) {
                        for (int col = 0; col < W; col++) {
                            // 找最高分类别 (sigmoid + argmax)
                            float max_cls = -1e10f;
                            int best_label = -1;
                            for (int j = 0; j < 80; j++) {
                                float val = cls[j * H * W + row * W + col];
                                if (val > max_cls) { max_cls = val; best_label = j; }
                            }

                            // Debug: 输出前 10 个格子的原始 cls / conf 值
                            static int dbg = 0;
                            if (!dbg && s == 0 && row * W + col < 10) {
                                printf("[YOLO] s=%d [%d,%d] max_cls=%.4f best=%d conf=%.4f\n",
                                       s, row, col, max_cls, best_label,
                                       conf[row * W + col]);
                                if (row * W + col == 9) dbg = 1;
                            }

                            // 模型可能已在图中对 cls/conf 做了 sigmoid，故不重复 sigmoid
                            float conf_val = conf[row * W + col];
                            if (conf_val < 0.01f) conf_val = 0.01f;
                            float score = max_cls * conf_val;
                            if (score > detection_score_threshold(best_label)) {
                                // 仅保留相关类别
                                static const int relevant[] = {0, 1, 2, 3, 5, 7};
                                bool ok = false;
                                for (int ri = 0; ri < 6; ri++)
                                    if (best_label == relevant[ri]) { ok = true; break; }
                                if (!ok) continue;

                                // DFL: 4 个 bbox 参数 × 16-bin → softmax → 加权和
                                float bbox[4];
                                for (int k = 0; k < 4; k++) {
                                    float vals[16], max_v = -1e10f;
                                    for (int i = 0; i < 16; i++) {
                                        vals[i] = dist[(k * 16 + i) * H * W + row * W + col];
                                        if (vals[i] > max_v) max_v = vals[i];
                                    }
                                    float sum_exp = 0;
                                    for (int i = 0; i < 16; i++) {
                                        vals[i] = expf(vals[i] - max_v);
                                        sum_exp += vals[i];
                                    }
                                    float dfl_val = 0;
                                    for (int i = 0; i < 16; i++)
                                        dfl_val += (vals[i] / sum_exp) * i;
                                    bbox[k] = dfl_val;
                                }

                                // 网格坐标 → 图像坐标 (letterbox: y 减 80)
                                float x1 = (col - bbox[0]) * stride;
                                float y1 = (row - bbox[1]) * stride - 80;
                                float x2 = (col + bbox[2]) * stride;
                                float y2 = (row + bbox[3]) * stride - 80;
                                if (x1 < 0) x1 = 0; if (x2 > CAM_W) x2 = CAM_W;
                                if (y1 < 0) y1 = 0; if (y2 > CAM_H) y2 = CAM_H;
                                dets.push_back({(int)x1, (int)y1, (int)x2, (int)y2,
                                    best_label, score});
                            }
                        }
                    }
                }
                yolo_ok_async.store(true, std::memory_order_relaxed);
                suppress_duplicate_detections(dets);
                try_distance_calibration(dets);
                estimate_detection_distances(dets);
                update_detection_risk(dets, current_mode() == MODE_REVERSE);

                // 交换检测结果
                { std::lock_guard<std::mutex> lock(yolo_det_mutex);
                  yolo_detections.swap(dets); }
            }

            yolo_infer_count.fetch_add(1, std::memory_order_relaxed);
        } catch (const std::exception &e) {
            yolo_ok_async.store(false, std::memory_order_relaxed);
            fprintf(stderr, "\n[YOLO worker ERROR] %s\n", e.what());
        }
    }
    printf("\n[YOLO worker] done, total inferences: %d\n",
           yolo_infer_count.load(std::memory_order_relaxed));
    return NULL;
}

// ============================================================================
// 异步 JPEG 编码线程
// ============================================================================
static void *jpeg_worker(void *) {
    while (g_running) {
        if (!jpeg_in_ready.load(std::memory_order_acquire)) {
            usleep(10000);
            continue;
        }

        // 拷贝帧到局部缓冲区（先拷贝再清标志，避免竞态）
        uint8_t frame_copy[CAM_W * CAM_H * 2];
        memcpy(frame_copy, jpeg_in_buf, sizeof(frame_copy));
        jpeg_in_ready.store(false, std::memory_order_release);

        // JPEG 编码（CPU 密集型，在后台线程执行）
        cv::Mat bgr = yuyv_to_bgr(frame_copy, CAM_W, CAM_H);
        std::vector<uchar> jpeg;
        std::vector<int> params = {cv::IMWRITE_JPEG_QUALITY, 60};
        if (cv::imencode(".jpg", bgr, jpeg, params)) {
            std::lock_guard<std::mutex> lock(jpeg_out_mutex);
            int len = std::min((int)jpeg.size(), (int)sizeof(jpeg_out_buf));
            memcpy(jpeg_out_buf, jpeg.data(), len);
            jpeg_out_len = len;
        }
        jpeg_encode_count.fetch_add(1, std::memory_order_relaxed);
    }
    printf("\n[JPEG worker] done, total encodes: %d\n",
           jpeg_encode_count.load(std::memory_order_relaxed));
    return NULL;
}

// ============================================================================
// 异步报警线程：ADAS/事故告警输出
// ============================================================================
static bool write_alert_gpio_value(const char *value) {
    if (g_alert_gpio_value_path.empty())
        return false;
    int fd = open(g_alert_gpio_value_path.c_str(), O_WRONLY | O_CLOEXEC);
    if (fd < 0)
        return false;
    ssize_t n = write(fd, value, strlen(value));
    close(fd);
    return n == (ssize_t)strlen(value);
}

static void emit_alert_pulse(int risk_level, const char *reason) {
    int pulses = risk_level >= 2 ? 3 : 1;
    for (int i = 0; i < pulses && g_running; i++) {
        bool gpio_ok = write_alert_gpio_value("1");
        if (!gpio_ok && g_alert_terminal_bell) {
            fputc('\a', stdout);
            fflush(stdout);
        }
        usleep(g_alert_beep_ms * 1000);
        write_alert_gpio_value("0");
        if (i + 1 < pulses)
            usleep(g_alert_beep_ms * 1000);
    }
    printf("\n[ALERT] %s risk=%s\n", reason ? reason : "ADAS",
           risk_level_name(risk_level));
}

static void *alert_thread(void *) {
    struct timespec last = {0, 0};

    while (g_running) {
        if (!g_alert_enabled) {
            usleep(std::max(100, g_alert_poll_ms) * 1000);
            continue;
        }

        AdasState adas;
        {
            std::lock_guard<std::mutex> lock(g_adas_mutex);
            adas = g_adas_state;
        }

        SafetyEvent sev;
        {
            std::lock_guard<std::mutex> lock(g_safety_mutex);
            sev = g_safety_event;
        }

        int risk = adas.risk_level;
        const char *reason = adas.reverse ? "REVERSE" : "ADAS";
        if (sev.active && !sev.acknowledged) {
            risk = std::max(risk, 2);
            reason = sev.type[0] ? sev.type : "SAFETY";
        }

        if (risk >= g_alert_min_risk) {
            struct timespec now;
            clock_gettime(CLOCK_MONOTONIC, &now);
            float elapsed_ms = timespec_delta_s(now, last) * 1000.0f;
            if (last.tv_sec == 0 || elapsed_ms >= (float)g_alert_cooldown_ms) {
                emit_alert_pulse(risk, reason);
                clock_gettime(CLOCK_MONOTONIC, &last);
            }
        }

        usleep(std::max(50, g_alert_poll_ms) * 1000);
    }

    write_alert_gpio_value("0");
    return NULL;
}

static void *sos_thread(void *) {
    while (g_running) {
        bool should_send = false;
        {
            std::lock_guard<std::mutex> lock(g_safety_mutex);
            time_t now = time(NULL);
            should_send = g_safety_event.active &&
                          g_safety_event.sos_pending &&
                          !g_safety_event.sos_sent &&
                          !g_safety_event.sos_cancelled &&
                          g_safety_event.sos_deadline_ts > 0 &&
                          now >= g_safety_event.sos_deadline_ts;
        }

        if (should_send)
            send_sos_now("countdown");

        usleep(std::max(100, g_sos_poll_ms) * 1000);
    }
    return NULL;
}

static std::string json_escape(const char *s) {
    std::string out;
    if (!s) return out;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        unsigned char c = *p;
        switch (c) {
            case '\\': out += "\\\\"; break;
            case '"': out += "\\\""; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out += (char)c;
                }
                break;
        }
    }
    return out;
}

static bool write_sos_payload_file(const SafetyEvent &ev, const std::string &path) {
    FILE *fp = fopen(path.c_str(), "w");
    if (!fp)
        return false;

    std::string type = json_escape(ev.type);
    std::string message = json_escape(ev.message);
    std::string snapshot = json_escape(ev.snapshot_saved ? ev.image_path : "");
    fprintf(fp,
            "{"
            "\"type\":\"%s\","
            "\"message\":\"%s\","
            "\"severity\":%d,"
            "\"timestamp\":%ld,"
            "\"gps_valid\":%s,"
            "\"lat\":%.6f,"
            "\"lon\":%.6f,"
            "\"speed_kmh\":%.1f,"
            "\"roll\":%.2f,"
            "\"pitch\":%.2f,"
            "\"snapshot_saved\":%s,"
            "\"snapshot\":\"%s\""
            "}\n",
            type.c_str(),
            message.c_str(),
            ev.severity,
            (long)ev.ts,
            ev.gps_valid ? "true" : "false",
            ev.lat,
            ev.lon,
            ev.speed,
            ev.imu.roll,
            ev.imu.pitch,
            ev.snapshot_saved ? "true" : "false",
            snapshot.c_str());
    fclose(fp);
    return true;
}

static bool upload_sos_event_http(const SafetyEvent &ev, std::string *status) {
    if (g_sos_webhook_url.empty()) {
        if (status) *status = "no webhook";
        return false;
    }

    char payload_path[PATH_MAX];
    snprintf(payload_path, sizeof(payload_path), "/tmp/device_sos_%d_%ld.json",
             (int)getpid(), (long)ev.ts);
    if (!write_sos_payload_file(ev, payload_path)) {
        if (status) *status = "payload write failed";
        return false;
    }

    std::string payload = shell_quote(payload_path);
    std::string url = shell_quote(g_sos_webhook_url);
    char cmd[4096];
    snprintf(cmd, sizeof(cmd),
             "curl -fsS --max-time %d -H 'Content-Type: application/json' "
             "--data-binary @%s %s >/dev/null 2>&1",
             g_sos_upload_timeout_sec, payload.c_str(), url.c_str());
    int rc = system(cmd);
    if (rc != 0) {
        snprintf(cmd, sizeof(cmd),
                 "wget -q -T %d --header='Content-Type: application/json' "
                 "--post-file=%s -O /dev/null %s >/dev/null 2>&1",
                 g_sos_upload_timeout_sec, payload.c_str(), url.c_str());
        rc = system(cmd);
    }
    unlink(payload_path);

    if (rc == 0) {
        if (status) *status = "uploaded";
        return true;
    }
    if (status) *status = "upload failed";
    return false;
}

static void *sos_upload_thread(void *) {
    while (g_running) {
        SafetyEvent ev;
        bool should_upload = false;
        time_t now = time(NULL);
        {
            std::lock_guard<std::mutex> lock(g_safety_mutex);
            bool queued = g_safety_event.sos_upload_pending;
            bool retry_due = g_safety_event.sos_upload_failed &&
                             g_safety_event.sos_upload_next_retry_ts > 0 &&
                             now >= g_safety_event.sos_upload_next_retry_ts &&
                             g_safety_event.sos_upload_attempts <= g_sos_upload_max_retries;
            should_upload = g_safety_event.active &&
                            g_safety_event.sos_sent &&
                            !g_safety_event.sos_upload_done &&
                            (queued || retry_due);
            if (should_upload) {
                g_safety_event.sos_upload_pending = false;
                g_safety_event.sos_upload_failed = false;
                g_safety_event.sos_upload_next_retry_ts = 0;
                g_safety_event.sos_upload_attempts++;
                snprintf(g_safety_event.sos_upload_status,
                         sizeof(g_safety_event.sos_upload_status),
                         "%s", "uploading");
                ev = g_safety_event;
            }
        }

        if (should_upload) {
            std::string status;
            bool ok = upload_sos_event_http(ev, &status);
            {
                std::lock_guard<std::mutex> lock(g_safety_mutex);
                if (g_safety_event.ts == ev.ts) {
                    bool retry_left = !ok &&
                                      g_safety_event.sos_upload_attempts <= g_sos_upload_max_retries;
                    g_safety_event.sos_upload_done = ok;
                    g_safety_event.sos_upload_failed = !ok;
                    g_safety_event.sos_upload_pending = false;
                    g_safety_event.sos_upload_ts = time(NULL);
                    g_safety_event.sos_upload_next_retry_ts =
                        retry_left ? g_safety_event.sos_upload_ts + g_sos_upload_retry_sec : 0;
                    snprintf(g_safety_event.sos_upload_status,
                             sizeof(g_safety_event.sos_upload_status),
                             "%s%s", status.c_str(), retry_left ? "; retry scheduled" : "");
                    write_safety_event_meta(g_safety_event,
                                            g_safety_event.snapshot_saved ?
                                            g_safety_event.image_path : "pending");
                    upsert_safety_history_locked(g_safety_event);
                }
            }
            printf("\n[SOS] upload %s: %s\n", ok ? "OK" : "FAILED", status.c_str());
        }

        usleep(500000);
    }
    return NULL;
}

// ============================================================================
// 主函数
// ============================================================================
int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "--list") == 0) {
        const char *cards[] = {"/dev/dri/card0", "/dev/dri/card1", "/dev/dri/card2", NULL};
        for (int c = 0; cards[c]; c++) {
            int fd = open(cards[c], O_RDWR);
            if (fd < 0) continue;
            printf("=== %s ===\n", cards[c]);
            drmModeResPtr res = drmModeGetResources(fd);
            if (!res) { close(fd); continue; }
            printf("  CRTCs: %d, Connectors: %d\n", res->count_crtcs, res->count_connectors);
            for (int i = 0; i < res->count_connectors; i++) {
                drmModeConnectorPtr conn = drmModeGetConnector(fd, res->connectors[i]);
                if (!conn) continue;
                printf("  Connector %d: type=%s connected=%s\n",
                       conn->connector_id, conn_type_name(conn->connector_type),
                       conn->connection == DRM_MODE_CONNECTED ? "yes" : "no");
                for (int j = 0; j < conn->count_modes; j++)
                    printf("      %dx%d @%dHz\n", conn->modes[j].hdisplay,
                           conn->modes[j].vdisplay, conn->modes[j].vrefresh);
                drmModeFreeConnector(conn);
            }
            drmModeFreeResources(res);
            close(fd);
        }
        return 0;
    }

    signal(SIGINT, [](int) { g_running = 0; });
    signal(SIGTERM, [](int) { g_running = 0; });

    printf("========================================\n");
    printf("  Integrated Dashboard - YOLO + GPS + IMU\n");
    printf("========================================\n");
    printf("\nInitializing...\n");
    load_camera_calibration();
    load_distance_calibration();
    configure_distance_calibration_from_env();
    configure_ui_timing_from_env();
    configure_power_profile_from_env();
    configure_auto_power_from_env();
    configure_vision_policy_from_env();
    configure_music_from_env();
    configure_video_from_env();
    configure_map_timing_from_env();
    load_nav_destination_file();
    configure_trip_from_env();
    configure_ir_temp_from_env();
    configure_lower_uart_from_env();
    configure_alert_from_env();
    configure_imu_safety_from_env();
    configure_sos_from_env();

    // 初始化 DRM
    struct drm_dev drm;
    int drm_wait_sec = env_int_clamped("DRM_WAIT_SEC", 60, 0, 600);
    time_t drm_deadline = time(NULL) + drm_wait_sec;
    while (drm_init(&drm) < 0) {
        if (drm_wait_sec <= 0 || time(NULL) >= drm_deadline) {
            fprintf(stderr, "DRM init failed\n");
            return 1;
        }
        fprintf(stderr, "DRM init failed, waiting for display... (%ds left)\n",
                (int)std::max((time_t)0, drm_deadline - time(NULL)));
        sleep(2);
    }
    printf("  Display: %dx%d\n", drm.w, drm.h);
    g_scr_w = drm.w; g_scr_h = drm.h;

    // 初始化摄像头
    struct v4l2_ctx cam;
    bool cam_ok = (v4l2_init(&cam) == 0);
    printf("  Camera: %s\n", cam_ok ? "OK" : "FAILED");

    // 初始化 YOLO (ONNX Runtime + NPU)
    try {
        std::unordered_map<std::string, std::string> ep_opts;
        ep_opts["SPACEMIT_EP_INTRA_THREAD_NUM"] = "6";

        Ort::SessionOptions sess_opts;
        sess_opts.SetIntraOpNumThreads(1);
        sess_opts.SetInterOpNumThreads(1);
        SessionOptionsSpaceMITEnvInit(sess_opts, ep_opts);

        yolo_session = std::make_unique<Ort::Session>(ort_env,
            "/home/srtp/.cache/models/vision/yolov8/yolov8n.q.onnx", sess_opts);

        // 读取 input/output 名称
        auto alloc = Ort::AllocatorWithDefaultOptions();
        yolo_input_name = yolo_session->GetInputNameAllocated(0, alloc).get();
        yolo_output_name = yolo_session->GetOutputNameAllocated(0, alloc).get();

        printf("  YOLO: OK (NPU)\n");
    } catch (const std::exception &e) {
        printf("  YOLO: FAILED (%s)\n", e.what());
    }

    // 启动传感器线程 + YOLO 异步推理线程 + JPEG 编码线程
    pthread_t gps_tid, imu_tid, ir_tid, lower_uart_tid, kb_tid, touch_tid, netloc_tid, map_tid, music_tid, video_tid, alert_tid, sos_tid, sos_upload_tid, yolo_tid, jpeg_tid;
    pthread_create(&gps_tid, NULL, gps_thread, NULL);
    pthread_create(&imu_tid, NULL, imu_thread, NULL);
    pthread_create(&ir_tid, NULL, ir_temp_thread, NULL);
    pthread_create(&lower_uart_tid, NULL, lower_uart_thread, NULL);
    pthread_create(&kb_tid, NULL, kb_thread, NULL);
    pthread_create(&touch_tid, NULL, touch_thread, NULL);
    pthread_create(&netloc_tid, NULL, netloc_thread, NULL);
    pthread_create(&map_tid, NULL, map_thread, NULL);
    pthread_create(&music_tid, NULL, music_thread, NULL);
    pthread_create(&video_tid, NULL, video_thread, NULL);
    pthread_create(&alert_tid, NULL, alert_thread, NULL);
    pthread_create(&sos_tid, NULL, sos_thread, NULL);
    pthread_create(&sos_upload_tid, NULL, sos_upload_thread, NULL);
    if (yolo_session)
        pthread_create(&yolo_tid, NULL, yolo_worker, NULL);
    else
        yolo_tid = 0;
    pthread_create(&jpeg_tid, NULL, jpeg_worker, NULL);
    printf("  Sensors: GPS + IMU + IR temperature + lower UART threads started\n");
    printf("  Touch: enabled\n");
    printf("  NetLoc: enabled (IP geolocation fallback)\n");
    printf("  Music: enabled (PCM WAV via ALSA)\n");
    printf("  Video: enabled (MP4 via OpenCV + ffmpeg audio)\n");
    printf("  Alert: async risk alarm thread started\n");
    printf("  SOS: countdown monitor started\n");
    printf("  SOS upload: async webhook worker started\n");

    if (ws_init(&g_ws, 8080) == 0)
        printf("  WebSocket: listening on port 8080\n");
    else
        printf("  WebSocket: FAILED\n");

    printf("\nTouch swipe or '['/']' page, [1]PARK [2]DRIVE [3]REVERSE [4]LOCK [q]Quit\n");
    printf("----------------------------------------\n");

    // 主循环
    int frame_count = 0, fps = 0;
    time_t fps_last = time(NULL);
    int last_yolo_count = yolo_infer_count.load(std::memory_order_relaxed);
    int last_jpeg_count = jpeg_encode_count.load(std::memory_order_relaxed);
    int cam_idx = -1;
    std::vector<Detection> detections;
    bool yolo_ok = false;
    int yolo_submit_tick = 0;
    int jpeg_submit_tick = 0;

    while (g_running) {
        int64_t frame_start_us = media_now_us();
        // === WebSocket: poll connections and handle commands ===
        {
            int ws_len = ws_poll(&g_ws);
            if (ws_len > 0)
                handle_ws_command(&g_ws, (const char*)g_ws.recv_buf, ws_len);
        }

        int mode = current_mode();
        int page = current_page();
        bool video_clients = has_video_clients(&g_ws);
        VisionPolicy policy = get_vision_policy(mode, video_clients);
        if (page != PAGE_CAMERA) {
            policy.camera_on = (mode != MODE_LOCK) && video_clients;
            policy.yolo_on = false;
            policy.yolo_interval_frames = 0;
            policy.jpeg_on = (mode != MODE_LOCK) && video_clients;
            policy.jpeg_interval_frames =
                power_scaled_interval(g_vision_background_jpeg_interval);
            policy.idle_sleep_us = (mode == MODE_LOCK) ?
                g_ui_lock_sleep_us :
                (page == PAGE_NAV ? g_ui_nav_sleep_us : g_ui_non_camera_sleep_us);
        }
        if (safety_snapshot_pending()) {
            policy.camera_on = true;
            policy.jpeg_on = policy.jpeg_on || video_clients;
        }
        if (page == PAGE_NAV) {
            policy.camera_on = false;
            policy.yolo_on = false;
            policy.jpeg_on = false;
            policy.yolo_interval_frames = 0;
            policy.jpeg_interval_frames = 0;
            policy.idle_sleep_us = (mode == MODE_LOCK) ?
                g_ui_lock_sleep_us :
                (nav_drag_recent() ? g_ui_nav_drag_sleep_us : g_ui_nav_sleep_us);
        }
        int auto_power_reason =
            g_auto_power_enabled.load(std::memory_order_relaxed) ?
            AUTO_POWER_NORMAL : AUTO_POWER_DISABLED;
        bool auto_power_active =
            policy.yolo_on && auto_drive_safe_active(mode);
        if (auto_power_active)
            auto_power_reason = AUTO_POWER_ADAS_SAFE;
        g_perf_auto_power_enabled.store(
            g_auto_power_enabled.load(std::memory_order_relaxed) ? 1 : 0,
            std::memory_order_relaxed);
        g_perf_auto_power_active.store(auto_power_active ? 1 : 0,
                                      std::memory_order_relaxed);
        g_perf_auto_power_reason.store(auto_power_reason,
                                      std::memory_order_relaxed);

        if (cam_ok && v4l2_set_streaming(&cam, policy.camera_on) < 0) {
            policy.camera_on = false;
        }

        // 抓取摄像头帧
        cam_idx = -1;
        uint8_t *cam_data = NULL;
        if (cam_ok && policy.camera_on && cam.streaming) {
            struct pollfd pfd = { .fd = cam.fd, .events = POLLIN };
            if (poll(&pfd, 1, 100) > 0) {
                cam_idx = v4l2_dequeue(&cam);
                if (cam_idx >= 0)
                    cam_data = (uint8_t *)cam.bufs[cam_idx].start;
            }
        }

        // 共享最新摄像头帧给 YOLO 工作线程
        if (cam_data)
            save_safety_snapshot_if_needed(cam_data);

        yolo_submit_tick++;
        bool submit_yolo = policy.yolo_on &&
                           policy.yolo_interval_frames > 0 &&
                           yolo_session &&
                           cam_data && cam_idx >= 0 &&
                           (yolo_submit_tick % policy.yolo_interval_frames == 0);
        if (submit_yolo) {
            memcpy(yolo_frame_buf, cam_data, sizeof(yolo_frame_buf));
            yolo_frame_ready.store(true, std::memory_order_release);
        } else if (!policy.yolo_on) {
            yolo_frame_ready.store(false, std::memory_order_release);
        }

        // 读取 YOLO 异步检测结果 (保留旧结果直到工作线程产出新结果)
        if (policy.yolo_on) {
            std::lock_guard<std::mutex> lock(yolo_det_mutex);
            if (!yolo_detections.empty()) {
                detections.swap(yolo_detections);
            }
        } else {
            detections.clear();
            std::lock_guard<std::mutex> lock(yolo_det_mutex);
            yolo_detections.clear();
            reset_adas_state(mode == MODE_REVERSE);
        }
        yolo_ok = policy.yolo_on && yolo_ok_async.load(std::memory_order_relaxed);

        // 渲染 UI
        render_app(&drm, cam_data, cam_idx, detections, fps, yolo_ok, policy);

        // 翻转显示
        drm_flip(&drm, &drm.bufs[drm.front ^ 1]);
        drm.front ^= 1;

        // === WebSocket: send JPEG frames (异步编码线程) + vehicle state ===
        {
            static int ws_send = 0;
            ws_send = (ws_send + 1) % 1000;
            jpeg_submit_tick++;
            // 提交帧到异步 JPEG 编码线程
            bool submit_jpeg = policy.jpeg_on &&
                               policy.jpeg_interval_frames > 0 &&
                               cam_data &&
                               (jpeg_submit_tick % policy.jpeg_interval_frames == 0);
            if (submit_jpeg) {
                memcpy(jpeg_in_buf, cam_data, sizeof(jpeg_in_buf));
                jpeg_in_ready.store(true, std::memory_order_release);
            } else if (!policy.jpeg_on) {
                jpeg_in_ready.store(false, std::memory_order_release);
            }
            // 发送最新编码结果（非阻塞，毫秒级 memcpy + sendmsg）
            {
                std::lock_guard<std::mutex> lock(jpeg_out_mutex);
                if (!policy.jpeg_on) {
                    jpeg_out_len = 0;
                } else if (jpeg_out_len > 0 && video_clients) {
                    uint32_t len32 = jpeg_out_len;
                    g_ws.send_buf[0] = (len32 >> 24) & 0xFF;
                    g_ws.send_buf[1] = (len32 >> 16) & 0xFF;
                    g_ws.send_buf[2] = (len32 >> 8) & 0xFF;
                    g_ws.send_buf[3] = len32 & 0xFF;
                    memcpy(g_ws.send_buf + 4, jpeg_out_buf, jpeg_out_len);
                    ws_broadcast_binary(&g_ws, g_ws.send_buf, 4 + jpeg_out_len);
                }
            }
            if (ws_send % 5 == 0)
                send_vehicle_state(&g_ws);
        }

        // 归还摄像头 buffer
        if (cam_idx >= 0)
            v4l2_enqueue(&cam, cam_idx);

        // FPS 统计
        frame_count++;
        time_t now = time(NULL);
        if (now != fps_last) {
            int yolo_total = yolo_infer_count.load(std::memory_order_relaxed);
            int jpeg_total = jpeg_encode_count.load(std::memory_order_relaxed);
            fps = frame_count;
            g_perf_ui_fps.store(fps, std::memory_order_relaxed);
            g_perf_yolo_fps.store(std::max(0, yolo_total - last_yolo_count),
                                  std::memory_order_relaxed);
            g_perf_jpeg_fps.store(std::max(0, jpeg_total - last_jpeg_count),
                                  std::memory_order_relaxed);
            g_perf_yolo_total.store(yolo_total, std::memory_order_relaxed);
            g_perf_jpeg_total.store(jpeg_total, std::memory_order_relaxed);
            g_perf_camera_on.store(policy.camera_on ? 1 : 0, std::memory_order_relaxed);
            g_perf_yolo_on.store(policy.yolo_on ? 1 : 0, std::memory_order_relaxed);
            g_perf_jpeg_on.store(policy.jpeg_on ? 1 : 0, std::memory_order_relaxed);
            g_perf_video_clients.store(video_clients ? 1 : 0, std::memory_order_relaxed);
            g_perf_idle_sleep_us.store(policy.idle_sleep_us, std::memory_order_relaxed);
            g_perf_yolo_interval.store(policy.yolo_interval_frames, std::memory_order_relaxed);
            g_perf_jpeg_interval.store(policy.jpeg_interval_frames, std::memory_order_relaxed);
            last_yolo_count = yolo_total;
            last_jpeg_count = jpeg_total;
            frame_count = 0;
            fps_last = now;
            printf("\rFPS:%d Page:%s Mode:%s CAM:%s YOLO:%s JPG:%s Dets:%zu NPU:%d ENC:%d Sleep:%dus  ",
                   fps, g_page_names[current_page()], g_mode_names[current_mode()],
                   policy.camera_on ? "on" : "off",
                   policy.yolo_on ? "on" : "off",
                   policy.jpeg_on ? "on" : "off",
                   detections.size(),
                   yolo_infer_count.load(std::memory_order_relaxed),
                   jpeg_encode_count.load(std::memory_order_relaxed),
                   policy.idle_sleep_us);
            fflush(stdout);
        }

        if (policy.idle_sleep_us > 0) {
            int64_t frame_elapsed_us = media_now_us() - frame_start_us;
            int64_t sleep_us = (int64_t)policy.idle_sleep_us - frame_elapsed_us;
            if (sleep_us > 0)
                usleep((useconds_t)sleep_us);
        }
    }

    // 清理
    printf("\nShutting down...\n");
    g_running = 0;
    pthread_join(kb_tid, NULL);
    pthread_join(gps_tid, NULL);
    pthread_join(imu_tid, NULL);
    pthread_join(ir_tid, NULL);
    pthread_join(lower_uart_tid, NULL);
    pthread_join(touch_tid, NULL);
    pthread_join(netloc_tid, NULL);
    pthread_join(map_tid, NULL);
    pthread_join(music_tid, NULL);
    pthread_join(video_tid, NULL);
    pthread_join(alert_tid, NULL);
    pthread_join(sos_tid, NULL);
    pthread_join(sos_upload_tid, NULL);
    if (yolo_tid) pthread_join(yolo_tid, NULL);
    pthread_join(jpeg_tid, NULL);

    ws_cleanup(&g_ws);

    if (cam_ok) {
        int t = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        ioctl(cam.fd, VIDIOC_STREAMOFF, &t);
        for (int i = 0; i < cam.nbufs; i++)
            munmap(cam.bufs[i].start, cam.bufs[i].length);
        close(cam.fd);
    }
    yolo_session.reset();  // ONNX Runtime cleanup
    drm_cleanup(&drm);
    printf("Done.\n");
    return 0;
}
