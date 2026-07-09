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

#include <linux/videodev2.h>
#include <xf86drm.h>
#include <xf86drmMode.h>

#include <opencv2/opencv.hpp>
// Bianbu GCC on RISC-V may define __riscv_zfh while still not accepting
// the __fp16 type used by this ONNX Runtime header. Use its portable path.
#if defined(__riscv) && defined(__riscv_zfh)
#undef __riscv_zfh
#endif
#include <onnxruntime_cxx_api.h>
#include "spacemit_ort_env.h"
#include "sensors.h"
#include "afu_temp.h"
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
#define AFU_TEMP_DEV "/dev/ttyS8"
#define I2C_DEV     "/dev/i2c-3"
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
    PAGE_NAV = 1,
    PAGE_CAMERA = 2,
    PAGE_COUNT = 3
};

static std::atomic<int> g_page{PAGE_CAMERA};
static const char *g_page_names[] = {"MUSIC", "NAV", "CAMERA"};

static std::atomic<bool> g_music_playing{false};
static std::atomic<int> g_music_track{0};
static std::atomic<int> g_music_volume{60};
static const char *g_music_demo_tracks[] = {
    "Road Demo Track",
    "Navigation Prompt",
    "Parking Assist Tone"
};
static constexpr int MUSIC_DEMO_TRACK_COUNT =
    (int)(sizeof(g_music_demo_tracks) / sizeof(g_music_demo_tracks[0]));

static std::atomic<int> g_nav_zoom{15};
static std::atomic<int> g_nav_refresh_request{0};
static std::mutex g_nav_map_mutex;
static cv::Mat g_nav_map_bgr;
static std::string g_nav_status = "Map: waiting";
static std::atomic<int> g_nav_fetch_count{0};
static std::atomic<int> g_nav_fetch_fail_count{0};

struct VisionPolicy {
    bool camera_on;
    bool yolo_on;
    bool jpeg_on;
    int yolo_interval_frames;
    int jpeg_interval_frames;
    int idle_sleep_us;
};

static int current_mode() {
    int mode = g_mode.load(std::memory_order_relaxed);
    if (mode < 0 || mode >= MODE_COUNT) return MODE_PARK;
    return mode;
}

static void set_mode(int mode) {
    if (mode >= 0 && mode < MODE_COUNT)
        g_mode.store(mode, std::memory_order_relaxed);
}

static int current_page() {
    int page = g_page.load(std::memory_order_relaxed);
    if (page < 0 || page >= PAGE_COUNT) return PAGE_CAMERA;
    return page;
}

static void set_page(int page) {
    if (page < 0) page = 0;
    if (page >= PAGE_COUNT) page = PAGE_COUNT - 1;
    g_page.store(page, std::memory_order_relaxed);
}

static void step_page(int delta) {
    set_page(current_page() + delta);
}

static bool is_safe_url_token(const char *s) {
    if (!s || !s[0]) return false;
    for (const char *p = s; *p; p++) {
        unsigned char c = (unsigned char)*p;
        if (!(isalnum(c) || c == '_' || c == '-')) return false;
    }
    return true;
}

static VisionPolicy get_vision_policy(int mode, bool video_clients) {
    switch (mode) {
        case MODE_REVERSE:
            return {true, true, video_clients, 3, 2, 0};
        case MODE_DRIVE:
            return {true, true, video_clients, 8, 4, 0};
        case MODE_LOCK:
            return {false, false, false, 0, 0, 200000};
        case MODE_PARK:
        default:
            return {true, false, video_clients, 0, 6, 20000};
    }
}

static GPS_Data g_gps = {0};
static IMU_Data g_imu = {0};
static AFUTemp_Data g_afu_temp = {0};
struct NetLoc { double lat, lon; int valid; };
static NetLoc g_netloc = {0};
static int g_scr_w = 800, g_scr_h = 480;
static std::mutex g_sensor_mutex;
static WSServer g_ws;

// ============================================================================
// IMU safety event detection
// ============================================================================
struct SafetyEvent {
    bool active = false;
    bool acknowledged = false;
    bool snapshot_pending = false;
    bool snapshot_saved = false;
    time_t ts = 0;
    time_t last_trigger_ts = 0;
    int severity = 0;
    char type[32] = {0};
    char message[160] = {0};
    char image_path[PATH_MAX] = {0};
    char meta_path[PATH_MAX] = {0};
    double lat = 0.0;
    double lon = 0.0;
    bool gps_valid = false;
    float speed = 0.0f;
    IMU_Data imu = {0};
};

static std::mutex g_safety_mutex;
static SafetyEvent g_safety_event;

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
    fclose(fp);
}

static void trigger_safety_event(const char *type, const char *message,
                                 int severity, const IMU_Data &imu) {
    time_t now = time(NULL);
    GPS_Data gps = {0};
    NetLoc netloc = {0};
    {
        std::lock_guard<std::mutex> lock(g_sensor_mutex);
        gps = g_gps;
        netloc = g_netloc;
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
    ev.gps_valid = gps.valid != 0;
    ev.lat = ev.gps_valid ? gps.latitude : (netloc.valid ? netloc.lat : 0.0);
    ev.lon = ev.gps_valid ? gps.longitude : (netloc.valid ? netloc.lon : 0.0);
    ev.speed = gps.speed;
    ev.imu = imu;
    format_event_paths(ev.type, ev.ts, ev.meta_path, sizeof(ev.meta_path),
                       ev.image_path, sizeof(ev.image_path));
    write_safety_event_meta(ev, "pending");
    g_safety_event = ev;

    printf("\n[SAFETY] %s: %s -> %s\n", ev.type, ev.message, ev.meta_path);
}

static void evaluate_imu_safety_event(const IMU_Data &imu) {
    static bool have_prev = false;
    static IMU_Data prev = {0};
    static struct timespec prev_ts = {0, 0};

    if (!imu.valid) return;

    struct timespec now_ts;
    clock_gettime(CLOCK_MONOTONIC, &now_ts);

    if (!have_prev) {
        prev = imu;
        prev_ts = now_ts;
        have_prev = true;
        return;
    }

    float dt = (float)(now_ts.tv_sec - prev_ts.tv_sec) +
               (float)(now_ts.tv_nsec - prev_ts.tv_nsec) / 1000000000.0f;
    if (dt < 0.01f || dt > 1.0f) dt = 0.05f;

    float total_accel = hypot3f(imu.accel_x, imu.accel_y, imu.accel_z);
    float horizontal_accel = sqrtf(imu.accel_x * imu.accel_x + imu.accel_y * imu.accel_y);
    float accel_delta = hypot3f(imu.accel_x - prev.accel_x,
                                imu.accel_y - prev.accel_y,
                                imu.accel_z - prev.accel_z);
    float accel_jerk = accel_delta / dt;
    float yaw_rate = fabsf(imu.gyro_z);
    float roll_abs = fabsf(imu.roll);
    float pitch_abs = fabsf(imu.pitch);

    const char *type = NULL;
    const char *message = NULL;
    int severity = 0;
    char detail[160];

    if (total_accel > 2.6f || accel_delta > 1.25f || accel_jerk > 18.0f) {
        type = "COLLISION";
        snprintf(detail, sizeof(detail), "Suspected accident: impact %.2fg, delta %.2fg, jerk %.1fg/s",
                 total_accel, accel_delta, accel_jerk);
        message = detail;
        severity = 4;
    } else if (roll_abs > 55.0f || pitch_abs > 55.0f) {
        type = "ROLLOVER";
        snprintf(detail, sizeof(detail), "Rollover risk: roll %.1f deg, pitch %.1f deg",
                 imu.roll, imu.pitch);
        message = detail;
        severity = 4;
    } else if (roll_abs > 35.0f || pitch_abs > 35.0f) {
        type = "TILT";
        snprintf(detail, sizeof(detail), "Vehicle tilt warning: roll %.1f deg, pitch %.1f deg",
                 imu.roll, imu.pitch);
        message = detail;
        severity = 3;
    } else if (yaw_rate > 120.0f || (horizontal_accel > 0.65f && yaw_rate > 70.0f)) {
        type = "SHARP_TURN";
        snprintf(detail, sizeof(detail), "Sharp turn: yaw %.1f deg/s, lateral %.2fg",
                 imu.gyro_z, horizontal_accel);
        message = detail;
        severity = 2;
    } else if (horizontal_accel > 0.75f || accel_delta > 0.80f || accel_jerk > 10.0f) {
        type = "HARD_BRAKE";
        snprintf(detail, sizeof(detail), "Hard brake or acceleration shock: %.2fg, delta %.2fg",
                 horizontal_accel, accel_delta);
        message = detail;
        severity = 2;
    }

    if (type)
        trigger_safety_event(type, message, severity, imu);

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
    if (g_safety_event.active)
        g_safety_event.acknowledged = true;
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
        }
    }

    printf("\n[SAFETY] snapshot saved: %s\n", ev.image_path);
}

struct Detection {
    int x1, y1, x2, y2, label;
    float score;
    float distance_m = 0.0f;
    bool has_distance = false;
};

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

static void estimate_detection_distances(std::vector<Detection> &dets) {
    if (!g_distance_ready.load(std::memory_order_relaxed)) return;

    for (auto &det : dets) {
        const DistanceClassSpec *spec = distance_spec_for_label(det.label);
        if (!spec) continue;

        float calibrated_distance = estimate_distance_from_camera_calibration(det, spec);
        if (calibrated_distance > 0.0f) {
            det.distance_m = calibrated_distance;
            det.has_distance = det.distance_m > 0.05f && det.distance_m < 200.0f;
            continue;
        }

        float px = detection_pixel_size(det, spec->use_height);
        if (px <= 1.0f) continue;
        float focal = spec->use_height ? g_distance_focal_y : g_distance_focal_x;
        if (focal <= 1.0f) focal = g_distance_focal_px;
        if (focal <= 1.0f) continue;
        det.distance_m = focal * spec->real_size_m / px;
        det.has_distance = det.distance_m > 0.05f && det.distance_m < 200.0f;
    }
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
        uint32_t color;
        if (d.label == 0)      color = 0xFFFF0000;  // 红 = 行人
        else if (d.label <= 3) color = 0xFFFFFF00;  // 黄 = 自行车/汽车/摩托车
        else                   color = 0xFFFFA500;  // 橙 = 公交车/卡车
        int t = 2;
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
        if (d.has_distance)
            snprintf(label, sizeof(label), "%s %.0f%% %.1fm",
                     detection_label_name(d.label), d.score * 100.0f, d.distance_m);
        else
            snprintf(label, sizeof(label), "%s %.0f%%",
                     detection_label_name(d.label), d.score * 100.0f);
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

static Rect get_alarm_button_rect(int scr_w, int scr_h) {
    int bw = std::min(220, scr_w - 120);
    int bh = 48;
    return {scr_w / 2 - bw / 2, scr_h / 2 + 36, bw, bh};
}

struct MusicRects {
    Rect prev, play, next, vol_down, vol_up;
};

static MusicRects get_music_rects(int scr_w, int scr_h) {
    int art = std::min(scr_h - 170, 220);
    int info_x = 36 + art + 36;
    int btn_y = 254;
    int vol_y = std::min(scr_h - 104, btn_y + 62);
    return {
        {info_x, btn_y, 86, 42},
        {info_x + 100, btn_y, 86, 42},
        {info_x + 200, btn_y, 86, 42},
        {info_x, vol_y, 86, 38},
        {info_x + 100, vol_y, 86, 38}
    };
}

struct NavRects {
    Rect zoom_out, refresh, zoom_in;
};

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
    int box_h = 188;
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

    Rect br = get_alarm_button_rect(fw, fh);
    fill_rect(fb, pitch, br.x, br.y, br.w, br.h, UI_RED);
    draw_rect_border(fb, pitch, br.x, br.y, br.w, br.h, UI_TEXT, 3);
    const char *btn = "取消报警";
    draw_string(fb, fw, fh, pitch,
                br.x + br.w / 2 - text_width(btn) / 2,
                br.y + br.h / 2 - 8,
                btn, UI_TEXT, UI_RED);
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
        char gps_status[64];
        if (g_gps.valid)
            snprintf(gps_status, sizeof(gps_status), "GPS:%d sat %.1fkm/h",
                     g_gps.satellites, g_gps.speed);
        else
            snprintf(gps_status, sizeof(gps_status), "GPS: searching...");
        draw_string(fb, w, h, pitch, w - text_width(gps_status) - 12, 12,
                    gps_status, g_gps.valid ? UI_GREEN : UI_YELLOW, 0xFF1A1A2E);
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
    draw_rect_border(fb, pitch, cam_off_x - 2, cam_off_y - 2,
                     cam_disp_w + 4, cam_disp_h + 4, g_mode_colors[mode], 2);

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
        char line[128];
        if (g_gps.valid) {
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
        } else if (g_netloc.valid) {
            draw_string(fb, w, h, pitch, gps_panel_x + 8, panel_y + 24,
                        "[Network Location]", UI_YELLOW, UI_PANEL);
            snprintf(line, sizeof(line), "Lat: %.4f", g_netloc.lat);
            draw_string(fb, w, h, pitch, gps_panel_x + 8, panel_y + 44, line, UI_TEXT, UI_PANEL);
            snprintf(line, sizeof(line), "Lon: %.4f", g_netloc.lon);
            draw_string(fb, w, h, pitch, gps_panel_x + 8, panel_y + 64, line, UI_TEXT, UI_PANEL);
            draw_string(fb, w, h, pitch, gps_panel_x + panel_w/2, panel_y + 44,
                        "(IP approx)", UI_GRAY, UI_PANEL);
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
                "IMU DATA", UI_ACCENT, UI_PANEL);
    {
        std::lock_guard<std::mutex> lock(g_sensor_mutex);
        char line[128];
        if (g_imu.valid) {
            snprintf(line, sizeof(line), "Roll: %+7.1fdeg  Pitch: %+7.1fdeg",
                     g_imu.roll, g_imu.pitch);
            draw_string(fb, w, h, pitch, imu_panel_x + 8, panel_y + 24, line, UI_TEXT, UI_PANEL);
            snprintf(line, sizeof(line), "Accel: %.2f %.2f %.2f g",
                     g_imu.accel_x, g_imu.accel_y, g_imu.accel_z);
            draw_string(fb, w, h, pitch, imu_panel_x + 8, panel_y + 44, line, UI_TEXT, UI_PANEL);
            snprintf(line, sizeof(line), "Gyro: %.1f %.1f %.1f",
                     g_imu.gyro_x, g_imu.gyro_y, g_imu.gyro_z);
            draw_string(fb, w, h, pitch, imu_panel_x + 8, panel_y + 64, line, UI_TEXT, UI_PANEL);
            snprintf(line, sizeof(line), "Temp: %.1fC", g_imu.temperature);
            draw_string(fb, w, h, pitch, imu_panel_x + panel_w/2, panel_y + 44,
                        line, UI_GRAY, UI_PANEL);
            if (g_afu_temp.valid) {
                snprintf(line, sizeof(line), "Body: %.1fC", g_afu_temp.body_temperature);
            } else {
                snprintf(line, sizeof(line), "AFU: waiting...");
            }
            draw_string(fb, w, h, pitch, imu_panel_x + panel_w/2, panel_y + 64,
                        line, g_afu_temp.valid ? UI_GREEN : UI_YELLOW, UI_PANEL);
        } else {
            draw_string(fb, w, h, pitch, imu_panel_x + 8, panel_y + 24,
                        "IMU: waiting...", UI_YELLOW, UI_PANEL);
            if (g_afu_temp.valid) {
                snprintf(line, sizeof(line), "Body: %.1fC", g_afu_temp.body_temperature);
            } else {
                snprintf(line, sizeof(line), "AFU: waiting...");
            }
            draw_string(fb, w, h, pitch, imu_panel_x + 8, panel_y + 44,
                        line, g_afu_temp.valid ? UI_GREEN : UI_YELLOW, UI_PANEL);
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

    char pages[64];
    snprintf(pages, sizeof(pages), "%s | %s | %s",
             g_page_names[PAGE_MUSIC], g_page_names[PAGE_NAV],
             g_page_names[PAGE_CAMERA]);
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

static void render_music_page(struct drm_dev *drm, int fps) {
    uint8_t *fb = drm->bufs[drm->front ^ 1].map;
    int w = drm->w, h = drm->h, pitch = drm->bufs[0].pitch;

    fill_rect(fb, pitch, 0, 0, w, h, UI_BG);
    draw_page_title(fb, w, h, pitch, "[MUSIC]", UI_GREEN);

    int art = std::min(h - 170, 220);
    int art_x = 36;
    int art_y = 78;
    fill_rect(fb, pitch, art_x, art_y, art, art, 0xFF101820);
    draw_rect_border(fb, pitch, art_x, art_y, art, art, UI_GREEN, 3);
    draw_string(fb, w, h, pitch, art_x + art / 2 - text_width("AUDIO") / 2,
                art_y + art / 2 - 8, "AUDIO", UI_GREEN, 0xFF101820);

    int info_x = art_x + art + 36;
    int track = g_music_track.load(std::memory_order_relaxed);
    if (track < 0 || track >= MUSIC_DEMO_TRACK_COUNT) track = 0;
    bool playing = g_music_playing.load(std::memory_order_relaxed);
    int volume = g_music_volume.load(std::memory_order_relaxed);
    char line[128];
    snprintf(line, sizeof(line), "Track: %s", g_music_demo_tracks[track]);
    draw_string(fb, w, h, pitch, info_x, 88, line, UI_TEXT, UI_BG);
    snprintf(line, sizeof(line), "State: %s", playing ? "PLAYING" : "PAUSED");
    draw_string(fb, w, h, pitch, info_x, 116, line, playing ? UI_GREEN : UI_GRAY, UI_BG);
    snprintf(line, sizeof(line), "Volume: %d%%  Output: ALSA / ES8326", volume);
    draw_string(fb, w, h, pitch, info_x, 144, line, UI_GRAY, UI_BG);

    int bar_x = info_x;
    int bar_y = 206;
    int bar_w = std::max(120, w - bar_x - 44);
    fill_rect(fb, pitch, bar_x, bar_y, bar_w, 8, 0xFF444444);
    fill_rect(fb, pitch, bar_x, bar_y, bar_w / 5, 8, UI_GREEN);

    MusicRects mr = get_music_rects(w, h);
    draw_button(fb, w, h, pitch, mr.prev.x, mr.prev.y, mr.prev.w, mr.prev.h,
                "PREV", false, UI_GREEN);
    draw_button(fb, w, h, pitch, mr.play.x, mr.play.y, mr.play.w, mr.play.h,
                playing ? "PAUSE" : "PLAY", playing, UI_GREEN);
    draw_button(fb, w, h, pitch, mr.next.x, mr.next.y, mr.next.w, mr.next.h,
                "NEXT", false, UI_GREEN);
    draw_button(fb, w, h, pitch, mr.vol_down.x, mr.vol_down.y, mr.vol_down.w, mr.vol_down.h,
                "VOL-", false, UI_GREEN);
    draw_button(fb, w, h, pitch, mr.vol_up.x, mr.vol_up.y, mr.vol_up.w, mr.vol_up.h,
                "VOL+", false, UI_GREEN);

    char status[96];
    snprintf(status, sizeof(status), "%d FPS  swipe left/right to switch pages", fps);
    draw_string(fb, w, h, pitch, 18, h - 58, status, UI_GRAY, UI_BG);
    draw_page_footer(fb, w, h, pitch);
    draw_safety_alarm_overlay(fb, w, h, pitch);
}

static void render_nav_page(struct drm_dev *drm, int fps) {
    uint8_t *fb = drm->bufs[drm->front ^ 1].map;
    int w = drm->w, h = drm->h, pitch = drm->bufs[0].pitch;

    fill_rect(fb, pitch, 0, 0, w, h, UI_BG);
    draw_page_title(fb, w, h, pitch, "[NAV]", UI_ACCENT);

    int map_x = 18;
    int map_y = 58;
    int map_w = w - 36;
    int map_h = h - 136;
    fill_rect(fb, pitch, map_x, map_y, map_w, map_h, 0xFF18222A);
    draw_rect_border(fb, pitch, map_x, map_y, map_w, map_h, UI_ACCENT, 3);
    std::string nav_status;
    bool has_map = false;
    {
        std::lock_guard<std::mutex> lock(g_nav_map_mutex);
        nav_status = g_nav_status;
        if (!g_nav_map_bgr.empty()) {
            draw_bgr_image(fb, w, h, pitch, map_x, map_y, g_nav_map_bgr);
            has_map = true;
        }
    }

    if (!has_map) {
        for (int x = map_x + 40; x < map_x + map_w; x += 80)
            fill_rect(fb, pitch, x, map_y + 1, 1, map_h - 2, 0xFF263846);
        for (int y = map_y + 40; y < map_y + map_h; y += 60)
            fill_rect(fb, pitch, map_x + 1, y, map_w - 2, 1, 0xFF263846);
    draw_string(fb, w, h, pitch, map_x + 20, map_y + 18,
                    "AMap static map", UI_TEXT, 0xFF18222A);
    }

    char nav_line[160];
    snprintf(nav_line, sizeof(nav_line), "%s  Zoom:%d  OK:%d Fail:%d",
             nav_status.c_str(),
             g_nav_zoom.load(std::memory_order_relaxed),
             g_nav_fetch_count.load(std::memory_order_relaxed),
             g_nav_fetch_fail_count.load(std::memory_order_relaxed));
    fill_rect(fb, pitch, map_x + 8, map_y + 8, std::min(map_w - 16, text_width(nav_line) + 12), 24, 0xC0000000);
    draw_string(fb, w, h, pitch, map_x + 14, map_y + 12,
                nav_line, has_map ? UI_TEXT : UI_GRAY, 0xC0000000);

    GPS_Data gps = {0};
    NetLoc netloc = {0};
    {
        std::lock_guard<std::mutex> lock(g_sensor_mutex);
        gps = g_gps;
        netloc = g_netloc;
    }

    char line[128];
    if (gps.valid) {
        snprintf(line, sizeof(line), "GPS %.6f, %.6f  %.1f km/h  sat:%d",
                 gps.latitude, gps.longitude, gps.speed, gps.satellites);
    } else if (netloc.valid) {
        snprintf(line, sizeof(line), "NET %.6f, %.6f  waiting for GPS",
                 netloc.lat, netloc.lon);
    } else {
        snprintf(line, sizeof(line), "Location: waiting for GPS / network");
    }
    draw_string(fb, w, h, pitch, 18, h - 82, line, UI_TEXT, UI_BG);

    char status[96];
    snprintf(status, sizeof(status), "%d FPS  camera/yolo parked on nav page", fps);
    draw_string(fb, w, h, pitch, 18, h - 58, status, UI_GRAY, UI_BG);
    NavRects nr = get_nav_rects(w, h);
    draw_button(fb, w, h, pitch, nr.zoom_out.x, nr.zoom_out.y, nr.zoom_out.w, nr.zoom_out.h,
                "ZOOM-", false, UI_ACCENT);
    draw_button(fb, w, h, pitch, nr.refresh.x, nr.refresh.y, nr.refresh.w, nr.refresh.h,
                "REFRESH", false, UI_ACCENT);
    draw_button(fb, w, h, pitch, nr.zoom_in.x, nr.zoom_in.y, nr.zoom_in.w, nr.zoom_in.h,
                "ZOOM+", false, UI_ACCENT);
    draw_page_footer(fb, w, h, pitch);
    draw_safety_alarm_overlay(fb, w, h, pitch);
}

static void render_app(struct drm_dev *drm, uint8_t *cam_buf,
                       int cam_idx, const std::vector<Detection> &dets,
                       int fps, bool yolo_ok, const VisionPolicy &policy) {
    switch (current_page()) {
        case PAGE_MUSIC:
            render_music_page(drm, fps);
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
            std::lock_guard<std::mutex> lock(g_sensor_mutex);
            g_gps = data;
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
// AFU infrared body temperature thread
// ============================================================================
static void *afu_temp_thread(void *arg) {
    (void)arg;
    int fd = afu_temp_init(AFU_TEMP_DEV);
    if (fd < 0) {
        fprintf(stderr, "[AFU] init failed on %s\n", AFU_TEMP_DEV);
        return NULL;
    }

    while (g_running) {
        bool low_power = current_mode() == MODE_LOCK;
        AFUTemp_Data data = {0};
        if (afu_temp_take_reading(fd, &data) == 0) {
            std::lock_guard<std::mutex> lock(g_sensor_mutex);
            data.read_errors = g_afu_temp.read_errors;
            g_afu_temp = data;
        } else {
            std::lock_guard<std::mutex> lock(g_sensor_mutex);
            g_afu_temp.valid = 0;
            g_afu_temp.read_errors++;
        }
        usleep(low_power ? 1000000 : 500000);
    }

    afu_temp_close(fd);
    return NULL;
}

static void *netloc_thread(void *) {
    while (g_running) {
        if (current_mode() == MODE_LOCK) {
            sleep(1);
            continue;
        }
        FILE *fp = popen("wget -q -O- 'http://ip-api.com/json/?fields=lat,lon,status' 2>/dev/null", "r");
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
        for (int i = 0; i < 60 && g_running; i++) sleep(1);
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

static bool get_nav_center(double *lat, double *lon, bool *valid) {
    std::lock_guard<std::mutex> lock(g_sensor_mutex);
    if (g_gps.valid) {
        *lat = g_gps.latitude;
        *lon = g_gps.longitude;
        *valid = true;
        return true;
    }
    if (g_netloc.valid) {
        *lat = g_netloc.lat;
        *lon = g_netloc.lon;
        *valid = true;
        return true;
    }
    *lat = 0.0;
    *lon = 0.0;
    *valid = false;
    return false;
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

static void *map_thread(void *) {
    const char *ak = getenv("AMAP_WEB_KEY");
    if (!is_safe_url_token(ak))
        set_nav_status("Map: set AMAP_WEB_KEY");

    time_t last_fetch = 0;
    int last_refresh = -1;
    int last_zoom = -1;
    double last_lat = 0.0, last_lon = 0.0;

    while (g_running) {
        int refresh = g_nav_refresh_request.load(std::memory_order_relaxed);
        int zoom = g_nav_zoom.load(std::memory_order_relaxed);
        bool forced = refresh != last_refresh;
        bool active = current_page() == PAGE_NAV || forced;
        if (!active) {
            usleep(300000);
            continue;
        }

        ak = getenv("AMAP_WEB_KEY");
        if (!is_safe_url_token(ak)) {
            set_nav_status("Map: set AMAP_WEB_KEY");
            sleep(1);
            continue;
        }

        double lat = 0.0, lon = 0.0;
        bool loc_valid = false;
        get_nav_center(&lat, &lon, &loc_valid);
        if (!loc_valid) {
            set_nav_status("Map: waiting for location");
            sleep(1);
            continue;
        }

        double map_lat = lat;
        double map_lon = lon;
        bool converted = amap_convert_gps_to_gcj(ak, lat, lon, &map_lat, &map_lon);

        time_t now = time(NULL);
        bool moved = fabs(map_lat - last_lat) > 0.0008 || fabs(map_lon - last_lon) > 0.0008;
        bool zoom_changed = zoom != last_zoom;
        if (!forced && !moved && !zoom_changed && now - last_fetch < 15) {
            usleep(500000);
            continue;
        }

        int map_w = std::max(160, g_scr_w - 36);
        int map_h = std::max(120, g_scr_h - 136);
        char url[2048];
        snprintf(url, sizeof(url),
                 "https://restapi.amap.com/v3/staticmap?key=%s&location=%.6f,%.6f&zoom=%d&size=%d*%d&markers=mid,0xFF0000,A:%.6f,%.6f",
                 ak, map_lon, map_lat, zoom, map_w, map_h, map_lon, map_lat);

        char out_path[PATH_MAX];
        snprintf(out_path, sizeof(out_path), "/tmp/device_amap_map_%d.png", (int)getpid());
        char cmd[2300];
        snprintf(cmd, sizeof(cmd), "wget -q -T 8 -O '%s' '%s'", out_path, url);

        set_nav_status(converted ? "Map: fetching gcj02" : "Map: fetching raw");
        int rc = system(cmd);
        if (rc != 0) {
            g_nav_fetch_fail_count.fetch_add(1, std::memory_order_relaxed);
            set_nav_status("Map: fetch failed");
            sleep(2);
            continue;
        }

        cv::Mat img = cv::imread(out_path, cv::IMREAD_COLOR);
        unlink(out_path);
        if (img.empty()) {
            g_nav_fetch_fail_count.fetch_add(1, std::memory_order_relaxed);
            set_nav_status("Map: decode failed");
            sleep(2);
            continue;
        }
        if (img.cols != map_w || img.rows != map_h)
            cv::resize(img, img, cv::Size(map_w, map_h), 0, 0, cv::INTER_AREA);

        {
            std::lock_guard<std::mutex> lock(g_nav_map_mutex);
            g_nav_map_bgr = img;
            g_nav_status = "Map: cached";
        }
        g_nav_fetch_count.fetch_add(1, std::memory_order_relaxed);
        last_fetch = now;
        last_refresh = refresh;
        last_zoom = zoom;
        last_lat = map_lat;
        last_lon = map_lon;
    }
    return NULL;
}

static void *kb_thread(void *arg) {
    struct termios oldt, newt;
    tcgetattr(STDIN_FILENO, &oldt);
    newt = oldt;
    newt.c_lflag &= ~(ICANON | ECHO);
    tcsetattr(STDIN_FILENO, TCSANOW, &newt);

    while (g_running) {
        char ch = getchar();
        if (ch == '1') set_mode(MODE_PARK);
        else if (ch == '2') set_mode(MODE_DRIVE);
        else if (ch == '3') set_mode(MODE_REVERSE);
        else if (ch == '4') set_mode(MODE_LOCK);
        else if (ch == 'a' || ch == 'A') acknowledge_safety_alarm();
        else if (ch == 'q' || ch == 27) g_running = 0; // q or ESC
    }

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
    int tracking_ids[32] = {-1};  // 每个 MT slot 的 tracking ID
    bool touch_active = false;
    int down_x = 0, down_y = 0, last_x = 0, last_y = 0;
    bool have_down = false;

    while (g_running) {
        struct pollfd pfd = { .fd = ts_fd, .events = POLLIN };
        if (poll(&pfd, 1, 200) <= 0) continue;
        if (read(ts_fd, &ev, sizeof(ev)) != (int)sizeof(ev)) continue;

        bool tap = false;

        if (ev.type == EV_ABS) {
            if (ev.code == ABS_X || ev.code == ABS_MT_POSITION_X) touch_x = ev.value;
            else if (ev.code == ABS_Y || ev.code == ABS_MT_POSITION_Y) touch_y = ev.value;
            else if (ev.code == ABS_MT_SLOT) slot = ev.value;
            else if (ev.code == ABS_MT_TRACKING_ID) tracking_ids[slot] = ev.value;
        }

        if (ev.type == EV_KEY && ev.code == BTN_TOUCH && ev.value == 1) {
            down_x = last_x = touch_x;
            down_y = last_y = touch_y;
            have_down = true;
        } else if (ev.type == EV_KEY && ev.code == BTN_TOUCH && ev.value == 0) {
            last_x = touch_x;
            last_y = touch_y;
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
            }
            if (any) {
                last_x = touch_x;
                last_y = touch_y;
            }
            if (!any && touch_active) {
                last_x = touch_x;
                last_y = touch_y;
                tap = true;
            }
            touch_active = any;
        }

        int sx = 0;
        if (tap) {
            // 映射到屏幕坐标
            sx = (touch_x - x_min) * g_scr_w / (x_max - x_min);
            sx = (touch_x - x_min) * g_scr_w / (x_max - x_min);
            int sy = (touch_y - y_min) * g_scr_h / (y_max - y_min);
            int down_sx = sx, down_sy = sy, last_sx = sx, last_sy = sy;
            if (have_down && x_max != x_min && y_max != y_min) {
                down_sx = (down_x - x_min) * g_scr_w / (x_max - x_min);
                down_sy = (down_y - y_min) * g_scr_h / (y_max - y_min);
                last_sx = (last_x - x_min) * g_scr_w / (x_max - x_min);
                last_sy = (last_y - y_min) * g_scr_h / (y_max - y_min);
            }
            int dx = last_sx - down_sx;
            int dy = last_sy - down_sy;
            if (abs(dx) >= g_scr_w * 18 / 100 && abs(dx) >= abs(dy) * 3 / 2) {
                step_page(dx < 0 ? 1 : -1);
                have_down = false;
                continue;
            }
            have_down = false;
            Rect alarm = get_alarm_button_rect(g_scr_w, g_scr_h);
            if (safety_alarm_active() && point_in_rect(sx, sy, alarm)) {
                acknowledge_safety_alarm();
                continue;
            }
            if (current_page() == PAGE_MUSIC) {
                MusicRects mr = get_music_rects(g_scr_w, g_scr_h);
                if (point_in_rect(sx, sy, mr.prev)) {
                    int track = g_music_track.load(std::memory_order_relaxed);
                    g_music_track.store((track + MUSIC_DEMO_TRACK_COUNT - 1) % MUSIC_DEMO_TRACK_COUNT,
                                        std::memory_order_relaxed);
                    continue;
                }
                if (point_in_rect(sx, sy, mr.play)) {
                    bool playing = g_music_playing.load(std::memory_order_relaxed);
                    g_music_playing.store(!playing, std::memory_order_relaxed);
                    continue;
                }
                if (point_in_rect(sx, sy, mr.next)) {
                    int track = g_music_track.load(std::memory_order_relaxed);
                    g_music_track.store((track + 1) % MUSIC_DEMO_TRACK_COUNT,
                                        std::memory_order_relaxed);
                    continue;
                }
                if (point_in_rect(sx, sy, mr.vol_down)) {
                    int volume = g_music_volume.load(std::memory_order_relaxed);
                    g_music_volume.store(std::max(0, volume - 5), std::memory_order_relaxed);
                    continue;
                }
                if (point_in_rect(sx, sy, mr.vol_up)) {
                    int volume = g_music_volume.load(std::memory_order_relaxed);
                    g_music_volume.store(std::min(100, volume + 5), std::memory_order_relaxed);
                    continue;
                }
            }
            if (current_page() == PAGE_NAV) {
                NavRects nr = get_nav_rects(g_scr_w, g_scr_h);
                if (point_in_rect(sx, sy, nr.zoom_out)) {
                    int zoom = g_nav_zoom.load(std::memory_order_relaxed);
                    g_nav_zoom.store(std::max(3, zoom - 1), std::memory_order_relaxed);
                    continue;
                }
                if (point_in_rect(sx, sy, nr.refresh)) {
                    g_nav_refresh_request.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                if (point_in_rect(sx, sy, nr.zoom_in)) {
                    int zoom = g_nav_zoom.load(std::memory_order_relaxed);
                    g_nav_zoom.store(std::min(19, zoom + 1), std::memory_order_relaxed);
                    continue;
                }
            }
            auto br = get_button_rects(g_scr_w, g_scr_h);
            if (current_page() == PAGE_CAMERA &&
                sy >= br.btn_y && sy <= br.btn_y + br.btn_h) {
                for (int i = 0; i < MODE_COUNT; i++) {
                    int x1 = br.start_x + (br.btn_w + br.btn_gap) * i;
                    int x2 = x1 + br.btn_w;
                    if (sx >= x1 && sx < x2) {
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

    char json[4096];
    double glat = 0, glon = 0;
    float gspeed = 0, galt = 0;
    int gsat = 0, gfix = 0;
    bool gps_valid = false, netloc_valid = false;

    {
        std::lock_guard<std::mutex> lock(g_sensor_mutex);
        gps_valid = (g_gps.valid != 0);
        netloc_valid = (g_netloc.valid != 0);
        glat = gps_valid ? g_gps.latitude : (netloc_valid ? g_netloc.lat : 0.0);
        glon = gps_valid ? g_gps.longitude : (netloc_valid ? g_netloc.lon : 0.0);
        gspeed = g_gps.speed;
        galt = g_gps.altitude;
        gsat = g_gps.satellites;
        gfix = g_gps.fix_quality;
    }

    IMU_Data imu;
    AFUTemp_Data afu_temp;
    {
        std::lock_guard<std::mutex> lock(g_sensor_mutex);
        imu = g_imu;
        afu_temp = g_afu_temp;
    }

    SafetyEvent sev;
    {
        std::lock_guard<std::mutex> lock(g_safety_mutex);
        sev = g_safety_event;
    }

    int n = snprintf(json, sizeof(json),
        "{"
        "\"mode\":\"%s\","
        "\"mode_labels\":[\"PARK\",\"DRIVE\",\"REVERSE\",\"LOCK\"],"
        "\"ts\":%ld,"
        "\"connection\":{\"rssi\":0,\"netloc\":%s},"
        "\"gps\":{"
          "\"lat\":%.6f,\"lon\":%.6f,"
          "\"speed\":%.1f,\"alt\":%.0f,"
          "\"satellites\":%d,\"fix_quality\":%d,"
          "\"valid\":%s"
        "},"
        "\"imu\":{"
          "\"roll\":%.1f,\"pitch\":%.1f,\"yaw\":%.1f,"
          "\"accel_x\":%.3f,\"accel_y\":%.3f,\"accel_z\":%.3f,"
          "\"gyro_x\":%.1f,\"gyro_y\":%.1f,\"gyro_z\":%.1f,"
          "\"temp\":%.1f,\"valid\":%s"
        "},"
        "\"afu_temp\":{"
          "\"body\":%.1f,\"raw\":%d,\"valid\":%s,"
          "\"last_update\":%ld,\"read_errors\":%d"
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
          "\"snapshot\":\"%s\""
        "}"
        "}",
        g_mode_names[current_mode()],
        (long)time(NULL),
        netloc_valid ? "true" : "false",
        glat, glon, gspeed, galt, gsat, gfix,
        gps_valid ? "true" : "false",
        imu.roll, imu.pitch, imu.yaw,
        imu.accel_x, imu.accel_y, imu.accel_z,
        imu.gyro_x, imu.gyro_y, imu.gyro_z,
        imu.temperature,
        imu.valid ? "true" : "false",
        afu_temp.body_temperature,
        afu_temp.raw_decicelsius,
        afu_temp.valid ? "true" : "false",
        (long)afu_temp.last_update,
        afu_temp.read_errors,
        sev.active ? "true" : "false",
        sev.acknowledged ? "true" : "false",
        (sev.active && !sev.acknowledged) ? "true" : "false",
        sev.type,
        sev.message,
        sev.severity,
        (long)sev.ts,
        sev.gps_valid ? "true" : "false",
        sev.lat, sev.lon,
        sev.snapshot_saved ? "true" : "false",
        sev.snapshot_saved ? sev.image_path : ""
    );

    if (n > 0 && n < (int)sizeof(json))
        ws_broadcast_text(ws, json, n);
}

static void handle_ws_command(WSServer *ws, const char *data, int len) {
    (void)len;
    // Client command: {"cmd":"set_mode","value":"DRIVE"} or {"cmd":"ping"}
    if (strstr(data, "\"subscribe\"") && strstr(data, "\"state\"")) {
        int idx = ws->last_client_index;
        if (idx >= 0 && idx < WS_MAX_CLIENTS && ws->clients[idx].active) {
            ws->clients[idx].state_only = 1;
            printf("[WS] Client %d subscribed to state only\n", idx);
        }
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

    // 初始化 DRM
    struct drm_dev drm;
    if (drm_init(&drm) < 0) { fprintf(stderr, "DRM init failed\n"); return 1; }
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
    pthread_t gps_tid, imu_tid, afu_temp_tid, kb_tid, touch_tid, netloc_tid, map_tid, yolo_tid, jpeg_tid;
    pthread_create(&gps_tid, NULL, gps_thread, NULL);
    pthread_create(&imu_tid, NULL, imu_thread, NULL);
    pthread_create(&afu_temp_tid, NULL, afu_temp_thread, NULL);
    pthread_create(&kb_tid, NULL, kb_thread, NULL);
    pthread_create(&touch_tid, NULL, touch_thread, NULL);
    pthread_create(&netloc_tid, NULL, netloc_thread, NULL);
    pthread_create(&map_tid, NULL, map_thread, NULL);
    if (yolo_session)
        pthread_create(&yolo_tid, NULL, yolo_worker, NULL);
    else
        yolo_tid = 0;
    pthread_create(&jpeg_tid, NULL, jpeg_worker, NULL);
    printf("  Sensors: GPS + IMU + AFU temperature threads started\n");
    printf("  AFU temperature: %s 38400 8N1\n", AFU_TEMP_DEV);
    printf("  Touch: enabled\n");
    printf("  NetLoc: enabled (IP geolocation fallback)\n");

    if (ws_init(&g_ws, 8080) == 0)
        printf("  WebSocket: listening on port 8080\n");
    else
        printf("  WebSocket: FAILED\n");

    printf("\nTouch or [1]PARK [2]DRIVE [3]REVERSE [4]LOCK [q]Quit\n");
    printf("----------------------------------------\n");

    // 主循环
    int frame_count = 0, fps = 0;
    time_t fps_last = time(NULL);
    int cam_idx = -1;
    std::vector<Detection> detections;
    bool yolo_ok = false;
    int yolo_submit_tick = 0;
    int jpeg_submit_tick = 0;

    while (g_running) {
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
            policy.camera_on = video_clients;
            policy.yolo_on = false;
            policy.yolo_interval_frames = 0;
            policy.jpeg_on = video_clients;
            policy.jpeg_interval_frames = 6;
            policy.idle_sleep_us = 33000;
        }
        if (safety_snapshot_pending()) {
            policy.camera_on = true;
            policy.jpeg_on = policy.jpeg_on || video_clients;
        }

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
            fps = frame_count;
            frame_count = 0;
            fps_last = now;
            printf("\rFPS: %d  Page:%s  Mode:%s  Dets:%zu  YOLO:%d  JPG:%d  ",
                   fps, g_page_names[current_page()], g_mode_names[current_mode()], detections.size(),
                   yolo_infer_count.load(std::memory_order_relaxed),
                   jpeg_encode_count.load(std::memory_order_relaxed));
            fflush(stdout);
        }

        if (policy.idle_sleep_us > 0)
            usleep(policy.idle_sleep_us);
    }

    // 清理
    printf("\nShutting down...\n");
    g_running = 0;
    pthread_join(kb_tid, NULL);
    pthread_join(gps_tid, NULL);
    pthread_join(imu_tid, NULL);
    pthread_join(afu_temp_tid, NULL);
    pthread_join(touch_tid, NULL);
    pthread_join(netloc_tid, NULL);
    pthread_join(map_tid, NULL);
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
