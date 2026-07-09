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
#include <unistd.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/ioctl.h>
#include <errno.h>
#include <signal.h>
#include <stdint.h>
#include <poll.h>
#include <time.h>
#include <math.h>
#include <termios.h>
#include <pthread.h>
#include <mutex>
#include <atomic>
#include <algorithm>
#include <array>
#include <memory>
#include <vector>
#include <linux/input.h>

#include <linux/videodev2.h>
#include <xf86drm.h>
#include <xf86drmMode.h>

#include <opencv2/opencv.hpp>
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
#define CAM_W       640
#define CAM_H       480
#define GPS_DEV     "/dev/ttyS2"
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
static std::atomic<int> g_mode{0};   // 0=驻车 1=行车 2=倒车
static const char *g_mode_names[] = {"PARK", "DRIVE", "REVERSE"};
static uint32_t g_mode_colors[] = {UI_GREEN, UI_ACCENT, UI_RED};

static GPS_Data g_gps = {0};
static IMU_Data g_imu = {0};
struct NetLoc { double lat, lon; int valid; };
static NetLoc g_netloc = {0};
static int g_scr_w = 800, g_scr_h = 480;
static std::mutex g_sensor_mutex;
static WSServer g_ws;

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
};

static int v4l2_init(struct v4l2_ctx *cam) {
    memset(cam, 0, sizeof(*cam));
    cam->fd = open(CAM_DEV, O_RDWR);
    if (cam->fd < 0) { perror("open " CAM_DEV); return -1; }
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
        ioctl(cam->fd, VIDIOC_QBUF, &buf);
    }
    int type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    ioctl(cam->fd, VIDIOC_STREAMON, &type);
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

struct Detection {
    int x1, y1, x2, y2, label;
    float score;
};

static int detection_group(int label) {
    if (label == 0) return 0;  // person
    if (label == 1 || label == 2 || label == 3 || label == 5 || label == 7)
        return 1;              // bicycle/car/motorcycle/bus/truck
    return label + 10;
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
    }
}

// ============================================================================
// 位图字体渲染 (8x16)
// ============================================================================
static void draw_char(uint8_t *fb, int fw, int fh, int pitch,
                      int x, int y, char ch, uint32_t fg, uint32_t bg) {
    if (ch < 32 || ch > 126) ch = ' ';
    int idx = ch - 32;
    for (int row = 0; row < 16 && y + row < fh; row++) {
        uint8_t bits = font8x16[idx][row];
        uint32_t *line = (uint32_t *)(fb + (y + row) * pitch);
        for (int col = 0; col < 8 && x + col < fw; col++) {
            line[x + col] = (bits & (0x80 >> col)) ? fg : bg;
        }
    }
}

static void draw_string(uint8_t *fb, int fw, int fh, int pitch,
                        int x, int y, const char *s,
                        uint32_t fg, uint32_t bg) {
    while (*s) {
        if (*s == '\n') { x = 0; y += 20; }
        else { draw_char(fb, fw, fh, pitch, x, y, *s, fg, bg); x += 9; }
        s++;
    }
}

static int text_width(const char *s) {
    int w = 0;
    while (*s) { if (*s != '\n') w += 9; s++; }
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
    int btn_w = (scr_w - 20) / 3, btn_gap = 6;
    int total_w = btn_w * 3 + btn_gap * 2;
    return { (scr_w - total_w) / 2, btn_y, btn_w, btn_h, btn_gap };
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

static void render_ui(struct drm_dev *drm, uint8_t *cam_buf,
                      int cam_idx, const std::vector<Detection> &dets,
                      int fps, bool yolo_ok) {
    uint8_t *fb = drm->bufs[drm->front ^ 1].map; // 后台 buffer
    int w = drm->w, h = drm->h, pitch = drm->bufs[0].pitch;

    // 清屏 (深色背景)
    fill_rect(fb, pitch, 0, 0, w, h, UI_BG);

    // ========== 顶部状态栏 ==========
    int top_h = 40;
    fill_rect(fb, pitch, 0, 0, w, top_h, 0xFF1A1A2E);
    // 模式名称
    char mode_text[64];
    snprintf(mode_text, sizeof(mode_text), "[%s]", g_mode_names[g_mode]);
    draw_string(fb, w, h, pitch, 12, 12, mode_text, g_mode_colors[g_mode], 0xFF1A1A2E);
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
                     cam_disp_w + 4, cam_disp_h + 4, g_mode_colors[g_mode], 2);

    // 转换并显示摄像头画面
    if (cam_buf && cam_idx >= 0)
        yuyv_to_rgb(cam_buf, CAM_W, CAM_H, fb + cam_off_y * pitch + cam_off_x * 4,
                    cam_disp_w, cam_disp_h, pitch);
    else
        fill_rect(fb, pitch, cam_off_x, cam_off_y, cam_disp_w, cam_disp_h, 0xFF000000);

    // YOLO 检测框
    draw_detections(fb, w, h, pitch, cam_off_x, cam_off_y, cam_disp_w, cam_disp_h, dets);

    // 倒车引导线
    if (g_mode == 2)
        draw_parking_guide(fb, w, h, pitch, cam_off_x, cam_off_y, cam_disp_w, cam_disp_h);

    // FPS + YOLO 状态
    char info[64];
    snprintf(info, sizeof(info), "%d FPS  %s", fps, yolo_ok ? "YOLO:ON" : "YOLO:--");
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
            snprintf(line, sizeof(line), "Gyro: %.1f %.1f %.1f deg/s",
                     g_imu.gyro_x, g_imu.gyro_y, g_imu.gyro_z);
            draw_string(fb, w, h, pitch, imu_panel_x + 8, panel_y + 64, line, UI_TEXT, UI_PANEL);
            snprintf(line, sizeof(line), "Temp: %.1fC", g_imu.temperature);
            draw_string(fb, w, h, pitch, imu_panel_x + panel_w/2, panel_y + 44,
                        line, UI_GRAY, UI_PANEL);
        } else {
            draw_string(fb, w, h, pitch, imu_panel_x + 8, panel_y + 24,
                        "IMU: waiting...", UI_YELLOW, UI_PANEL);
        }
    }

    // ========== 底部模式选择按钮 ==========
    auto br = get_button_rects(w, h);
    draw_button(fb, w, h, pitch, br.start_x, br.btn_y, br.btn_w, br.btn_h,
                "PARK", g_mode == 0, UI_GREEN);
    draw_button(fb, w, h, pitch, br.start_x + br.btn_w + br.btn_gap, br.btn_y,
                br.btn_w, br.btn_h, "DRIVE", g_mode == 1, UI_ACCENT);
    draw_button(fb, w, h, pitch, br.start_x + (br.btn_w + br.btn_gap) * 2, br.btn_y,
                br.btn_w, br.btn_h, "REVERSE", g_mode == 2, UI_RED);

    // 底部提示
    char hint[64];
    snprintf(hint, sizeof(hint), "q: Quit");
    draw_string(fb, w, h, pitch, w - text_width(hint) - 8, br.btn_y + 10,
                hint, UI_GRAY, UI_BG);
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
        IMU_Data data = {0};
        if (imu_read(fd, &data) == 0) {
            std::lock_guard<std::mutex> lock(g_sensor_mutex);
            g_imu = data;
        }
        usleep(50000); // 50ms (20 Hz)
    }
    imu_close(fd);
    return NULL;
}

// ============================================================================
// 网络定位线程 (IP geolocation fallback)
// ============================================================================
static void *netloc_thread(void *) {
    while (g_running) {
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
static void *kb_thread(void *arg) {
    struct termios oldt, newt;
    tcgetattr(STDIN_FILENO, &oldt);
    newt = oldt;
    newt.c_lflag &= ~(ICANON | ECHO);
    tcsetattr(STDIN_FILENO, TCSANOW, &newt);

    while (g_running) {
        char ch = getchar();
        if (ch == '1') g_mode = 0;
        else if (ch == '2') g_mode = 1;
        else if (ch == '3') g_mode = 2;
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

        if (ev.type == EV_KEY && ev.code == BTN_TOUCH && ev.value == 0)
            tap = true;

        if (ev.type == EV_SYN && ev.code == SYN_REPORT) {
            bool any = false;
            for (int s = 0; s < 32; s++)
                if (tracking_ids[s] >= 0) { any = true; break; }
            // tracking ID 从有效变为全部无效 → 抬起
            if (!any && touch_active) tap = true;
            touch_active = any;
        }

        if (tap) {
            // 映射到屏幕坐标
            int sx = (touch_x - x_min) * g_scr_w / (x_max - x_min);
            int sy = (touch_y - y_min) * g_scr_h / (y_max - y_min);
            auto br = get_button_rects(g_scr_w, g_scr_h);
            if (sy >= br.btn_y && sy <= br.btn_y + br.btn_h) {
                if (sx >= br.start_x && sx < br.start_x + br.btn_w)
                    g_mode = 0;
                else if (sx >= br.start_x + br.btn_w + br.btn_gap &&
                         sx < br.start_x + br.btn_w*2 + br.btn_gap)
                    g_mode = 1;
                else if (sx >= br.start_x + (br.btn_w + br.btn_gap)*2 &&
                         sx < br.start_x + (br.btn_w + br.btn_gap)*2 + br.btn_w)
                    g_mode = 2;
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

static void send_vehicle_state(WSServer *ws) {
    if (!has_ws_clients(ws)) return;

    char json[2048];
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
    {
        std::lock_guard<std::mutex> lock(g_sensor_mutex);
        imu = g_imu;
    }

    int n = snprintf(json, sizeof(json),
        "{"
        "\"mode\":\"%s\","
        "\"mode_labels\":[\"PARK\",\"DRIVE\",\"REVERSE\"],"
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
        "}"
        "}",
        g_mode_names[g_mode],
        (long)time(NULL),
        netloc_valid ? "true" : "false",
        glat, glon, gspeed, galt, gsat, gfix,
        gps_valid ? "true" : "false",
        imu.roll, imu.pitch, imu.yaw,
        imu.accel_x, imu.accel_y, imu.accel_z,
        imu.gyro_x, imu.gyro_y, imu.gyro_z,
        imu.temperature,
        imu.valid ? "true" : "false"
    );

    if (n > 0 && n < (int)sizeof(json))
        ws_broadcast_text(ws, json, n);
}

static void handle_ws_command(WSServer *ws, const char *data, int len) {
    (void)len;
    // Client command: {"cmd":"set_mode","value":"DRIVE"} or {"cmd":"ping"}
    if (strstr(data, "\"set_mode\"")) {
        const char *val = strstr(data, "\"value\"");
        if (!val) return;
        val = strchr(val + 7, '"');
        if (!val) return;
        val++;
        if (strncmp(val, "PARK", 4) == 0) g_mode = 0;
        else if (strncmp(val, "DRIVE", 5) == 0) g_mode = 1;
        else if (strncmp(val, "REVERSE", 7) == 0) g_mode = 2;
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
                            if (score > 0.25f) {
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

    // 启动传感器线程 + YOLO 异步推理线程
    pthread_t gps_tid, imu_tid, kb_tid, touch_tid, netloc_tid, yolo_tid;
    pthread_create(&gps_tid, NULL, gps_thread, NULL);
    pthread_create(&imu_tid, NULL, imu_thread, NULL);
    pthread_create(&kb_tid, NULL, kb_thread, NULL);
    pthread_create(&touch_tid, NULL, touch_thread, NULL);
    pthread_create(&netloc_tid, NULL, netloc_thread, NULL);
    if (yolo_session)
        pthread_create(&yolo_tid, NULL, yolo_worker, NULL);
    else
        yolo_tid = 0;
    printf("  Sensors: GPS + IMU threads started\n");
    printf("  Touch: enabled\n");
    printf("  NetLoc: enabled (IP geolocation fallback)\n");

    if (ws_init(&g_ws, 8080) == 0)
        printf("  WebSocket: listening on port 8080\n");
    else
        printf("  WebSocket: FAILED\n");

    printf("\nTouch or [1]PARK [2]DRIVE [3]REVERSE [q]Quit\n");
    printf("----------------------------------------\n");

    // 主循环
    int frame_count = 0, fps = 0;
    time_t fps_last = time(NULL);
    int cam_idx = -1;
    std::vector<Detection> detections;
    bool yolo_ok = false;

    while (g_running) {
        // === WebSocket: poll connections and handle commands ===
        {
            int ws_len = ws_poll(&g_ws);
            if (ws_len > 0)
                handle_ws_command(&g_ws, (const char*)g_ws.recv_buf, ws_len);
        }

        // 抓取摄像头帧
        cam_idx = -1;
        uint8_t *cam_data = NULL;
        if (cam_ok) {
            struct pollfd pfd = { .fd = cam.fd, .events = POLLIN };
            if (poll(&pfd, 1, 100) > 0) {
                cam_idx = v4l2_dequeue(&cam);
                if (cam_idx >= 0)
                    cam_data = (uint8_t *)cam.bufs[cam_idx].start;
            }
        }

        // 共享最新摄像头帧给 YOLO 工作线程
        if (cam_data && cam_idx >= 0) {
            memcpy(yolo_frame_buf, cam_data, sizeof(yolo_frame_buf));
            yolo_frame_ready.store(true, std::memory_order_release);
        }

        // 读取 YOLO 异步检测结果 (保留旧结果直到工作线程产出新结果)
        {
            std::lock_guard<std::mutex> lock(yolo_det_mutex);
            if (!yolo_detections.empty())
                detections.swap(yolo_detections);  // yolo_detections 变为空
        }
        yolo_ok = yolo_ok_async.load(std::memory_order_relaxed);

        // 渲染 UI
        render_ui(&drm, cam_data, cam_idx, detections, fps, yolo_ok);

        // 翻转显示
        drm_flip(&drm, &drm.bufs[drm.front ^ 1]);
        drm.front ^= 1;

        // === WebSocket: send JPEG frames + vehicle state ===
        {
            static int ws_send = 0;
            ws_send = (ws_send + 1) % 1000;
            if (cam_data && ws_send % 2 == 0)
                send_jpeg_frame(&g_ws, cam_data);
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
            printf("\rFPS: %d  Mode: %s  Dets: %zu  Infer: %d  ",
                   fps, g_mode_names[g_mode], detections.size(),
                   yolo_infer_count.load(std::memory_order_relaxed));
            fflush(stdout);
        }
    }

    // 清理
    printf("\nShutting down...\n");
    g_running = 0;
    pthread_join(kb_tid, NULL);
    pthread_join(gps_tid, NULL);
    pthread_join(imu_tid, NULL);
    pthread_join(touch_tid, NULL);
    pthread_join(netloc_tid, NULL);
    if (yolo_tid) pthread_join(yolo_tid, NULL);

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
