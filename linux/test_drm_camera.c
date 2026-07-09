/*
 * USB 摄像头 → MIPI 屏幕直出 (DRM/KMS)
 *
 * 编译: gcc -o test_drm_camera test_drm_camera.c -ldrm
 * 运行: sudo ./test_drm_camera           (全屏显示摄像头画面)
 *       sudo ./test_drm_camera --list    (只列出显示设备)
 *
 * 流程: V4L2 YUYV 采集 → 软件缩放 + 转 RGB → DRM page flip
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/ioctl.h>
#include <errno.h>
#include <signal.h>
#include <stdint.h>
#include <poll.h>
#include <time.h>
#include <dirent.h>
#include <limits.h>
#include <linux/videodev2.h>

#include <xf86drm.h>
#include <xf86drmMode.h>

#define CAM_DEV         "/dev/video20"
#define USB_CAM_VENDOR  "2757"
#define USB_CAM_PRODUCT "3020"
#define CAM_W           640
#define CAM_H           480

static volatile int keep_running = 1;
static void int_handler(int sig) { (void)sig; keep_running = 0; }

/* 兼容旧版 libdrm 的 connector 类型名 */
#ifndef DRM_MODE_CONNECTOR_DSI
#define DRM_MODE_CONNECTOR_DSI 18
#endif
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

/* ===================== DRM 部分 ===================== */

struct drm_buf {
    uint32_t fb_id;          /* DRM framebuffer ID */
    uint32_t handle;
    size_t   pitch;
    size_t   size;
    uint8_t *map;            /* mmap 映射 */
};

struct drm_dev {
    int fd;
    drmModeModeInfo mode;
    uint32_t conn_id;
    uint32_t crtc_id;
    uint32_t plane_id;
    int w, h;
    struct drm_buf bufs[2];
    int front;               /* 当前显示 buffer 索引 */
    drmModeCrtcPtr saved_crtc;  /* 恢复用 */
};

static int drm_find_connector(struct drm_dev *drm)
{
    drmModeResPtr res = drmModeGetResources(drm->fd);
    if (!res) { perror("drmModeGetResources"); return -1; }

    for (int i = 0; i < res->count_connectors; i++) {
        drmModeConnectorPtr conn = drmModeGetConnector(drm->fd, res->connectors[i]);
        if (!conn) continue;

        int dsi = (conn->connector_type == DRM_MODE_CONNECTOR_DSI);
        int hdmi = (conn->connector_type == DRM_MODE_CONNECTOR_HDMIA);
        int edp  = (conn->connector_type == DRM_MODE_CONNECTOR_eDP);

        printf("Connector %d: type=%s connected=%s modes=%d\n",
               conn->connector_id,
               conn_type_name(conn->connector_type),
               conn->connection == DRM_MODE_CONNECTED ? "yes" : "no",
               conn->count_modes);

        if (conn->connection == DRM_MODE_CONNECTED && conn->count_modes > 0) {
            drm->conn_id = conn->connector_id;
            drm->mode = conn->modes[0];           /* 首选分辨率 */
            drm->w = conn->modes[0].hdisplay;
            drm->h = conn->modes[0].vdisplay;

            /* 找关联的 CRTC */
            if (conn->encoder_id) {
                drmModeEncoderPtr enc = drmModeGetEncoder(drm->fd, conn->encoder_id);
                if (enc) {
                    drm->crtc_id = enc->crtc_id;
                    drmModeFreeEncoder(enc);
                }
            }
            /* 如果 encoder 没有 CRT C, 遍历找 */
            if (!drm->crtc_id && res->count_crtcs == 1)
                drm->crtc_id = res->crtcs[0];
            if (!drm->crtc_id)
                drm->crtc_id = res->crtcs[0];

            drmModeFreeConnector(conn);
            drmModeFreeResources(res);

            printf("  → 使用: %dx%d @%dHz, CRTC=%u\n",
                   drm->w, drm->h, drm->mode.vrefresh, drm->crtc_id);
            return 0;
        }
        drmModeFreeConnector(conn);
    }
    drmModeFreeResources(res);
    fprintf(stderr, "未找到已连接的显示器\n");
    return -1;
}

static int drm_create_fb(struct drm_dev *drm, struct drm_buf *buf)
{
    struct drm_mode_create_dumb create = {0};
    create.width  = drm->w;
    create.height = drm->h;
    create.bpp    = 32;
    if (drmIoctl(drm->fd, DRM_IOCTL_MODE_CREATE_DUMB, &create) < 0) {
        perror("CREATE_DUMB"); return -1;
    }
    buf->handle = create.handle;
    buf->pitch  = create.pitch;
    buf->size   = create.size;

    /* mmap */
    struct drm_mode_map_dumb map = {0};
    map.handle = buf->handle;
    if (drmIoctl(drm->fd, DRM_IOCTL_MODE_MAP_DUMB, &map) < 0) {
        perror("MAP_DUMB"); return -1;
    }
    buf->map = mmap(NULL, buf->size, PROT_READ|PROT_WRITE,
                    MAP_SHARED, drm->fd, map.offset);
    if (buf->map == MAP_FAILED) {
        perror("mmap dumb"); return -1;
    }

    /* 创建 FB */
    if (drmModeAddFB(drm->fd, drm->w, drm->h, 24, 32,
                     buf->pitch, buf->handle, &buf->fb_id) < 0) {
        perror("drmModeAddFB"); return -1;
    }
    return 0;
}

static void drm_destroy_fb(struct drm_dev *drm, struct drm_buf *buf)
{
    if (buf->map)  munmap(buf->map, buf->size);
    if (buf->fb_id) drmModeRmFB(drm->fd, buf->fb_id);
    if (buf->handle) {
        struct drm_mode_destroy_dumb d = {0};
        d.handle = buf->handle;
        drmIoctl(drm->fd, DRM_IOCTL_MODE_DESTROY_DUMB, &d);
    }
}

static int drm_init(struct drm_dev *drm)
{
    memset(drm, 0, sizeof(*drm));

    /* 遍历所有 card 找有显示器的 */
    const char *cards[] = {"/dev/dri/card0", "/dev/dri/card1", "/dev/dri/card2", NULL};
    int found = 0;
    for (int c = 0; cards[c]; c++) {
        drm->fd = open(cards[c], O_RDWR);
        if (drm->fd < 0) continue;
        printf("Trying %s...\n", cards[c]);
        if (drm_find_connector(drm) == 0) { found = 1; break; }
        close(drm->fd);
    }
    if (!found) { fprintf(stderr, "未找到已连接的显示器\n"); return -1; }

    printf("DRM fd opened, connector=%u crtc=%u %dx%d\n",
           drm->conn_id, drm->crtc_id, drm->w, drm->h);

    /* 夺取 DRM master 控制权 */
    int master_ret = drmSetMaster(drm->fd);
    if (master_ret < 0) {
        printf("drmSetMaster: %s (尝试切换到另一 VT 再运行)\n", strerror(errno));
        /* 继续尝试, drmModeSetCrtc 也会报错, 但走 cleanup 能恢复 */
    } else {
        printf("DRM master 已夺取\n");
    }

    /* 保存当前 CRTC 状态 */
    drm->saved_crtc = drmModeGetCrtc(drm->fd, drm->crtc_id);

    /* 创建双缓冲 */
    if (drm_create_fb(drm, &drm->bufs[0]) < 0 ||
        drm_create_fb(drm, &drm->bufs[1]) < 0) return -1;

    drm->front = 0;
    return 0;
}

static void drm_cleanup(struct drm_dev *drm)
{
    drmDropMaster(drm->fd);
    if (drm->saved_crtc) {
        drmModeSetCrtc(drm->fd, drm->saved_crtc->crtc_id,
                       drm->saved_crtc->buffer_id,
                       drm->saved_crtc->x, drm->saved_crtc->y,
                       &drm->conn_id, 1, &drm->saved_crtc->mode);
        drmModeFreeCrtc(drm->saved_crtc);
    }
    drm_destroy_fb(drm, &drm->bufs[0]);
    drm_destroy_fb(drm, &drm->bufs[1]);
    if (drm->fd >= 0) close(drm->fd);
}

/* 显示一帧 (page flip) */
static int drm_flip(struct drm_dev *drm, struct drm_buf *buf)
{
    int ret = drmModeSetCrtc(drm->fd, drm->crtc_id, buf->fb_id,
                             0, 0, &drm->conn_id, 1, &drm->mode);
    if (ret < 0) perror("drmModeSetCrtc");
    return ret;
}

/* ===================== YUYV → XRGB8888 + 缩放 ===================== */

/*
 * 将 YUYV 图像缩放到目标尺寸并转换为 XRGB8888
 * src: YUYV 数据, sw×sh
 * dst: XRGB8888, dw×dh, pitch 字节每行
 */
static void yuyv_to_rgb_scale(const uint8_t *src, int sw, int sh,
                               uint8_t *dst, int dw, int dh, int pitch)
{
    for (int dy = 0; dy < dh; dy++) {
        int sy = dy * sh / dh;
        if (sy >= sh) sy = sh - 1;
        sy = (sy / 2) * 2;  /* YUYV 是成对采样, 行对齐 */

        uint32_t *row = (uint32_t *)(dst + dy * pitch);

        for (int dx = 0; dx < dw; dx++) {
            int sx = dx * sw / dw;
            if (sx >= sw) sx = sw - 1;

            /* YUYV 每个宏像素 = 2 个 Y + 1 个 U + 1 个 V */
            int src_idx = sy * sw * 2 + (sx / 2) * 4;
            uint8_t y0 = src[src_idx];
            uint8_t u  = src[src_idx + 1];
            uint8_t y1 = src[src_idx + 2];
            uint8_t v  = src[src_idx + 3];
            uint8_t y  = (sx & 1) ? y1 : y0;

            /* BT.601 满范围 */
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

/* ===================== V4L2 部分 ===================== */

struct v4l2_ctx {
    int fd;
    struct buffer {
        void   *start;
        size_t  length;
    } bufs[4];
    int nbufs;
    char dev_path[64];
};

static int read_sysfs_value(const char *path, char *buf, size_t len)
{
    FILE *fp = fopen(path, "r");
    if (!fp) return 0;
    int ok = fgets(buf, len, fp) != NULL;
    fclose(fp);
    if (!ok) return 0;
    buf[strcspn(buf, "\r\n")] = '\0';
    return 1;
}

static int sysfs_path_has_usb_id(const char *path, const char *vendor, const char *product)
{
    char current[PATH_MAX];
    snprintf(current, sizeof(current), "%s", path);

    while (current[0]) {
        char vendor_path[PATH_MAX], product_path[PATH_MAX];
        char found_vendor[32], found_product[32];
        snprintf(vendor_path, sizeof(vendor_path), "%s/idVendor", current);
        snprintf(product_path, sizeof(product_path), "%s/idProduct", current);

        if (read_sysfs_value(vendor_path, found_vendor, sizeof(found_vendor)) &&
            read_sysfs_value(product_path, found_product, sizeof(found_product)) &&
            strcasecmp(found_vendor, vendor) == 0 &&
            strcasecmp(found_product, product) == 0) {
            return 1;
        }

        char *slash = strrchr(current, '/');
        if (!slash || slash == current) break;
        *slash = '\0';
    }

    return 0;
}

static int v4l2_is_capture_device(const char *dev_path)
{
    int fd = open(dev_path, O_RDWR | O_NONBLOCK);
    if (fd < 0) return 0;

    struct v4l2_capability cap = {0};
    int ok = 0;
    if (ioctl(fd, VIDIOC_QUERYCAP, &cap) == 0) {
        uint32_t caps = cap.capabilities;
        if (cap.capabilities & V4L2_CAP_DEVICE_CAPS) caps = cap.device_caps;
        ok = (caps & V4L2_CAP_VIDEO_CAPTURE) != 0;
    }

    close(fd);
    return ok;
}

static const char *select_camera_device(void)
{
    static char selected[64];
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

            char link_path[PATH_MAX], real_path[PATH_MAX], dev_path[64];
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

static int v4l2_init(struct v4l2_ctx *cam)
{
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
    fmt.fmt.pix.width  = CAM_W;
    fmt.fmt.pix.height = CAM_H;
    fmt.fmt.pix.pixelformat = V4L2_PIX_FMT_YUYV;
    fmt.fmt.pix.field = V4L2_FIELD_NONE;
    if (ioctl(cam->fd, VIDIOC_S_FMT, &fmt) < 0) { perror("S_FMT"); return -1; }
    printf("Camera: %dx%d YUYV\n", fmt.fmt.pix.width, fmt.fmt.pix.height);

    /* request buffers */
    struct v4l2_requestbuffers req = {0};
    req.count  = 4;
    req.type   = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    req.memory = V4L2_MEMORY_MMAP;
    if (ioctl(cam->fd, VIDIOC_REQBUFS, &req) < 0) { perror("REQBUFS"); return -1; }
    cam->nbufs = req.count;

    for (int i = 0; i < cam->nbufs; i++) {
        struct v4l2_buffer buf = {0};
        buf.type   = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        buf.memory = V4L2_MEMORY_MMAP;
        buf.index  = i;
        ioctl(cam->fd, VIDIOC_QUERYBUF, &buf);
        cam->bufs[i].length = buf.length;
        cam->bufs[i].start = mmap(NULL, buf.length, PROT_READ|PROT_WRITE,
                                  MAP_SHARED, cam->fd, buf.m.offset);
        /* 入队 */
        ioctl(cam->fd, VIDIOC_QBUF, &buf);
    }

    int type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    ioctl(cam->fd, VIDIOC_STREAMON, &type);
    printf("Camera: streaming started\n");
    return 0;
}

static int v4l2_dequeue(struct v4l2_ctx *cam)
{
    struct v4l2_buffer buf = {0};
    buf.type   = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    buf.memory = V4L2_MEMORY_MMAP;
    if (ioctl(cam->fd, VIDIOC_DQBUF, &buf) < 0) return -1;
    /* 返回 index, 调用者用完手动 QBUF */
    return buf.index;
}

static void v4l2_enqueue(struct v4l2_ctx *cam, int idx)
{
    struct v4l2_buffer buf = {0};
    buf.type   = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    buf.memory = V4L2_MEMORY_MMAP;
    buf.index  = idx;
    ioctl(cam->fd, VIDIOC_QBUF, &buf);
}

/* ===================== 主程序 ===================== */

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "--list") == 0) {
        const char *cards[] = {"/dev/dri/card0", "/dev/dri/card1", "/dev/dri/card2", NULL};
        for (int c = 0; cards[c]; c++) {
            int fd = open(cards[c], O_RDWR);
            if (fd < 0) continue;
            printf("=== %s ===\n", cards[c]);
            drmModeResPtr res = drmModeGetResources(fd);
            if (!res) { close(fd); continue; }
            printf("  CRTCs: %d, Connectors: %d\n",
                   res->count_crtcs, res->count_connectors);
            for (int i = 0; i < res->count_connectors; i++) {
                drmModeConnectorPtr conn = drmModeGetConnector(fd, res->connectors[i]);
                if (!conn) continue;
                printf("  Connector %d: type=%s connected=%s\n",
                       conn->connector_id,
                       conn_type_name(conn->connector_type),
                       conn->connection == DRM_MODE_CONNECTED ? "yes" : "no");
                for (int j = 0; j < conn->count_modes; j++)
                    printf("      %dx%d @%dHz\n",
                           conn->modes[j].hdisplay, conn->modes[j].vdisplay,
                           conn->modes[j].vrefresh);
                drmModeFreeConnector(conn);
            }
            drmModeFreeResources(res);
            close(fd);
        }
        return 0;
    }

    signal(SIGINT, int_handler);

    /* 初始化 DRM */
    struct drm_dev drm;
    if (drm_init(&drm) < 0) return 1;
    printf("DRM: %dx%d @%dHz\n", drm.w, drm.h, drm.mode.vrefresh);

    /* 初始化摄像头 */
    struct v4l2_ctx cam;
    if (v4l2_init(&cam) < 0) { drm_cleanup(&drm); return 1; }

    printf("\n按 Ctrl+C 退出\n\n");

    /* 主循环 */
    while (keep_running) {
        /* 等一帧 */
        struct pollfd pfd = { .fd = cam.fd, .events = POLLIN };
        int ret = poll(&pfd, 1, 2000);
        if (ret <= 0) continue;

        int idx = v4l2_dequeue(&cam);
        if (idx < 0) continue;

        /* 转换 + 缩放 → 显示 buffer */
        struct drm_buf *fb = &drm.bufs[drm.front ^ 1];  /* 后台 buffer */
        yuyv_to_rgb_scale(cam.bufs[idx].start, CAM_W, CAM_H,
                          fb->map, drm.w, drm.h, fb->pitch);

        /* 翻转显示 */
        drm_flip(&drm, fb);
        drm.front ^= 1;

        /* 把 buffer 还回摄像头 */
        v4l2_enqueue(&cam, idx);

        /* 显示 FPS (每分钟) */
        static int frame_count = 0;
        static time_t last_t = 0;
        frame_count++;
        time_t now = time(NULL);
        if (now != last_t) {
            if (last_t != 0)
                printf("\rFPS: %d  ", frame_count);
            frame_count = 0;
            last_t = now;
        }
    }

    printf("\n清理...\n");
    /* 停止摄像头 */
    int type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    ioctl(cam.fd, VIDIOC_STREAMOFF, &type);
    for (int i = 0; i < cam.nbufs; i++)
        munmap(cam.bufs[i].start, cam.bufs[i].length);
    close(cam.fd);

    /* 恢复桌面 */
    drm_cleanup(&drm);
    printf("已退出\n");
    return 0;
}
