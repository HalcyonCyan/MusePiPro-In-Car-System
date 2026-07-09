#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <errno.h>
#include <iostream>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <vector>

#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

struct Options {
    std::string camera = "/dev/video20";
    std::string out_file = "camera_calibration.yml";
    std::string frame_dir = "calib_frames";
    std::string from_dir;
    int squares_cols = 9;
    int squares_rows = 12;
    int inner_cols = 8;
    int inner_rows = 11;
    double square_size_m = 0.02;
    int samples = 25;
    int width = 640;
    int height = 480;
    int delay_ms = 1200;
    int max_frames = 5000;
};

static void usage(const char *argv0) {
    printf(
        "Usage:\n"
        "  %s [options]\n\n"
        "Board defaults: 9x12 squares, 2cm square size, so inner corners are 8x11.\n\n"
        "Options:\n"
        "  --camera DEV          Camera device, default /dev/video20 or CAM_DEV env\n"
        "  --squares COLSxROWS   Checkerboard square count, default 9x12\n"
        "  --inner-corners CxR   Override inner corner count directly\n"
        "  --square-size M       One square side length in meters, default 0.02\n"
        "  --samples N           Frames with detected corners to collect, default 25\n"
        "  --out FILE            Output YAML, default camera_calibration.yml\n"
        "  --frames DIR          Save annotated sample frames, default calib_frames\n"
        "  --from-dir DIR        Calibrate from images in DIR instead of live camera\n"
        "  --width W --height H  Camera capture size, default 640x480\n"
        "  --delay-ms MS         Minimum interval between live samples, default 1200\n"
        "  --max-frames N        Live camera frame limit, default 5000\n",
        argv0);
}

static bool parse_pair(const char *value, int *a, int *b) {
    return sscanf(value, "%dx%d", a, b) == 2 || sscanf(value, "%dX%d", a, b) == 2;
}

static bool parse_args(int argc, char **argv, Options *opt) {
    const char *env_cam = getenv("CAM_DEV");
    if (env_cam && env_cam[0]) opt->camera = env_cam;

    for (int i = 1; i < argc; i++) {
        const char *arg = argv[i];
        auto need_value = [&](const char *name) -> const char * {
            if (i + 1 >= argc) {
                fprintf(stderr, "%s needs a value\n", name);
                return NULL;
            }
            return argv[++i];
        };

        if (strcmp(arg, "--help") == 0 || strcmp(arg, "-h") == 0) {
            usage(argv[0]);
            return false;
        } else if (strcmp(arg, "--camera") == 0) {
            const char *v = need_value(arg); if (!v) return false;
            opt->camera = v;
        } else if (strcmp(arg, "--squares") == 0) {
            const char *v = need_value(arg); if (!v) return false;
            if (!parse_pair(v, &opt->squares_cols, &opt->squares_rows)) return false;
            opt->inner_cols = opt->squares_cols - 1;
            opt->inner_rows = opt->squares_rows - 1;
        } else if (strcmp(arg, "--inner-corners") == 0) {
            const char *v = need_value(arg); if (!v) return false;
            if (!parse_pair(v, &opt->inner_cols, &opt->inner_rows)) return false;
        } else if (strcmp(arg, "--square-size") == 0 || strcmp(arg, "--square-size-m") == 0) {
            const char *v = need_value(arg); if (!v) return false;
            opt->square_size_m = atof(v);
        } else if (strcmp(arg, "--samples") == 0) {
            const char *v = need_value(arg); if (!v) return false;
            opt->samples = atoi(v);
        } else if (strcmp(arg, "--out") == 0) {
            const char *v = need_value(arg); if (!v) return false;
            opt->out_file = v;
        } else if (strcmp(arg, "--frames") == 0) {
            const char *v = need_value(arg); if (!v) return false;
            opt->frame_dir = v;
        } else if (strcmp(arg, "--from-dir") == 0) {
            const char *v = need_value(arg); if (!v) return false;
            opt->from_dir = v;
        } else if (strcmp(arg, "--width") == 0) {
            const char *v = need_value(arg); if (!v) return false;
            opt->width = atoi(v);
        } else if (strcmp(arg, "--height") == 0) {
            const char *v = need_value(arg); if (!v) return false;
            opt->height = atoi(v);
        } else if (strcmp(arg, "--delay-ms") == 0) {
            const char *v = need_value(arg); if (!v) return false;
            opt->delay_ms = atoi(v);
        } else if (strcmp(arg, "--max-frames") == 0) {
            const char *v = need_value(arg); if (!v) return false;
            opt->max_frames = atoi(v);
        } else {
            fprintf(stderr, "Unknown option: %s\n", arg);
            return false;
        }
    }

    return opt->inner_cols > 1 && opt->inner_rows > 1 &&
           opt->square_size_m > 0.0 && opt->samples > 2;
}

static int64_t now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

static void ensure_dir(const std::string &dir) {
    if (mkdir(dir.c_str(), 0755) < 0 && errno != EEXIST) {
        fprintf(stderr, "Cannot create %s: %s\n", dir.c_str(), strerror(errno));
    }
}

static bool has_image_ext(const std::string &name) {
    std::string lower = name;
    std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
    return lower.size() > 4 &&
           (lower.rfind(".jpg") == lower.size() - 4 ||
            lower.rfind(".png") == lower.size() - 4 ||
            lower.rfind(".bmp") == lower.size() - 4 ||
            lower.rfind(".jpeg") == lower.size() - 5);
}

static std::vector<std::string> list_images(const std::string &dir) {
    std::vector<std::string> files;
    DIR *dp = opendir(dir.c_str());
    if (!dp) {
        fprintf(stderr, "Cannot open image dir %s: %s\n", dir.c_str(), strerror(errno));
        return files;
    }
    struct dirent *entry;
    while ((entry = readdir(dp)) != NULL) {
        std::string name = entry->d_name;
        if (name == "." || name == ".." || !has_image_ext(name)) continue;
        files.push_back(dir + "/" + name);
    }
    closedir(dp);
    std::sort(files.begin(), files.end());
    return files;
}

static std::vector<cv::Point3f> build_object_points(const Options &opt) {
    std::vector<cv::Point3f> obj;
    obj.reserve(opt.inner_cols * opt.inner_rows);
    for (int r = 0; r < opt.inner_rows; r++) {
        for (int c = 0; c < opt.inner_cols; c++) {
            obj.emplace_back((float)(c * opt.square_size_m),
                             (float)(r * opt.square_size_m),
                             0.0f);
        }
    }
    return obj;
}

static bool find_corners(const cv::Mat &image, const cv::Size &pattern,
                         std::vector<cv::Point2f> *corners) {
    cv::Mat gray;
    if (image.channels() == 3)
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    else
        gray = image;

    int flags = cv::CALIB_CB_ADAPTIVE_THRESH |
                cv::CALIB_CB_NORMALIZE_IMAGE |
                cv::CALIB_CB_FAST_CHECK;
    bool found = cv::findChessboardCorners(gray, pattern, *corners, flags);
    if (!found) return false;

    cv::cornerSubPix(gray, *corners, cv::Size(11, 11), cv::Size(-1, -1),
                     cv::TermCriteria(cv::TermCriteria::EPS + cv::TermCriteria::COUNT, 30, 0.001));
    return true;
}

static bool save_calibration(const Options &opt, const cv::Size &image_size,
                             const std::vector<std::vector<cv::Point3f>> &object_points,
                             const std::vector<std::vector<cv::Point2f>> &image_points) {
    cv::Mat camera_matrix, dist_coeffs;
    std::vector<cv::Mat> rvecs, tvecs;
    double rms = cv::calibrateCamera(object_points, image_points, image_size,
                                     camera_matrix, dist_coeffs, rvecs, tvecs);

    cv::FileStorage fs(opt.out_file, cv::FileStorage::WRITE);
    if (!fs.isOpened()) {
        fprintf(stderr, "Cannot write %s\n", opt.out_file.c_str());
        return false;
    }

    fs << "image_width" << image_size.width;
    fs << "image_height" << image_size.height;
    fs << "squares_cols" << opt.squares_cols;
    fs << "squares_rows" << opt.squares_rows;
    fs << "inner_corners_cols" << opt.inner_cols;
    fs << "inner_corners_rows" << opt.inner_rows;
    fs << "square_size_m" << opt.square_size_m;
    fs << "sample_count" << (int)image_points.size();
    fs << "rms_reprojection_error" << rms;
    fs << "camera_matrix" << camera_matrix;
    fs << "distortion_coefficients" << dist_coeffs;
    fs.release();

    printf("\nCalibration finished.\n");
    printf("  samples: %d\n", (int)image_points.size());
    printf("  RMS reprojection error: %.4f\n", rms);
    printf("  output: %s\n", opt.out_file.c_str());
    std::cout << "  camera_matrix:\n" << camera_matrix << "\n";
    std::cout << "  distortion_coefficients:\n" << dist_coeffs << "\n";
    return true;
}

static int calibrate_from_images(const Options &opt) {
    cv::Size pattern(opt.inner_cols, opt.inner_rows);
    std::vector<cv::Point3f> obj = build_object_points(opt);
    std::vector<std::vector<cv::Point3f>> object_points;
    std::vector<std::vector<cv::Point2f>> image_points;
    cv::Size image_size;

    std::vector<std::string> files = list_images(opt.from_dir);
    for (const std::string &file : files) {
        cv::Mat frame = cv::imread(file, cv::IMREAD_COLOR);
        if (frame.empty()) continue;
        image_size = frame.size();

        std::vector<cv::Point2f> corners;
        if (find_corners(frame, pattern, &corners)) {
            object_points.push_back(obj);
            image_points.push_back(corners);
            printf("accepted %s (%d/%d)\n", file.c_str(), (int)image_points.size(), opt.samples);
        } else {
            printf("rejected %s: corners not found\n", file.c_str());
        }
        if ((int)image_points.size() >= opt.samples) break;
    }

    if ((int)image_points.size() < 3) {
        fprintf(stderr, "Not enough valid images. Need at least 3, recommended 20+.\n");
        return 1;
    }
    return save_calibration(opt, image_size, object_points, image_points) ? 0 : 1;
}

static int calibrate_from_camera(const Options &opt) {
    ensure_dir(opt.frame_dir);

    cv::VideoCapture cap(opt.camera, cv::CAP_V4L2);
    if (!cap.isOpened()) {
        fprintf(stderr, "Cannot open camera %s\n", opt.camera.c_str());
        return 1;
    }
    cap.set(cv::CAP_PROP_FRAME_WIDTH, opt.width);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, opt.height);

    cv::Size pattern(opt.inner_cols, opt.inner_rows);
    std::vector<cv::Point3f> obj = build_object_points(opt);
    std::vector<std::vector<cv::Point3f>> object_points;
    std::vector<std::vector<cv::Point2f>> image_points;
    cv::Size image_size;

    printf("Camera calibration started.\n");
    printf("  camera: %s\n", opt.camera.c_str());
    printf("  board: %dx%d squares, inner corners %dx%d\n",
           opt.squares_cols, opt.squares_rows, opt.inner_cols, opt.inner_rows);
    printf("  square size: %.3fm\n", opt.square_size_m);
    printf("  target samples: %d\n\n", opt.samples);
    printf("Move the checkerboard to different positions and angles.\n");

    int64_t last_sample = 0;
    int frame_index = 0;
    while ((int)image_points.size() < opt.samples && frame_index < opt.max_frames) {
        cv::Mat frame;
        cap >> frame;
        if (frame.empty()) {
            fprintf(stderr, "Empty frame from camera\n");
            continue;
        }
        frame_index++;
        image_size = frame.size();

        std::vector<cv::Point2f> corners;
        bool found = find_corners(frame, pattern, &corners);
        int64_t t = now_ms();
        if (found && t - last_sample >= opt.delay_ms) {
            object_points.push_back(obj);
            image_points.push_back(corners);
            last_sample = t;

            cv::Mat annotated = frame.clone();
            cv::drawChessboardCorners(annotated, pattern, corners, true);
            char path[512];
            snprintf(path, sizeof(path), "%s/sample_%03d.jpg",
                     opt.frame_dir.c_str(), (int)image_points.size());
            cv::imwrite(path, annotated);

            printf("accepted sample %d/%d -> %s\n",
                   (int)image_points.size(), opt.samples, path);
        } else if (frame_index % 60 == 0) {
            printf("frame %d: %s, samples %d/%d\n",
                   frame_index, found ? "corners found" : "searching",
                   (int)image_points.size(), opt.samples);
        }
    }

    if ((int)image_points.size() < 3) {
        fprintf(stderr, "Not enough samples. Check lighting, focus, and board visibility.\n");
        return 1;
    }
    if ((int)image_points.size() < opt.samples) {
        printf("Only collected %d samples; calibrating anyway.\n", (int)image_points.size());
    }
    return save_calibration(opt, image_size, object_points, image_points) ? 0 : 1;
}

int main(int argc, char **argv) {
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            usage(argv[0]);
            return 0;
        }
    }

    Options opt;
    if (!parse_args(argc, argv, &opt)) {
        usage(argv[0]);
        return 1;
    }

    if (!opt.from_dir.empty())
        return calibrate_from_images(opt);
    return calibrate_from_camera(opt);
}
