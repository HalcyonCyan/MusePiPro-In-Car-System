#include "sensors.h"

static int parse_boolish_int(const char *text) {
    if (!text) return 0;
    while (*text == ' ' || *text == '\t') text++;
    return atoi(text) > 0;
}

static int parse_key_value_gps(const char *line, GPS_Data *gps) {
    if (!line || !gps) return 0;
    if (strstr(line, "gps_fix") == NULL &&
        strstr(line, "lat") == NULL &&
        strstr(line, "lon") == NULL) {
        return 0;
    }

    char buffer[256];
    strncpy(buffer, line, sizeof(buffer) - 1);
    buffer[sizeof(buffer) - 1] = '\0';

    int fix = 0;
    int has_lat = 0;
    int has_lon = 0;
    char *saveptr = NULL;
    for (char *token = strtok_r(buffer, ",", &saveptr);
         token != NULL;
         token = strtok_r(NULL, ",", &saveptr)) {
        while (*token == ' ' || *token == '\t') token++;
        char *sep = strchr(token, ':');
        if (!sep) sep = strchr(token, '=');
        if (!sep) continue;
        *sep = '\0';
        const char *key = token;
        const char *value = sep + 1;

        if (strcmp(key, "gps_fix") == 0 || strcmp(key, "fix") == 0) {
            fix = parse_boolish_int(value);
        } else if (strcmp(key, "lat") == 0 || strcmp(key, "latitude") == 0) {
            gps->latitude = atof(value);
            has_lat = 1;
        } else if (strcmp(key, "lon") == 0 || strcmp(key, "lng") == 0 ||
                   strcmp(key, "longitude") == 0) {
            gps->longitude = atof(value);
            has_lon = 1;
        } else if (strcmp(key, "speed") == 0 || strcmp(key, "speed_kmh") == 0) {
            gps->speed = atof(value);
        } else if (strcmp(key, "alt") == 0 || strcmp(key, "altitude") == 0) {
            gps->altitude = atof(value);
        } else if (strcmp(key, "sat") == 0 || strcmp(key, "satellites") == 0) {
            gps->satellites = atoi(value);
        }
    }

    if (!has_lat || !has_lon) return 0;
    gps->fix_quality = fix ? 1 : 0;
    gps->status = fix ? 'A' : 'V';
    gps->valid = fix;
    return 1;
}

// 计算 NMEA 校验和
static int nmea_checksum(const char *sentence) {
    int checksum = 0;
    const char *p = sentence;
    if (*p == '$') p++;
    while (*p && *p != '*') {
        checksum ^= *p++;
    }
    return checksum;
}

// 解析 GPRMC 语句
static void parse_rmc(const char *sentence, GPS_Data *gps) {
    char buffer[256];
    char *token;
    int field = 0;
    
    strncpy(buffer, sentence, sizeof(buffer));
    token = strtok(buffer, ",");
    
    while (token != NULL) {
        switch (field) {
            case 1:  // UTC时间
                if (strlen(token) >= 6) {
                    snprintf(gps->time_str, sizeof(gps->time_str), 
                             "%c%c:%c%c:%c%c", token[0], token[1], 
                             token[2], token[3], token[4], token[5]);
                }
                break;
            case 2:  // 状态
                if (strlen(token) > 0) gps->status = token[0];
                break;
            case 3:  // 纬度
                if (strlen(token) > 0 && token[0] != ',') {
                    float lat_deg = atof(token);
                    int degrees = (int)(lat_deg / 100);
                    float minutes = lat_deg - degrees * 100;
                    gps->latitude = degrees + minutes / 60.0;
                }
                break;
            case 4:  // 南北纬
                if (token[0] == 'S') gps->latitude = -gps->latitude;
                break;
            case 5:  // 经度
                if (strlen(token) > 0 && token[0] != ',') {
                    float lon_deg = atof(token);
                    int degrees = (int)(lon_deg / 100);
                    float minutes = lon_deg - degrees * 100;
                    gps->longitude = degrees + minutes / 60.0;
                }
                break;
            case 6:  // 东西经
                if (token[0] == 'W') gps->longitude = -gps->longitude;
                break;
            case 7:  // 速度（节）
                if (strlen(token) > 0) {
                    gps->speed = atof(token) * 1.852;  // 转为 km/h
                }
                break;
            case 9:  // 日期
                if (strlen(token) >= 6) {
                    snprintf(gps->date_str, sizeof(gps->date_str), 
                             "20%c%c-%c%c-%c%c", token[4], token[5],
                             token[2], token[3], token[0], token[1]);
                }
                break;
        }
        field++;
        token = strtok(NULL, ",");
    }
    
    gps->valid = (gps->status == 'A');
}

// 解析 GPGGA 语句
static void parse_gga(const char *sentence, GPS_Data *gps) {
    char buffer[256];
    char *token;
    int field = 0;
    
    strncpy(buffer, sentence, sizeof(buffer));
    token = strtok(buffer, ",");
    
    while (token != NULL) {
        switch (field) {
            case 2:  // 纬度
                if (strlen(token) > 0) {
                    float lat_deg = atof(token);
                    int degrees = (int)(lat_deg / 100);
                    float minutes = lat_deg - degrees * 100;
                    gps->latitude = degrees + minutes / 60.0;
                }
                break;
            case 3:  // 南北纬
                if (token[0] == 'S') gps->latitude = -gps->latitude;
                break;
            case 4:  // 经度
                if (strlen(token) > 0) {
                    float lon_deg = atof(token);
                    int degrees = (int)(lon_deg / 100);
                    float minutes = lon_deg - degrees * 100;
                    gps->longitude = degrees + minutes / 60.0;
                }
                break;
            case 5:  // 东西经
                if (token[0] == 'W') gps->longitude = -gps->longitude;
                break;
            case 6:  // 定位质量
                if (strlen(token) > 0) gps->fix_quality = atoi(token);
                break;
            case 7:  // 卫星数
                if (strlen(token) > 0) gps->satellites = atoi(token);
                break;
            case 9:  // 海拔
                if (strlen(token) > 0) gps->altitude = atof(token);
                break;
        }
        field++;
        token = strtok(NULL, ",");
    }
}

// 初始化 GPS 串口
int gps_init(const char *device) {
    int fd;
    struct termios tty;
    
    fd = open(device, O_RDWR | O_NOCTTY);
    if (fd < 0) {
        perror("Failed to open GPS device");
        return -1;
    }
    
    memset(&tty, 0, sizeof(tty));
    
    if (tcgetattr(fd, &tty) != 0) {
        perror("tcgetattr");
        close(fd);
        return -1;
    }
    
    cfsetospeed(&tty, B9600);
    cfsetispeed(&tty, B9600);
    
    tty.c_cflag &= ~PARENB;   // 无校验
    tty.c_cflag &= ~CSTOPB;   // 1 停止位
    tty.c_cflag &= ~CSIZE;
    tty.c_cflag |= CS8;       // 8 数据位
    tty.c_cflag |= CREAD | CLOCAL;
    tty.c_lflag &= ~(ICANON | ECHO | ECHOE | ISIG);
    tty.c_iflag &= ~(IXON | IXOFF | IXANY);
    tty.c_cc[VMIN] = 0;
    tty.c_cc[VTIME] = 10;
    
    if (tcsetattr(fd, TCSANOW, &tty) != 0) {
        perror("tcsetattr");
        close(fd);
        return -1;
    }
    
    printf("GPS 初始化成功: %s\n", device);
    return fd;
}

// 读取一行 NMEA 数据
static int read_nmea_line(int fd, char *buffer, int max_len) {
    char ch;
    int idx = 0;
    
    while (idx < max_len - 1) {
        if (read(fd, &ch, 1) != 1) {
            return -1;
        }
        if (ch == '\r') {
            continue;
        }
        if (ch == '$' || ch == 'g' || ch == 'G') {
            idx = 0;
            buffer[idx++] = ch;
        } else if (ch == '\n') {
            if (idx > 0) {
                buffer[idx] = '\0';
                return idx;
            }
        } else if (idx > 0) {
            buffer[idx++] = ch;
        }
    }
    return -1;
}

// 读取并解析 GPS 数据
int gps_read(int fd, GPS_Data *gps) {
    char sentence[256];
    
    // 初始化
    gps->valid = 0;
    
    while (read_nmea_line(fd, sentence, sizeof(sentence)) > 0) {
        if (parse_key_value_gps(sentence, gps)) {
            if (gps->valid) {
                return 0;
            }
        }
        else if (strncmp(sentence, "$GPRMC", 6) == 0 || 
            strncmp(sentence, "$GNRMC", 6) == 0) {
            parse_rmc(sentence, gps);
        }
        else if (strncmp(sentence, "$GPGGA", 6) == 0 || 
                 strncmp(sentence, "$GNGGA", 6) == 0) {
            parse_gga(sentence, gps);
        }
        
        // 如果有有效数据，返回
        if (gps->valid) {
            return 0;
        }
    }
    
    return -1;
}

void gps_close(int fd) {
    if (fd > 0) close(fd);
}

void gps_print(const GPS_Data *gps) {
    if (!gps->valid) {
        printf("📍 GPS: 定位中... (搜星数: %d)\n", gps->satellites);
        return;
    }
    
    printf("\n┌───────────── GPS 数据 ─────────────┐\n");
    printf("│ 时间(UTC): %-26s │\n", gps->time_str);
    printf("│ 日期:       %-26s │\n", gps->date_str);
    printf("│ 纬度:       %-26.6f │\n", gps->latitude);
    printf("│ 经度:       %-26.6f │\n", gps->longitude);
    printf("│ 速度:       %-26.1f km/h │\n", gps->speed);
    printf("│ 海拔:       %-26.1f m │\n", gps->altitude);
    printf("│ 卫星数:     %-26d │\n", gps->satellites);
    printf("│ 定位质量:   %-26s │\n", 
           gps->fix_quality == 1 ? "GPS Fix" : 
           (gps->fix_quality == 2 ? "DGPS Fix" : "无效"));
    printf("└────────────────────────────────────┘\n");
}
