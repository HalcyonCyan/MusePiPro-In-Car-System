#ifndef SENSORS_H
#define SENSORS_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <termios.h>
#include <sys/ioctl.h>
#include <linux/i2c-dev.h>
#include <stdint.h>
#include <signal.h>
#include <time.h>
#include <math.h>

// ============ MPU6050 寄存器定义 ============
#define MPU6050_ADDR        0x68
#define PWR_MGMT_1          0x6B
#define ACCEL_XOUT_H        0x3B
#define GYRO_XOUT_H         0x43
#define TEMP_OUT_H          0x41

// ============ 数据结构 ============
typedef struct {
    double latitude;      // 纬度
    double longitude;     // 经度
    float speed;          // 速度 (km/h)
    float altitude;       // 海拔 (m)
    int satellites;       // 卫星数
    int fix_quality;      // 定位质量
    char status;          // 'A'=有效, 'V'=无效
    char time_str[16];    // UTC时间
    char date_str[16];    // 日期
    int valid;            // 数据是否有效
} GPS_Data;

typedef struct {
    float accel_x;        // 加速度 X (g)
    float accel_y;        // 加速度 Y (g)
    float accel_z;        // 加速度 Z (g)
    float gyro_x;         // 角速度 X (°/s)
    float gyro_y;         // 角速度 Y (°/s)
    float gyro_z;         // 角速度 Z (°/s)
    float temperature;    // 温度 (°C)
    float roll;           // 横滚角 (度)
    float pitch;          // 俯仰角 (度)
    float yaw;            // 偏航角 (度)
    int valid;            // 数据是否有效
} IMU_Data;

// ============ 函数声明 ============
// GPS 函数
int gps_init(const char *device);
int gps_read(int fd, GPS_Data *gps);
void gps_close(int fd);
void gps_print(const GPS_Data *gps);

// IMU 函数
int imu_init(const char *i2c_device);
int imu_read(int fd, IMU_Data *imu);
void imu_close(int fd);
void imu_print(const IMU_Data *imu);

// 辅助函数
void calculate_orientation(IMU_Data *imu);
void clear_screen();

#endif
