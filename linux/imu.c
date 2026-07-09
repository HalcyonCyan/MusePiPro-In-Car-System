#include "sensors.h"

// I2C 读取
static int i2c_read(int fd, uint8_t reg, uint8_t *buf, int len) {
    if (write(fd, &reg, 1) != 1) return -1;
    if (read(fd, buf, len) != len) return -1;
    return 0;
}

// I2C 写入
static int i2c_write(int fd, uint8_t reg, uint8_t value) {
    uint8_t buf[2] = {reg, value};
    if (write(fd, buf, 2) != 2) return -1;
    return 0;
}

// 初始化 MPU6050
int imu_init(const char *i2c_device) {
    int fd;
    
    fd = open(i2c_device, O_RDWR);
    if (fd < 0) {
        perror("Failed to open I2C device");
        return -1;
    }
    
    if (ioctl(fd, I2C_SLAVE, MPU6050_ADDR) < 0) {
        perror("Failed to set I2C address");
        close(fd);
        return -1;
    }
    
    // 唤醒 MPU6050（退出休眠模式）
    if (i2c_write(fd, PWR_MGMT_1, 0x00) < 0) {
        perror("Failed to wake up MPU6050");
        close(fd);
        return -1;
    }
    
    printf("MPU6050 初始化成功: %s (地址 0x%02X)\n", i2c_device, MPU6050_ADDR);
    return fd;
}

// 计算姿态角（从加速度计）
void calculate_orientation(IMU_Data *imu) {
    // 从加速度计算俯仰角和横滚角
    // pitch = atan2(-ax, sqrt(ay^2 + az^2))
    // roll = atan2(ay, az)
    
    imu->pitch = atan2(-imu->accel_x, 
                       sqrt(imu->accel_y * imu->accel_y + 
                            imu->accel_z * imu->accel_z)) * 180.0 / M_PI;
    imu->roll = atan2(imu->accel_y, imu->accel_z) * 180.0 / M_PI;
    // yaw 需要磁力计，这里简单用陀螺仪积分，但实际需要融合
    imu->yaw = 0;
}

// 读取 MPU6050 数据
int imu_read(int fd, IMU_Data *imu) {
    uint8_t data[6];
    int16_t ax, ay, az, gx, gy, gz, temp_raw;
    
    // 读取加速度计
    if (i2c_read(fd, ACCEL_XOUT_H, data, 6) < 0) {
        return -1;
    }
    ax = (data[0] << 8) | data[1];
    ay = (data[2] << 8) | data[3];
    az = (data[4] << 8) | data[5];
    
    imu->accel_x = ax / 16384.0;
    imu->accel_y = ay / 16384.0;
    imu->accel_z = az / 16384.0;
    
    // 读取陀螺仪
    if (i2c_read(fd, GYRO_XOUT_H, data, 6) < 0) {
        return -1;
    }
    gx = (data[0] << 8) | data[1];
    gy = (data[2] << 8) | data[3];
    gz = (data[4] << 8) | data[5];
    
    imu->gyro_x = gx / 131.0;
    imu->gyro_y = gy / 131.0;
    imu->gyro_z = gz / 131.0;
    
    // 读取温度
    if (i2c_read(fd, TEMP_OUT_H, data, 2) < 0) {
        return -1;
    }
    temp_raw = (data[0] << 8) | data[1];
    imu->temperature = (temp_raw / 340.0) + 36.53;
    
    // 计算姿态角
    calculate_orientation(imu);
    
    imu->valid = 1;
    return 0;
}

void imu_close(int fd) {
    if (fd > 0) close(fd);
}

void imu_print(const IMU_Data *imu) {
    if (!imu->valid) {
        printf("⚡ IMU: 无数据\n");
        return;
    }
    
    printf("\n┌───────────── IMU 数据 ─────────────┐\n");
    printf("│ 加速度 X:   %-26.3f g │\n", imu->accel_x);
    printf("│ 加速度 Y:   %-26.3f g │\n", imu->accel_y);
    printf("│ 加速度 Z:   %-26.3f g │\n", imu->accel_z);
    printf("│ 角速度 X:   %-26.1f °/s │\n", imu->gyro_x);
    printf("│ 角速度 Y:   %-26.1f °/s │\n", imu->gyro_y);
    printf("│ 角速度 Z:   %-26.1f °/s │\n", imu->gyro_z);
    printf("│ 温度:       %-26.1f °C │\n", imu->temperature);
    printf("│ 横滚角:     %-26.1f ° │\n", imu->roll);
    printf("│ 俯仰角:     %-26.1f ° │\n", imu->pitch);
    printf("└────────────────────────────────────┘\n");
}