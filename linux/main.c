#include "sensors.h"
#include <unistd.h>

static volatile int running = 1;

void signal_handler(int sig) {
    (void)sig;
    running = 0;
    printf("\n\n正在退出...\n");
}

void clear_screen() {
    printf("\033[2J\033[H");
}

void print_header() {
    printf("\n");
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║    基于 RISC-V 的多模态智能车机管理系统 - 传感器测试        ║\n");
    printf("║                    GPS + IMU 数据采集                       ║\n");
    printf("╠════════════════════════════════════════════════════════════╣\n");
    printf("║  按 Ctrl+C 退出程序                                         ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n");
}

void print_merged_data(const GPS_Data *gps, const IMU_Data *imu, int count) {
    printf("\n");
    printf("┌─────────────────────────────────────────────────────────────┐\n");
    printf("│                      实时数据 (第 %-3d 次)                   │\n", count);
    printf("├─────────────────────────────────────────────────────────────┤\n");
    
    // GPS 行
    if (gps->valid) {
        printf("│ 📍 位置: %10.6f, %10.6f                           │\n", 
               gps->latitude, gps->longitude);
        printf("│ 🏁 速度: %7.1f km/h     🛰️ 卫星: %2d                      │\n",
               gps->speed, gps->satellites);
    } else {
        printf("│ 📍 GPS: 定位中... (搜星数: %2d)                            │\n", 
               gps->satellites);
    }
    
    // IMU 行
    if (imu->valid) {
        printf("│ ⚡ 加速度: %5.2f, %5.2f, %5.2f g                        │\n",
               imu->accel_x, imu->accel_y, imu->accel_z);
        printf("│ 🔄 姿态:   俯仰 %6.1f°  横滚 %6.1f°                       │\n",
               imu->pitch, imu->roll);
        printf("│ 🌡️ 温度:   %5.1f °C                                      │\n",
               imu->temperature);
    } else {
        printf("│ ⚡ IMU: 无数据                                            │\n");
    }
    
    printf("├─────────────────────────────────────────────────────────────┤\n");
    
    // 时间戳
    time_t now = time(NULL);
    struct tm *tm_info = localtime(&now);
    printf("│ 🕐 时间: %02d:%02d:%02d                                      │\n",
           tm_info->tm_hour, tm_info->tm_min, tm_info->tm_sec);
    
    printf("└─────────────────────────────────────────────────────────────┘\n");
}

int main(int argc, char *argv[]) {
    int gps_fd = -1;
    int imu_fd = -1;
    GPS_Data gps = {0};
    IMU_Data imu = {0};
    int count = 0;
    char gps_device[64] = "/dev/ttyS2";   // 默认串口，根据实际修改
    char i2c_device[64] = "/dev/i2c-6";   // 默认 I2C 总线，根据实际修改
    
    // 解析命令行参数
    if (argc > 1) {
        snprintf(gps_device, sizeof(gps_device), "%s", argv[1]);
    }
    if (argc > 2) {
        snprintf(i2c_device, sizeof(i2c_device), "%s", argv[2]);
    }
    
    // 设置信号处理
    signal(SIGINT, signal_handler);
    
    clear_screen();
    print_header();
    
    // 初始化 GPS
    printf("\n[1/2] 正在初始化 GPS...\n");
    gps_fd = gps_init(gps_device);
    if (gps_fd < 0) {
        printf("错误: 无法打开 GPS 设备 %s\n", gps_device);
        printf("提示: 请检查串口是否正确，例如 /dev/ttyS2\n");
    }
    
    // 初始化 IMU
    printf("\n[2/2] 正在初始化 IMU (MPU6050)...\n");
    imu_fd = imu_init(i2c_device);
    if (imu_fd < 0) {
        printf("错误: 无法打开 I2C 设备 %s\n", i2c_device);
        printf("提示: 请检查 I2C 总线是否正确，例如 /dev/i2c-6\n");
        printf("      可用命令 i2cdetect -y <总线号> 扫描设备\n");
    }
    
    if (gps_fd < 0 && imu_fd < 0) {
        printf("\n错误: 无法初始化任何传感器，程序退出\n");
        return -1;
    }
    
    printf("\n========================================\n");
    printf("传感器初始化完成，开始采集数据...\n");
    printf("按 Ctrl+C 退出\n");
    printf("========================================\n");
    
    // 主循环
    while (running) {
        count++;
        
        // 读取 GPS
        if (gps_fd >= 0) {
            if (gps_read(gps_fd, &gps) == 0) {
                // 成功读取
            }
        }
        
        // 读取 IMU
        if (imu_fd >= 0) {
            if (imu_read(imu_fd, &imu) == 0) {
                // 成功读取
            }
        }
        
        // 显示合并数据
        clear_screen();
        print_header();
        print_merged_data(&gps, &imu, count);
        
        // 可选：详细输出（调试用，去掉注释可启用）
        // gps_print(&gps);
        // imu_print(&imu);
        
        sleep(1);
    }
    
    // 清理
    printf("\n正在清理资源...\n");
    if (gps_fd >= 0) gps_close(gps_fd);
    if (imu_fd >= 0) imu_close(imu_fd);
    
    printf("程序已退出\n");
    return 0;
}