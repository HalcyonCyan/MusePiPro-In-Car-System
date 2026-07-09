package com.srtp.vehiclemonitor

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.navigation.NavGraph.Companion.findStartDestination
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.currentBackStackEntryAsState
import androidx.navigation.compose.rememberNavController
import com.srtp.vehiclemonitor.data.VehicleRepository
import com.srtp.vehiclemonitor.data.model.VehicleState
import com.srtp.vehiclemonitor.ui.camera.CameraScreen
import com.srtp.vehiclemonitor.ui.camera.CameraViewModel
import com.srtp.vehiclemonitor.ui.control.ControlScreen
import com.srtp.vehiclemonitor.ui.control.ControlViewModel
import com.srtp.vehiclemonitor.ui.dashboard.DashboardScreen
import com.srtp.vehiclemonitor.ui.dashboard.DashboardViewModel
import com.srtp.vehiclemonitor.ui.location.LocationScreen
import com.srtp.vehiclemonitor.ui.location.LocationViewModel
import com.srtp.vehiclemonitor.ui.navigation.Screen
import com.srtp.vehiclemonitor.ui.navigation.VehicleBottomNavBar
import com.srtp.vehiclemonitor.ui.theme.VehicleMonitorTheme
import com.srtp.vehiclemonitor.util.NumberFormatter
import java.util.Locale

class MainActivity : ComponentActivity() {

    private lateinit var repository: VehicleRepository

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()

        repository = VehicleRepository(applicationContext)

        setContent {
            VehicleMonitorTheme {
                val navController = rememberNavController()
                val navBackStackEntry by navController.currentBackStackEntryAsState()
                val currentRoute = navBackStackEntry?.destination?.route

                val dashboardVm = remember { DashboardViewModel(repository) }
                val cameraVm = remember { CameraViewModel(repository) }
                val locationVm = remember { LocationViewModel(repository) }
                val controlVm = remember { ControlViewModel(repository) }
                var mobileAlert by remember { mutableStateOf<MobileAlert?>(null) }
                var dismissedAlertKey by remember { mutableStateOf<String?>(null) }

                LaunchedEffect(repository) {
                    repository.uiState.collect { vehicleState ->
                        val nextAlert = vehicleState.toMobileAlert()
                        if (nextAlert == null) {
                            mobileAlert = null
                            dismissedAlertKey = null
                        } else if (nextAlert.key != mobileAlert?.key && nextAlert.key != dismissedAlertKey) {
                            mobileAlert = nextAlert
                        }
                    }
                }

                Scaffold(
                    bottomBar = {
                        VehicleBottomNavBar(
                            currentRoute = currentRoute,
                            onNavigate = { screen ->
                                navController.navigate(screen.route) {
                                    popUpTo(navController.graph.findStartDestination().id) {
                                        saveState = true
                                    }
                                    launchSingleTop = true
                                    restoreState = true
                                }
                            }
                        )
                    }
                ) { innerPadding ->
                    NavHost(
                        navController = navController,
                        startDestination = Screen.Dashboard.route,
                        modifier = Modifier.padding(innerPadding)
                    ) {
                        composable(Screen.Dashboard.route) {
                            DashboardScreen(viewModel = dashboardVm)
                        }
                        composable(Screen.Camera.route) {
                            CameraScreen(viewModel = cameraVm)
                        }
                        composable(Screen.Location.route) {
                            LocationScreen(viewModel = locationVm)
                        }
                        composable(Screen.Control.route) {
                            ControlScreen(viewModel = controlVm)
                        }
                    }
                }

                mobileAlert?.let { alert ->
                    AlertDialog(
                        onDismissRequest = {
                            dismissedAlertKey = alert.key
                            mobileAlert = null
                        },
                        title = { Text(alert.title) },
                        text = { Text(alert.message) },
                        confirmButton = {
                            Button(
                                onClick = {
                                    dismissedAlertKey = alert.key
                                    mobileAlert = null
                                }
                            ) {
                                Text("知道了")
                            }
                        },
                        dismissButton = {
                            if (alert.canCancelSos) {
                                TextButton(
                                    onClick = {
                                        repository.cancelSos()
                                        dismissedAlertKey = alert.key
                                        mobileAlert = null
                                    }
                                ) {
                                    Text("取消 SOS")
                                }
                            }
                        }
                    )
                }
            }
        }
    }
}

private data class MobileAlert(
    val key: String,
    val title: String,
    val message: String,
    val canCancelSos: Boolean = false
)

private fun VehicleState.toMobileAlert(): MobileAlert? {
    val event = safetyEvent
    if (event.active && !event.acknowledged) {
        val title = translateSafetyType(event.type).ifBlank { "安全报警" }
        val detail = safetyEventChineseMessage(event.type)
        val sos = when {
            event.sosPending -> "\nSOS 将在 ${event.sosRemainingSec} 秒后自动发送。"
            event.sosSent -> "\nSOS 已发送。"
            event.snapshotSaved -> "\n已保存现场快照。"
            else -> ""
        }
        return MobileAlert(
            key = "safety_${event.type}_${event.timestamp}",
            title = title,
            message = detail + sos,
            canCancelSos = event.sosPending
        )
    }

    if (irTemp.alarm) {
        return MobileAlert(
            key = "ir_temp",
            title = "红外温度告警",
            message = "目标温度 ${NumberFormatter.temperature(irTemp.objectC)}，阈值 ${NumberFormatter.temperature(irTemp.thresholdC)}。"
        )
    }

    if (adas.riskLevel >= 2) {
        val target = adas.target.ifBlank { "目标" }
        val distance = NumberFormatter.distance(adas.distanceM)
        return MobileAlert(
            key = "adas_risk",
            title = if (adas.reverse) "倒车风险报警" else "驾驶风险报警",
            message = "$target 距离 $distance，请注意避让。"
        )
    }

    val lowerDistanceAlarmThreshold = lowerDistanceAlarmThreshold(mode)
    if (isLowerDistanceAlarm(mode, lowerUart.fresh, lowerUart.distanceValid, lowerUart.distanceM)) {
        return MobileAlert(
            key = "lower_distance",
            title = "近距离报警",
            message = "下位机测距 ${NumberFormatter.distance(lowerUart.distanceM)}，已低于 ${NumberFormatter.distance(lowerDistanceAlarmThreshold)}。"
        )
    }

    return null
}

private fun lowerDistanceAlarmThreshold(mode: String): Float {
    return if (mode.equals("PARK", ignoreCase = true)) 0.5f else 1.0f
}

private fun isVisibleLowerDistance(fresh: Boolean, valid: Boolean, distanceM: Float): Boolean {
    return fresh && valid && distanceM >= 0.1f
}

private fun isLowerDistanceAlarm(
    mode: String,
    fresh: Boolean,
    valid: Boolean,
    distanceM: Float
): Boolean {
    if (!isVisibleLowerDistance(fresh, valid, distanceM)) return false
    val threshold = lowerDistanceAlarmThreshold(mode)
    return if (mode.equals("PARK", ignoreCase = true)) {
        distanceM < threshold
    } else {
        distanceM <= threshold
    }
}

private fun translateSafetyType(type: String): String {
    return when (type.uppercase(Locale.US)) {
        "COLLISION" -> "碰撞报警"
        "HARD_BRAKE" -> "急刹报警"
        "SHARP_TURN" -> "急转弯报警"
        "ROLLOVER" -> "翻车风险报警"
        "TILT" -> "车身倾斜报警"
        "SOS" -> "SOS 报警"
        "" -> ""
        else -> type
    }
}

private fun safetyEventChineseMessage(type: String): String {
    return when (type.uppercase(Locale.US)) {
        "COLLISION" -> "检测到疑似碰撞，请立即检查车辆和人员安全。"
        "HARD_BRAKE" -> "检测到急刹车，请注意前方和后方车辆。"
        "SHARP_TURN" -> "检测到急转弯，请降低车速并保持稳定。"
        "ROLLOVER" -> "检测到翻车风险，请立即停车检查。"
        "TILT" -> "检测到车身异常倾斜，请注意路面和车辆姿态。"
        "SOS" -> "SOS 已触发，请尽快处理。"
        else -> "车辆触发安全事件，请立即检查。"
    }
}
