package com.srtp.vehiclemonitor.ui.dashboard

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.srtp.vehiclemonitor.data.model.SafetyEventHistoryItem
import com.srtp.vehiclemonitor.ui.components.ConnectionBadge
import com.srtp.vehiclemonitor.ui.components.ModeIndicator
import com.srtp.vehiclemonitor.ui.components.StatusCard
import com.srtp.vehiclemonitor.ui.theme.Background
import com.srtp.vehiclemonitor.ui.theme.Card
import com.srtp.vehiclemonitor.ui.theme.DangerRed
import com.srtp.vehiclemonitor.ui.theme.DriveBlue
import com.srtp.vehiclemonitor.ui.theme.ParkGreen
import com.srtp.vehiclemonitor.ui.theme.TextSecondary
import com.srtp.vehiclemonitor.ui.theme.WarningAmber
import com.srtp.vehiclemonitor.util.NumberFormatter
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

@Composable
fun DashboardScreen(
    viewModel: DashboardViewModel
) {
    val state by viewModel.uiState.collectAsStateWithLifecycle()
    val scrollState = rememberScrollState()

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(Background)
            .verticalScroll(scrollState)
            .padding(16.dp)
    ) {
        DashboardTopAlert(state)?.let { alert ->
            TopAlarmBanner(alert)
            Spacer(Modifier.height(12.dp))
        }

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            ModeIndicator(mode = state.mode)
            ConnectionBadge(isConnected = state.isConnected)
        }

        Spacer(Modifier.height(20.dp))

        NavSummary(state)

        Spacer(Modifier.height(16.dp))

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            StatusCard(
                label = "板端页面",
                value = state.page.ifBlank { "--" },
                modifier = Modifier.weight(1f)
            )
            StatusCard(
                label = "定位来源",
                value = when {
                    state.gpsValid -> "GPS"
                    state.isNetworkLocation -> "网络"
                    else -> "等待"
                },
                modifier = Modifier.weight(1f),
                valueColor = if (state.gpsValid || state.isNetworkLocation) ParkGreen else WarningAmber
            )
        }

        Spacer(Modifier.height(8.dp))

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            StatusCard(
                label = "纬度",
                value = NumberFormatter.latLng(state.latitude),
                modifier = Modifier.weight(1f),
                monoValue = true
            )
            StatusCard(
                label = "经度",
                value = NumberFormatter.latLng(state.longitude),
                modifier = Modifier.weight(1f),
                monoValue = true
            )
        }

        Spacer(Modifier.height(8.dp))

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            StatusCard(
                label = "车速",
                value = "${NumberFormatter.speed(state.speed)} km/h",
                modifier = Modifier.weight(1f),
                valueColor = DriveBlue,
                monoValue = true
            )
            StatusCard(
                label = "海拔",
                value = "${NumberFormatter.altitude(state.altitude)} m",
                modifier = Modifier.weight(1f),
                monoValue = true
            )
        }

        Spacer(Modifier.height(8.dp))

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            StatusCard(
                label = "Trip",
                value = NumberFormatter.distance(state.trip.distanceM),
                modifier = Modifier.weight(1f),
                valueColor = if (state.trip.active) ParkGreen else TextSecondary,
                monoValue = true
            )
            StatusCard(
                label = "Pts",
                value = state.trip.points.toString(),
                modifier = Modifier.weight(1f),
                monoValue = true
            )
            StatusCard(
                label = "Vmax",
                value = "${NumberFormatter.speed(state.trip.maxSpeed)} km/h",
                modifier = Modifier.weight(1f),
                monoValue = true
            )
        }

        Spacer(Modifier.height(16.dp))

        LowerUartSummary(state)

        Spacer(Modifier.height(16.dp))

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            StatusCard(
                label = "IMU",
                value = if (state.imuValid) "在线" else "等待",
                modifier = Modifier.weight(1f),
                valueColor = if (state.imuValid) ParkGreen else WarningAmber
            )
            StatusCard(
                label = "IMU 温度",
                value = NumberFormatter.temperature(state.imuTemperature),
                modifier = Modifier.weight(1f),
                monoValue = true
            )
        }

        Spacer(Modifier.height(8.dp))

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            StatusCard(
                label = "横滚 Roll",
                value = NumberFormatter.angle(state.roll),
                modifier = Modifier.weight(1f),
                monoValue = true
            )
            StatusCard(
                label = "俯仰 Pitch",
                value = NumberFormatter.angle(state.pitch),
                modifier = Modifier.weight(1f),
                monoValue = true
            )
            StatusCard(
                label = "偏航 Yaw",
                value = NumberFormatter.angle(state.yaw),
                modifier = Modifier.weight(1f),
                monoValue = true
            )
        }

        Spacer(Modifier.height(8.dp))

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            StatusCard(
                label = "Acc X",
                value = NumberFormatter.accel(state.accelX),
                modifier = Modifier.weight(1f),
                monoValue = true
            )
            StatusCard(
                label = "Acc Y",
                value = NumberFormatter.accel(state.accelY),
                modifier = Modifier.weight(1f),
                monoValue = true
            )
            StatusCard(
                label = "Acc Z",
                value = NumberFormatter.accel(state.accelZ),
                modifier = Modifier.weight(1f),
                monoValue = true
            )
        }

        Spacer(Modifier.height(8.dp))

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            StatusCard(
                label = "Gyro X",
                value = NumberFormatter.gyro(state.gyroX),
                modifier = Modifier.weight(1f),
                monoValue = true
            )
            StatusCard(
                label = "Gyro Y",
                value = NumberFormatter.gyro(state.gyroY),
                modifier = Modifier.weight(1f),
                monoValue = true
            )
            StatusCard(
                label = "Gyro Z",
                value = NumberFormatter.gyro(state.gyroZ),
                modifier = Modifier.weight(1f),
                monoValue = true
            )
        }

        Spacer(Modifier.height(16.dp))

        RuntimeSummary(state)

        Spacer(Modifier.height(16.dp))

        AdasSummary(state)

        Spacer(Modifier.height(16.dp))

        IrTempSummary(state)

        Spacer(Modifier.height(16.dp))

        MusicSummary(state)

        Spacer(Modifier.height(16.dp))

        SafetyEventSummary(state)

        Spacer(Modifier.height(16.dp))

        SafetyEventHistory(state)
    }
}

private data class DashboardAlertContent(
    val title: String,
    val message: String
)

private fun DashboardTopAlert(state: DashboardUiState): DashboardAlertContent? {
    val event = state.safetyEvent
    if (event.active && !event.acknowledged) {
        val eventTitle = translateSafetyType(event.type).ifBlank { "安全报警" }
        val title = "不安全事件：$eventTitle"
        val sos = when {
            event.sosPending -> "SOS 将在 ${event.sosRemainingSec} 秒后自动发送。"
            event.sosSent -> "SOS 已发送。"
            event.snapshotSaved -> "已保存现场快照。"
            else -> ""
        }
        return DashboardAlertContent(
            title = title,
            message = listOf(safetyEventChineseMessage(event.type), sos)
                .filter { it.isNotBlank() }
                .joinToString(" ")
        )
    }

    if (state.irTemp.alarm) {
        return DashboardAlertContent(
            title = "红外温度报警",
            message = "目标温度 ${NumberFormatter.temperature(state.irTemp.objectC)}，超过阈值 ${NumberFormatter.temperature(state.irTemp.thresholdC)}。"
        )
    }

    if (state.adas.riskLevel >= 2) {
        val target = state.adas.target.ifBlank { "目标" }
        return DashboardAlertContent(
            title = if (state.adas.reverse) "倒车风险报警" else "驾驶风险报警",
            message = "$target 距离 ${NumberFormatter.distance(state.adas.distanceM)}，请立即注意避让。"
        )
    }

    val lower = state.lowerUart
    val lowerDistanceAlarmThreshold = lowerDistanceAlarmThreshold(state.mode)
    if (isLowerDistanceAlarm(state)) {
        return DashboardAlertContent(
            title = "近距离报警",
            message = "下位机测距 ${NumberFormatter.distance(lower.distanceM)}，低于安全距离 ${NumberFormatter.distance(lowerDistanceAlarmThreshold)}。"
        )
    }

    return null
}

@Composable
private fun TopAlarmBanner(alert: DashboardAlertContent) {
    Box(
        modifier = Modifier
            .fillMaxWidth()
            .background(DangerRed, RoundedCornerShape(12.dp))
            .padding(16.dp)
    ) {
        Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
            Text(
                text = alert.title,
                color = androidx.compose.ui.graphics.Color.White,
                fontWeight = FontWeight.Bold,
                fontSize = 18.sp
            )
            Text(
                text = alert.message,
                color = androidx.compose.ui.graphics.Color.White,
                fontSize = 14.sp
            )
        }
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

private fun lowerDistanceAlarmThreshold(mode: String): Float {
    return if (mode.equals("PARK", ignoreCase = true)) 0.5f else 1.0f
}

private fun isVisibleLowerDistance(state: DashboardUiState): Boolean {
    val lower = state.lowerUart
    return lower.fresh && lower.distanceValid && lower.distanceM >= 0.1f
}

private fun isLowerDistanceAlarm(state: DashboardUiState): Boolean {
    val lower = state.lowerUart
    if (!isVisibleLowerDistance(state)) return false
    val threshold = lowerDistanceAlarmThreshold(state.mode)
    return if (state.mode.equals("PARK", ignoreCase = true)) {
        lower.distanceM < threshold
    } else {
        lower.distanceM <= threshold
    }
}

@Composable
private fun NavSummary(state: DashboardUiState) {
    val nav = state.nav
    val hasDestination = nav.destinationSet || nav.destName.isNotBlank() || nav.destLat != 0.0 || nav.destLon != 0.0
    val color = when {
        nav.routeValid -> DriveBlue
        hasDestination -> WarningAmber
        else -> TextSecondary
    }
    val title = when {
        nav.routeValid -> "导航中"
        hasDestination -> "目的地已设置"
        else -> "未设置导航"
    }
    val dest = nav.destName
        .ifBlank { nav.destAddress }
        .ifBlank {
            if (hasDestination) {
                "${NumberFormatter.latLng(nav.destLat)}, ${NumberFormatter.latLng(nav.destLon)}"
            } else {
                "等待手机或板端设置目的地"
            }
        }
    val detail = when {
        nav.routeValid -> "${NumberFormatter.distance(nav.distanceM)} · ${NumberFormatter.duration(nav.durationS)} · ${nav.status.ifBlank { "路线有效" }}"
        hasDestination -> nav.status.ifBlank { "等待路线规划" }
        else -> "可在位置页选择目的地并同步到板端"
    }

    Box(
        modifier = Modifier
            .fillMaxWidth()
            .background(Card, RoundedCornerShape(12.dp))
            .padding(16.dp)
    ) {
        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text(
                text = title,
                color = color,
                fontWeight = FontWeight.SemiBold,
                fontSize = 16.sp
            )
            Text(text = dest, color = TextSecondary, fontSize = 13.sp)
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                StatusCard(
                    label = "剩余距离",
                    value = if (nav.routeValid) NumberFormatter.distance(nav.distanceM) else "--",
                    modifier = Modifier.weight(1f),
                    valueColor = color,
                    monoValue = true
                )
                StatusCard(
                    label = "预计时间",
                    value = if (nav.routeValid) NumberFormatter.duration(nav.durationS) else "--",
                    modifier = Modifier.weight(1f),
                    monoValue = true
                )
            }
            Text(text = detail, color = TextSecondary, fontSize = 12.sp)
        }
    }
}

@Composable
private fun LowerUartSummary(state: DashboardUiState) {
    val lower = state.lowerUart
    val online = lower.fresh && (lower.distanceValid || lower.temperatureValid || lower.humidityValid)
    val distanceDanger = isLowerDistanceAlarm(state)
    val showDistance = isVisibleLowerDistance(state)
    val color = when {
        distanceDanger -> DangerRed
        online -> ParkGreen
        else -> WarningAmber
    }
    val title = when {
        distanceDanger -> "近距离告警"
        online -> "下位机环境"
        else -> "下位机等待"
    }

    Box(
        modifier = Modifier
            .fillMaxWidth()
            .background(Card, RoundedCornerShape(12.dp))
            .padding(16.dp)
    ) {
        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text(
                text = title,
                color = color,
                fontWeight = FontWeight.SemiBold,
                fontSize = 16.sp
            )
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                StatusCard(
                    label = "距离",
                    value = if (showDistance) NumberFormatter.distance(lower.distanceM) else "--",
                    modifier = Modifier.weight(1f),
                    valueColor = color,
                    monoValue = true
                )
                StatusCard(
                    label = "温度",
                    value = if (lower.fresh && lower.temperatureValid) NumberFormatter.temperature(lower.temperatureC) else "--",
                    modifier = Modifier.weight(1f),
                    monoValue = true
                )
                StatusCard(
                    label = "湿度",
                    value = if (lower.fresh && lower.humidityValid) NumberFormatter.humidity(lower.humidityPct) else "--",
                    modifier = Modifier.weight(1f),
                    monoValue = true
                )
            }
        }
    }
}

@Composable
private fun AdasSummary(state: DashboardUiState) {
    val adas = state.adas
    val color = when {
        adas.riskLevel >= 2 -> DangerRed
        adas.riskLevel == 1 -> WarningAmber
        else -> ParkGreen
    }
    val title = if (adas.reverse) "倒车辅助 ${adas.risk}" else "ADAS ${adas.risk}"
    val detail = when {
        adas.hasTarget && adas.ttcS > 0f ->
            "${adas.target.ifBlank { "目标" }} ${NumberFormatter.distance(adas.distanceM)}，TTC ${String.format("%.1f", adas.ttcS)} s"
        adas.hasTarget ->
            "${adas.target.ifBlank { "目标" }} ${NumberFormatter.distance(adas.distanceM)}"
        else -> "当前未发现风险目标"
    }

    Box(
        modifier = Modifier
            .fillMaxWidth()
            .background(Card, RoundedCornerShape(12.dp))
            .padding(16.dp)
    ) {
        Column {
            Text(
                text = title,
                color = color,
                fontWeight = FontWeight.SemiBold,
                fontSize = 16.sp
            )
            Spacer(Modifier.height(10.dp))
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                StatusCard(
                    label = "风险目标",
                    value = adas.targets.toString(),
                    modifier = Modifier.weight(1f),
                    valueColor = color,
                    monoValue = true
                )
                StatusCard(
                    label = "最近距离",
                    value = if (adas.hasTarget) NumberFormatter.distance(adas.distanceM) else "--",
                    modifier = Modifier.weight(1f),
                    valueColor = color,
                    monoValue = true
                )
            }
            Spacer(Modifier.height(8.dp))
            Text(text = detail, color = TextSecondary, fontSize = 13.sp)
        }
    }
}

@Composable
private fun RuntimeSummary(state: DashboardUiState) {
    val runtime = state.runtime
    val sleepMs = runtime.idleSleepUs / 1000
    val policy = listOf(
        if (runtime.cameraOn) "CAM" else "CAM off",
        if (runtime.yoloOn) "YOLO" else "YOLO off",
        if (runtime.jpegOn) "JPEG" else "JPEG off"
    ).joinToString(" · ")

    Box(
        modifier = Modifier
            .fillMaxWidth()
            .background(Card, RoundedCornerShape(12.dp))
            .padding(16.dp)
    ) {
        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text(
                text = "运行负载",
                color = TextSecondary,
                fontWeight = FontWeight.SemiBold,
                fontSize = 14.sp
            )
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                RuntimeMetric("UI FPS", runtime.uiFps.toString(), Modifier.weight(1f))
                RuntimeMetric(
                    "YOLO/s",
                    runtime.yoloFps.toString(),
                    Modifier.weight(1f),
                    if (runtime.yoloOn) ParkGreen else TextSecondary
                )
                RuntimeMetric(
                    "JPEG/s",
                    runtime.jpegFps.toString(),
                    Modifier.weight(1f),
                    if (runtime.jpegOn) ParkGreen else TextSecondary
                )
            }
            Text(
                text = "${runtime.powerProfile} · auto ${runtime.policyReason} · $policy · sleep ${sleepMs}ms · video ${if (runtime.videoClients) "on" else "off"}",
                color = TextSecondary,
                fontSize = 12.sp
            )
        }
    }
}

@Composable
private fun RuntimeMetric(
    label: String,
    value: String,
    modifier: Modifier = Modifier,
    valueColor: androidx.compose.ui.graphics.Color = TextSecondary
) {
    Column(modifier = modifier) {
        Text(text = label, color = TextSecondary, fontSize = 11.sp)
        Text(text = value, color = valueColor, fontSize = 18.sp, fontWeight = FontWeight.SemiBold)
    }
}

@Composable
private fun IrTempSummary(state: DashboardUiState) {
    val ir = state.irTemp
    val isLock = state.mode == "LOCK"
    val color = when {
        ir.alarm -> DangerRed
        ir.valid -> ParkGreen
        else -> WarningAmber
    }
    val title = when {
        ir.alarm -> "红外温度告警"
        isLock -> "锁车红外安防"
        else -> "红外测温"
    }
    val detail = when {
        !ir.valid -> "等待红外测温模块数据"
        ir.alarm -> "目标温度超过 ${NumberFormatter.temperature(ir.thresholdC)}"
        isLock -> "锁车中持续监测异常热源"
        else -> "模块在线，锁车后用于安防监测"
    }

    Box(
        modifier = Modifier
            .fillMaxWidth()
            .background(Card, RoundedCornerShape(12.dp))
            .padding(16.dp)
    ) {
        Column {
            Text(
                text = title,
                color = color,
                fontWeight = FontWeight.SemiBold,
                fontSize = 16.sp
            )
            Spacer(Modifier.height(10.dp))
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                StatusCard(
                    label = "目标温度",
                    value = NumberFormatter.temperature(ir.objectC),
                    modifier = Modifier.weight(1f),
                    valueColor = color,
                    monoValue = true
                )
                StatusCard(
                    label = "环境温度",
                    value = NumberFormatter.temperature(ir.ambientC),
                    modifier = Modifier.weight(1f),
                    monoValue = true
                )
            }
            Spacer(Modifier.height(8.dp))
            Text(text = detail, color = TextSecondary, fontSize = 13.sp)
        }
    }
}

@Composable
private fun MusicSummary(state: DashboardUiState) {
    val music = state.music
    val active = music.playing
    val title = music.title.ifBlank { "无音乐" }
    val source = if (music.playlist) "播放列表" else "本地目录"
    val repeat = musicRepeatLabel(music.repeatMode, music.repeat)
    val detail = when {
        music.trackCount <= 0 -> "$source · 等待曲库扫描"
        music.durationMs > 0 ->
            "$source · ${formatMusicTime(music.playedMs)} / ${formatMusicTime(music.durationMs)} · $repeat"
        music.status.isNotBlank() -> "$source · ${music.status}"
        else -> "$source · ${music.trackIndex + 1}/${music.trackCount} · $repeat"
    }

    Box(
        modifier = Modifier
            .fillMaxWidth()
            .background(Card, RoundedCornerShape(12.dp))
            .padding(16.dp)
    ) {
        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Text(
                    text = if (active) "音乐播放中" else "音乐暂停",
                    color = if (active) ParkGreen else TextSecondary,
                    fontWeight = FontWeight.SemiBold,
                    fontSize = 16.sp
                )
                Text(
                    text = "VOL ${music.volume}%",
                    color = TextSecondary,
                    fontSize = 12.sp
                )
            }
            Text(text = title, color = TextSecondary, fontSize = 13.sp)
            Text(text = detail, color = TextSecondary, fontSize = 12.sp)
        }
    }
}

@Composable
private fun SafetyEventSummary(state: DashboardUiState) {
    val event = state.safetyEvent
    val active = event.active && !event.acknowledged
    val color = when {
        active || event.suspectedAccident -> DangerRed
        event.severity > 0 -> WarningAmber
        else -> ParkGreen
    }
    val title = when {
        event.sosSent -> "SOS 已发送"
        event.sosPending -> "SOS 倒计时"
        event.sosCancelled -> "SOS 已取消"
        active && event.type.isNotBlank() -> translateSafetyType(event.type)
        active -> "安全事件"
        else -> "无安全事件"
    }
    val uploadRetryRemainingSec =
        (event.sosUploadNextRetryTs - state.timestamp).coerceAtLeast(0L)
    val detail = when {
        event.sosPending -> "将在 ${event.sosRemainingSec} 秒后自动发送 SOS"
        event.sosSent && event.sosUploadDone -> "事故 SOS 已上传"
        event.sosSent && event.sosUploadFailed && uploadRetryRemainingSec > 0 ->
            "事故 SOS 上传失败，将在 ${uploadRetryRemainingSec} 秒后重试"
        event.sosSent && event.sosUploadFailed -> "事故 SOS 上传失败：${event.sosUploadStatus.ifBlank { "检查网络" }}"
        event.sosSent && event.sosUploadPending -> "事故 SOS 已记录，等待上传"
        event.sosSent -> "事故 SOS 已记录"
        event.sosCancelled -> "用户已取消本次 SOS"
        active -> safetyEventChineseMessage(event.type)
        event.snapshotSaved -> "已保存快照"
        else -> "车辆状态正常"
    }

    Box(
        modifier = Modifier
            .fillMaxWidth()
            .background(Card, RoundedCornerShape(12.dp))
            .padding(16.dp)
    ) {
        Column {
            Text(
                text = title,
                color = color,
                fontWeight = FontWeight.SemiBold,
                fontSize = 16.sp
            )
            Spacer(Modifier.height(6.dp))
            Text(text = detail, color = TextSecondary, fontSize = 13.sp)
            if (event.snapshotPath.isNotBlank()) {
                Spacer(Modifier.height(4.dp))
                Text(text = event.snapshotPath, color = TextSecondary, fontSize = 12.sp)
            }
        }
    }
}

@Composable
private fun SafetyEventHistory(state: DashboardUiState) {
    if (state.safetyEvents.isEmpty()) return

    Box(
        modifier = Modifier
            .fillMaxWidth()
            .background(Card, RoundedCornerShape(12.dp))
            .padding(16.dp)
    ) {
        Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Text(
                text = "最近安全事件",
                color = TextSecondary,
                fontWeight = FontWeight.SemiBold,
                fontSize = 14.sp
            )
            state.safetyEvents.take(5).forEach { event ->
                SafetyEventHistoryRow(event)
            }
        }
    }
}

@Composable
private fun SafetyEventHistoryRow(event: SafetyEventHistoryItem) {
    val color = when {
        event.severity >= 4 -> DangerRed
        event.severity > 0 -> WarningAmber
        else -> ParkGreen
    }
    val status = when {
        event.sosUploadDone -> "已上传"
        event.sosUploadFailed -> "上传失败"
        event.sosSent -> "SOS 已发送"
        event.sosCancelled -> "已取消"
        else -> "已记录"
    }
    val location = if (event.gpsValid) {
        "${NumberFormatter.latLng(event.latitude)}, ${NumberFormatter.latLng(event.longitude)}"
    } else {
        "无 GPS"
    }

    Column(verticalArrangement = Arrangement.spacedBy(3.dp)) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            Text(
                text = translateSafetyType(event.type).ifBlank { "安全事件" },
                color = color,
                fontWeight = FontWeight.SemiBold,
                fontSize = 14.sp
            )
            Text(
                text = "${formatEventTime(event.timestamp)} · $status",
                color = TextSecondary,
                fontSize = 12.sp
            )
        }
        Text(
            text = safetyEventChineseMessage(event.type),
            color = TextSecondary,
            fontSize = 12.sp
        )
        Text(
            text = if (event.snapshotSaved) "$location · 快照已保存" else location,
            color = TextSecondary,
            fontSize = 12.sp
        )
    }
}

private fun formatEventTime(timestamp: Long): String {
    if (timestamp <= 0L) return "--:--"
    return SimpleDateFormat("HH:mm:ss", Locale.getDefault()).format(Date(timestamp * 1000L))
}

private fun formatMusicTime(ms: Int): String {
    val totalSeconds = (ms / 1000).coerceAtLeast(0)
    return String.format(Locale.US, "%02d:%02d", totalSeconds / 60, totalSeconds % 60)
}

private fun musicRepeatLabel(repeatMode: Int, repeat: String): String {
    return when {
        repeatMode == 0 || repeat.equals("SEQUENCE", ignoreCase = true) -> "顺序"
        repeatMode == 1 || repeat.equals("REPEAT_ONE", ignoreCase = true) -> "单曲"
        repeatMode == 2 || repeat.equals("REPEAT_ALL", ignoreCase = true) -> "列表"
        else -> "列表"
    }
}
