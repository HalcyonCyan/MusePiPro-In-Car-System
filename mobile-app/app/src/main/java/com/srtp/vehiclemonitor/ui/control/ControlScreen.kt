package com.srtp.vehiclemonitor.ui.control

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.srtp.vehiclemonitor.ui.components.ConnectionBadge
import com.srtp.vehiclemonitor.ui.components.SensorGauge
import com.srtp.vehiclemonitor.ui.components.StatusCard
import com.srtp.vehiclemonitor.ui.components.modeColor
import com.srtp.vehiclemonitor.ui.components.modeLabel
import com.srtp.vehiclemonitor.ui.theme.AccentCyan
import com.srtp.vehiclemonitor.ui.theme.Background
import com.srtp.vehiclemonitor.ui.theme.Border
import com.srtp.vehiclemonitor.ui.theme.Card
import com.srtp.vehiclemonitor.ui.theme.DangerRed
import com.srtp.vehiclemonitor.ui.theme.ParkGreen
import com.srtp.vehiclemonitor.ui.theme.Surface
import com.srtp.vehiclemonitor.ui.theme.TextPrimary
import com.srtp.vehiclemonitor.ui.theme.TextSecondary
import com.srtp.vehiclemonitor.ui.theme.WarningAmber
import com.srtp.vehiclemonitor.util.NumberFormatter

@Composable
fun ControlScreen(
    viewModel: ControlViewModel
) {
    val state by viewModel.uiState.collectAsStateWithLifecycle()
    var showSettings by remember { mutableStateOf(false) }
    val scrollState = rememberScrollState()

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(Background)
            .verticalScroll(scrollState)
            .padding(16.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text("模式控制", fontWeight = FontWeight.SemiBold, fontSize = 18.sp, color = TextPrimary)
            ConnectionBadge(isConnected = state.isConnected)
        }

        Spacer(Modifier.height(16.dp))

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            state.availableModes.forEach { mode ->
                ModeButton(
                    mode = mode,
                    isActive = state.mode == mode,
                    enabled = !state.isSwitching,
                    modifier = Modifier.weight(1f),
                    onClick = { viewModel.setMode(mode) }
                )
            }
        }

        Spacer(Modifier.height(16.dp))

        PowerProfilePanel(state = state, viewModel = viewModel)

        Spacer(Modifier.height(16.dp))

        MusicControlPanel(state = state, viewModel = viewModel)

        Spacer(Modifier.height(16.dp))

        IrTempCards(state)

        Spacer(Modifier.height(8.dp))

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            StatusCard(
                label = "IMU",
                value = if (state.imu.valid) "在线" else "等待",
                modifier = Modifier.weight(1f),
                valueColor = if (state.imu.valid) ParkGreen else WarningAmber
            )
            StatusCard(
                label = "IMU 温度",
                value = NumberFormatter.temperature(state.imu.temperature),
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
                value = NumberFormatter.angle(state.imu.roll),
                modifier = Modifier.weight(1f),
                monoValue = true
            )
            StatusCard(
                label = "俯仰 Pitch",
                value = NumberFormatter.angle(state.imu.pitch),
                modifier = Modifier.weight(1f),
                monoValue = true
            )
            StatusCard(
                label = "偏航 Yaw",
                value = NumberFormatter.angle(state.imu.yaw),
                modifier = Modifier.weight(1f),
                monoValue = true
            )
        }

        Spacer(Modifier.height(8.dp))

        SensorGauge(
            label = "加速度 (g)",
            valueX = "X: ${NumberFormatter.accel(state.imu.accelX)}",
            valueY = "Y: ${NumberFormatter.accel(state.imu.accelY)}",
            valueZ = "Z: ${NumberFormatter.accel(state.imu.accelZ)}"
        )

        Spacer(Modifier.height(8.dp))

        SensorGauge(
            label = "角速度 (deg/s)",
            valueX = "X: ${NumberFormatter.gyro(state.imu.gyroX)}",
            valueY = "Y: ${NumberFormatter.gyro(state.imu.gyroY)}",
            valueZ = "Z: ${NumberFormatter.gyro(state.imu.gyroZ)}"
        )

        Spacer(Modifier.height(16.dp))

        OutlinedButton(
            onClick = { showSettings = !showSettings },
            modifier = Modifier.fillMaxWidth(),
            colors = ButtonDefaults.outlinedButtonColors(contentColor = TextSecondary),
            shape = RoundedCornerShape(12.dp)
        ) {
            Text(if (showSettings) "收起连接设置" else "连接设置")
        }

        if (showSettings) {
            Spacer(Modifier.height(8.dp))
            ConnectionSettings(state = state, viewModel = viewModel)
        }
    }
}

@Composable
private fun PowerProfilePanel(
    state: ControlUiState,
    viewModel: ControlViewModel
) {
    val profiles = listOf("PERFORMANCE", "BALANCED", "ECO")
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(12.dp))
            .background(Card)
            .padding(12.dp)
    ) {
        Text(
            text = "功耗档位",
            color = TextSecondary,
            fontWeight = FontWeight.SemiBold,
            fontSize = 14.sp
        )
        Spacer(Modifier.height(8.dp))
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            profiles.forEach { profile ->
                val active = state.runtime.powerProfile == profile
                OutlinedButton(
                    onClick = { viewModel.setPowerProfile(profile) },
                    modifier = Modifier.weight(1f),
                    enabled = state.isConnected && !active,
                    colors = ButtonDefaults.outlinedButtonColors(
                        contentColor = if (active) ParkGreen else TextSecondary
                    ),
                    shape = RoundedCornerShape(12.dp)
                ) {
                    Text(
                        when (profile) {
                            "PERFORMANCE" -> "性能"
                            "ECO" -> "省电"
                            else -> "均衡"
                        }
                    )
                }
            }
        }
        Spacer(Modifier.height(6.dp))
        Text(
            text = "YOLO ${state.runtime.yoloInterval} · JPEG ${state.runtime.jpegInterval} · auto ${state.runtime.policyReason}",
            color = TextSecondary,
            fontSize = 12.sp
        )
    }
}

@Composable
private fun MusicControlPanel(
    state: ControlUiState,
    viewModel: ControlViewModel
) {
    val music = state.music
    val source = if (music.playlist) "播放列表" else "本地目录"
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(12.dp))
            .background(Card)
            .padding(12.dp)
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    text = if (music.playing) "音乐播放中" else "音乐暂停",
                    color = if (music.playing) ParkGreen else TextSecondary,
                    fontWeight = FontWeight.SemiBold,
                    fontSize = 15.sp
                )
                Text(
                    text = "$source · ${music.title.ifBlank { "无音乐" }}",
                    color = TextSecondary,
                    fontSize = 12.sp
                )
            }
            Text(
                text = "${music.volume}%",
                color = TextSecondary,
                fontSize = 12.sp
            )
        }
        Spacer(Modifier.height(10.dp))
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            OutlinedButton(
                onClick = { viewModel.previousTrack() },
                modifier = Modifier
                    .weight(1f)
                    .height(48.dp),
                enabled = state.isConnected && music.trackCount > 0,
                colors = ButtonDefaults.outlinedButtonColors(contentColor = TextSecondary),
                shape = RoundedCornerShape(12.dp)
            ) {
                MusicButtonText("上一首")
            }
            Button(
                onClick = { viewModel.toggleMusic() },
                modifier = Modifier
                    .weight(1f)
                    .height(48.dp),
                enabled = state.isConnected && music.trackCount > 0,
                shape = RoundedCornerShape(12.dp),
                colors = ButtonDefaults.buttonColors(containerColor = AccentCyan)
            ) {
                MusicButtonText(if (music.playing) "暂停" else "播放")
            }
            OutlinedButton(
                onClick = { viewModel.nextTrack() },
                modifier = Modifier
                    .weight(1f)
                    .height(48.dp),
                enabled = state.isConnected && music.trackCount > 0,
                colors = ButtonDefaults.outlinedButtonColors(contentColor = TextSecondary),
                shape = RoundedCornerShape(12.dp)
            ) {
                MusicButtonText("下一首")
            }
        }
        Spacer(Modifier.height(8.dp))
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            OutlinedButton(
                onClick = { viewModel.volumeDown() },
                modifier = Modifier
                    .weight(1f)
                    .height(48.dp),
                enabled = state.isConnected,
                colors = ButtonDefaults.outlinedButtonColors(contentColor = TextSecondary),
                shape = RoundedCornerShape(12.dp)
            ) {
                MusicButtonText("音量 -")
            }
            OutlinedButton(
                onClick = { viewModel.cycleRepeatMode() },
                modifier = Modifier
                    .weight(1f)
                    .height(48.dp),
                enabled = state.isConnected,
                colors = ButtonDefaults.outlinedButtonColors(contentColor = TextSecondary),
                shape = RoundedCornerShape(12.dp)
            ) {
                MusicButtonText(musicRepeatLabel(music.repeatMode, music.repeat))
            }
            OutlinedButton(
                onClick = { viewModel.volumeUp() },
                modifier = Modifier
                    .weight(1f)
                    .height(48.dp),
                enabled = state.isConnected,
                colors = ButtonDefaults.outlinedButtonColors(contentColor = TextSecondary),
                shape = RoundedCornerShape(12.dp)
            ) {
                MusicButtonText("音量 +")
            }
        }
        if (music.tracks.isNotEmpty()) {
            Spacer(Modifier.height(10.dp))
            music.tracks.take(6).forEach { track ->
                val active = track.index == music.trackIndex
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(8.dp))
                        .clickable(
                            enabled = state.isConnected && !active,
                            onClick = { viewModel.selectMusicTrack(track.index) }
                        )
                        .padding(vertical = 7.dp, horizontal = 8.dp),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(
                        text = track.title.ifBlank { "Track ${track.index + 1}" },
                        color = if (active) ParkGreen else TextSecondary,
                        fontWeight = if (active) FontWeight.SemiBold else FontWeight.Normal,
                        fontSize = 12.sp,
                        modifier = Modifier.weight(1f)
                    )
                    Text(
                        text = if (track.cached) "PCM" else "SRC",
                        color = TextSecondary,
                        fontSize = 11.sp
                    )
                }
            }
        }
    }
}

@Composable
private fun MusicButtonText(text: String) {
    Text(
        text = text,
        fontSize = 12.sp,
        maxLines = 1,
        softWrap = false
    )
}

private fun musicRepeatLabel(repeatMode: Int, repeat: String): String {
    return when {
        repeatMode == 0 || repeat.equals("SEQUENCE", ignoreCase = true) -> "顺序"
        repeatMode == 1 || repeat.equals("REPEAT_ONE", ignoreCase = true) -> "单曲"
        repeatMode == 2 || repeat.equals("REPEAT_ALL", ignoreCase = true) -> "列表"
        else -> "列表"
    }
}

@Composable
private fun IrTempCards(state: ControlUiState) {
    val ir = state.irTemp
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.spacedBy(8.dp)
    ) {
        StatusCard(
            label = "红外模块",
            value = when {
                ir.alarm -> "告警"
                ir.valid -> "在线"
                else -> "等待"
            },
            modifier = Modifier.weight(1f),
            valueColor = when {
                ir.alarm -> DangerRed
                ir.valid -> ParkGreen
                else -> WarningAmber
            }
        )
        StatusCard(
            label = "目标温度",
            value = NumberFormatter.temperature(ir.objectC),
            modifier = Modifier.weight(1f),
            valueColor = if (ir.alarm) DangerRed else TextPrimary,
            monoValue = true
        )
        StatusCard(
            label = "环境温度",
            value = NumberFormatter.temperature(ir.ambientC),
            modifier = Modifier.weight(1f),
            monoValue = true
        )
    }
}

@Composable
private fun ModeButton(
    mode: String,
    isActive: Boolean,
    enabled: Boolean,
    modifier: Modifier = Modifier,
    onClick: () -> Unit
) {
    val color = modeColor(mode)
    Column(
        modifier = modifier
            .clip(RoundedCornerShape(12.dp))
            .background(if (isActive) color.copy(alpha = 0.2f) else Surface)
            .border(
                width = if (isActive) 2.dp else 1.dp,
                color = if (isActive) color else Border,
                shape = RoundedCornerShape(12.dp)
            )
            .clickable(enabled = enabled && !isActive, onClick = onClick)
            .padding(vertical = 14.dp),
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        Text(
            text = modeLabel(mode),
            color = if (isActive) color else TextSecondary,
            fontWeight = FontWeight.Bold,
            fontSize = 16.sp
        )
        if (isActive) {
            Spacer(Modifier.height(4.dp))
            Text(text = "当前", color = color, fontSize = 11.sp)
        }
    }
}

@Composable
private fun ConnectionSettings(
    state: ControlUiState,
    viewModel: ControlViewModel
) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(12.dp))
            .background(Card)
            .padding(12.dp)
    ) {
        OutlinedTextField(
            value = state.serverIp,
            onValueChange = { viewModel.updateServerIp(it) },
            label = { Text("开发板 IP") },
            modifier = Modifier.fillMaxWidth(),
            singleLine = true,
            colors = OutlinedTextFieldDefaults.colors(
                focusedBorderColor = AccentCyan,
                unfocusedBorderColor = Border,
                focusedLabelColor = AccentCyan,
                cursorColor = AccentCyan
            )
        )
        Spacer(Modifier.height(8.dp))
        OutlinedTextField(
            value = state.serverPort.toString(),
            onValueChange = { s -> s.toIntOrNull()?.let { p -> viewModel.updateServerPort(p) } },
            label = { Text("端口") },
            modifier = Modifier.fillMaxWidth(),
            singleLine = true,
            keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
            colors = OutlinedTextFieldDefaults.colors(
                focusedBorderColor = AccentCyan,
                unfocusedBorderColor = Border,
                focusedLabelColor = AccentCyan,
                cursorColor = AccentCyan
            )
        )
        Spacer(Modifier.height(8.dp))
        Button(
            onClick = { viewModel.connect() },
            modifier = Modifier.fillMaxWidth(),
            shape = RoundedCornerShape(12.dp),
            colors = ButtonDefaults.buttonColors(containerColor = AccentCyan)
        ) {
            Text("连接")
        }
    }
}
