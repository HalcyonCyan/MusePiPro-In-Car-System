package com.srtp.vehiclemonitor.ui.camera

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Fill
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.srtp.vehiclemonitor.ui.theme.Background
import com.srtp.vehiclemonitor.ui.theme.TextSecondary
import com.srtp.vehiclemonitor.util.NumberFormatter
import kotlin.math.roundToInt

@Composable
fun CameraScreen(
    viewModel: CameraViewModel
) {
    val state by viewModel.uiState.collectAsStateWithLifecycle()

    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(Background)
    ) {
        val bitmap = state.bitmap
        if (bitmap != null) {
            Canvas(modifier = Modifier.fillMaxSize()) {
                val canvasWidth = size.width
                val canvasHeight = size.height

                val scale = minOf(canvasWidth / bitmap.width, canvasHeight / bitmap.height)
                val imgW = bitmap.width * scale
                val imgH = bitmap.height * scale
                val offsetX = (canvasWidth - imgW) / 2f
                val offsetY = (canvasHeight - imgH) / 2f

                drawImage(
                    image = bitmap.asImageBitmap(),
                    dstOffset = IntOffset(offsetX.roundToInt(), offsetY.roundToInt()),
                    dstSize = IntSize(imgW.roundToInt(), imgH.roundToInt())
                )

                if (state.mode == "REVERSE") {
                    drawReverseGuide(offsetX, offsetY, imgW, imgH)
                }
            }

            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(start = 16.dp, top = 40.dp)
            ) {
                Text(
                    text = String.format("FPS: %.1f", state.fps),
                    color = Color.White,
                    fontSize = 14.sp
                )
            }
        } else {
            Box(
                modifier = Modifier.fillMaxSize(),
                contentAlignment = Alignment.Center
            ) {
                Text(
                    text = "未收到摄像头信号",
                    color = TextSecondary,
                    fontSize = 16.sp
                )
            }
        }

        Box(
            modifier = Modifier
                .fillMaxWidth()
                .background(Color.Black.copy(alpha = 0.5f))
                .padding(horizontal = 16.dp, vertical = 8.dp)
                .align(Alignment.TopCenter)
        ) {
            Text(
                text = when (state.mode) {
                    "REVERSE" -> "倒车影像"
                    "DRIVE" -> "行车记录"
                    "LOCK" -> "锁车监控"
                    else -> "摄像头预览"
                },
                color = Color.White,
                fontSize = 14.sp
            )
        }

        val adasColor = when {
            state.adas.riskLevel >= 2 -> Color(0xFFEF4444)
            state.adas.riskLevel == 1 -> Color(0xFFF59E0B)
            else -> Color(0xFF22C55E)
        }
        val adasText = when {
            state.adas.hasTarget && state.adas.ttcS > 0f ->
                "${if (state.adas.reverse) "REVERSE" else "ADAS"} ${state.adas.risk} ${NumberFormatter.distance(state.adas.distanceM)} TTC ${String.format("%.1f", state.adas.ttcS)}s"
            state.adas.hasTarget ->
                "${if (state.adas.reverse) "REVERSE" else "ADAS"} ${state.adas.risk} ${state.adas.target} ${NumberFormatter.distance(state.adas.distanceM)}"
            else ->
                "${if (state.adas.reverse) "REVERSE" else "ADAS"} SAFE"
        }
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 16.dp, vertical = 20.dp)
                .background(Color.Black.copy(alpha = 0.55f))
                .padding(horizontal = 12.dp, vertical = 8.dp)
                .align(Alignment.BottomCenter)
        ) {
            Text(
                text = adasText,
                color = adasColor,
                fontSize = 14.sp
            )
        }
    }
}

private fun androidx.compose.ui.graphics.drawscope.DrawScope.drawReverseGuide(
    offsetX: Float,
    offsetY: Float,
    imgW: Float,
    imgH: Float
) {
    val guideColor = Color(0xFF22C55E).copy(alpha = 0.3f)
    val guideStroke = Stroke(width = 2f)

    drawLine(
        color = guideColor,
        start = Offset(offsetX + imgW / 2, offsetY),
        end = Offset(offsetX + imgW / 2, offsetY + imgH),
        strokeWidth = 2f
    )

    val h1 = offsetY + imgH * 0.6f
    val h2 = offsetY + imgH * 0.75f
    val h3 = offsetY + imgH * 0.85f
    listOf(h1, h2, h3).forEach { y ->
        drawLine(
            color = guideColor,
            start = Offset(offsetX + imgW * 0.2f, y),
            end = Offset(offsetX + imgW * 0.8f, y),
            strokeWidth = 2f
        )
    }

    val path = Path().apply {
        moveTo(offsetX + imgW * 0.3f, h1)
        lineTo(offsetX + imgW * 0.7f, h1)
        lineTo(offsetX + imgW * 0.9f, offsetY + imgH)
        lineTo(offsetX + imgW * 0.1f, offsetY + imgH)
        close()
    }
    drawPath(path, guideColor.copy(alpha = 0.1f), style = Fill)
    drawPath(path, guideColor, style = guideStroke)
}
