package com.srtp.vehiclemonitor.ui.components

import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.srtp.vehiclemonitor.ui.theme.DriveBlue
import com.srtp.vehiclemonitor.ui.theme.LockGray
import com.srtp.vehiclemonitor.ui.theme.ParkGreen
import com.srtp.vehiclemonitor.ui.theme.ReverseRed

@Composable
fun ModeIndicator(
    mode: String,
    modifier: Modifier = Modifier
) {
    val modeColor by animateColorAsState(
        targetValue = modeColor(mode),
        animationSpec = tween(300),
        label = "modeColor"
    )

    Row(
        modifier = modifier
            .clip(RoundedCornerShape(12.dp))
            .background(modeColor.copy(alpha = 0.15f))
            .padding(horizontal = 16.dp, vertical = 12.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.Center
    ) {
        Box(
            modifier = Modifier
                .size(12.dp)
                .clip(CircleShape)
                .background(modeColor)
        )
        Spacer(Modifier.width(10.dp))
        Text(
            text = modeLabel(mode),
            color = modeColor,
            fontWeight = FontWeight.Bold,
            fontSize = 28.sp,
            letterSpacing = 0.sp
        )
    }
}

fun modeColor(mode: String): Color = when (mode) {
    "PARK" -> ParkGreen
    "DRIVE" -> DriveBlue
    "REVERSE" -> ReverseRed
    "LOCK" -> LockGray
    else -> LockGray
}

fun modeLabel(mode: String): String = when (mode) {
    "PARK" -> "驻车"
    "DRIVE" -> "行车"
    "REVERSE" -> "倒车"
    "LOCK" -> "锁车"
    else -> mode
}
