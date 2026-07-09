package com.srtp.vehiclemonitor.ui.theme

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable

private val VehicleColorScheme = darkColorScheme(
    primary = DriveBlue,
    onPrimary = TextPrimary,
    secondary = AccentCyan,
    onSecondary = TextPrimary,
    background = Background,
    onBackground = TextPrimary,
    surface = Card,
    onSurface = TextPrimary,
    surfaceVariant = Surface,
    onSurfaceVariant = TextSecondary,
    outline = Border,
    error = DangerRed,
    onError = TextPrimary
)

@Composable
fun VehicleMonitorTheme(content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = VehicleColorScheme,
        typography = VehicleTypography,
        shapes = VehicleShapes,
        content = content
    )
}
