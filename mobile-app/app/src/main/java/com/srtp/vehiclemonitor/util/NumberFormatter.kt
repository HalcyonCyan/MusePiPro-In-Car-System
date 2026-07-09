package com.srtp.vehiclemonitor.util

import java.util.Locale

object NumberFormatter {
    fun latLng(value: Double): String = String.format(Locale.US, "%.6f", value)
    fun speed(value: Float): String = String.format(Locale.US, "%.1f", value)
    fun altitude(value: Float): String = String.format(Locale.US, "%.0f", value)
    fun distance(value: Float): String = String.format(Locale.US, "%.1f m", value)
    fun angle(value: Float): String = String.format(Locale.US, "%+.1f deg", value)
    fun accel(value: Float): String = String.format(Locale.US, "%.2f", value)
    fun gyro(value: Float): String = String.format(Locale.US, "%.1f", value)
    fun temperature(value: Float): String = String.format(Locale.US, "%.1f C", value)
    fun humidity(value: Float): String = String.format(Locale.US, "%.0f %%", value)
    fun duration(seconds: Float): String {
        val total = seconds.toInt().coerceAtLeast(0)
        val minutes = total / 60
        val hours = minutes / 60
        return if (hours > 0) {
            String.format(Locale.US, "%d h %02d min", hours, minutes % 60)
        } else {
            String.format(Locale.US, "%d min", minutes)
        }
    }
}
