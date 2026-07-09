package com.srtp.vehiclemonitor.data.model

data class GpsData(
    val latitude: Double = 0.0,
    val longitude: Double = 0.0,
    val speed: Float = 0f,
    val altitude: Float = 0f,
    val satellites: Int = 0,
    val fixQuality: Int = 0,
    val valid: Boolean = false
)
