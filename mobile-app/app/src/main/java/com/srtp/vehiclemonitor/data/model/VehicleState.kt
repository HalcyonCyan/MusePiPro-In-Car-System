package com.srtp.vehiclemonitor.data.model

data class VehicleState(
    val mode: String = "PARK",
    val page: String = "",
    val gps: GpsData = GpsData(),
    val imu: ImuData = ImuData(),
    val runtime: RuntimeData = RuntimeData(),
    val trip: TripData = TripData(),
    val nav: NavRouteData = NavRouteData(),
    val lowerUart: LowerUartData = LowerUartData(),
    val irTemp: IrTempData = IrTempData(),
    val adas: AdasData = AdasData(),
    val music: MusicData = MusicData(),
    val safetyEvent: SafetyEventData = SafetyEventData(),
    val safetyEvents: List<SafetyEventHistoryItem> = emptyList(),
    val isConnected: Boolean = false,
    val isNetworkLocation: Boolean = false,
    val rssi: Int = 0,
    val availableModes: List<String> = listOf("PARK", "DRIVE", "REVERSE"),
    val timestamp: Long = 0L
)

data class NavRouteData(
    val routeValid: Boolean = false,
    val destinationSet: Boolean = false,
    val destName: String = "",
    val destAddress: String = "",
    val destPoiId: String = "",
    val destLat: Double = 0.0,
    val destLon: Double = 0.0,
    val distanceM: Float = 0f,
    val durationS: Float = 0f,
    val status: String = "",
    val polyline: String = ""
)

data class LowerUartData(
    val distanceM: Float = 0f,
    val temperatureC: Float = 0f,
    val humidityPct: Float = 0f,
    val distanceValid: Boolean = false,
    val temperatureValid: Boolean = false,
    val humidityValid: Boolean = false,
    val fresh: Boolean = false,
    val ageSec: Int = -1,
    val lines: Int = 0,
    val device: String = ""
)

data class RuntimeData(
    val uiFps: Int = 0,
    val yoloFps: Int = 0,
    val jpegFps: Int = 0,
    val yoloTotal: Int = 0,
    val jpegTotal: Int = 0,
    val cameraOn: Boolean = false,
    val yoloOn: Boolean = false,
    val jpegOn: Boolean = false,
    val videoClients: Boolean = false,
    val idleSleepUs: Int = 0,
    val yoloInterval: Int = 0,
    val jpegInterval: Int = 0,
    val autoPower: Boolean = true,
    val autoPowerActive: Boolean = false,
    val policyReason: String = "NORMAL",
    val powerProfile: String = "BALANCED",
    val powerProfileLevel: Int = 1
)

data class TripData(
    val enabled: Boolean = true,
    val active: Boolean = false,
    val points: Int = 0,
    val distanceM: Float = 0f,
    val maxSpeed: Float = 0f,
    val startTs: Long = 0L,
    val lastTs: Long = 0L,
    val startLat: Double = 0.0,
    val startLon: Double = 0.0,
    val lastLat: Double = 0.0,
    val lastLon: Double = 0.0
)

data class AdasData(
    val risk: String = "SAFE",
    val riskLevel: Int = 0,
    val reverse: Boolean = false,
    val targets: Int = 0,
    val hasTarget: Boolean = false,
    val target: String = "",
    val distanceM: Float = 0f,
    val ttcS: Float = 0f,
    val timestamp: Long = 0L
)

data class IrTempData(
    val objectC: Float = 0f,
    val ambientC: Float = 0f,
    val valid: Boolean = false,
    val alarm: Boolean = false,
    val thresholdC: Float = 55f,
    val timestamp: Long = 0L
)

data class MusicData(
    val playing: Boolean = false,
    val trackIndex: Int = 0,
    val trackCount: Int = 0,
    val title: String = "",
    val volume: Int = 0,
    val playedMs: Int = 0,
    val durationMs: Int = 0,
    val repeatMode: Int = 2,
    val repeat: String = "REPEAT_ALL",
    val playlist: Boolean = false,
    val status: String = "",
    val tracks: List<MusicTrackData> = emptyList()
)

data class MusicTrackData(
    val index: Int = 0,
    val title: String = "",
    val cached: Boolean = false
)

data class SafetyEventData(
    val active: Boolean = false,
    val acknowledged: Boolean = false,
    val suspectedAccident: Boolean = false,
    val type: String = "",
    val message: String = "",
    val severity: Int = 0,
    val timestamp: Long = 0L,
    val gpsValid: Boolean = false,
    val latitude: Double = 0.0,
    val longitude: Double = 0.0,
    val snapshotSaved: Boolean = false,
    val snapshotPath: String = "",
    val sosPending: Boolean = false,
    val sosSent: Boolean = false,
    val sosCancelled: Boolean = false,
    val sosRemainingSec: Int = 0,
    val sosDeadlineTs: Long = 0L,
    val sosSentTs: Long = 0L,
    val sosUploadPending: Boolean = false,
    val sosUploadDone: Boolean = false,
    val sosUploadFailed: Boolean = false,
    val sosUploadAttempts: Int = 0,
    val sosUploadStatus: String = "",
    val sosUploadTs: Long = 0L,
    val sosUploadNextRetryTs: Long = 0L
)

data class SafetyEventHistoryItem(
    val type: String = "",
    val message: String = "",
    val severity: Int = 0,
    val timestamp: Long = 0L,
    val gpsValid: Boolean = false,
    val latitude: Double = 0.0,
    val longitude: Double = 0.0,
    val snapshotSaved: Boolean = false,
    val snapshotPath: String = "",
    val sosSent: Boolean = false,
    val sosCancelled: Boolean = false,
    val sosUploadDone: Boolean = false,
    val sosUploadFailed: Boolean = false,
    val sosUploadStatus: String = ""
)
