package com.srtp.vehiclemonitor.service

import com.srtp.vehiclemonitor.data.model.GpsData
import com.srtp.vehiclemonitor.data.model.ImuData
import com.srtp.vehiclemonitor.data.model.IrTempData
import com.srtp.vehiclemonitor.data.model.LowerUartData
import com.srtp.vehiclemonitor.data.model.MusicData
import com.srtp.vehiclemonitor.data.model.MusicTrackData
import com.srtp.vehiclemonitor.data.model.NavRouteData
import com.srtp.vehiclemonitor.data.model.RuntimeData
import com.srtp.vehiclemonitor.data.model.TripData
import com.srtp.vehiclemonitor.data.model.AdasData
import com.srtp.vehiclemonitor.data.model.SafetyEventData
import com.srtp.vehiclemonitor.data.model.SafetyEventHistoryItem
import com.srtp.vehiclemonitor.data.model.VehicleState
import org.json.JSONObject

object MessageParser {

    data class ParseResult(
        val state: VehicleState? = null,
        val frameData: ByteArray? = null
    )

    fun parseJson(json: String): VehicleState? {
        return try {
            val obj = JSONObject(json)
            val gpsObj = obj.optJSONObject("gps") ?: obj
            val imuObj = obj.optJSONObject("imu")
            val runtimeObj = obj.optJSONObject("runtime")
            val tripObj = obj.optJSONObject("trip")
            val navObj = obj.optJSONObject("nav")
            val lowerUartObj = obj.optJSONObject("lower_uart")
            val irTempObj = obj.optJSONObject("ir_temp")
            val musicObj = obj.optJSONObject("music")
            val adasObj = obj.optJSONObject("adas")
            val safetyObj = obj.optJSONObject("safety_event")

            VehicleState(
                mode = obj.optString("mode", "PARK"),
                page = obj.optString("page", ""),
                timestamp = obj.optLong("ts", obj.optLong("updated_at", System.currentTimeMillis() / 1000)),
                isConnected = true,
                rssi = obj.optJSONObject("connection")?.optInt("rssi", 0) ?: 0,
                isNetworkLocation = obj.optJSONObject("connection")?.optBoolean("netloc", false) ?: false,
                availableModes = obj.optJSONArray("mode_labels")?.let { arr ->
                    (0 until arr.length()).map { arr.optString(it) }
                } ?: listOf("PARK", "DRIVE", "REVERSE"),
                gps = GpsData(
                    latitude = gpsObj.optDoubleAny(0.0, "lat", "latitude"),
                    longitude = gpsObj.optDoubleAny(0.0, "lon", "lng", "longitude"),
                    speed = gpsObj.optDoubleAny(0.0, "speed", "speed_kmh").toFloat(),
                    altitude = gpsObj.optDoubleAny(0.0, "alt", "altitude", "altitude_m").toFloat(),
                    satellites = gpsObj.optIntAny(0, "satellites", "sat"),
                    fixQuality = gpsObj.optIntAny(0, "fix_quality", "quality"),
                    valid = gpsObj.optBoolean("valid", gpsObj.optIntAny(0, "fix_quality", "quality") > 0)
                ),
                imu = ImuData(
                    roll = imuObj?.optDouble("roll", 0.0)?.toFloat() ?: 0f,
                    pitch = imuObj?.optDouble("pitch", 0.0)?.toFloat() ?: 0f,
                    yaw = imuObj?.optDouble("yaw", 0.0)?.toFloat() ?: 0f,
                    accelX = imuObj?.optDouble("accel_x", 0.0)?.toFloat() ?: 0f,
                    accelY = imuObj?.optDouble("accel_y", 0.0)?.toFloat() ?: 0f,
                    accelZ = imuObj?.optDouble("accel_z", 1.0)?.toFloat() ?: 1f,
                    gyroX = imuObj?.optDouble("gyro_x", 0.0)?.toFloat() ?: 0f,
                    gyroY = imuObj?.optDouble("gyro_y", 0.0)?.toFloat() ?: 0f,
                    gyroZ = imuObj?.optDouble("gyro_z", 0.0)?.toFloat() ?: 0f,
                    temperature = imuObj?.optDoubleAny(0.0, "temp", "temperature")?.toFloat() ?: 0f,
                    valid = imuObj?.optBoolean("valid", false) ?: false
                ),
                runtime = RuntimeData(
                    uiFps = runtimeObj?.optInt("ui_fps", 0) ?: 0,
                    yoloFps = runtimeObj?.optInt("yolo_fps", 0) ?: 0,
                    jpegFps = runtimeObj?.optInt("jpeg_fps", 0) ?: 0,
                    yoloTotal = runtimeObj?.optInt("yolo_total", 0) ?: 0,
                    jpegTotal = runtimeObj?.optInt("jpeg_total", 0) ?: 0,
                    cameraOn = runtimeObj?.optBoolean("camera_on", false) ?: false,
                    yoloOn = runtimeObj?.optBoolean("yolo_on", false) ?: false,
                    jpegOn = runtimeObj?.optBoolean("jpeg_on", false) ?: false,
                    videoClients = runtimeObj?.optBoolean("video_clients", false) ?: false,
                    idleSleepUs = runtimeObj?.optInt("idle_sleep_us", 0) ?: 0,
                    yoloInterval = runtimeObj?.optInt("yolo_interval", 0) ?: 0,
                    jpegInterval = runtimeObj?.optInt("jpeg_interval", 0) ?: 0,
                    autoPower = runtimeObj?.optBoolean("auto_power", true) ?: true,
                    autoPowerActive = runtimeObj?.optBoolean("auto_power_active", false) ?: false,
                    policyReason = runtimeObj?.optString("policy_reason", "NORMAL") ?: "NORMAL",
                    powerProfile = runtimeObj?.optString("power_profile", "BALANCED") ?: "BALANCED",
                    powerProfileLevel = runtimeObj?.optInt("power_profile_level", 1) ?: 1
                ),
                trip = TripData(
                    enabled = tripObj?.optBoolean("enabled", true) ?: true,
                    active = tripObj?.optBoolean("active", false) ?: false,
                    points = tripObj?.optInt("points", 0) ?: 0,
                    distanceM = tripObj?.optDoubleAny(0.0, "distance_m", "distance")?.toFloat() ?: 0f,
                    maxSpeed = tripObj?.optDoubleAny(0.0, "max_speed", "max_speed_kmh")?.toFloat() ?: 0f,
                    startTs = tripObj?.optLong("start_ts", 0L) ?: 0L,
                    lastTs = tripObj?.optLong("last_ts", 0L) ?: 0L,
                    startLat = tripObj?.optDouble("start_lat", 0.0) ?: 0.0,
                    startLon = tripObj?.optDouble("start_lon", 0.0) ?: 0.0,
                    lastLat = tripObj?.optDouble("last_lat", 0.0) ?: 0.0,
                    lastLon = tripObj?.optDouble("last_lon", 0.0) ?: 0.0
                ),
                nav = NavRouteData(
                    routeValid = navObj?.optBoolean("route_valid", false) ?: false,
                    destinationSet = navObj?.optBoolean("destination_set", false) ?: false,
                    destName = navObj?.optString("dest_name", "") ?: "",
                    destAddress = navObj?.optString("dest_address", "") ?: "",
                    destPoiId = navObj?.optString("dest_poi_id", "") ?: "",
                    destLat = navObj?.optDouble("dest_lat", 0.0) ?: 0.0,
                    destLon = navObj?.optDouble("dest_lon", 0.0) ?: 0.0,
                    distanceM = navObj?.optDoubleAny(0.0, "distance_m", "distance")?.toFloat() ?: 0f,
                    durationS = navObj?.optDoubleAny(0.0, "duration_s", "duration")?.toFloat() ?: 0f,
                    status = navObj?.optString("status", "") ?: "",
                    polyline = navObj?.optString("polyline", "") ?: ""
                ),
                lowerUart = LowerUartData(
                    distanceM = lowerUartObj?.optDoubleAny(0.0, "distance_m", "distance")?.toFloat() ?: 0f,
                    temperatureC = lowerUartObj?.optDoubleAny(0.0, "temp_c", "temperature_c", "temperature")?.toFloat() ?: 0f,
                    humidityPct = lowerUartObj?.optDoubleAny(0.0, "humidity_pct", "humidity")?.toFloat() ?: 0f,
                    distanceValid = lowerUartObj?.optBoolean("distance_valid", false) ?: false,
                    temperatureValid = lowerUartObj?.optBooleanAny(false, "temp_valid", "temperature_valid") ?: false,
                    humidityValid = lowerUartObj?.optBoolean("humidity_valid", false) ?: false,
                    fresh = lowerUartObj?.optBoolean("fresh", false) ?: false,
                    ageSec = lowerUartObj?.optInt("age_sec", -1) ?: -1,
                    lines = lowerUartObj?.optInt("lines", 0) ?: 0,
                    device = lowerUartObj?.optString("dev", "") ?: ""
                ),
                irTemp = IrTempData(
                    objectC = irTempObj?.optDoubleAny(0.0, "object_c", "object", "target_c")?.toFloat() ?: 0f,
                    ambientC = irTempObj?.optDoubleAny(0.0, "ambient_c", "ambient")?.toFloat() ?: 0f,
                    valid = irTempObj?.optBoolean("valid", false) ?: false,
                    alarm = irTempObj?.optBoolean("alarm", false) ?: false,
                    thresholdC = irTempObj?.optDoubleAny(55.0, "threshold_c", "alarm_c")?.toFloat() ?: 55f,
                    timestamp = irTempObj?.optLong("ts", 0L) ?: 0L
                ),
                music = MusicData(
                    playing = musicObj?.optBoolean("playing", false) ?: false,
                    trackIndex = musicObj?.optInt("track_index", 0) ?: 0,
                    trackCount = musicObj?.optInt("track_count", 0) ?: 0,
                    title = musicObj?.optString("title", "") ?: "",
                    volume = musicObj?.optInt("volume", 0) ?: 0,
                    playedMs = musicObj?.optInt("played_ms", 0) ?: 0,
                    durationMs = musicObj?.optInt("duration_ms", 0) ?: 0,
                    repeatMode = musicObj?.optInt("repeat_mode", 2) ?: 2,
                    repeat = musicObj?.optString("repeat", "REPEAT_ALL") ?: "REPEAT_ALL",
                    playlist = musicObj?.optBoolean("playlist", false) ?: false,
                    status = musicObj?.optString("status", "") ?: "",
                    tracks = parseMusicTracks(musicObj)
                ),
                adas = AdasData(
                    risk = adasObj?.optString("risk", "SAFE") ?: "SAFE",
                    riskLevel = adasObj?.optInt("risk_level", 0) ?: 0,
                    reverse = adasObj?.optBoolean("reverse", false) ?: false,
                    targets = adasObj?.optIntAny(0, "targets", "target_count") ?: 0,
                    hasTarget = adasObj?.optBoolean("has_target", false) ?: false,
                    target = adasObj?.optString("target", "") ?: "",
                    distanceM = adasObj?.optDoubleAny(0.0, "distance_m", "nearest_distance_m")?.toFloat() ?: 0f,
                    ttcS = adasObj?.optDoubleAny(0.0, "ttc_s", "ttc")?.toFloat() ?: 0f,
                    timestamp = adasObj?.optLong("ts", 0L) ?: 0L
                ),
                safetyEvent = SafetyEventData(
                    active = safetyObj?.optBoolean("active", false) ?: false,
                    acknowledged = safetyObj?.optBoolean("acknowledged", false) ?: false,
                    suspectedAccident = safetyObj?.optBoolean("suspected_accident", false) ?: false,
                    type = safetyObj?.optString("type", "") ?: "",
                    message = safetyObj?.optString("message", "") ?: "",
                    severity = safetyObj?.optInt("severity", 0) ?: 0,
                    timestamp = safetyObj?.optLong("ts", 0L) ?: 0L,
                    gpsValid = safetyObj?.optBoolean("gps_valid", false) ?: false,
                    latitude = safetyObj?.optDouble("lat", 0.0) ?: 0.0,
                    longitude = safetyObj?.optDouble("lon", 0.0) ?: 0.0,
                    snapshotSaved = safetyObj?.optBoolean("snapshot_saved", false) ?: false,
                    snapshotPath = safetyObj?.optString("snapshot", "") ?: "",
                    sosPending = safetyObj?.optBoolean("sos_pending", false) ?: false,
                    sosSent = safetyObj?.optBoolean("sos_sent", false) ?: false,
                    sosCancelled = safetyObj?.optBoolean("sos_cancelled", false) ?: false,
                    sosRemainingSec = safetyObj?.optInt("sos_remaining_sec", 0) ?: 0,
                    sosDeadlineTs = safetyObj?.optLong("sos_deadline_ts", 0L) ?: 0L,
                    sosSentTs = safetyObj?.optLong("sos_sent_ts", 0L) ?: 0L,
                    sosUploadPending = safetyObj?.optBoolean("sos_upload_pending", false) ?: false,
                    sosUploadDone = safetyObj?.optBoolean("sos_upload_done", false) ?: false,
                    sosUploadFailed = safetyObj?.optBoolean("sos_upload_failed", false) ?: false,
                    sosUploadAttempts = safetyObj?.optInt("sos_upload_attempts", 0) ?: 0,
                    sosUploadStatus = safetyObj?.optString("sos_upload_status", "") ?: "",
                    sosUploadTs = safetyObj?.optLong("sos_upload_ts", 0L) ?: 0L,
                    sosUploadNextRetryTs = safetyObj?.optLong("sos_upload_next_retry_ts", 0L) ?: 0L
                ),
                safetyEvents = parseSafetyHistory(obj)
            )
        } catch (e: Exception) {
            null
        }
    }

    /** Parse camera JPEG frame from binary data: [4-byte length][JPEG bytes] */
    fun extractJpegFrame(data: ByteArray): ByteArray? {
        if (data.size < 4) return null
        val length = ((data[0].toInt() and 0xFF) shl 24) or
                ((data[1].toInt() and 0xFF) shl 16) or
                ((data[2].toInt() and 0xFF) shl 8) or
                (data[3].toInt() and 0xFF)
        if (length <= 0 || data.size < 4 + length) return null
        return data.copyOfRange(4, 4 + length)
    }
}

private fun parseMusicTracks(obj: JSONObject?): List<MusicTrackData> {
    val arr = obj?.optJSONArray("tracks") ?: return emptyList()
    return (0 until arr.length()).mapNotNull { index ->
        val item = arr.optJSONObject(index) ?: return@mapNotNull null
        MusicTrackData(
            index = item.optInt("index", index),
            title = item.optString("title", ""),
            cached = item.optBoolean("cached", false)
        )
    }
}

private fun parseSafetyHistory(obj: JSONObject): List<SafetyEventHistoryItem> {
    val arr = obj.optJSONArray("safety_events") ?: return emptyList()
    return (0 until arr.length()).mapNotNull { index ->
        val item = arr.optJSONObject(index) ?: return@mapNotNull null
        SafetyEventHistoryItem(
            type = item.optString("type", ""),
            message = item.optString("message", ""),
            severity = item.optInt("severity", 0),
            timestamp = item.optLong("ts", 0L),
            gpsValid = item.optBoolean("gps_valid", false),
            latitude = item.optDouble("lat", 0.0),
            longitude = item.optDouble("lon", 0.0),
            snapshotSaved = item.optBoolean("snapshot_saved", false),
            snapshotPath = item.optString("snapshot", ""),
            sosSent = item.optBoolean("sos_sent", false),
            sosCancelled = item.optBoolean("sos_cancelled", false),
            sosUploadDone = item.optBoolean("sos_upload_done", false),
            sosUploadFailed = item.optBoolean("sos_upload_failed", false),
            sosUploadStatus = item.optString("sos_upload_status", "")
        )
    }
}

private fun JSONObject.optDoubleAny(defaultValue: Double, vararg keys: String): Double {
    for (key in keys) {
        if (!isNull(key)) return optDouble(key, defaultValue)
    }
    return defaultValue
}

private fun JSONObject.optIntAny(defaultValue: Int, vararg keys: String): Int {
    for (key in keys) {
        if (!isNull(key)) return optInt(key, defaultValue)
    }
    return defaultValue
}

private fun JSONObject.optBooleanAny(defaultValue: Boolean, vararg keys: String): Boolean {
    for (key in keys) {
        if (!isNull(key)) return optBoolean(key, defaultValue)
    }
    return defaultValue
}
