package com.srtp.vehiclemonitor.ui.dashboard

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.srtp.vehiclemonitor.data.VehicleRepository
import com.srtp.vehiclemonitor.data.model.AdasData
import com.srtp.vehiclemonitor.data.model.IrTempData
import com.srtp.vehiclemonitor.data.model.LowerUartData
import com.srtp.vehiclemonitor.data.model.MusicData
import com.srtp.vehiclemonitor.data.model.NavRouteData
import com.srtp.vehiclemonitor.data.model.RuntimeData
import com.srtp.vehiclemonitor.data.model.SafetyEventData
import com.srtp.vehiclemonitor.data.model.SafetyEventHistoryItem
import com.srtp.vehiclemonitor.data.model.TripData
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch

data class DashboardUiState(
    val mode: String = "PARK",
    val page: String = "",
    val latitude: Double = 0.0,
    val longitude: Double = 0.0,
    val speed: Float = 0f,
    val altitude: Float = 0f,
    val satellites: Int = 0,
    val fixQuality: Int = 0,
    val gpsValid: Boolean = false,
    val imuValid: Boolean = false,
    val imuTemperature: Float = 0f,
    val runtime: RuntimeData = RuntimeData(),
    val trip: TripData = TripData(),
    val nav: NavRouteData = NavRouteData(),
    val lowerUart: LowerUartData = LowerUartData(),
    val irTemp: IrTempData = IrTempData(),
    val adas: AdasData = AdasData(),
    val music: MusicData = MusicData(),
    val roll: Float = 0f,
    val pitch: Float = 0f,
    val yaw: Float = 0f,
    val accelX: Float = 0f,
    val accelY: Float = 0f,
    val accelZ: Float = 1f,
    val gyroX: Float = 0f,
    val gyroY: Float = 0f,
    val gyroZ: Float = 0f,
    val safetyEvent: SafetyEventData = SafetyEventData(),
    val safetyEvents: List<SafetyEventHistoryItem> = emptyList(),
    val isNetworkLocation: Boolean = false,
    val isConnected: Boolean = false,
    val timestamp: Long = 0L
)

class DashboardViewModel(
    private val repository: VehicleRepository
) : ViewModel() {

    private val _uiState = MutableStateFlow(DashboardUiState())
    val uiState: StateFlow<DashboardUiState> = _uiState.asStateFlow()

    init {
        viewModelScope.launch {
            repository.uiState.collect { state ->
                _uiState.value = DashboardUiState(
                    mode = state.mode,
                    page = state.page,
                    latitude = state.gps.latitude,
                    longitude = state.gps.longitude,
                    speed = state.gps.speed,
                    altitude = state.gps.altitude,
                    satellites = state.gps.satellites,
                    fixQuality = state.gps.fixQuality,
                    gpsValid = state.gps.valid,
                    imuValid = state.imu.valid,
                    imuTemperature = state.imu.temperature,
                    runtime = state.runtime,
                    trip = state.trip,
                    nav = state.nav,
                    lowerUart = state.lowerUart,
                    irTemp = state.irTemp,
                    adas = state.adas,
                    music = state.music,
                    roll = state.imu.roll,
                    pitch = state.imu.pitch,
                    yaw = state.imu.yaw,
                    accelX = state.imu.accelX,
                    accelY = state.imu.accelY,
                    accelZ = state.imu.accelZ,
                    gyroX = state.imu.gyroX,
                    gyroY = state.imu.gyroY,
                    gyroZ = state.imu.gyroZ,
                    safetyEvent = state.safetyEvent,
                    safetyEvents = state.safetyEvents,
                    isNetworkLocation = state.isNetworkLocation,
                    isConnected = state.isConnected,
                    timestamp = state.timestamp
                )
            }
        }
    }
}
