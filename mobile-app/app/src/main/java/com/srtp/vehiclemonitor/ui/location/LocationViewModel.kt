package com.srtp.vehiclemonitor.ui.location

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.srtp.vehiclemonitor.data.VehicleRepository
import com.srtp.vehiclemonitor.data.model.NavRouteData
import com.srtp.vehiclemonitor.data.model.TripData
import kotlinx.coroutines.flow.*
import kotlinx.coroutines.launch

data class LocationUiState(
    val latitude: Double = 0.0,
    val longitude: Double = 0.0,
    val speed: Float = 0f,
    val altitude: Float = 0f,
    val satellites: Int = 0,
    val fixQuality: Int = 0,
    val gpsValid: Boolean = false,
    val isNetworkLocation: Boolean = false,
    val trip: TripData = TripData(),
    val nav: NavRouteData = NavRouteData()
)

class LocationViewModel(
    private val repository: VehicleRepository
) : ViewModel() {

    private val _uiState = MutableStateFlow(LocationUiState())
    val uiState: StateFlow<LocationUiState> = _uiState.asStateFlow()

    init {
        viewModelScope.launch {
            repository.uiState.collect { state ->
                _uiState.value = LocationUiState(
                    latitude = state.gps.latitude,
                    longitude = state.gps.longitude,
                    speed = state.gps.speed,
                    altitude = state.gps.altitude,
                    satellites = state.gps.satellites,
                    fixQuality = state.gps.fixQuality,
                    gpsValid = state.gps.valid,
                    isNetworkLocation = state.isNetworkLocation,
                    trip = state.trip,
                    nav = state.nav
                )
            }
        }
    }
}
