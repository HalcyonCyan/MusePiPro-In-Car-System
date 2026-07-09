package com.srtp.vehiclemonitor.ui.control

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.srtp.vehiclemonitor.data.VehicleRepository
import com.srtp.vehiclemonitor.data.model.ImuData
import com.srtp.vehiclemonitor.data.model.IrTempData
import com.srtp.vehiclemonitor.data.model.MusicData
import com.srtp.vehiclemonitor.data.model.RuntimeData
import kotlinx.coroutines.flow.*
import kotlinx.coroutines.launch

data class ControlUiState(
    val mode: String = "PARK",
    val imu: ImuData = ImuData(),
    val irTemp: IrTempData = IrTempData(),
    val music: MusicData = MusicData(),
    val runtime: RuntimeData = RuntimeData(),
    val availableModes: List<String> = listOf("PARK", "DRIVE", "REVERSE"),
    val isConnected: Boolean = false,
    val serverIp: String = "192.168.1.100",
    val serverPort: Int = 8080,
    val isSwitching: Boolean = false
)

class ControlViewModel(
    private val repository: VehicleRepository
) : ViewModel() {

    private val _uiState = MutableStateFlow(ControlUiState())
    val uiState: StateFlow<ControlUiState> = _uiState.asStateFlow()

    init {
        viewModelScope.launch {
            repository.uiState.collect { state ->
                _uiState.value = _uiState.value.copy(
                    mode = state.mode,
                    imu = state.imu,
                    irTemp = state.irTemp,
                    music = state.music,
                    runtime = state.runtime,
                    availableModes = state.availableModes,
                    isConnected = state.isConnected
                )
            }
        }
    }

    fun setMode(mode: String) {
        if (_uiState.value.isSwitching) return
        _uiState.value = _uiState.value.copy(isSwitching = true)
        repository.setMode(mode)
        viewModelScope.launch {
            kotlinx.coroutines.delay(500)
            _uiState.value = _uiState.value.copy(isSwitching = false)
        }
    }

    fun setPowerProfile(profile: String) {
        repository.setPowerProfile(profile)
    }

    fun setAutoPower(enabled: Boolean) {
        repository.setAutoPower(enabled)
    }

    fun updateServerIp(ip: String) {
        _uiState.value = _uiState.value.copy(serverIp = ip)
    }

    fun updateServerPort(port: Int) {
        _uiState.value = _uiState.value.copy(serverPort = port)
    }

    fun connect() {
        val s = _uiState.value
        repository.connect(s.serverIp, s.serverPort)
    }

    fun disconnect() {
        repository.disconnect()
    }

    fun toggleMusic() {
        repository.toggleMusic()
    }

    fun previousTrack() {
        repository.previousTrack()
    }

    fun nextTrack() {
        repository.nextTrack()
    }

    fun volumeDown() {
        repository.setMusicVolume(_uiState.value.music.volume - 5)
    }

    fun volumeUp() {
        repository.setMusicVolume(_uiState.value.music.volume + 5)
    }

    fun cycleRepeatMode() {
        repository.setMusicRepeat((_uiState.value.music.repeatMode + 1) % 3)
    }

    fun selectMusicTrack(index: Int) {
        repository.selectMusicTrack(index)
    }
}
