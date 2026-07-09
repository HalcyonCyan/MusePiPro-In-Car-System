package com.srtp.vehiclemonitor.data

import android.content.Context
import android.content.Intent
import com.srtp.vehiclemonitor.data.model.VehicleState
import com.srtp.vehiclemonitor.data.protocol.ControlCommand
import com.srtp.vehiclemonitor.service.WebSocketService
import com.srtp.vehiclemonitor.service.WebSocketState
import com.srtp.vehiclemonitor.util.throttleLatest
import kotlinx.coroutines.*
import kotlinx.coroutines.flow.*

class VehicleRepository(private val context: Context) {

    private val service get() = WebSocketService.getInstance()

    private val _connectionState = MutableStateFlow<WebSocketState>(WebSocketState.Disconnected)
    val connectionState: StateFlow<WebSocketState> = _connectionState.asStateFlow()

    private val _vehicleState = MutableStateFlow(VehicleState())
    val vehicleState: StateFlow<VehicleState> = _vehicleState.asStateFlow()

    private val _frameData = MutableSharedFlow<ByteArray>(replay = 0, extraBufferCapacity = 2)
    val frameData: SharedFlow<ByteArray> = _frameData.asSharedFlow()

    /** Vehicle state throttled for UI updates (200ms) */
    val uiState: Flow<VehicleState> = vehicleState.throttleLatest(200L)

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private var bridgingStarted = false

    /** Bridge service state flows into repo's local flows once service is available. */
    private fun ensureBridging() {
        if (bridgingStarted) return
        bridgingStarted = true
        scope.launch {
            // Wait for service to be created
            while (service == null) delay(100)
            val svc = service!!
            launch { svc.connectionState.collect { _connectionState.value = it } }
            launch { svc.vehicleState.collect { _vehicleState.value = it } }
            launch { svc.frameData.collect { _frameData.emit(it) } }
        }
    }

    fun connect(ip: String, port: Int) {
        ensureBridging()
        val intent = Intent(context, WebSocketService::class.java).apply {
            action = WebSocketService.ACTION_CONNECT
            putExtra(WebSocketService.EXTRA_IP, ip)
            putExtra(WebSocketService.EXTRA_PORT, port)
        }
        context.startService(intent)
    }

    fun disconnect() {
        val intent = Intent(context, WebSocketService::class.java).apply {
            action = WebSocketService.ACTION_DISCONNECT
        }
        context.startService(intent)
    }

    fun setMode(mode: String) {
        service?.sendCommand(ControlCommand.SetMode(mode))
    }

    fun setPowerProfile(profile: String) {
        service?.sendCommand(ControlCommand.SetPowerProfile(profile))
    }

    fun setAutoPower(enabled: Boolean) {
        service?.sendCommand(ControlCommand.SetAutoPower(enabled))
    }

    fun sendSos() {
        service?.sendCommand(ControlCommand.SendSos)
    }

    fun cancelSos() {
        service?.sendCommand(ControlCommand.CancelSos)
    }

    fun resetTrip() {
        service?.sendCommand(ControlCommand.ResetTrip)
    }

    fun toggleMusic() {
        service?.sendCommand(ControlCommand.MusicToggle)
    }

    fun previousTrack() {
        service?.sendCommand(ControlCommand.MusicPrev)
    }

    fun nextTrack() {
        service?.sendCommand(ControlCommand.MusicNext)
    }

    fun setMusicVolume(value: Int) {
        service?.sendCommand(ControlCommand.MusicVolume(value.coerceIn(0, 100)))
    }

    fun setMusicRepeat(value: Int) {
        service?.sendCommand(ControlCommand.MusicRepeat(value.coerceIn(0, 2)))
    }

    fun selectMusicTrack(index: Int) {
        service?.sendCommand(ControlCommand.MusicTrack(index.coerceAtLeast(0)))
    }
}
