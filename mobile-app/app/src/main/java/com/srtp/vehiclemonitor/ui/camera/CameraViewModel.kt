package com.srtp.vehiclemonitor.ui.camera

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.srtp.vehiclemonitor.data.VehicleRepository
import com.srtp.vehiclemonitor.data.model.AdasData
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.*
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

data class Detection(
    val x: Float,
    val y: Float,
    val width: Float,
    val height: Float,
    val label: Int,
    val score: Float
)

data class CameraUiState(
    val bitmap: Bitmap? = null,
    val detections: List<Detection> = emptyList(),
    val fps: Float = 0f,
    val mode: String = "PARK",
    val adas: AdasData = AdasData()
)

class CameraViewModel(
    private val repository: VehicleRepository
) : ViewModel() {

    private val _uiState = MutableStateFlow(CameraUiState())
    val uiState: StateFlow<CameraUiState> = _uiState.asStateFlow()

    private var frameCount = 0L
    private var lastFpsTime = System.currentTimeMillis()

    init {
        viewModelScope.launch {
            repository.frameData.collect { jpegBytes ->
                withContext(Dispatchers.Default) {
                    val bitmap = BitmapFactory.decodeByteArray(jpegBytes, 0, jpegBytes.size)
                    bitmap?.let {
                        frameCount++
                        val now = System.currentTimeMillis()
                        val fps = if (now - lastFpsTime > 1000) {
                            val calculated = frameCount * 1000f / (now - lastFpsTime)
                            frameCount = 0
                            lastFpsTime = now
                            calculated
                        } else _uiState.value.fps

                        _uiState.value = _uiState.value.copy(
                            bitmap = it,
                            fps = fps
                        )
                    }
                }
            }
        }

        viewModelScope.launch {
            repository.uiState.collect { state ->
                _uiState.value = _uiState.value.copy(
                    mode = state.mode,
                    adas = state.adas
                )
            }
        }
    }
}
