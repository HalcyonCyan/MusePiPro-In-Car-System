package com.srtp.vehiclemonitor.service

import android.app.Service
import android.content.Intent
import android.os.IBinder
import android.util.Log
import com.srtp.vehiclemonitor.data.model.VehicleState
import com.srtp.vehiclemonitor.data.protocol.ControlCommand
import kotlinx.coroutines.*
import kotlinx.coroutines.flow.*
import okhttp3.*

class WebSocketService : Service() {

    companion object {
        const val DEFAULT_RECONNECT_DELAY = 2000L
        const val MAX_RECONNECT_DELAY = 30000L
        const val PING_INTERVAL = 10000L

        const val ACTION_CONNECT = "com.srtp.vehiclemonitor.CONNECT"
        const val ACTION_DISCONNECT = "com.srtp.vehiclemonitor.DISCONNECT"
        const val EXTRA_IP = "extra_ip"
        const val EXTRA_PORT = "extra_port"

        private var instance: WebSocketService? = null
        fun getInstance() = instance
    }

    private val client = OkHttpClient.Builder()
        .pingInterval(PING_INTERVAL, java.util.concurrent.TimeUnit.MILLISECONDS)
        .build()

    private var webSocket: WebSocket? = null
    private val scope = CoroutineScope(Dispatchers.IO + SupervisorJob())
    private var reconnectDelay = DEFAULT_RECONNECT_DELAY
    private var reconnectJob: Job? = null
    private var serverIp = "192.168.1.100"
    private var serverPort = 8080
    private var connecting = false

    private val _connectionState = MutableStateFlow<WebSocketState>(WebSocketState.Disconnected)
    val connectionState: StateFlow<WebSocketState> = _connectionState.asStateFlow()

    private val _vehicleState = MutableStateFlow(VehicleState())
    val vehicleState: StateFlow<VehicleState> = _vehicleState.asStateFlow()

    private val _frameData = MutableSharedFlow<ByteArray>(replay = 0, extraBufferCapacity = 2)
    val frameData: SharedFlow<ByteArray> = _frameData.asSharedFlow()

    private val _lastMessageTime = MutableStateFlow(0L)
    val lastMessageTime: StateFlow<Long> = _lastMessageTime.asStateFlow()

    override fun onCreate() {
        super.onCreate()
        instance = this
        Log.d("WebSocketService", "onCreate: service created, instance=$instance")
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        Log.d("WebSocketService", "onStartCommand: action=${intent?.action}, ip=$serverIp, port=$serverPort")
        when (intent?.action) {
            ACTION_CONNECT -> {
                serverIp = intent.getStringExtra(EXTRA_IP) ?: serverIp
                serverPort = intent.getIntExtra(EXTRA_PORT, serverPort)
                connect()
            }
            ACTION_DISCONNECT -> disconnect()
        }
        return START_STICKY
    }

    override fun onBind(intent: Intent?): IBinder? = null

    private fun connect() {
        if (connecting) {
            Log.d("WebSocketService", "connect: already connecting, skipping")
            return
        }
        connecting = true
        disconnect()
        reconnectJob?.cancel()
        _connectionState.value = WebSocketState.Connecting

        val url = "ws://$serverIp:$serverPort/ws"
        Log.d("WebSocketService", "Connecting to $url")
        val request = Request.Builder().url(url).build()
        webSocket = client.newWebSocket(request, object : WebSocketListener() {
            override fun onOpen(webSocket: WebSocket, response: Response) {
                connecting = false
                _connectionState.value = WebSocketState.Connected
                reconnectDelay = DEFAULT_RECONNECT_DELAY
            }

            override fun onMessage(webSocket: WebSocket, text: String) {
                _lastMessageTime.value = System.currentTimeMillis()
                MessageParser.parseJson(text)?.let { state ->
                    _vehicleState.value = state
                }
            }

            override fun onMessage(webSocket: WebSocket, bytes: okio.ByteString) {
                _lastMessageTime.value = System.currentTimeMillis()
                MessageParser.extractJpegFrame(bytes.toByteArray())?.let { jpeg ->
                    _frameData.tryEmit(jpeg)
                }
            }

            override fun onFailure(webSocket: WebSocket, t: Throwable, response: Response?) {
                connecting = false
                val msg = t.message ?: "Unknown error"
                Log.e("WebSocketService", "onFailure: $msg (response=$response)")
                _connectionState.value = WebSocketState.Error(msg)
                scheduleReconnect()
            }

            override fun onClosed(webSocket: WebSocket, code: Int, reason: String) {
                connecting = false
                Log.d("WebSocketService", "onClosed: code=$code reason=$reason")
                _connectionState.value = WebSocketState.Disconnected
                scheduleReconnect()
            }
        })
    }

    private fun disconnect() {
        webSocket?.close(1000, "User disconnected")
        webSocket = null
        reconnectJob?.cancel()
        _connectionState.value = WebSocketState.Disconnected
        _vehicleState.value = VehicleState()
    }

    private fun scheduleReconnect() {
        reconnectJob?.cancel()
        reconnectJob = scope.launch {
            delay(reconnectDelay)
            _connectionState.value = WebSocketState.Connecting
            connect()
            reconnectDelay = (reconnectDelay * 2).coerceAtMost(MAX_RECONNECT_DELAY)
        }
    }

    fun sendCommand(command: ControlCommand) {
        webSocket?.send(command.toJson())
    }

    override fun onDestroy() {
        disconnect()
        scope.cancel()
        instance = null
        super.onDestroy()
    }
}
