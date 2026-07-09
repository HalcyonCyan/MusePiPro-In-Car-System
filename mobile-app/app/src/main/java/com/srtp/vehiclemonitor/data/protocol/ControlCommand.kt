package com.srtp.vehiclemonitor.data.protocol

import org.json.JSONObject

sealed class ControlCommand {
    abstract fun toJson(): String

    data class SetMode(val mode: String) : ControlCommand() {
        override fun toJson(): String = JSONObject().apply {
            put("cmd", "set_mode")
            put("value", mode)
        }.toString()
    }

    data class SetPowerProfile(val profile: String) : ControlCommand() {
        override fun toJson(): String = JSONObject().apply {
            put("cmd", "set_power_profile")
            put("value", profile)
        }.toString()
    }

    data class SetAutoPower(val enabled: Boolean) : ControlCommand() {
        override fun toJson(): String = JSONObject().apply {
            put("cmd", "set_auto_power")
            put("value", if (enabled) 1 else 0)
        }.toString()
    }

    data object Ping : ControlCommand() {
        override fun toJson(): String = JSONObject().apply {
            put("cmd", "ping")
        }.toString()
    }

    data object SendSos : ControlCommand() {
        override fun toJson(): String = JSONObject().apply {
            put("cmd", "send_sos")
        }.toString()
    }

    data object CancelSos : ControlCommand() {
        override fun toJson(): String = JSONObject().apply {
            put("cmd", "cancel_sos")
        }.toString()
    }

    data object ResetTrip : ControlCommand() {
        override fun toJson(): String = JSONObject().apply {
            put("cmd", "reset_trip")
        }.toString()
    }

    data object MusicPlay : ControlCommand() {
        override fun toJson(): String = JSONObject().apply {
            put("cmd", "music_play")
        }.toString()
    }

    data object MusicPause : ControlCommand() {
        override fun toJson(): String = JSONObject().apply {
            put("cmd", "music_pause")
        }.toString()
    }

    data object MusicToggle : ControlCommand() {
        override fun toJson(): String = JSONObject().apply {
            put("cmd", "music_toggle")
        }.toString()
    }

    data object MusicNext : ControlCommand() {
        override fun toJson(): String = JSONObject().apply {
            put("cmd", "music_next")
        }.toString()
    }

    data object MusicPrev : ControlCommand() {
        override fun toJson(): String = JSONObject().apply {
            put("cmd", "music_prev")
        }.toString()
    }

    data class MusicVolume(val value: Int) : ControlCommand() {
        override fun toJson(): String = JSONObject().apply {
            put("cmd", "music_volume")
            put("value", value)
        }.toString()
    }

    data class MusicRepeat(val value: Int) : ControlCommand() {
        override fun toJson(): String = JSONObject().apply {
            put("cmd", "music_repeat")
            put("value", value)
        }.toString()
    }

    data class MusicTrack(val value: Int) : ControlCommand() {
        override fun toJson(): String = JSONObject().apply {
            put("cmd", "music_track")
            put("value", value)
        }.toString()
    }
}
