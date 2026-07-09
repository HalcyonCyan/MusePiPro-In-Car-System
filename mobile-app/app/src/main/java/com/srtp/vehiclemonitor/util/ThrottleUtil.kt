package com.srtp.vehiclemonitor.util

import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow

fun <T> Flow<T>.throttleLatest(intervalMs: Long): Flow<T> = flow {
    var lastEmitTime = 0L
    collect { value ->
        val now = System.currentTimeMillis()
        if (now - lastEmitTime >= intervalMs) {
            lastEmitTime = now
            emit(value)
        }
    }
}
