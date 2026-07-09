package com.srtp.vehiclemonitor.ui.location

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.amap.api.maps2d.AMap
import com.amap.api.maps2d.CameraUpdateFactory
import com.amap.api.maps2d.CoordinateConverter
import com.amap.api.maps2d.MapView
import com.amap.api.maps2d.model.BitmapDescriptorFactory
import com.amap.api.maps2d.model.Circle
import com.amap.api.maps2d.model.CircleOptions
import com.amap.api.maps2d.model.LatLng
import com.amap.api.maps2d.model.LatLngBounds
import com.amap.api.maps2d.model.Marker
import com.amap.api.maps2d.model.MarkerOptions
import com.amap.api.maps2d.model.Polyline
import com.amap.api.maps2d.model.PolylineOptions
import com.srtp.vehiclemonitor.ui.components.StatusCard
import com.srtp.vehiclemonitor.ui.theme.Background
import com.srtp.vehiclemonitor.ui.theme.Card
import com.srtp.vehiclemonitor.ui.theme.ParkGreen
import com.srtp.vehiclemonitor.ui.theme.TextPrimary
import com.srtp.vehiclemonitor.ui.theme.TextSecondary
import com.srtp.vehiclemonitor.ui.theme.WarningAmber
import com.srtp.vehiclemonitor.util.NumberFormatter

@Composable
fun LocationScreen(
    viewModel: LocationViewModel
) {
    val state by viewModel.uiState.collectAsStateWithLifecycle()
    val hasLocation = state.latitude != 0.0 || state.longitude != 0.0

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(Background)
    ) {
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .weight(1f)
                .background(Card)
        ) {
            VehicleMap(
                latitude = state.latitude,
                longitude = state.longitude,
                hasLocation = hasLocation,
                route = state.nav,
                modifier = Modifier.fillMaxSize()
            )

            LocationStatusOverlay(
                state = state,
                hasLocation = hasLocation,
                modifier = Modifier
                    .align(Alignment.TopStart)
                    .padding(12.dp)
            )
        }

        Column(
            modifier = Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(topStart = 8.dp, topEnd = 8.dp))
                .background(Card)
                .padding(16.dp)
        ) {
            Text(
                text = "GPS",
                fontWeight = FontWeight.SemiBold,
                color = TextPrimary,
                fontSize = 16.sp
            )
            Spacer(Modifier.height(12.dp))

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                StatusCard(
                    label = "Lat",
                    value = NumberFormatter.latLng(state.latitude),
                    modifier = Modifier.weight(1f),
                    monoValue = true
                )
                StatusCard(
                    label = "Lon",
                    value = NumberFormatter.latLng(state.longitude),
                    modifier = Modifier.weight(1f),
                    monoValue = true
                )
            }

            Spacer(Modifier.height(8.dp))

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                StatusCard(
                    label = "Alt",
                    value = "${NumberFormatter.altitude(state.altitude)} m",
                    modifier = Modifier.weight(1f),
                    monoValue = true
                )
                StatusCard(
                    label = "Speed",
                    value = "${NumberFormatter.speed(state.speed)} km/h",
                    modifier = Modifier.weight(1f),
                    monoValue = true
                )
                StatusCard(
                    label = "Sat",
                    value = "${state.satellites}",
                    modifier = Modifier.weight(1f),
                    monoValue = true
                )
                StatusCard(
                    label = "Fix",
                    value = when {
                        state.gpsValid -> "GPS"
                        state.isNetworkLocation -> "API"
                        else -> "None"
                    },
                    modifier = Modifier.weight(1f),
                    valueColor = if (state.gpsValid || state.isNetworkLocation) ParkGreen else WarningAmber
                )
            }

            Spacer(Modifier.height(8.dp))

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                StatusCard(
                    label = "Route",
                    value = if (state.nav.routeValid) {
                        NumberFormatter.distance(state.nav.distanceM)
                    } else {
                        "No route"
                    },
                    modifier = Modifier.weight(1f),
                    monoValue = true,
                    valueColor = if (state.nav.routeValid) ParkGreen else TextSecondary
                )
                StatusCard(
                    label = "ETA",
                    value = if (state.nav.routeValid) {
                        "${(state.nav.durationS / 60f).toInt()} min"
                    } else {
                        "-"
                    },
                    modifier = Modifier.weight(1f),
                    monoValue = true
                )
                StatusCard(
                    label = "Trip",
                    value = NumberFormatter.distance(state.trip.distanceM),
                    modifier = Modifier.weight(1f),
                    monoValue = true,
                    valueColor = if (state.trip.active) ParkGreen else TextSecondary
                )
            }
        }
    }
}

@Composable
private fun VehicleMap(
    latitude: Double,
    longitude: Double,
    hasLocation: Boolean,
    route: com.srtp.vehiclemonitor.data.model.NavRouteData,
    modifier: Modifier = Modifier
) {
    val context = LocalContext.current
    val lifecycle = (context as? ComponentActivity)?.lifecycle
    var mapView by remember { mutableStateOf<MapView?>(null) }
    var aMap by remember { mutableStateOf<AMap?>(null) }
    var marker by remember { mutableStateOf<Marker?>(null) }
    var destMarker by remember { mutableStateOf<Marker?>(null) }
    var circle by remember { mutableStateOf<Circle?>(null) }
    var routeLine by remember { mutableStateOf<Polyline?>(null) }
    var firstFix by remember { mutableStateOf(true) }

    AndroidView(
        modifier = modifier,
        factory = { ctx ->
            MapView(ctx).also { mv ->
                mv.onCreate(Bundle())
                mapView = mv
                mv.map?.let { map ->
                    aMap = map
                    map.uiSettings.isZoomControlsEnabled = false

                    val defaultPos = LatLng(30.2741, 120.1551)
                    map.moveCamera(CameraUpdateFactory.newLatLngZoom(defaultPos, 15f))

                    val markerBitmap = createVehicleMarkerBitmap(ctx.resources.displayMetrics.density)
                    marker = map.addMarker(
                        MarkerOptions()
                            .position(defaultPos)
                            .icon(BitmapDescriptorFactory.fromBitmap(markerBitmap))
                            .anchor(0.5f, 0.5f)
                    )
                    circle = map.addCircle(
                        CircleOptions()
                            .center(defaultPos)
                            .radius(10.0)
                            .strokeColor(android.graphics.Color.parseColor("#24c26a"))
                            .strokeWidth(2f)
                            .fillColor(0x2E24C26A.toInt())
                    )
                }
            }
        }
    )

    DisposableEffect(lifecycle) {
        val observer = LifecycleEventObserver { _, event ->
            when (event) {
                Lifecycle.Event.ON_RESUME -> mapView?.onResume()
                Lifecycle.Event.ON_PAUSE -> mapView?.onPause()
                Lifecycle.Event.ON_DESTROY -> {
                    mapView?.onDestroy()
                    mapView = null
                }
                else -> Unit
            }
        }
        lifecycle?.addObserver(observer)
        onDispose { lifecycle?.removeObserver(observer) }
    }

    LaunchedEffect(latitude, longitude, hasLocation) {
        val map = aMap ?: return@LaunchedEffect
        if (!hasLocation) return@LaunchedEffect

        val dest = convertGpsToAmap(latitude, longitude)
        marker?.position = dest
        circle?.center = dest
        if (firstFix) {
            map.animateCamera(CameraUpdateFactory.newLatLngZoom(dest, 17f))
            firstFix = false
        } else {
            map.animateCamera(CameraUpdateFactory.changeLatLng(dest))
        }
    }

    LaunchedEffect(route.polyline, route.routeValid, route.destLat, route.destLon) {
        val map = aMap ?: return@LaunchedEffect
        routeLine?.remove()
        routeLine = null
        destMarker?.remove()
        destMarker = null

        if (!route.routeValid) return@LaunchedEffect
        val points = parseRoutePolyline(route.polyline)
        if (points.size >= 2) {
            routeLine = map.addPolyline(
                PolylineOptions()
                    .addAll(points)
                    .width(10f)
                    .color(android.graphics.Color.parseColor("#3366FF"))
            )
            val bounds = LatLngBounds.builder().apply {
                points.forEach { include(it) }
            }.build()
            map.animateCamera(CameraUpdateFactory.newLatLngBounds(bounds, 48))
        }
        if (route.destLat != 0.0 || route.destLon != 0.0) {
            val dest = convertGpsToAmap(route.destLat, route.destLon)
            destMarker = map.addMarker(
                MarkerOptions()
                    .position(dest)
                    .title("Destination")
            )
        }
    }
}

private fun convertGpsToAmap(latitude: Double, longitude: Double): LatLng {
    val src = LatLng(latitude, longitude)
    return try {
        CoordinateConverter()
            .from(CoordinateConverter.CoordType.GPS)
            .coord(src)
            .convert()
    } catch (_: Exception) {
        src
    }
}

private fun parseRoutePolyline(polyline: String): List<LatLng> {
    if (polyline.isBlank()) return emptyList()
    return polyline.split(';').mapNotNull { pair ->
        val parts = pair.split(',')
        if (parts.size != 2) return@mapNotNull null
        val lon = parts[0].toDoubleOrNull() ?: return@mapNotNull null
        val lat = parts[1].toDoubleOrNull() ?: return@mapNotNull null
        LatLng(lat, lon)
    }
}

private fun createVehicleMarkerBitmap(density: Float): Bitmap {
    val size = (48 * density).toInt().coerceAtLeast(32)
    val bitmap = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
    val canvas = Canvas(bitmap)
    val cx = size / 2f
    val cy = size / 2f
    val outerR = size / 2f - 2f
    val shadow = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = android.graphics.Color.argb(80, 0, 0, 0)
    }
    val green = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = android.graphics.Color.parseColor("#24c26a")
    }
    val white = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = android.graphics.Color.WHITE
    }
    val stroke = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = android.graphics.Color.WHITE
        style = Paint.Style.STROKE
        strokeWidth = 3f
    }

    canvas.drawCircle(cx + 1.5f, cy + 1.5f, outerR, shadow)
    canvas.drawCircle(cx, cy, outerR, green)
    canvas.drawCircle(cx, cy, outerR - 1.5f, stroke)
    canvas.drawCircle(cx, cy, outerR * 0.3f, white)
    return bitmap
}

@Composable
private fun LocationStatusOverlay(
    state: LocationUiState,
    hasLocation: Boolean,
    modifier: Modifier = Modifier
) {
    Column(
        modifier = modifier
            .clip(RoundedCornerShape(8.dp))
            .background(Color(0xEE111820))
            .padding(horizontal = 12.dp, vertical = 10.dp)
    ) {
        Text(
            text = when {
                state.gpsValid -> "GPS fix"
                state.isNetworkLocation -> "API location"
                else -> "Waiting"
            },
            color = if (state.gpsValid || state.isNetworkLocation) ParkGreen else WarningAmber,
            fontSize = 14.sp,
            fontWeight = FontWeight.SemiBold
        )
        Spacer(Modifier.height(4.dp))
        Text(
            text = if (hasLocation) {
                "${NumberFormatter.latLng(state.latitude)}, ${NumberFormatter.latLng(state.longitude)}"
            } else {
                "Waiting for board GPS/API data"
            },
            color = TextSecondary,
            fontSize = 12.sp,
            fontFamily = FontFamily.Monospace
        )
        if (state.nav.routeValid) {
            Spacer(Modifier.height(4.dp))
            Text(
                text = "Route ${NumberFormatter.distance(state.nav.distanceM)}",
                color = ParkGreen,
                fontSize = 12.sp,
                fontFamily = FontFamily.Monospace
            )
        }
    }
}
