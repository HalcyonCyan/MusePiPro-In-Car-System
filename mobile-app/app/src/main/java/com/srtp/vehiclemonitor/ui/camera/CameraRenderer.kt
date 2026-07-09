package com.srtp.vehiclemonitor.ui.camera

import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF

object CameraRenderer {

    private val boxPaint = Paint().apply {
        style = Paint.Style.STROKE
        strokeWidth = 3f
    }

    private val labelPaint = Paint().apply {
        style = Paint.Style.FILL
        textSize = 36f
        isAntiAlias = true
    }

    private val guidePaint = Paint().apply {
        style = Paint.Style.STROKE
        color = Color.argb(180, 34, 197, 94)
        strokeWidth = 2f
    }

    private val guideFillPaint = Paint().apply {
        style = Paint.Style.FILL
        color = Color.argb(30, 34, 197, 94)
    }

    fun drawDetections(
        canvas: Canvas,
        detections: List<Detection>,
        viewWidth: Float,
        viewHeight: Float,
        frameWidth: Int = 640,
        frameHeight: Int = 480
    ) {
        val scaleX = viewWidth / frameWidth
        val scaleY = viewHeight / frameHeight

        for (det in detections) {
            val left = det.x * scaleX
            val top = det.y * scaleY
            val right = (det.x + det.width) * scaleX
            val bottom = (det.y + det.height) * scaleY

            val isPerson = det.label == 0
            boxPaint.color = if (isPerson) Color.RED else Color.GREEN

            canvas.drawRect(left, top, right, bottom, boxPaint)

            // Score label
            labelPaint.color = if (isPerson) Color.RED else Color.GREEN
            canvas.drawText(
                String.format("%s %.0f%%", if (isPerson) "Person" else "Object", det.score * 100),
                left + 4f, top - 8f, labelPaint
            )
        }
    }

    fun drawGuideLines(canvas: Canvas, width: Float, height: Float) {
        // Center vertical line
        canvas.drawLine(width / 2, 0f, width / 2, height, guidePaint)

        // Horizontal lines (distance markers)
        val h1 = height * 0.6f
        val h2 = height * 0.75f
        val h3 = height * 0.85f

        canvas.drawLine(width * 0.2f, h1, width * 0.8f, h1, guidePaint)
        canvas.drawLine(width * 0.15f, h2, width * 0.85f, h2, guidePaint)
        canvas.drawLine(width * 0.1f, h3, width * 0.9f, h3, guidePaint)

        // Trapezoid guide zone
        val path = android.graphics.Path().apply {
            moveTo(width * 0.3f, h1)
            lineTo(width * 0.7f, h1)
            lineTo(width * 0.9f, height)
            lineTo(width * 0.1f, height)
            close()
        }
        canvas.drawPath(path, guideFillPaint)
        canvas.drawPath(path, guidePaint)
    }
}
