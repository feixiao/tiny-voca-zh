package com.fx.tinyvocazh.theme

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.compositionLocalOf
import androidx.compose.ui.graphics.Color

/** Paper/ink palette mirroring the web demo (light + dark schemes). */
@Immutable
data class TtsPalette(
    val paper: Color,
    val ink: Color,
    val muted: Color,
    val line: Color,
    val panel: Color,
    val accent: Color,
    val accentInk: Color
)

private val lightPalette = TtsPalette(
    paper = Color(0xFFF7F4ED),
    ink = Color(0xFF1B1915),
    muted = Color(0xFF6D665B),
    line = Color(0xFFDCD5C7),
    panel = Color(0xFFFFFDF9),
    accent = Color(0xFFC04824),
    accentInk = Color(0xFFFFFFFF)
)

private val darkPalette = TtsPalette(
    paper = Color(0xFF141311),
    ink = Color(0xFFEBE5D9),
    muted = Color(0xFF999183),
    line = Color(0xFF343029),
    panel = Color(0xFF1C1A17),
    accent = Color(0xFFE57342),
    accentInk = Color(0xFF141311)
)

internal val LocalPalette = compositionLocalOf { lightPalette }

@Composable
fun TtsTheme(content: @Composable () -> Unit) {
    val dark = androidx.compose.foundation.isSystemInDarkTheme()
    val palette = if (dark) darkPalette else lightPalette
    val scheme = if (dark) {
        darkColorScheme(primary = palette.accent, onPrimary = palette.accentInk, background = palette.paper, onBackground = palette.ink, surface = palette.panel, onSurface = palette.ink)
    } else {
        lightColorScheme(primary = palette.accent, onPrimary = palette.accentInk, background = palette.paper, onBackground = palette.ink, surface = palette.panel, onSurface = palette.ink)
    }
    MaterialTheme(colorScheme = scheme) {
        CompositionLocalProvider(LocalPalette provides palette) {
            content()
        }
    }
}
