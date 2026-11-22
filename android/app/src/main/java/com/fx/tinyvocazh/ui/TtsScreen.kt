package com.fx.tinyvocazh.ui

import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.wrapContentHeight
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextDecoration
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.fx.tinyvocazh.R
import com.fx.tinyvocazh.theme.LocalPalette

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun TtsScreen(
    ui: UiState,
    onSpeak: () -> Unit,
    onReplay: () -> Unit,
    onStop: () -> Unit,
    onVoiceChange: (String) -> Unit,
    onOpenLink: (String) -> Unit
) {
    val palette = LocalPalette.current
    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(palette.paper)
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 16.dp)
    ) {
        Spacer(Modifier.height(28.dp))

        // --- Header
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text(
                text = stringResource(R.string.app_name),
                fontSize = 30.sp,
                fontWeight = FontWeight.Bold,
                fontFamily = FontFamily.Serif,
                color = palette.ink
            )
            Spacer(Modifier.width(8.dp))
            Badge(palette, stringResource(R.string.badge_params))
        }
        Spacer(Modifier.height(12.dp))
        val subA = stringResource(R.string.subtitle_a)
        val subB = stringResource(R.string.subtitle_b)
        val subC = stringResource(R.string.subtitle_c)
        val subtitle = buildAnnotatedString {
            append(subA)
            withStyle(SpanStyle(fontWeight = FontWeight.SemiBold, color = palette.ink)) {
                append(subB)
            }
            append(subC)
        }
        Text(subtitle, fontSize = 15.sp, color = palette.muted)

        // --- Input panel
        Box(
            modifier = Modifier
                .padding(top = 28.dp)
                .fillMaxWidth()
                .background(palette.panel, RoundedCornerShape(14.dp))
                .border(1.dp, palette.line, RoundedCornerShape(14.dp))
                .padding(20.dp)
        ) {
            Column {
                BasicTextField(
                    value = ui.text,
                    onValueChange = { ui.text = it },
                    modifier = Modifier
                        .fillMaxWidth()
                        .wrapContentHeight(Alignment.Bottom)
                        .heightIn(min = 132.dp),
                    textStyle = androidx.compose.ui.text.TextStyle(
                        fontSize = 17.sp,
                        fontFamily = FontFamily.Serif,
                        color = palette.ink
                    ),
                    cursorBrush = SolidColor(palette.accent)
                )
                Spacer(Modifier.height(10.dp))
                FlowRow(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    ExampleChip(palette, stringResource(R.string.ex_introduction), ui, R.string.default_text)
                    ExampleChip(
                        palette, stringResource(R.string.ex_numbers), ui,
                        R.string.ex_numbers_text
                    )
                    ExampleChip(
                        palette, stringResource(R.string.ex_sandhi), ui,
                        R.string.ex_sandhi_text
                    )
                    ExampleChip(
                        palette, stringResource(R.string.ex_poem), ui,
                        R.string.ex_poem_text
                    )
                    ExampleChip(
                        palette, stringResource(R.string.ex_yujie), ui,
                        R.string.ex_yujie_text,
                        voice = "F2",
                        onVoiceChange = onVoiceChange
                    )
                    ExampleChip(
                        palette, stringResource(R.string.ex_shaonv), ui,
                        R.string.ex_shaonv_text,
                        voice = "F3",
                        onVoiceChange = onVoiceChange
                    )
                }
                DividerLine(palette)
                FlowRow(
                    horizontalArrangement = Arrangement.spacedBy(16.dp),
                    verticalArrangement = Arrangement.spacedBy(14.dp)
                ) {
                    VoiceSelector(palette, ui, onVoiceChange)
                    SpeedControl(palette, ui)
                }
                SpeakButton(palette, ui, onSpeak)
            }
        }

        // --- Status + progress bar
        Spacer(Modifier.height(16.dp))
        Text(ui.statusText, fontSize = 14.sp, color = palette.muted)
        val showBar = ui.phase == UiPhase.Loading
        if (showBar || ui.progress > 0f) {
            val widthAnim by animateFloatAsState(targetValue = ui.progress, label = "bar")
            Box(
                Modifier
                    .padding(top = 8.dp)
                    .fillMaxWidth()
                    .height(3.dp)
                    .clip(RoundedCornerShape(2.dp))
                    .background(palette.line)
            ) {
                Box(
                    Modifier
                        .fillMaxHeight()
                        .fillMaxWidth(widthAnim.coerceIn(0f, 1f))
                        .background(palette.accent)
                )
            }
        }

        // --- Result
        val result = ui.result
        if (ui.phase == UiPhase.Done && result != null) {
            Spacer(Modifier.height(24.dp))
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                PlayButton(palette, onClick = onReplay)
                StopButton(palette, onClick = onStop)
                Spacer(Modifier.width(4.dp))
                Text(
                    "%.2fs".format(result.duration) + " @ " + result.sampleRate + " Hz",
                    fontSize = 13.sp,
                    fontFamily = FontFamily.Monospace,
                    color = palette.muted
                )
            }
            Spacer(Modifier.height(16.dp))
            Row {
                StatCell(palette, stringResource(R.string.stat_duration), "%.2fs".format(result.duration), Modifier.weight(1f))
                StatCell(palette, stringResource(R.string.stat_elapsed), "%.2fs".format(result.elapsed), Modifier.weight(1f))
            }
            Row {
                StatCell(palette, stringResource(R.string.stat_rtf), "%.3f".format(result.rtf), Modifier.weight(1f))
                StatCell(palette, stringResource(R.string.stat_sr), "${result.sampleRate} Hz", Modifier.weight(1f))
            }
        }

        // --- Facts
        Spacer(Modifier.height(32.dp))
        val facts = listOf(
            R.string.fact1_v to R.string.fact1_l,
            R.string.fact2_v to R.string.fact2_l,
            R.string.fact3_v to R.string.fact3_l,
            R.string.fact4_v to R.string.fact4_l,
            R.string.fact5_v to R.string.fact5_l,
            R.string.fact6_v to R.string.fact6_l
        )
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .drawTopBorder(palette)
        ) {
            for (i in 0 until facts.size step 2) {
                Row(modifier = Modifier.fillMaxWidth()) {
                    FactCell(palette, stringResource(facts[i].first), stringResource(facts[i].second), Modifier.weight(1f))
                    FactCell(palette, stringResource(facts[i + 1].first), stringResource(facts[i + 1].second), Modifier.weight(1f))
                }
            }
        }

        // --- Footer
        Spacer(Modifier.height(32.dp))
        Row(horizontalArrangement = Arrangement.spacedBy(16.dp)) {
            FooterLink(palette, stringResource(R.string.footer_ref), "https://github.com/n4ze3m/tiny-voca", onOpenLink)
            FooterLink(palette, stringResource(R.string.footer_repo), "https://github.com/fx/tiny-voca-zh", onOpenLink)
        }
        Spacer(Modifier.height(12.dp))
        Text(stringResource(R.string.footer_license), fontSize = 13.sp, color = palette.muted)
        Spacer(Modifier.height(64.dp))
    }
}

private fun Modifier.drawTopBorder(palette: com.fx.tinyvocazh.theme.TtsPalette): Modifier =
    this.drawBehind {
        drawLine(
            color = palette.line,
            start = Offset(0f, 0f),
            end = Offset(size.width, 0f),
            strokeWidth = 1.5f
        )
    }

@Composable
private fun Badge(palette: com.fx.tinyvocazh.theme.TtsPalette, text: String) {
    Box(
        modifier = Modifier
            .clip(RoundedCornerShape(4.dp))
            .background(palette.line)
            .padding(horizontal = 8.dp, vertical = 3.dp)
    ) {
        Text(text, fontSize = 12.sp, color = palette.muted, fontWeight = FontWeight.Medium)
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun ExampleChip(
    palette: com.fx.tinyvocazh.theme.TtsPalette,
    label: String,
    ui: UiState,
    textRes: Int,
    voice: String? = null,
    onVoiceChange: ((String) -> Unit)? = null
) {
    val context = androidx.compose.ui.platform.LocalContext.current
    Surface(
        onClick = {
            ui.text = context.getString(textRes)
            if (voice != null && onVoiceChange != null) {
                onVoiceChange(voice)
            }
        },
        shape = RoundedCornerShape(50),
        color = Color.Transparent,
        border = androidx.compose.foundation.BorderStroke(1.dp, palette.line)
    ) {
        Box(modifier = Modifier.padding(horizontal = 12.dp, vertical = 5.dp)) {
            Text(label, fontSize = 13.sp, color = palette.muted)
        }
    }
}

@Composable
private fun DividerLine(palette: com.fx.tinyvocazh.theme.TtsPalette) {
    Box(
        Modifier
            .padding(vertical = 16.dp)
            .fillMaxWidth()
            .height(1.dp)
            .background(palette.line)
    )
}

@Composable
private fun VoiceSelector(
    palette: com.fx.tinyvocazh.theme.TtsPalette,
    ui: UiState,
    onVoiceChange: (String) -> Unit
) {
    val options = listOf(
        "F1" to stringResource(R.string.voice_f1),
        "M1" to stringResource(R.string.voice_m1),
        "F2" to stringResource(R.string.voice_f2),
        "F3" to stringResource(R.string.voice_f3)
    )
    Row(modifier = Modifier.border(1.dp, palette.line, RoundedCornerShape(8.dp))) {
        for ((name, label) in options) {
            val checked = ui.voice == name
            Box(
                modifier = Modifier
                    .background(if (checked) palette.paper else Color.Transparent)
                    .clickable { onVoiceChange(name) }
                    .padding(horizontal = 14.dp, vertical = 7.dp)
            ) {
                Text(
                    label,
                    fontSize = 14.sp,
                    color = if (checked) palette.ink else palette.muted,
                    fontWeight = if (checked) FontWeight.SemiBold else FontWeight.Normal
                )
            }
        }
    }
}

@Composable
private fun SpeedControl(palette: com.fx.tinyvocazh.theme.TtsPalette, ui: UiState) {
    Row(verticalAlignment = Alignment.CenterVertically) {
        Text(stringResource(R.string.speed_label), fontSize = 14.sp, color = palette.muted)
        Spacer(Modifier.width(8.dp))
        Slider(
            value = ui.speed,
            onValueChange = { ui.speed = it },
            valueRange = 0.7f..1.4f,
            steps = 13,
            modifier = Modifier.width(120.dp),
            colors = androidx.compose.material3.SliderDefaults.colors(
                thumbColor = palette.accent,
                activeTrackColor = palette.accent,
                inactiveTrackColor = palette.line
            )
        )
        Text(
            "%.2f".format(ui.speed),
            fontSize = 13.sp,
            fontFamily = FontFamily.Monospace,
            color = palette.ink
        )
    }
}

@Composable
private fun SpeakButton(
    palette: com.fx.tinyvocazh.theme.TtsPalette,
    ui: UiState,
    onSpeak: () -> Unit
) {
    val enabled = ui.phase == UiPhase.Ready || ui.phase == UiPhase.Done || ui.phase == UiPhase.Error
    val label = when (ui.phase) {
        UiPhase.Loading -> stringResource(R.string.btn_initializing)
        UiPhase.Ready, UiPhase.Done -> stringResource(R.string.btn_speak)
        UiPhase.Synthesizing -> stringResource(R.string.btn_synthesizing)
        UiPhase.Error -> stringResource(R.string.btn_retry)
    }
    Surface(
        onClick = onSpeak,
        enabled = enabled,
        color = palette.accent.copy(alpha = if (enabled) 1f else 0.45f),
        contentColor = palette.accentInk,
        shape = RoundedCornerShape(8.dp),
        modifier = Modifier
            .padding(top = 18.dp)
            .fillMaxWidth()
    ) {
        Box(Modifier.padding(vertical = 11.dp), contentAlignment = Alignment.Center) {
            Text(
                label,
                fontSize = 15.sp,
                fontWeight = FontWeight.SemiBold,
                color = if (enabled) palette.accentInk else palette.ink.copy(alpha = 0.6f)
            )
        }
    }
}

@Composable
private fun PlayButton(palette: com.fx.tinyvocazh.theme.TtsPalette, onClick: () -> Unit) {
    Surface(
        onClick = onClick,
        color = palette.accent,
        shape = CircleShape,
        modifier = Modifier.size(44.dp)
    ) {
        Box(contentAlignment = Alignment.Center) {
            Canvas(modifier = Modifier.size(16.dp)) {
                val p = Path().apply {
                    moveTo(size.width * 0.25f, size.height * 0.15f)
                    lineTo(size.width * 0.85f, size.height * 0.5f)
                    lineTo(size.width * 0.25f, size.height * 0.85f)
                    close()
                }
                drawPath(p, palette.accentInk)
            }
        }
    }
}

@Composable
private fun StopButton(palette: com.fx.tinyvocazh.theme.TtsPalette, onClick: () -> Unit) {
    Surface(
        onClick = onClick,
        color = palette.line,
        shape = CircleShape,
        modifier = Modifier.size(44.dp)
    ) {
        Box(contentAlignment = Alignment.Center) {
            Canvas(modifier = Modifier.size(14.dp)) {
                drawRect(palette.ink)
            }
        }
    }
}
@Composable
private fun StatCell(
    palette: com.fx.tinyvocazh.theme.TtsPalette,
    dt: String,
    dd: String,
    modifier: Modifier = Modifier
) {
    Column(
        modifier = modifier
            .drawTopBorder(palette)
            .padding(top = 8.dp)
    ) {
        Text(dt, fontSize = 12.sp, color = palette.muted)
        Spacer(Modifier.height(2.dp))
        Text(dd, fontSize = 14.sp, fontFamily = FontFamily.Monospace, color = palette.ink)
    }
}

@Composable
private fun FactCell(
    palette: com.fx.tinyvocazh.theme.TtsPalette,
    value: String,
    label: String,
    modifier: Modifier = Modifier
) {
    Column(modifier = modifier.padding(vertical = 14.dp, horizontal = 8.dp)) {
        Text(value, fontSize = 18.sp, fontWeight = FontWeight.SemiBold, fontFamily = FontFamily.Serif, color = palette.ink)
        Text(label, fontSize = 12.sp, color = palette.muted)
    }
}

@Composable
private fun FooterLink(
    palette: com.fx.tinyvocazh.theme.TtsPalette,
    text: String,
    url: String,
    onOpenLink: (String) -> Unit
) {
    Text(
        text,
        fontSize = 14.sp,
        color = palette.ink,
        textDecoration = TextDecoration.Underline,
        modifier = Modifier.clickable { onOpenLink(url) }
    )
}
