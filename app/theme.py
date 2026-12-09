"""Visual theme for the demo: quiet graphite neutrals, one off-white/near-black primary action,
and type that covers Latin, Cyrillic, Devanagari and Han text.

The colour lives in the annotated text (entity marks), not in the chrome.
"""

from __future__ import annotations

from pathlib import Path

import gradio as gr

CSS_PATH = Path(__file__).with_name("style.css")

# Entity mark colours: toned down so they sit inside the neutral ramp in both light and dark mode.
ENTITY_COLORS = {"Person": "#d9a05b", "Organisation": "#8fb08a", "Location": "#6fa3c7"}

_SANS = [
    gr.themes.GoogleFont("IBM Plex Sans"),
    "Noto Sans",
    "Noto Sans Devanagari",
    "Noto Sans SC",
    "Microsoft YaHei",
    "system-ui",
    "sans-serif",
]
_MONO = [gr.themes.GoogleFont("IBM Plex Mono"), "ui-monospace", "Consolas", "monospace"]

# Graphite ramp (light / dark).
_HAIRLINE_LIGHT = "rgba(23, 23, 23, 0.08)"
_HAIRLINE_DARK = "rgba(237, 237, 237, 0.08)"


def build_theme() -> gr.themes.Base:
    return gr.themes.Base(
        primary_hue=gr.themes.colors.neutral,
        secondary_hue=gr.themes.colors.neutral,
        neutral_hue=gr.themes.colors.zinc,
        radius_size=gr.themes.sizes.radius_md,
        font=_SANS,
        font_mono=_MONO,
    ).set(
        body_background_fill="#fafafa",
        body_background_fill_dark="#141415",
        body_text_color="#171717",
        body_text_color_dark="#ededed",
        body_text_color_subdued="#737373",
        body_text_color_subdued_dark="#85858b",
        block_background_fill="#ffffff",
        block_background_fill_dark="#19191b",
        block_border_color=_HAIRLINE_LIGHT,
        block_border_color_dark=_HAIRLINE_DARK,
        block_border_width="1px",
        block_radius="12px",
        block_shadow="none",
        block_shadow_dark="none",
        block_label_background_fill="transparent",
        block_label_background_fill_dark="transparent",
        block_label_text_color="#737373",
        block_label_text_color_dark="#85858b",
        block_label_border_width="0px",
        block_title_text_weight="500",
        input_background_fill="#f4f4f5",
        input_background_fill_dark="#232325",
        input_border_color=_HAIRLINE_LIGHT,
        input_border_color_dark=_HAIRLINE_DARK,
        input_border_color_focus="#a1a1a6",
        input_border_color_focus_dark="#85858b",
        input_shadow="none",
        input_shadow_dark="none",
        input_shadow_focus="none",
        input_shadow_focus_dark="none",
        border_color_primary=_HAIRLINE_LIGHT,
        border_color_primary_dark=_HAIRLINE_DARK,
        button_large_radius="8px",
        button_medium_radius="8px",
        button_small_radius="6px",
        button_primary_background_fill="#171717",
        button_primary_background_fill_hover="#2e2e30",
        button_primary_background_fill_dark="#ededed",
        button_primary_background_fill_hover_dark="#d4d4d8",
        button_primary_text_color="#ffffff",
        button_primary_text_color_dark="#141415",
        button_primary_border_color="transparent",
        button_primary_border_color_dark="transparent",
        button_secondary_background_fill="#f4f4f5",
        button_secondary_background_fill_dark="#232325",
        button_secondary_background_fill_hover="#e4e4e7",
        button_secondary_background_fill_hover_dark="#2c2c2f",
        button_secondary_text_color="#171717",
        button_secondary_text_color_dark="#ededed",
        button_secondary_border_color=_HAIRLINE_LIGHT,
        button_secondary_border_color_dark=_HAIRLINE_DARK,
        table_border_color=_HAIRLINE_LIGHT,
        table_border_color_dark=_HAIRLINE_DARK,
        table_even_background_fill="#ffffff",
        table_even_background_fill_dark="#19191b",
        table_odd_background_fill="#fafafa",
        table_odd_background_fill_dark="#1d1d1f",
    )
