from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class PositionStyle:
    x: float = 0.5
    y: float = 0.72
    anchor: str = "center"


@dataclass(frozen=True)
class CaptionStyle:
    name: str = "cutclip-classic"
    font: str = "Arial Black"
    font_size: int = 70
    primary_color: str = "&H00FFFFFF"
    active_color: str = "&H0000FF00"
    outline_color: str = "&H00000000"
    background_color: str = "&H90000000"
    outline: int = 5
    shadow: int = 2
    bold: bool = True
    position: PositionStyle = field(default_factory=PositionStyle)
    margin_v: int = 260
    words_per_phrase: int = 4
    active_scale: int = 130
    uppercase: bool = True
    enabled: bool = True

    @property
    def position_x(self) -> int:
        return round(self.position.x * 1080)

    @property
    def position_y(self) -> int:
        return round(self.position.y * 1920)


@dataclass(frozen=True)
class TitleStyle:
    name: str = "masked"
    font: str = "Arial Black"
    font_size: int = 48
    position: PositionStyle = field(default_factory=lambda: PositionStyle(y=0.18))
    max_width: int = 800
    box_padding_x: int = 35
    box_padding_y: int = 25
    line_spacing: int = 16
    corner_radius: int = 22
    duration: float = 3.5
    enabled: bool = True
    mode: str = "all"
    top_n: int = 5
    uppercase: bool = True
    video_through_text: bool = True
    box_color: tuple[int, int, int, int] = (255, 255, 255, 255)

    @property
    def position_x(self) -> float:
        return self.position.x

    @property
    def position_y(self) -> float:
        return self.position.y


@dataclass(frozen=True)
class CompositionStyle:
    caption: CaptionStyle = field(default_factory=CaptionStyle)
    title: TitleStyle = field(default_factory=TitleStyle)


CAPTION_PRESETS = {
    "cutclip-classic": CaptionStyle(),
    "clean": CaptionStyle(name="clean", font="Arial", font_size=64, active_color="&H00FFFFFF", outline=3, shadow=0, position_y=1660, margin_v=220),
    "highlight": CaptionStyle(name="highlight", font="Arial Black", font_size=74, active_color="&H0000FFFF", outline=5, active_scale=125),
}

TITLE_PRESETS = {
    "masked": TitleStyle(),
    "minimal": TitleStyle(name="minimal", font="Arial", font_size=54, duration=3.0, box_padding_x=25, box_padding_y=18),
}


def _position_from_dict(value: Any, default: PositionStyle) -> PositionStyle:
    data = value if isinstance(value, dict) else {}
    return PositionStyle(
        x=float(data.get("x", default.x)),
        y=float(data.get("y", default.y)),
        anchor=str(data.get("anchor", default.anchor)),
    )


def composition_style_from_dict(value: dict[str, Any] | None) -> CompositionStyle:
    value = value or {}
    caption_data = dict(value.get("caption") or value.get("captions") or {})
    title_data = dict(value.get("title") or {})
    caption_preset = CAPTION_PRESETS.get(str(value.get("caption_preset", "cutclip-classic")), CAPTION_PRESETS["cutclip-classic"])
    title_preset = TITLE_PRESETS.get(str(value.get("title_preset", "masked")), TITLE_PRESETS["masked"])

    caption_position = _position_from_dict(caption_data.pop("position", None), caption_preset.position)
    title_position = _position_from_dict(title_data.pop("position", None), title_preset.position)
    if "active_color" in caption_data:
        hex_color = str(caption_data["active_color"]).lstrip("#")
        if len(hex_color) == 6:
            caption_data["active_color"] = f"&H00{hex_color[4:6]}{hex_color[2:4]}{hex_color[0:2]}"
    caption_data["position"] = caption_position
    title_data["position"] = title_position
    return CompositionStyle(
        caption=CaptionStyle(**{**caption_preset.__dict__, **caption_data}),
        title=TitleStyle(**{**title_preset.__dict__, **title_data}),
    )
