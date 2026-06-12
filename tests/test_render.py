from pathlib import Path

from PIL import ImageFont

from pipeline.render import _wrap_text


def test_wrap_text_splits_long_word_to_fit_width():
    font_path = Path("C:/Windows/Fonts/arial.ttf")
    if not font_path.exists():
        font_path = Path("C:/Windows/Fonts/segoeui.ttf")
    font = ImageFont.truetype(str(font_path), 16)

    lines = _wrap_text("supercalifragilistic", font, 40)

    assert len(lines) > 1
    assert all((font.getbbox(line)[2] - font.getbbox(line)[0]) <= 40 for line in lines)
