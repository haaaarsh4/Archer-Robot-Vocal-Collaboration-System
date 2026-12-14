#!/usr/bin/env python3

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parents[1] / "build" / "icon.png"
SIZE = 1024


def find_font() -> ImageFont.FreeTypeFont:
    candidates = [
        "/usr/share/fonts/truetype/noto/NotoSansCanadianAboriginal-Regular.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCanadianAboriginal-Regular.otf",
        "/System/Library/Fonts/Supplemental/NotoSansCanadianAboriginal-Regular.ttf",
        "C:/Windows/Fonts/NotoSansCanadianAboriginal-Regular.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, int(SIZE * 0.62))
    for path in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                 "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
                 "C:/Windows/Fonts/arialbd.ttf"):
        if Path(path).exists():
            return ImageFont.truetype(path, int(SIZE * 0.62))
    return ImageFont.load_default()

def main() -> int:
    image = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)

    radius = int(SIZE * 0.22)
    draw.rounded_rectangle(
        [(0, 0), (SIZE - 1, SIZE - 1)],
        radius=radius,
        fill=(18, 15, 12, 255),
        outline=(94, 72, 48, 255),
        width=max(2, SIZE // 128),
    )
    glow = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(glow)
    gdraw.ellipse(
        [(SIZE * 0.18, SIZE * 0.18), (SIZE * 0.82, SIZE * 0.82)],
        fill=(198, 158, 104, 60),
    )
    image.alpha_composite(glow.filter(__import__("PIL.ImageFilter", fromlist=["GaussianBlur"]).GaussianBlur(48)))

    font = find_font()
    text = "ᐊ"
    box = draw.textbbox((0, 0), text, font=font)
    width, height = box[2] - box[0], box[3] - box[1]
    draw.text(
        ((SIZE - width) / 2 - box[0], (SIZE - height) / 2 - box[1]),
        text,
        font=font,
        fill=(232, 220, 198, 255),
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    image.save(OUT)
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
