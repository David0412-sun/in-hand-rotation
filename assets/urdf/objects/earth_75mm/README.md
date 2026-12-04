# 75 mm 实验地球纹理

`earth.png` 是 2048 × 1024 的 RGB 等距柱状投影地图。上端为北极，中央经线为 0°，左右接缝为 180°。陆地轮廓来自 Natural Earth v5.1.2 的 1:110m Land 数据。绿地、蓝海及 15° 经纬网为本项目配色，30° 间隔的经纬数字用于给开阔洋面增加辨识线索。这是本项目用于仿真的地图纹理。

[原始陆地矢量](https://github.com/nvkelso/natural-earth-vector/blob/v5.1.2/geojson/ne_110m_land.geojson) · [Natural Earth 公共领域说明](https://www.naturalearthdata.com/about/terms-of-use/)

<details>
<summary>重制同一张纹理</summary>

在本目录使用 Python 3、Pillow 10.0.1 和 DejaVu Sans。先下载矢量，再将下方 Python 代码保存到临时目录并执行。

```bash
curl -fL https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/geojson/ne_110m_land.geojson -o /tmp/earth-land.geojson
python /tmp/earth-render.py /tmp/earth-land.geojson earth.png
```

原始 GeoJSON 的 SHA256 为 `9e0729ee253ca7d7a5c4ae9395fb1902264c5377c52e224d13dd85010e2835d9`。生成时 DejaVuSans.ttf 的 SHA256 为 `437a5ecec2ec177cba9284cbffc56055311347f3e9fe4f2b4b40323d0290a6db`。本次 PNG 的 SHA256 为 `feb785db43cf8a5f2f3f5feb9a44e5648f265bce874308064d8a80bf74066c7c`。

```python
import json
import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

W, H, S = 2048, 1024, 2
w, h = W * S, H * S
def pixel(lon, lat):
    return round((lon + 180) * w / 360), round((90 - lat) * h / 180)

ocean, land = "#26759A", "#A0B864"
mask = Image.new("L", (w, h), 0)
pen = ImageDraw.Draw(mask)
for feature in json.loads(Path(sys.argv[1]).read_text())["features"]:
    for i, ring in enumerate(feature["geometry"]["coordinates"]):
        pen.polygon([pixel(lon, lat) for lon, lat in ring], fill=255 if i == 0 else 0)
im = Image.composite(Image.new("RGB", mask.size, land), Image.new("RGB", mask.size, ocean), mask)
draw = ImageDraw.Draw(im, "RGBA")
for lon in range(-180, 181, 15):
    draw.line((pixel(lon, -90), pixel(lon, 90)), fill=(222, 241, 229, 108), width=S)
for lat in range(-75, 76, 15):
    draw.line((pixel(-180, lat), pixel(180, lat)), fill=(222, 241, 229, 108), width=S)
font = ImageFont.truetype("DejaVuSans.ttf", 11 * S)
for lon in range(-150, 151, 30):
    for lat in range(-60, 61, 30):
        x, y = pixel(lon, lat)
        text = f"{abs(lon)}{'W' if lon < 0 else 'E' if lon > 0 else ''} {abs(lat)}{'S' if lat < 0 else 'N' if lat > 0 else ''}"
        draw.text((x + 4*S, y + 2*S), text, font=font, fill=(18, 48, 64, 245))
out = im.resize((W, H), Image.Resampling.LANCZOS)
out.save(sys.argv[2], optimize=True)
```

</details>
