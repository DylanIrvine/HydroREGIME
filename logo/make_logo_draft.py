# writes the first draft of HydroREGIME_hex.svg and HydroREGIME_icon.svg from HydroSTITCH_hex.svg
# (same teal surface water background, contours, rim and title font), then renders the pngs.
# needs rsvg-convert and the Titillium Web font installed.
# run from this folder: python make_logo_draft.py path/to/HydroSTITCH_hex.svg

import subprocess
import sys

import numpy as np

src = open(sys.argv[1] if len(sys.argv) > 1 else '../../logos/HydroSTITCH_hex.svg').read()
head = src.split('<g\n     id="layer-rim"')[0].replace('HydroSTITCH_hex.svg', 'HydroREGIME_hex.svg')

rim = '''  <g
     id="layer-rim"
     inkscape:groupmode="layer"
     inkscape:label="Rim">
    <polygon
       id="rim"
       points="433.0,12.0 855.6,256.0 855.6,744.0 433.0,988.0 10.4,744.0 10.4,256.0"
       fill="none"
       stroke="#C9CED6"
       style="stroke-width:5" />
  </g>
'''

# a hydrograph of three events on a seasonal baseflow, and the baseflow under it (Eckhardt filter)
x0, x1, ybase, ytop = 160.0, 725.0, 715.0, 395.0
n = 400
t = np.linspace(0, 1, n)
base = 0.10 + 0.22 * np.exp(-((t - 0.42) / 0.30) ** 2)
q = base.copy()
for c, h, w in ((0.17, 0.55, 0.018), (0.38, 1.0, 0.022), (0.60, 0.72, 0.020), (0.80, 0.35, 0.016)):
    rise = np.clip((t - c) / w, 0, None)
    q += h * np.where(t < c, np.exp(-((t - c) / (w * 0.6)) ** 2), np.exp(-rise / 2.2))
b = np.empty(n)
b[0] = q[0]
a, bfimax = 0.985, 0.6
for k in range(1, n):
    b[k] = min(((1 - bfimax) * a * b[k - 1] + (1 - a) * bfimax * q[k]) / (1 - a * bfimax), q[k])
scale = (ybase - ytop) / q.max()
X = x0 + t * (x1 - x0)
Yq, Yb = ybase - q * scale, ybase - b * scale


def path(xs, ys):
    return 'M ' + ' L '.join(f'{x:.1f},{y:.1f}' for x, y in zip(xs, ys))


icon = ['  <g\n     id="layer-icon"\n     inkscape:groupmode="layer"\n     inkscape:label="Icon">']
icon.append('    <path id="axes" style="fill:none;stroke:#ffffff;stroke-width:5.7" d="M 143,380 V 728.6 H 740" />')
area = path(X, Yb) + f' L {x1:.1f},{ybase:.1f} L {x0:.1f},{ybase:.1f} Z'
icon.append(f'    <path id="baseflow_area" style="fill:#efbd47;fill-opacity:0.35;stroke:none" d="{area}" />')
icon.append(f'    <path id="baseflow" style="fill:none;stroke:#efbd47;stroke-width:14;stroke-linecap:round;stroke-linejoin:round" d="{path(X, Yb)}" />')
icon.append(f'    <path id="hydrograph" style="fill:none;stroke:#ffffff;stroke-width:16;stroke-linecap:round;stroke-linejoin:round" d="{path(X, Yq)}" />')
icon.append('  </g>')

text = '''  <g
     id="layer-text"
     inkscape:groupmode="layer"
     inkscape:label="Text">
    <text
       id="title"
       x="433.0"
       y="285.0"
       text-anchor="middle"
       font-family="'Titillium Web', sans-serif"
       font-weight="400"
       font-size="108"
       fill="#F2F4F7">HydroREGIME</text>
  </g>
</svg>
'''
open('HydroREGIME_hex.svg', 'w').write(head + rim + '\n'.join(icon) + '\n' + text)
ic = '\n'.join(icon).replace('inkscape:label="Icon">', 'inkscape:label="Icon"\n     transform="translate(0,-90)">', 1)
open('HydroREGIME_icon.svg', 'w').write(head + rim + ic + '\n</svg>\n')

subprocess.run(['rsvg-convert', '-w', '1732', '-h', '2000', 'HydroREGIME_hex.svg', '-o', 'HydroREGIME_logo.png'], check=True)
subprocess.run(['rsvg-convert', '-w', '443', '-h', '512', 'HydroREGIME_icon.svg', '-o', 'HydroREGIME_icon_tall.png'], check=True)

# square icon for the browser tab, and a grey badge for the figure watermark
from PIL import Image, ImageOps

tall = Image.open('HydroREGIME_icon_tall.png').convert('RGBA')
square = Image.new('RGBA', (512, 512), (0, 0, 0, 0))
square.paste(tall, ((512 - tall.width) // 2, 0), tall)
square.save('HydroREGIME_icon.png')
badge = tall.resize((139, 160), Image.LANCZOS)
grey = ImageOps.grayscale(badge.convert('RGB')).convert('RGBA')
grey.putalpha(badge.getchannel('A'))
grey.save('HydroREGIME_badge.png')
import os
os.remove('HydroREGIME_icon_tall.png')
