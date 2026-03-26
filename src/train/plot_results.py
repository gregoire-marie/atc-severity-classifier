from pathlib import Path
import csv

project_dir = Path(__file__).resolve().parent.parent.parent
latest = sorted(Path(f'{project_dir}/outputs/transformer').glob('run_*'), key=lambda p: p.stat().st_mtime, reverse=True)[0]
csv_path = latest / 'confusion_matrix_test.csv'
svg_path = latest / 'confusion_matrix_test.svg'

with csv_path.open('r', encoding='utf-8') as f:
    rows = list(csv.reader(f))

labels = rows[0][1:]
matrix = [[int(x) for x in r[1:]] for r in rows[1:]]
n = len(labels)
max_val = max((max(r) for r in matrix), default=0)

# Layout
cell = 92
left = 150
top = 110
right_pad = 60
bottom = 90
width = left + n * cell + right_pad
height = top + n * cell + bottom

def blend(v: float):
    # light -> dark blue
    c0 = (235, 245, 255)
    c1 = (8, 69, 148)
    r = int(c0[0] + (c1[0] - c0[0]) * v)
    g = int(c0[1] + (c1[1] - c0[1]) * v)
    b = int(c0[2] + (c1[2] - c0[2]) * v)
    return f"#{r:02x}{g:02x}{b:02x}"

parts = []
parts.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">')
parts.append('<rect width="100%" height="100%" fill="white"/>')
parts.append('<style> text { font-family: -apple-system, Segoe UI, Roboto, Arial, sans-serif; } </style>')
parts.append(f'<text x="{width/2}" y="42" text-anchor="middle" font-size="24" font-weight="700">Confusion Matrix (Test)</text>')

# Axis titles
parts.append(f'<text x="{left + (n*cell)/2}" y="{height-22}" text-anchor="middle" font-size="16" fill="#111">Predicted label</text>')
parts.append(f'<text x="28" y="{top + (n*cell)/2}" text-anchor="middle" transform="rotate(-90 28 {top + (n*cell)/2})" font-size="16" fill="#111">True label</text>')

# Labels top and left
for j, lab in enumerate(labels):
    x = left + j * cell + cell / 2
    parts.append(f'<text x="{x}" y="82" text-anchor="middle" font-size="13" fill="#111">{lab}</text>')

for i, lab in enumerate(labels):
    y = top + i * cell + cell / 2 + 5
    parts.append(f'<text x="{left-14}" y="{y}" text-anchor="end" font-size="13" fill="#111">{lab}</text>')

# Cells
for i, row in enumerate(matrix):
    for j, value in enumerate(row):
        norm = (value / max_val) if max_val else 0.0
        fill = blend(norm)
        x = left + j * cell
        y = top + i * cell
        parts.append(f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" fill="{fill}" stroke="#ffffff" stroke-width="2"/>')
        text_color = '#ffffff' if norm > 0.55 else '#111111'
        parts.append(f'<text x="{x + cell/2}" y="{y + cell/2 + 6}" text-anchor="middle" font-size="26" font-weight="700" fill="{text_color}">{value}</text>')

# Border around matrix
parts.append(f'<rect x="{left}" y="{top}" width="{n*cell}" height="{n*cell}" fill="none" stroke="#d1d5db" stroke-width="1"/>')

# Simple legend
legend_x = left + n*cell + 16
legend_y = top
legend_h = n * cell
steps = 120
for k in range(steps):
    frac = k / (steps - 1)
    y = legend_y + (1 - frac) * legend_h
    parts.append(f'<rect x="{legend_x}" y="{y}" width="18" height="{legend_h/steps + 1}" fill="{blend(frac)}" stroke="none"/>')
parts.append(f'<rect x="{legend_x}" y="{legend_y}" width="18" height="{legend_h}" fill="none" stroke="#d1d5db" stroke-width="1"/>')
parts.append(f'<text x="{legend_x+26}" y="{legend_y+4}" font-size="12" fill="#111">{max_val}</text>')
parts.append(f'<text x="{legend_x+26}" y="{legend_y+legend_h}" font-size="12" fill="#111">0</text>')

parts.append('</svg>')
svg_path.write_text('\n'.join(parts), encoding='utf-8')
print(svg_path)