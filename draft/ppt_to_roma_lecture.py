"""
ConvRefiner Block Diagram — PowerPoint generator
Run:  python ppt_to_roma_lecture.py
Output: ConvRefiner_BlockDiagram.pptx  (same folder)
Requires: pip install python-pptx
"""

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_CONNECTOR
from lxml import etree
import pptx.oxml.ns as qn_ns

# ── Helpers ───────────────────────────────────────────────────────────────────

def rgb(r, g, b):
    return RGBColor(r, g, b)


def add_box(slide, x, y, w, h, text,
            fill_rgb, text_rgb=None, font_size=11, bold=False):
    if text_rgb is None:
        text_rgb = rgb(255, 255, 255)
    shape = slide.shapes.add_shape(
        1,  # MSO_SHAPE_TYPE.RECTANGLE
        Inches(x), Inches(y), Inches(w), Inches(h)
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_rgb
    shape.line.color.rgb = rgb(60, 60, 60)
    shape.line.width = Pt(1.2)

    tf = shape.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE

    for i, line in enumerate(text.split('\n')):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        run = p.add_run()
        run.text = line
        run.font.size = Pt(font_size)
        run.font.bold = bold
        run.font.color.rgb = text_rgb
    return shape


def add_label(slide, x, y, w, h, text,
              font_size=10, color=None, bold=False, align=PP_ALIGN.CENTER):
    if color is None:
        color = rgb(30, 30, 30)
    txBox = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = txBox.text_frame
    tf.word_wrap = True
    for i, line in enumerate(text.split('\n')):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        run = p.add_run()
        run.text = line
        run.font.size = Pt(font_size)
        run.font.bold = bold
        run.font.color.rgb = color
    return txBox


def add_arrow(slide, x1, y1, x2, y2,
              color=None, width=Pt(1.8)):
    if color is None:
        color = rgb(60, 60, 60)
    conn = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT,
        Inches(x1), Inches(y1), Inches(x2), Inches(y2)
    )
    conn.line.color.rgb = color
    conn.line.width = width
    ln = conn.line._ln
    # arrowhead at end
    head = etree.SubElement(ln, qn_ns.qn('a:headEnd'))
    head.set('type', 'arrow')
    head.set('w', 'med')
    head.set('len', 'med')
    tail = etree.SubElement(ln, qn_ns.qn('a:tailEnd'))
    tail.set('type', 'none')
    return conn


# ── Colour palette ────────────────────────────────────────────────────────────
C_INPUT  = rgb(41,  98,  171)   # blue   — input tensors
C_OP     = rgb(30, 130,  80)    # green  — operations
C_EMBD   = rgb(20, 140, 160)    # teal   — embedding
C_CAT    = rgb(200, 120,  20)   # orange — concat
C_CONV   = rgb(170,  50,  30)   # red    — conv blocks
C_OUT    = rgb(110,  40, 160)   # purple — outputs
C_UPDATE = rgb(50,   50,  50)   # dark   — decoder update bar
C_TITLE  = rgb(20,   20,  20)

# ── Slide setup ───────────────────────────────────────────────────────────────
prs = Presentation()
prs.slide_width  = Inches(16)
prs.slide_height = Inches(9)

slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank

# ── Title ─────────────────────────────────────────────────────────────────────
add_label(slide, 0.3, 0.08, 15, 0.5,
          "RoMa — ConvRefiner  Forward Pass  Block Diagram",
          font_size=22, bold=True, color=C_TITLE)

# ─────────────────────────────────────────────────────────────────────────────
#  ROW 1 — Inputs   y = 0.85
# ─────────────────────────────────────────────────────────────────────────────
Y1 = 0.85
BOX_H = 0.72

add_box(slide, 0.20, Y1, 2.20, BOX_H,
        "f1\nimage1 features\n(B, C, H, W)",              C_INPUT, font_size=10)

add_box(slide, 2.70, Y1, 2.20, BOX_H,
        "f2\nimage2 features\n(B, C, H, W)",              C_INPUT, font_size=10)

add_box(slide, 5.20, Y1, 2.60, BOX_H,
        "flow  (current warp)\n(B, 2, H, W)\nvalues ∈ [-1, 1]", C_INPUT, font_size=10)

add_box(slide, 8.10, Y1, 2.20, BOX_H,
        "logits\ncurrent certainty\n(B, 1, H, W)",        C_INPUT, font_size=10)

# ─────────────────────────────────────────────────────────────────────────────
#  ROW 2 — Feature operations   y = 2.20
# ─────────────────────────────────────────────────────────────────────────────
Y2 = 2.20

add_box(slide, 0.20, Y2, 2.50, BOX_H,
        "grid_sample(f2, flow)\n→  x_hat\n(B, C, H, W)",  C_OP, font_size=10)

add_box(slide, 3.10, Y2, 2.50, BOX_H,
        "flow − identity_grid\n→  in_displacement\n(B, 2, H, W)", C_OP, font_size=10)

add_box(slide, 5.90, Y2, 2.50, BOX_H,
        "disp_emb  [1×1 Conv]\n2 → D  channels\n→  emb_displacement\n(B, D, H, W)",
        C_EMBD, font_size=9)

add_box(slide, 8.70, Y2, 2.80, BOX_H,
        "local_correlation\nradius r  →  (2r+1)² scores\naround flow prediction in f2\n(B, (2r+1)², H, W)",
        C_OP, font_size=9)

# ── Arrow colours (one per arrow, 20 total) ───────────────────────────────────
A = [
    rgb(220,  50,  50),   #  0  f1        → grid_sample
    rgb(255, 140,   0),   #  1  f2        → grid_sample
    rgb(34,  139,  34),   #  2  flow      → grid_sample
    rgb(30,  144, 255),   #  3  flow      → in_displacement
    rgb(148,   0, 211),   #  4  in_disp   → disp_emb
    rgb(255,  20, 147),   #  5  f1        → local_corr
    rgb(0,   206, 209),   #  6  f2        → local_corr
    rgb(255, 215,   0),   #  7  flow      → local_corr
    rgb(0,   128,   0),   #  8  x_hat     → concat
    rgb(100, 149, 237),   #  9  emb_disp  → concat
    rgb(210, 105,  30),   # 10  local_corr→ concat
    rgb(220,  20,  60),   # 11  logits    → concat
    rgb(70,  130, 180),   # 12  f1 direct → concat
    rgb(50,  205,  50),   # 13  concat    → block1
    rgb(255, 165,   0),   # 14  block1    → hidden_blocks
    rgb(138,  43, 226),   # 15  hidden    → out_conv
    rgb(0,   191, 255),   # 16  out       → delta_flow
    rgb(255,  69,   0),   # 17  out       → delta_certainty
    rgb(60,  179, 113),   # 18  delta_flow→ update
    rgb(199,  21, 133),   # 19  delta_cert→ update
]

# arrows  ROW1 → ROW2  (flipped: arrowhead now at source side)
#  f1, f2, flow → grid_sample
add_arrow(slide, 1.45, Y2,          1.30, Y1+BOX_H,  color=A[0])
add_arrow(slide, 1.45, Y2,          3.80, Y1+BOX_H,  color=A[1])
add_arrow(slide, 1.45, Y2,          6.50, Y1+BOX_H,  color=A[2])
#  flow → in_displacement
add_arrow(slide, 4.35, Y2,          6.50, Y1+BOX_H,  color=A[3])
#  in_displacement → disp_emb
add_arrow(slide, 5.90, Y2+BOX_H*0.5, 4.35, Y2+BOX_H*0.5, color=A[4])
#  f1, f2, flow → local_corr
add_arrow(slide, 10.10, Y2,         1.30, Y1+BOX_H,  color=A[5])
add_arrow(slide, 10.10, Y2,         3.80, Y1+BOX_H,  color=A[6])
add_arrow(slide, 10.10, Y2,         6.50, Y1+BOX_H,  color=A[7])

# ─────────────────────────────────────────────────────────────────────────────
#  ROW 3 — Concatenation   y = 3.60
# ─────────────────────────────────────────────────────────────────────────────
Y3 = 3.60

add_box(slide, 1.00, Y3, 10.00, 0.80,
        "Concatenate   →   d  =  [ f1  |  x_hat  |  emb_displacement  |  local_corr  |  logits ]\n"
        "shape:  (B,   C + C + D + (2r+1)² + 1,   H,  W)",
        C_CAT, font_size=11, bold=True)

# arrows ROW2 → concat (flipped)
add_arrow(slide, 3.50, Y3,   1.45,  Y2+BOX_H,  color=A[8])   # x_hat
add_arrow(slide, 6.50, Y3,   7.15,  Y2+BOX_H,  color=A[9])   # emb_displacement
add_arrow(slide, 8.50, Y3,   10.10, Y2+BOX_H,  color=A[10])  # local_corr
add_arrow(slide, 9.20, Y3,   9.20,  Y1+BOX_H,  color=A[11])  # logits (direct)
add_arrow(slide, 2.20, Y3,   1.30,  Y1+BOX_H,  color=A[12])  # f1 (direct)

# ─────────────────────────────────────────────────────────────────────────────
#  ROW 4 — Conv blocks   y = 5.00
# ─────────────────────────────────────────────────────────────────────────────
Y4 = 5.00

add_box(slide, 0.50, Y4, 4.30, 0.90,
        "block1\nConv(k×k, pad=k//2)  →  BN  →  ReLU  →  Conv(1×1)\nin_dim  →  hidden_dim",
        C_CONV, font_size=10)

add_box(slide, 5.20, Y4, 5.00, 0.90,
        "hidden_blocks  × N\nConv(k×k, pad=k//2)  →  BN  →  ReLU  →  Conv(1×1)\nhidden_dim  →  hidden_dim",
        C_CONV, font_size=10)

add_arrow(slide, 6.00, Y4,        6.00,  Y3+0.80,  color=A[13])  # concat → block1
add_arrow(slide, 5.20, Y4+0.45,   4.80,  Y4+0.45,  color=A[14])  # block1 → hidden_blocks

# ─────────────────────────────────────────────────────────────────────────────
#  ROW 5 — out_conv   y = 6.50
# ─────────────────────────────────────────────────────────────────────────────
Y5 = 6.50

add_box(slide, 3.50, Y5, 4.50, 0.70,
        "out_conv  [1×1 Conv]\nhidden_dim  →  3  channels  (dx, dy, certainty_logit)",
        C_CONV, font_size=10)

add_arrow(slide, 6.80, Y5,   7.70, Y4+0.90,  color=A[15])  # hidden_blocks → out_conv

# ─────────────────────────────────────────────────────────────────────────────
#  ROW 6 — Outputs   y = 7.60
# ─────────────────────────────────────────────────────────────────────────────
Y6 = 7.60

add_box(slide, 1.20, Y6, 3.50, 0.70,
        "delta_flow\n(B, 2, H, W)   residual warp correction",
        C_OUT, font_size=10, bold=True)

add_box(slide, 6.80, Y6, 3.50, 0.70,
        "delta_certainty\n(B, 1, H, W)   confidence update",
        C_OUT, font_size=10, bold=True)

add_arrow(slide, 2.95, Y6,   5.75, Y5+0.70,  color=A[16])  # out → delta_flow
add_arrow(slide, 8.55, Y6,   5.75, Y5+0.70,  color=A[17])  # out → delta_certainty

# ─────────────────────────────────────────────────────────────────────────────
#  ROW 7 — Decoder update bar   y = 8.55
# ─────────────────────────────────────────────────────────────────────────────
Y7 = 8.50

add_box(slide, 1.20, Y7, 9.10, 0.42,
        "Decoder update:   flow ← flow + delta_flow / refine_init     |     certainty ← certainty + delta_certainty",
        C_UPDATE, font_size=10, bold=True)

add_arrow(slide, 4.00, Y7,   2.95, Y6+0.70,  color=A[18])  # delta_flow → update
add_arrow(slide, 7.50, Y7,   8.55, Y6+0.70,  color=A[19])  # delta_certainty → update

# ─────────────────────────────────────────────────────────────────────────────
#  Legend   x = 12.0
# ─────────────────────────────────────────────────────────────────────────────
LX = 12.20
add_label(slide, LX, 0.85, 3.5, 0.40, "Legend", font_size=13, bold=True, color=C_TITLE)
legend_items = [
    (C_INPUT, "Input tensor"),
    (C_OP,    "Feature operation"),
    (C_EMBD,  "Embedding (1×1 Conv)"),
    (C_CAT,   "Concatenation"),
    (C_CONV,  "Conv block"),
    (C_OUT,   "Output tensor"),
    (C_UPDATE,"Decoder update"),
]
for i, (col, label) in enumerate(legend_items):
    ly = 1.40 + i * 0.55
    add_box(slide,  LX,       ly, 0.90, 0.38, "", col, font_size=1)
    add_label(slide, LX+1.0, ly, 2.60, 0.38, label, font_size=10, color=C_TITLE)

# ─────────────────────────────────────────────────────────────────────────────
#  Save
# ─────────────────────────────────────────────────────────────────────────────
import os
out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "ConvRefiner_BlockDiagram.pptx")
prs.save(out_path)
print(f"Saved → {out_path}")
