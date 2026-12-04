"""Builds samples/physics_notes.pdf, the 6-page document used by the demo and the evaluation.

Pages 2 (table) and 3 (bar chart) hold their data only as images, and page 5 is a "scanned" photo of a
page with a shadow and no text layer, so answering about them needs the vision model (and OpenCV).
"""
import io
from pathlib import Path

import pymupdf as fitz  # PyMuPDF
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFilter, ImageFont  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "samples" / "physics_notes.pdf"
W, H = 595, 842          # A4 in points
MARGIN = 56


def text_page(doc, title, paragraphs):
    page = doc.new_page(width=W, height=H)
    page.insert_textbox(fitz.Rect(MARGIN, 60, W - MARGIN, 110), title, fontsize=20, fontname="hebo")
    y = 120
    for para in paragraphs:
        rect = fitz.Rect(MARGIN, y, W - MARGIN, H - MARGIN)
        page.insert_textbox(rect, para, fontsize=12, fontname="helv", lineheight=1.4)
        y += 18 * (1 + para.count("\n") + len(para) // 80) + 12
    return page


def figure_png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def table_image() -> bytes:
    rows = [["Water", "1000"], ["Aluminium", "2700"], ["Iron", "7874"], ["Copper", "8960"],
            ["Lead", "11340"], ["Gold", "19300"]]
    fig, ax = plt.subplots(figsize=(5, 2.8))
    ax.axis("off")
    table = ax.table(cellText=rows, colLabels=["Material", "Density (kg/m³)"], loc="center", cellLoc="center")
    table.scale(1, 1.6)
    table.set_fontsize(12)
    return figure_png(fig)


def chart_image() -> bytes:
    months, rain = ["June", "July", "August", "September"], [580, 890, 520, 270]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    bars = ax.bar(months, rain, color=["#4C72B0", "#DD8452", "#55A868", "#C44E52"])
    ax.bar_label(bars, labels=[f"{r} mm" for r in rain], padding=3)
    ax.set_ylabel("Rainfall (mm)")
    ax.set_ylim(0, 1000)
    ax.set_title("Average monthly rainfall at the field station")
    return figure_png(fig)


def scanned_page_image() -> Image.Image:
    """A page 'photographed' with uneven lighting: dark shadow on one side, slight blur and rotation."""
    img = Image.new("L", (1240, 1754), 250)
    draw = ImageDraw.Draw(img)
    try:
        title_font, font = ImageFont.truetype("arial.ttf", 56), ImageFont.truetype("arial.ttf", 38)
    except OSError:
        title_font = font = ImageFont.load_default()
    draw.text((110, 140), "Laboratory safety rules", font=title_font, fill=20)
    rules = ["1. Wear safety goggles at all times.",
             "2. Never pipette by mouth.",
             "3. Report every spill to the lab assistant immediately.",
             "4. The fire extinguisher is next to the main door.",
             "5. Wash your hands before leaving the laboratory."]
    for i, rule in enumerate(rules):
        draw.text((110, 300 + i * 90), rule, font=font, fill=30)
    shade = np.tile(np.linspace(0.45, 1.0, img.width), (img.height, 1))       # shadow from the left
    arr = (np.array(img, dtype=np.float32) * shade).clip(0, 255).astype(np.uint8)
    photo = Image.fromarray(arr).rotate(1.2, fillcolor=120).filter(ImageFilter.GaussianBlur(1.2))
    return photo


def main():
    doc = fitz.open()
    text_page(doc, "1. Kinematics: equations of motion", [
        "For motion in a straight line with constant acceleration:",
        "    v = u + a t\n    s = u t + (1/2) a t^2\n    v^2 = u^2 + 2 a s",
        "Symbols: u is the initial velocity (m/s), v the final velocity (m/s), a the acceleration (m/s^2), "
        "t the time (s) and s the displacement (m).",
        "Worked example: a car starts from rest and accelerates uniformly at 3 m/s^2 for 8 s. "
        "Its final speed is 24 m/s and it travels 96 m.",
    ])
    p = text_page(doc, "2. Densities of common materials", ["Measured at 20 °C. Density = mass / volume."])
    p.insert_image(fitz.Rect(MARGIN, 170, W - MARGIN, 470), stream=table_image())
    p = text_page(doc, "3. Rainfall during the monsoon", ["Figure 1 shows the monsoon rainfall measured "
                                                           "at the field station (illustrative data)."])
    p.insert_image(fitz.Rect(MARGIN, 180, W - MARGIN, 520), stream=chart_image())
    text_page(doc, "4. Ohm's law and resistors", [
        "Ohm's law: V = I R, where V is the voltage (V), I the current (A) and R the resistance (ohm).",
        "Resistors in series: R = R1 + R2 + R3 + ...",
        "Resistors in parallel: 1/R = 1/R1 + 1/R2 + 1/R3 + ...",
        "Electrical power: P = V I.",
        "Example: a 12 V battery across a 4 ohm resistor drives a current of 3 A.",
    ])
    page = doc.new_page(width=W, height=H)                                   # scanned page: image only
    buf = io.BytesIO()
    scanned_page_image().save(buf, format="JPEG", quality=80)
    page.insert_image(page.rect, stream=buf.getvalue())
    text_page(doc, "6. Heat and temperature", [
        "The heat needed to change the temperature of a body: Q = m c dT, where m is the mass (kg), "
        "c the specific heat capacity and dT the temperature change (K).",
        "Specific heat capacity of water: 4186 J/(kg K). Specific heat capacity of copper: 385 J/(kg K).",
        "Ice melts at 0 °C and water boils at 100 °C at normal atmospheric pressure.",
    ])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT)
    print("wrote", OUT, len(doc), "pages")


if __name__ == "__main__":
    main()
