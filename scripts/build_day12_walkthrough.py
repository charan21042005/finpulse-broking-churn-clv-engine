"""Build a small, reproducible animated overview of the FinPulse project."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


# Step 1: Keep the output beside the other shareable project artwork.
ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = ROOT / "assets" / "finpulse_day12_walkthrough.gif"
FRAME_SIZE = (1120, 630)
BACKGROUND = "#101827"
PANEL = "#1d2b42"
WHITE = "#f8fafc"
MUTED = "#bdc9da"
CYAN = "#27c5f5"
GREEN = "#48d597"
AMBER = "#ffc857"
RED = "#ff7b83"


def load_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a common system font and fall back safely on minimal containers."""

    # Step 2: Use Arial when available so local regeneration is predictable.
    candidates = ["arialbd.ttf", "Arial Bold.ttf"] if bold else ["arial.ttf", "Arial.ttf"]
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue

    # Step 3: Pillow's built-in font keeps the builder portable without assets.
    return ImageFont.load_default()


def draw_frame(eyebrow: str, title: str, subtitle: str, cards: list[tuple[str, str, str]]) -> Image.Image:
    """Draw one project chapter using a consistent title and metric-card layout."""

    # Step 4: Start each chapter with the same dark canvas and project accent.
    image = Image.new("RGB", FRAME_SIZE, BACKGROUND)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, FRAME_SIZE[0], 12), fill=CYAN)
    draw.text((64, 55), eyebrow.upper(), font=load_font(19, bold=True), fill=CYAN)
    draw.text((64, 102), title, font=load_font(40, bold=True), fill=WHITE)
    draw.text((64, 165), subtitle, font=load_font(21), fill=MUTED)

    # Step 5: Lay out cards evenly so each chapter reads at GitHub preview size.
    top = 255
    gap = 18
    card_width = (FRAME_SIZE[0] - 128 - gap * (len(cards) - 1)) // len(cards)
    for index, (heading, value, detail) in enumerate(cards):
        left = 64 + index * (card_width + gap)
        right = left + card_width
        draw.rounded_rectangle((left, top, right, top + 245), radius=18, fill=PANEL, outline="#35445b", width=2)
        draw.text((left + 20, top + 22), heading, font=load_font(18, bold=True), fill=CYAN)
        draw.text((left + 20, top + 76), value, font=load_font(31, bold=True), fill=WHITE)
        draw.multiline_text((left + 20, top + 139), detail, font=load_font(17), fill=MUTED, spacing=8)

    # Step 6: Add a restrained footer to identify the walkthrough's source.
    draw.line((64, 555, FRAME_SIZE[0] - 64, 555), fill="#35445b", width=2)
    draw.text((64, 575), "FinPulse AI  ·  Choice Equity Broking portfolio build", font=load_font(16), fill=MUTED)
    return image


def main() -> None:
    """Render project stages and export a looping GIF for the repository README."""

    # Step 7: Describe the system from its data foundation through delivery.
    chapters = [
        ("12-day build · project map", "From brokerage activity to action", "A reproducible learning project for churn risk, client value, and retention decisions.", [
            ("DATA FOUNDATION", "15K clients", "Synthetic Indian\nbroking activity\nand support history"),
            ("FEATURE WAREHOUSE", "38 features", "Time-aware SQL\nfeatures with a\ncutoff-date guard"),
            ("DECISION LAYER", "Explainable", "Churn, CLV, SHAP,\nand retention policy\nserved through an API"),
        ]),
        ("01 · relational foundation", "Build trustworthy client history", "Normalized tables preserve who traded, when activity happened, and which records belong together.", [
            ("CLIENTS", "15,000", "Retail and HNI\nsynthetic profiles"),
            ("ACTIVITY", "146K+ rows", "Holdings, trades,\nand support records"),
            ("QUALITY", "DuckDB", "Keys, constraints,\nand SQL audits"),
        ]),
        ("02 · predictive evidence", "Rank churn risk with time held out", "The model benchmark is reported with its actual measured test metrics.", [
            ("CHURN LABEL", "30 days", "Forward inactivity\nwindow after the\nfeature cutoff"),
            ("LIGHTGBM AP", "0.178", "Measured test score;\nroadmap target is\nabove 0.72"),
            ("TOP-20% LIFT", "1.11×", "Measured test lift;\nroadmap target is\nabove 3.0×"),
        ]),
        ("03 · value and explanation", "Connect risk to client economics", "Calibrated probabilities, discounted brokerage, SHAP drivers, and a next action form one decision path.", [
            ("PROBABILITY", "Calibrated", "Brier score 0.1365\non the recorded\nDay 5 evaluation"),
            ("CLIENT VALUE", "12 months", "Discounted expected\nbrokerage estimate\nin INR"),
            ("EXPLANATION", "SHAP", "Local feature drivers\npaired with a\nretention action"),
        ]),
        ("04 · operational interface", "Make the result inspectable", "FastAPI serves typed contracts while Streamlit presents portfolio and relationship-manager views.", [
            ("API", "FastAPI", "Health, cohort,\nclient risk, and\nwhat-if routes"),
            ("DASHBOARD", "Streamlit", "Executive view and\nclient-level risk\ninspector"),
            ("CHARTS", "Plotly", "Cohort, persona,\nand SHAP waterfall\nvisuals"),
        ]),
        ("05 · day 12 delivery", "Validate, package, rehearse", "Automated checks and a Compose demo make the project easier to review and reproduce.", [
            ("PYTEST", "15 passed", "SQL integrity,\nleakage, API, and\nmodel report checks"),
            ("CONTAINERS", "Compose", "API + UI with a\nsmall demo warehouse\nfor a clean clone"),
            ("CI", "GitHub Actions", "Python checks plus\nimage build and\nHTTP smoke test"),
        ]),
    ]

    # Step 8: Generate optimized palette frames with a short, readable pause.
    frames = [draw_frame(*chapter) for chapter in chapters]
    palette_frames = [frame.convert("P", palette=Image.Palette.ADAPTIVE, colors=128) for frame in frames]
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    palette_frames[0].save(
        OUTPUT_PATH,
        save_all=True,
        append_images=palette_frames[1:],
        duration=[1900, 1700, 2100, 1700, 1700, 2100],
        loop=0,
        optimize=True,
        disposal=2,
    )
    print(f"Created {OUTPUT_PATH.relative_to(ROOT)} ({OUTPUT_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    # Step 9: Only render output when the script is run as a command.
    main()
