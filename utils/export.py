"""
InsightEd — Export Utilities
Generates downloadable CSV and PDF reports for counselor use.
"""

import io
import re
import pandas as pd
from datetime import datetime


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Convert DataFrame to CSV bytes for st.download_button."""
    buffer = io.BytesIO()
    df.to_csv(buffer, index=False)
    return buffer.getvalue()


def _safe(text: str) -> str:
    """
    Replace Unicode characters not supported by fpdf2's built-in Helvetica font
    (which only covers Latin-1 / cp1252) with safe ASCII equivalents.
    """
    replacements = {
        "\u2014": "-",    # em dash  —
        "\u2013": "-",    # en dash  –
        "\u2012": "-",    # figure dash
        "\u2010": "-",    # hyphen
        "\u2019": "'",   # right single quotation mark  '
        "\u2018": "'",   # left single quotation mark  '
        "\u201c": '"',   # left double quotation mark  "
        "\u201d": '"',   # right double quotation mark  "
        "\u2022": "*",   # bullet  •
        "\u2026": "...", # ellipsis  …
        "\u00b7": ".",   # middle dot  ·
        "\u2192": "->",  # right arrow  →
        "\u2190": "<-",  # left arrow  ←
        "\u2713": "OK",  # check mark  ✓
        "\u2715": "X",   # cross mark  ✕
        "\u00a0": " ",   # non-breaking space
        "\u00e9": "e",   # é
        "\u00e8": "e",   # è
        "\u00ea": "e",   # ê
        "\u00e0": "a",   # à
        "\u00e2": "a",   # â
        "\u00fc": "u",   # ü
        "\u00f6": "o",   # ö
        "\u00e4": "a",   # ä
    }
    for char, replacement in replacements.items():
        text = text.replace(char, replacement)

    # Strip any remaining non-Latin-1 chars
    text = text.encode("latin-1", errors="replace").decode("latin-1")
    return text


def to_pdf_bytes(df: pd.DataFrame, title: str = "InsightEd Risk Report", student_id: str = None) -> bytes:
    """
    Generate a PDF report using fpdf2.
    If student_id is provided, filters to that student.
    Returns PDF as bytes.
    """
    try:
        from fpdf import FPDF
    except ImportError:
        raise ImportError("fpdf2 is required for PDF export. Install it with: pip install fpdf2")

    if student_id:
        df = df[df["student_id"].astype(str) == str(student_id)].copy()

    # Sanitize title
    title = _safe(title)

    class PDF(FPDF):
        def header(self):
            self.set_fill_color(15, 23, 42)  # Dark navy
            self.rect(0, 0, 210, 30, "F")
            self.set_font("Helvetica", "B", 18)
            self.set_text_color(99, 179, 237)  # Sky blue
            self.cell(0, 20, "InsightEd", align="C", new_x="LMARGIN", new_y="NEXT")
            self.set_font("Helvetica", "", 10)
            self.set_text_color(160, 174, 192)
            self.cell(0, 8, "AI-Powered Student Dropout Prediction", align="C", new_x="LMARGIN", new_y="NEXT")
            self.ln(5)

        def footer(self):
            self.set_y(-15)
            self.set_font("Helvetica", "I", 8)
            self.set_text_color(128, 128, 128)
            self.cell(
                0, 10,
                f"Generated {datetime.utcnow().strftime('%Y-%m-%d %H:%M')} UTC  |  Page {self.page_no()}",
                align="C"
            )

    pdf = PDF()
    pdf.set_margins(15, 35, 15)
    pdf.add_page()

    # Title
    pdf.set_font("Helvetica", "B", 14)
    pdf.set_text_color(30, 30, 50)
    pdf.cell(0, 10, title, new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(100, 100, 120)
    pdf.cell(0, 6, f"Report Date: {datetime.utcnow().strftime('%Y-%m-%d %H:%M')} UTC", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    # Summary stats
    total = len(df)
    high   = (df["risk_tier"] == "High").sum()   if "risk_tier" in df.columns else 0
    medium = (df["risk_tier"] == "Medium").sum() if "risk_tier" in df.columns else 0
    low    = (df["risk_tier"] == "Low").sum()    if "risk_tier" in df.columns else 0

    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(30, 30, 50)
    pdf.cell(0, 8, "Cohort Summary", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.set_fill_color(240, 242, 246)
    pdf.cell(
        0, 7,
        f"  Total: {total}   |   High Risk: {high}   |   Medium Risk: {medium}   |   Low Risk: {low}",
        fill=True, new_x="LMARGIN", new_y="NEXT"
    )
    pdf.ln(6)

    # Table header
    display_cols = ["student_id", "risk_score", "risk_tier"]
    display_cols = [c for c in display_cols if c in df.columns]

    col_widths = {
        "student_id": 50,
        "risk_score": 40,
        "risk_tier":  40,
    }
    default_w = 35

    pdf.set_font("Helvetica", "B", 9)
    pdf.set_fill_color(15, 23, 42)
    pdf.set_text_color(255, 255, 255)
    for col in display_cols:
        w = col_widths.get(col, default_w)
        pdf.cell(w, 8, _safe(col.replace("_", " ").title()), border=0, fill=True, align="C")
    pdf.ln()

    # Table rows
    pdf.set_font("Helvetica", "", 8)
    tier_colors = {
        "High":   (255, 77, 77),
        "Medium": (255, 166, 77),
        "Low":    (77, 200, 100),
    }

    for i, (_, row) in enumerate(df.iterrows()):
        bg = (245, 246, 250) if i % 2 == 0 else (255, 255, 255)
        pdf.set_fill_color(*bg)

        for col in display_cols:
            w = col_widths.get(col, default_w)
            val = _safe(str(row.get(col, "")))

            if col == "risk_tier":
                tier = str(row.get("risk_tier", ""))
                color = tier_colors.get(tier, (100, 100, 100))
                pdf.set_text_color(*color)
                pdf.set_font("Helvetica", "B", 8)
            else:
                pdf.set_text_color(30, 30, 50)
                pdf.set_font("Helvetica", "", 8)

            if col == "risk_score":
                try:
                    val = f"{float(val)*100:.1f}%"
                except ValueError:
                    pass

            pdf.cell(w, 7, val, border=0, fill=True, align="C")
        pdf.ln()

        if pdf.get_y() > 260:
            pdf.add_page()

    return bytes(pdf.output())
