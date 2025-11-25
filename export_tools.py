# export_tools.py

import json
from fpdf import FPDF
from docx import Document


def export_json(data: dict, filename="summary.json"):
    with open(filename, "w") as f:
        json.dump(data, f, indent=4)
    return filename


def export_pdf(data: dict, filename="summary.pdf"):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)

    for key, value in data.items():
        pdf.multi_cell(0, 8, f"{key}:\n{value}\n")
        pdf.ln(3)

    pdf.output(filename)
    return filename


def export_docx(data: dict, filename="summary.docx"):
    doc = Document()
    for key, value in data.items():
        doc.add_heading(key, level=2)
        doc.add_paragraph(str(value))
    doc.save(filename)
    return filename
