from fpdf import FPDF
from datetime import datetime

def generate_pdf_report(summary, model_results, ai_insights, filename="churn_report"):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_margins(20, 20, 20)
    pdf.set_auto_page_break(auto=True, margin=20)
    page_width = pdf.w - 2 * pdf.l_margin

    def wrap(text, size=10):
        pdf.set_font("Helvetica", size=size)
        for line in str(text).split("\n"):
            line = line.strip()
            if not line:
                pdf.ln(3)
                continue
            words = line.split()
            cur = ""
            for w in words:
                test = cur + " " + w if cur else w
                if pdf.get_string_width(test) <= page_width:
                    cur = test
                else:
                    if cur:
                        pdf.cell(0, 6, cur, ln=True)
                    cur = w
            if cur:
                pdf.cell(0, 6, cur, ln=True)

    # Header
    pdf.set_fill_color(26, 26, 46)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 12, "Customer Churn Analytics Report", ln=True, fill=True, align="C")
    pdf.set_font("Helvetica", size=9)
    pdf.cell(0, 7, f"Generated: {datetime.now().strftime('%B %d, %Y at %H:%M')}", ln=True, align="C")
    pdf.ln(4)

    # KPIs
    pdf.set_fill_color(240, 239, 255)
    pdf.set_text_color(26, 26, 46)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 8, "Key Metrics", ln=True, fill=True)
    pdf.ln(2)
    pdf.set_font("Helvetica", size=10)
    pdf.set_text_color(60, 60, 60)
    for k, v in summary.items():
        pdf.cell(0, 7, f"  {str(k).replace('_', ' ').title()}: {v}", ln=True)
    pdf.ln(4)

    # Model results
    pdf.set_fill_color(83, 74, 183)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 8, "Model Performance Comparison", ln=True, fill=True)
    pdf.ln(3)
    pdf.set_text_color(60, 60, 60)
    for model_name, metrics in model_results.items():
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(0, 7, f"  {model_name}", ln=True)
        pdf.set_font("Helvetica", size=9)
        for metric, val in metrics.items():
            pdf.cell(0, 6, f"    {metric.upper()}: {val}%", ln=True)
        pdf.ln(2)

    # AI insights
    pdf.set_fill_color(26, 26, 46)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 8, "AI Retention Strategy", ln=True, fill=True)
    pdf.ln(3)

    clean = (
        ai_insights
        .replace("\u2022", "-").replace("\u2019", "'")
        .replace("\u201c", '"').replace("\u201d", '"')
        .replace("\u2013", "-").replace("\u2014", "-")
        .replace("**", "").replace("##", "").replace("#", "")
        .replace("*", "-").encode("ascii", "ignore").decode("ascii")
    )
    pdf.set_text_color(60, 60, 60)
    wrap(clean, 9)

    pdf.ln(6)
    pdf.set_font("Helvetica", "I", 8)
    pdf.set_text_color(160, 160, 160)
    pdf.cell(0, 5, "AI Churn Predictor | Review all insights before business decisions", ln=True, align="C")

    return bytes(pdf.output())