# -*- coding: utf-8 -*-
"""把 README.md 导出为 TXT 与 PDF（中文 + 英文完整内容，含公式与插图）。"""
import io, re, sys
from pathlib import Path
from html import escape

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent
MD = (ROOT / "README.md").read_text(encoding="utf-8")

TXT_OUT = ROOT / "Robust_CVaR_说明文档.txt"
PDF_OUT = ROOT / "Robust_CVaR_说明文档.pdf"

# TXT 中公式图片对应的纯文本写法
FORMULA_TEXT = {
    "eq01_loss": "L(w, R) = -w^T R",
    "eq02_cvar": "CVaR_alpha(L) = min_tau E[ tau + (L - tau)_+ / (1 - alpha) ],  其中 (z)_+ = max(z, 0)",
    "eq03_empirical": "F_hat_{alpha,n}(w, tau) = tau + [1/(n(1-alpha))] * sum_i (-w^T R_i - tau)_+",
    "eq04_smooth": "f_eps(z) = 0 (z < -eps);  (z+eps)^2/(4 eps) (-eps <= z <= eps);  z (z > eps)",
    "eq05_ueps": "U_eps(w, tau; r) = tau + f_eps(-w^T r - tau)/(1-alpha)",
    "eq06_softmax": "w_i(v) = e^{v_i} / sum_j e^{v_j}",
    "eq07_robust": "Phi_{eta2}(h; P_hat) = sup_mu { E_mu[h] - d_c(P_hat, mu)^2 / (2 eta2) }",
    "eq08_dual": "Phi_{eta2}(U_eps; P_hat) = inf_{a>=0} { (1/n) sum_i sup_{y in Xi}[ U_eps(w,tau;y) - a*c(R_i,y) ] + eta2*a^2/2 }",
    "eq09_objective": "J_{eta2}(v, tau, s) = Phi_{eta2}(U_eps; P_hat) + (eta1/2)(||v||^2 + tau^2),  eta1 = 0.01",
    "eq10_hoeffding": "P(|P_hat(A) - P(A)| > t) <= 2 e^{-2 n t^2}",
    "eq11_tv": "P(TV(P_hat, P) > t) <= 2^{K+1} e^{-2 n t^2}",
    "eq12_rn": "r_n(gamma) = C0 * min{1, sqrt(((K+1)ln2 + ln(1/gamma))/(2n))},  P(d_c(P_hat,P) <= r_n(gamma)) >= 1-gamma",
    "eq13_certificate": "E_P[h] <= Phi_{eta2}(h; P_hat) + r_n(gamma)^2/(2 eta2)",
    "eq14_cvar_certificate": "CVaR_{alpha,P}(L(w,R)) <= Phi_{eta2}(U_eps(w,tau;·); P_hat) + r_n(gamma)^2/(2 eta2)",
    "eq15_selection": "eta2_hat = eta2^(j_hat),  j_hat in argmin_{1<=j<=M} B_j",
}

# PDF/TXT 文本中把不兼容的 Unicode 上下标替换为普通写法
SUB_MAP = {
    "₀": "0", "₁": "1", "₂": "2", "ᵢ": "_i", "ʲ": "_j", "₊": "+",
    "ᵀ": "^T", "⁻": "-", "̂": "", "ʲ": "_j",
}


def clean_text(s):
    for k, v in SUB_MAP.items():
        s = s.replace(k, v)
    return s


# ------------------------------------------------------------ TXT 导出
def export_txt(md):
    lines = []
    in_code = False
    for raw in md.splitlines():
        line = raw.rstrip()
        if line.strip().startswith("```"):
            in_code = not in_code
            lines.append("-" * 60)
            continue
        if in_code:
            lines.append("    " + line)
            continue
        m = re.match(r"!\[([^\]]*)\]\(([^)]+)\)", line.strip())
        if m:
            alt, path = m.group(1), m.group(2)
            key = Path(path).stem
            if key in FORMULA_TEXT:
                lines.append("    [公式] " + FORMULA_TEXT[key])
            else:
                lines.append(f"    [插图] {alt}（图片文件：{path}）")
            lines.append("")
            continue
        if line.strip() == "---":
            lines.append("=" * 60)
            continue
        h = re.match(r"^(#{1,6})\s+(.*)", line)
        if h:
            level, title = len(h.group(1)), h.group(2)
            title = clean_inline(title)
            lines.append("")
            lines.append(title)
            lines.append(("=" if level == 1 else "-") * min(len(title) * 2, 60))
            continue
        line = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", line)  # 链接只留文字
        line = clean_inline(line)
        if line.strip().startswith(">"):
            line = "    " + line.strip().lstrip(">").strip()
        lines.append(line)
    text = "\n".join(lines)
    return clean_text(text)


def clean_inline(s):
    s = re.sub(r"\*\*([^*]+)\*\*", r"\1", s)
    s = re.sub(r"`([^`]+)`", r"\1", s)
    return s


TXT_OUT.write_text(export_txt(MD), encoding="utf-8")
print("TXT saved:", TXT_OUT)

# ------------------------------------------------------------ PDF 导出
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image,
                                Table, TableStyle, Preformatted, PageBreak)

pdfmetrics.registerFont(TTFont("YaHei", r"C:\Windows\Fonts\msyh.ttc", subfontIndex=0))
pdfmetrics.registerFont(TTFont("YaHei-Bold", r"C:\Windows\Fonts\msyhbd.ttc", subfontIndex=0))

PAGE_W = A4[0] - 4 * cm
styles = {
    "title": ParagraphStyle("title", fontName="YaHei-Bold", fontSize=20, leading=28,
                            spaceAfter=14, textColor=colors.HexColor("#1a3a5c")),
    "h1": ParagraphStyle("h1", fontName="YaHei-Bold", fontSize=16, leading=22,
                         spaceBefore=16, spaceAfter=8, textColor=colors.HexColor("#1a3a5c")),
    "h2": ParagraphStyle("h2", fontName="YaHei-Bold", fontSize=13, leading=18,
                         spaceBefore=12, spaceAfter=6, textColor=colors.HexColor("#24507a")),
    "h3": ParagraphStyle("h3", fontName="YaHei-Bold", fontSize=11.5, leading=16,
                         spaceBefore=10, spaceAfter=5, textColor=colors.HexColor("#24507a")),
    "body": ParagraphStyle("body", fontName="YaHei", fontSize=10, leading=17,
                           spaceAfter=6, alignment=0),
    "quote": ParagraphStyle("quote", fontName="YaHei", fontSize=9.5, leading=16,
                            leftIndent=14, spaceAfter=6,
                            textColor=colors.HexColor("#444444"),
                            borderColor=colors.HexColor("#9db8d2"),
                            borderWidth=0, borderPadding=6,
                            backColor=colors.HexColor("#f2f6fa")),
    "caption": ParagraphStyle("caption", fontName="YaHei-Bold", fontSize=9.5, leading=14,
                              spaceBefore=8, spaceAfter=4,
                              textColor=colors.HexColor("#333333")),
    "code": ParagraphStyle("code", fontName="YaHei", fontSize=8, leading=11,
                           backColor=colors.HexColor("#f4f4f4"),
                           borderPadding=6, leftIndent=4),
}


def inline_pdf(s):
    s = clean_text(s)
    s = escape(s, quote=False)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"`([^`]+)`", r"<font face='YaHei' backColor='#eeeeee'>\1</font>", s)
    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1", s)
    return s


def make_image(path):
    img = Image(str(ROOT / path))
    max_w, max_h = PAGE_W, 14 * cm
    scale = min(max_w / img.imageWidth, max_h / img.imageHeight, 1.0)
    img.drawWidth = img.imageWidth * scale * 0.55
    img.drawHeight = img.imageHeight * scale * 0.55
    img.hAlign = "CENTER"
    return img


def make_table(rows):
    data = [[Paragraph(inline_pdf(c.strip()), styles["body"]) for c in r] for r in rows]
    ncol = len(rows[0])
    t = Table(data, colWidths=[PAGE_W / ncol] * ncol, repeatRows=1)
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "YaHei"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dce8f5")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#9db8d2")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return t


story = []
lines = MD.splitlines()
i = 0
in_code = False
code_buf = []
while i < len(lines):
    line = lines[i].rstrip()
    if line.strip().startswith("```"):
        if in_code:
            story.append(Preformatted(clean_text("\n".join(code_buf)), styles["code"]))
            story.append(Spacer(1, 6))
            code_buf = []
        in_code = not in_code
        i += 1
        continue
    if in_code:
        code_buf.append(line)
        i += 1
        continue

    if not line.strip():
        story.append(Spacer(1, 4))
        i += 1
        continue
    if line.strip() == "---":
        story.append(Spacer(1, 6))
        i += 1
        continue

    img = re.match(r"!\[([^\]]*)\]\(([^)]+)\)", line.strip())
    if img:
        story.append(make_image(img.group(2)))
        story.append(Spacer(1, 8))
        i += 1
        continue

    # 表格：连续的 | 行
    if line.strip().startswith("|"):
        rows = []
        while i < len(lines) and lines[i].strip().startswith("|"):
            cells = [c for c in lines[i].strip().strip("|").split("|")]
            if not all(re.fullmatch(r"\s*:?-+:?\s*", c) for c in cells):
                rows.append(cells)
            i += 1
        story.append(make_table(rows))
        story.append(Spacer(1, 8))
        continue

    h = re.match(r"^(#{1,6})\s+(.*)", line)
    if h:
        level = len(h.group(1))
        text = inline_pdf(h.group(2))
        if level == 1:
            story.append(Paragraph(text, styles["title"]))
        elif level == 2:
            story.append(Paragraph(text, styles["h1"]))
        elif level == 3:
            story.append(Paragraph(text, styles["h2"]))
        else:
            story.append(Paragraph(text, styles["h3"]))
        i += 1
        continue

    if line.strip().startswith(">"):
        story.append(Paragraph(inline_pdf(line.strip().lstrip(">").strip()), styles["quote"]))
        i += 1
        continue

    # 图注（粗体且以“图”或 Figure 开头）
    if line.strip().startswith("**") and ("图" in line[:12] or "Figure" in line[:16]):
        story.append(Paragraph(inline_pdf(line), styles["caption"]))
        i += 1
        continue

    story.append(Paragraph(inline_pdf(line), styles["body"]))
    i += 1


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("YaHei", 8)
    canvas.setFillColor(colors.HexColor("#888888"))
    canvas.drawCentredString(A4[0] / 2, 1.1 * cm, f"- {doc.page} -")
    canvas.restoreState()


doc = SimpleDocTemplate(str(PDF_OUT), pagesize=A4,
                        leftMargin=2 * cm, rightMargin=2 * cm,
                        topMargin=2 * cm, bottomMargin=2 * cm,
                        title="Robust CVaR 说明文档")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("PDF saved:", PDF_OUT, "size:", PDF_OUT.stat().st_size)
