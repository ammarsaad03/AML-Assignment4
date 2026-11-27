"""Builds the Word report (report/AML_Assignment4_Report.docx) from the results, figures and verified references.

All tables are filled from the result files (results/*.csv, checkpoints/*/run_state.json, configs/budget.json), so the
report always matches the experiments. Figures come from scripts/make_figures.py.
Usage: python scripts/make_report.py
"""
import csv
import json
import re

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

from common import CKPT, CONFIGS, DATASETS, RESULTS, ROOT
from test_models import ALL

OUT = ROOT / "report" / "AML_Assignment4_Report.docx"
FIG = RESULTS / "figures"
ACCENT = RGBColor(0x1F, 0x38, 0x64)
HEAD_FILL = "DCE3EF"

doc = Document()
_fig = [0]
_tab = [0]


# ------------------------------------------------------------------------------------------------------------ helpers
def setup():
    s = doc.sections[0]
    s.page_height, s.page_width = Cm(29.7), Cm(21.0)
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(s, side, Cm(2.3))
    st = doc.styles
    st["Normal"].font.name = "Calibri"
    st["Normal"].font.size = Pt(11)
    st["Normal"].element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    pf = st["Normal"].paragraph_format
    pf.space_after, pf.line_spacing = Pt(6), 1.1
    for lvl, size, before in ((1, 15, 18), (2, 12.5, 12), (3, 11.5, 10)):
        h = st[f"Heading {lvl}"]
        h.font.name, h.font.size, h.font.bold, h.font.color.rgb = "Calibri", Pt(size), True, ACCENT
        rf = h.element.rPr.find(qn("w:rFonts"))
        if rf is None:
            rf = OxmlElement("w:rFonts")
            h.element.rPr.append(rf)
        for k in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
            rf.set(qn(k), "Calibri")
        for k in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
            if rf.get(qn(k)) is not None:
                del rf.attrib[qn(k)]
        h.paragraph_format.space_before, h.paragraph_format.space_after = Pt(before), Pt(6)
        h.paragraph_format.keep_with_next = True
    cap = st["Caption"]
    cap.font.name, cap.font.size, cap.font.italic, cap.font.bold = "Calibri", Pt(9.5), False, False
    cap.font.color.rgb = RGBColor(0x33, 0x33, 0x33)
    cap.paragraph_format.space_after = Pt(10)
    # page numbers in the footer
    p = s.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    field(p, "PAGE")


def field(paragraph, instr):
    r = paragraph.add_run()
    for kind, text in (("begin", None), (None, instr), ("end", None)):
        if kind:
            e = OxmlElement("w:fldChar")
            e.set(qn("w:fldCharType"), kind)
        else:
            e = OxmlElement("w:instrText")
            e.set(qn("xml:space"), "preserve")
            e.text = text
        r._r.append(e)


def runs(p, text, size=None):
    """Inline markup: **bold**, *italic*."""
    for part in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*)", text):
        if not part:
            continue
        if part.startswith("**"):
            r = p.add_run(part[2:-2])
            r.bold = True
        elif part.startswith("*"):
            r = p.add_run(part[1:-1])
            r.italic = True
        else:
            r = p.add_run(part)
        if size:
            r.font.size = Pt(size)
    return p


def H(text, level=1):
    return doc.add_heading(text, level)


def P(text, align=None, after=None, size=None):
    p = runs(doc.add_paragraph(), text, size)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY if align is None else align
    if after is not None:
        p.paragraph_format.space_after = Pt(after)
    return p


def B(text, style="List Bullet"):
    p = runs(doc.add_paragraph(style=style), text)
    p.paragraph_format.space_after = Pt(3)
    return p


def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tcPr.append(shd)


def caption(kind, text):
    ctr = _fig if kind == "Figure" else _tab
    ctr[0] += 1
    p = doc.add_paragraph(style="Caption")
    r = p.add_run(f"{kind} {ctr[0]}. ")
    r.bold = True
    runs(p, text)
    if kind == "Table":
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.space_after = Pt(4)
    return ctr[0]


def table(rows, widths, header=True, size=9, bold_cells=(), align_right_from=None, first_col_bold=False):
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            c = t.cell(i, j)
            c.width = Inches(widths[j])
            c.text = ""
            p = c.paragraphs[0]
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.line_spacing = 1.0
            runs(p, str(val), size)
            if header and i == 0:
                shade(c, HEAD_FILL)
                for r in p.runs:
                    r.bold = True
            if (i, j) in bold_cells or (first_col_bold and j == 0 and i > 0):
                for r in p.runs:
                    r.bold = True
            if align_right_from is not None and j >= align_right_from and i > 0:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            if header and i == 0 and align_right_from is not None and j >= align_right_from:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    # repeat header row on page breaks
    if header:
        trPr = t.rows[0]._tr.get_or_add_trPr()
        e = OxmlElement("w:tblHeader")
        e.set(qn("w:val"), "true")
        trPr.append(e)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def field_table(fields):
    """Two-column 'field | content' table used for the model and dataset entries."""
    t = table([["Field", "Content"]] + fields, [1.35, 5.15], size=9.5, first_col_bold=True)
    return t


def figure(name, text, width=6.3):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(FIG / f"{name}.png"), width=Inches(width))
    return caption("Figure", text)


def page_break():
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ------------------------------------------------------------------------------------------------------------- data
SUMMARY = {(r["model"], r["dataset"]): r for r in read_csv(RESULTS / "test_summary.csv")}
CX = {r["model"]: r for r in read_csv(RESULTS / "complexity.csv")}
CHECKS = {(r["model"], r["dataset"]): r for r in read_csv(RESULTS / "output_checks.csv")}
BUDGET = json.loads((CONFIGS / "budget.json").read_text(encoding="utf-8"))
STATE = {(m, d): json.loads((CKPT / m / d / "run_state.json").read_text(encoding="utf-8")) for m in ALL for d in DATASETS}
OFFICIAL = {"Retinexformer": {"LOL-v2-Real": 150000, "SDSD-indoor": 50000, "UHD-LL": 150000}, "SCI": 3000,
            "HVI-CIDNet": 1000, "LYT-Net": 1500, "R2RNet": 20}
OFFICIAL_TXT = {"Retinexformer": "150k it (LOL-v2), 50k it (SDSD)", "SCI": "3,000 epochs",
                "URetinex-Net++": "2,000 + 300 + 2,000 + 100 epochs (4 trainings)", "HVI-CIDNet": "1,000 epochs",
                "R2RNet": "3 phases × 20 epochs", "LYT-Net": "1,500 epochs"}
SHORT = {"LOL-v2-Real": "LOL-v2", "SDSD-indoor": "SDSD", "UHD-LL": "UHD-LL"}


def frac(m, d):
    b = BUDGET[m][d]
    if m == "URetinex-Net++":
        return b["fraction_of_official"]
    if m == "Retinexformer":
        return b["iters"] / OFFICIAL[m][d]
    return b["epochs"] / OFFICIAL[m]


def f(m, d, k):
    return float(SUMMARY[m, d][k])


# ----------------------------------------------------------------------------------------------------------- content
def title_page():
    for _ in range(5):
        doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Retinex-Centred Low-Light Image Enhancement\nunder an Equal Compute Budget")
    r.bold, r.font.size, r.font.color.rgb = True, Pt(22), ACCENT
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Six recent models trained from scratch and compared on three recent datasets")
    r.font.size, r.italic = Pt(14), True
    doc.add_paragraph()
    for line, size, bold in (("Advanced Machine Learning — Assignment 4", 12.5, True),
                             ("Option 1: Recent Models and Datasets", 12, False),
                             ("", 10, False), ("Ammar Saad", 12, True), ("November 2026", 11, False)):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(line)
        r.font.size, r.bold = Pt(size), bold
    for _ in range(6):
        doc.add_paragraph()
    P("**Keywords:** low-light image enhancement; Retinex theory; transformers; colour spaces; benchmark; "
      "reproducibility; UHD imaging.", align=WD_ALIGN_PARAGRAPH.CENTER, size=10)
    page_break()


def abstract_toc():
    H("Abstract", 1)
    P("This report reviews six recent, peer-reviewed low-light image enhancement (LLIE) models with public code — "
      "Retinexformer, SCI, URetinex-Net++, HVI-CIDNet, R2RNet and LYT-Net — and three recent paired datasets — "
      "LOL-v2-Real, SDSD-indoor and the 4K UHD-LL. Published scores are hard to compare because they come from "
      "different training lengths, checkpoint-selection rules and test-time corrections, so instead of copying them we "
      "trained all 18 model–dataset combinations **from scratch under one protocol**: the official architecture, "
      "loss and optimiser of each model, the same budget of 4 GPU-hours per run on an RTX 3060 (never more than the "
      "official schedule), a validation split held out from the training data for checkpoint selection, and testing "
      "without ground-truth-mean correction. Retinexformer is the most accurate model on LOL-v2-Real (20.88 dB) and "
      "SDSD-indoor (28.86 dB); HVI-CIDNet is the most accurate on UHD-LL (22.26 dB) and has the most faithful colours; "
      "LYT-Net comes within 0.8–1.3 dB of the best model on LOL-v2-Real and SDSD-indoor with 2.8 % of Retinexformer's "
      "parameters. Models that decompose the image explicitly into reflectance and illumination in several stages "
      "proved fragile when trained from scratch: R2RNet's decomposition collapsed for 3 of 4 initialisations on "
      "SDSD-indoor and its outputs keep only 40–50 % of the ground-truth colour saturation, and URetinex-Net++ depends "
      "on a brightness ratio that its official test code takes from the ground truth. Output checks further expose a "
      "green cast in SCI, tile seams in 4K inference, and a UHD-LL test set that is harder than its training data.")
    page_break()
    p = doc.add_paragraph()
    r = p.add_run("Contents")
    r.bold, r.font.size, r.font.color.rgb = True, Pt(15), ACCENT
    p = doc.add_paragraph()
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), 'TOC \\o "1-2" \\h \\z \\u')
    r = OxmlElement("w:r")
    t = OxmlElement("w:t")
    t.text = "Right-click and choose Update Field to build the table of contents."
    r.append(t)
    fld.append(r)
    p._p.append(fld)
    page_break()


def introduction():
    H("1. Introduction", 1)
    P("Images taken in poor light are dark, noisy and colour-shifted, which hurts both human viewing and downstream "
      "vision tasks. Many LLIE methods build on **Retinex theory**, which models an image as the element-wise product of "
      "a reflectance R (the scene's colours and textures) and an illumination L (the lighting): I = R ⊙ L. Enhancement "
      "then amounts to estimating L and brightening it while keeping R, and the noise hidden in the dark regions has to "
      "be handled as well. Assignment 1 surveyed Retinex-centred and structure-aware LLIE; Assignment 2 re-evaluated "
      "five methods (SCI, PairLIE, URetinex-Net, Retinexformer and RUAS) on LOL-v1 and LSRW. This assignment moves to "
      "**recent models (2023–2025) and recent datasets** and asks how they compare when trained under the same "
      "conditions.")
    P("A direct comparison of published numbers is misleading. The official repositories of the selected models report, "
      "for the same LOL-v2-Real test set, scores with and without a **ground-truth-mean (GT-mean) correction**, which "
      "rescales each output to the mean brightness of its reference: Retinexformer reports 22.80 dB without and "
      "27.71 dB with it; HVI-CIDNet 24.11 dB without and 28.14 dB with it. Some official training scripts also select "
      "the checkpoint on the test set (HVI-CIDNet, LYT-Net), and schedules range from 20 epochs to 3,000 epochs. A gap "
      "of 4–5 dB from the evaluation protocol alone is larger than most of the gaps between methods. We therefore "
      "re-trained every model ourselves.")
    P("**Contributions.**", after=2)
    B("A review of six recent LLIE models and three recent datasets with the fields required by the brief (paper, "
      "method, datasets, main result, strength, limitation, reason for selection; source, size, tasks, "
      "characteristics, advantages, limitations), with every reference checked against its DOI or official record.")
    B("A controlled benchmark: 18 runs trained from scratch with the official code under an equal compute budget, "
      "tested with PSNR, SSIM and LPIPS, plus parameters, FLOPs and runtime at 600×400 and 4K.")
    B("Output checks beyond the usual metrics (colour cast, colour saturation, tile seams) and a critical analysis "
      "of the training failures we met and their causes in each method's design.")


def selection():
    H("2. Selection Method", 1)
    H("2.1 Models", 2)
    P("Models were chosen with five criteria: (i) a peer-reviewed paper from 2023–2026 with a verifiable DOI; "
      "(ii) public official code that trains from scratch; (iii) a Retinex-centred or illumination/colour-decoupling "
      "idea, continuing the topic of Assignment 1; (iv) training that fits one 12 GB GPU; (v) diversity of design: "
      "a Retinex transformer, an unsupervised illumination learner, an optimisation-unfolding network, a new colour "
      "space, a multi-stage decomposition CNN and a lightweight transformer. Two models (Retinexformer and SCI) also "
      "link to Assignment 2, and URetinex-Net++ is the journal extension of the URetinex-Net evaluated there.")
    P("Candidates rejected: PairLIE needs at least two low-light shots of the same scene and cannot be trained on "
      "single-pair datasets such as LOL-v2; GSAD requires about two million iterations; Reti-Diff and SMG are trained on "
      "four GPUs; LightenDiffusion depends on a legacy environment; CSNorm's released configuration did not match its "
      "code; RetinexMamba was available only as a preprint.")
    H("2.2 Datasets", 2)
    P("The datasets had to be (i) paired real captures (low-light input and normal-light reference) so that "
      "full-reference metrics apply; (ii) recent and in active use; (iii) different from Assignment 2's LOL-v1 and LSRW; "
      "(iv) diverse in resolution, scene type and capture method; and (v) small enough to train six models on in a "
      "week. LOL-v2-Real is the standard benchmark; SDSD-indoor adds video frames with mechanically aligned camera "
      "motion; UHD-LL adds 4K resolution and strong real noise. LoLI-Street was considered and set aside because of "
      "its size.")


def model_entries():
    H("3. Selected Models", 1)
    P("Each entry gives the fields required by the brief. *Main result* is what the authors report (taken from the "
      "paper, its abstract or the official repository); our own results follow in Section 6. *Limitations* include "
      "what we observed when training the official code.")
    entries = [
        ("3.1 Retinexformer (ICCV 2023)", [
            ["Paper", "Y. Cai, H. Bian, J. Lin, H. Wang, R. Timofte, Y. Zhang, “Retinexformer: One-stage Retinex-based "
                      "Transformer for Low-light Image Enhancement”, ICCV 2023, pp. 12470–12479 [1]. Code: "
                      "github.com/caiyuanhao1998/Retinexformer."],
            ["Year", "2023"],
            ["Method", "One-stage Retinex framework: an illumination estimator predicts a light-up map that brightens "
                       "the image and a feature map that guides restoration. An Illumination-Guided Transformer (IGT) "
                       "then removes the noise and artefacts that brightening amplifies. Its self-attention (IG-MSA) "
                       "treats channels as tokens, so its cost grows linearly with image size. Trained with an L1 loss."],
            ["Datasets (paper)", "LOL-v1, LOL-v2-real, LOL-v2-synthetic, SID, SMID, SDSD-indoor, SDSD-outdoor "
                                 "(and MIT-Adobe FiveK in the repository)."],
            ["Main result", "LOL-v2-real 22.80 dB / 0.840 SSIM and SDSD-indoor 29.77 dB / 0.896, with 1.61 M "
                            "parameters and 15.57 GFLOPs (official table); second place in the NTIRE 2024 LLIE challenge."],
            ["Strength", "Most accurate model in our study on LOL-v2-Real and SDSD-indoor; trained stably on all "
                         "three datasets without any restart; low colour cast."],
            ["Limitation", "The official LOL-v2 setting (batch 8, 256×256) needs 12.5 GB of GPU memory, so we used "
                           "batch 4; 6.8 s per 4K image; visible seams in tiled 4K inference."],
            ["Reason for selection", "The reference one-stage Retinex transformer; widely used baseline; continuity "
                                     "with Assignment 2."]]),
        ("3.2 SCI — Self-Calibrated Illumination (TPAMI 2025)", [
            ["Paper", "L. Ma, T. Ma, C. Xu, J. Liu, X. Fan, Z. Luo, R. Liu, “Learning With Self-Calibrator for Fast "
                      "and Robust Low-Light Image Enhancement”, IEEE TPAMI 47(10), pp. 9095–9112, 2025 [2]. Journal "
                      "version of SCI (CVPR 2022). Code: github.com/vis-opt-group/SCI."],
            ["Year", "2025"],
            ["Method", "A weight-shared illumination-estimation block is cascaded during training; a self-calibrator "
                       "makes the stages converge to the same result, so only one basic block (three 3×3 "
                       "convolutions) is kept at inference. The output is the input divided by the estimated "
                       "illumination. Training is **unsupervised**: a fidelity loss between illumination and input "
                       "plus a smoothness loss, with no reference image. The journal version adds SCI++."],
            ["Datasets (paper)", "MIT-Adobe FiveK (500 training / 100 test pairs) and LSRW (500 / 50), plus "
                                 "in-the-wild images and downstream detection and segmentation."],
            ["Main result", "About 1,400 FPS with the smallest FLOPs and model size among the compared unsupervised "
                            "enhancers (ZeroDCE, RUAS, Zero-IG), and gains on downstream tasks (repository Fig. 1)."],
            ["Strength", "Extremely small and fast: a few hundred parameters, 0.016 GFLOPs at 256×256, 0.36 s per "
                         "4K image; needs no paired data."],
            ["Limitation", "Lowest accuracy in our study (15.5–17.5 dB); outputs are too dark, and on LOL-v2-Real "
                           "strongly green (Section 6.5): the illumination has one channel per colour and the loss "
                           "has no term that keeps the channels balanced."],
            ["Reason for selection", "Represents unsupervised illumination learning and the efficiency end of the "
                                     "spectrum; continuity with Assignment 2 (SCI CVPR version)."]]),
        ("3.3 URetinex-Net++ (TPAMI 2025)", [
            ["Paper", "W. Wu, J. Weng, P. Zhang, X. Wang, W. Yang, J. Jiang, “Interpretable Optimization-Inspired "
                      "Unfolding Network for Low-Light Image Enhancement”, IEEE TPAMI 47(4), pp. 2545–2562, 2025 [3]. "
                      "Code: github.com/AndersonYong/URetinex-Net-PLUS."],
            ["Year", "2025"],
            ["Method", "Retinex decomposition written as an optimisation problem with learned priors and unfolded "
                       "into a network: decomposition networks for the low- and normal-light images, an unfolding "
                       "module that alternately updates reflectance and illumination, and an illumination-adjustment "
                       "module (with a fusion block) driven by a brightness ratio. Trained in four sequential "
                       "trainings."],
            ["Datasets (paper)", "The repository evaluates on the LOL evaluation set (15 images)."],
            ["Main result", "LOL evaluation set: 23.83 dB PSNR, 0.841 SSIM, 0.231 LPIPS (official README); the "
                            "official test derives the brightness ratio from the ground truth."],
            ["Strength", "Interpretable reflectance/illumination maps and user-controllable brightness; small "
                         "(0.37 M parameters); good SSIM on UHD-LL (0.807)."],
            ["Limitation", "Needs a brightness ratio at test time (we fixed it on validation; the score changes by "
                           "5.5 dB between ratios 3 and 5 on UHD-LL); fragile training: a dead illumination network at "
                           "initialisation (SDSD run 1) and an exploding ratio on near-black patches (UHD-LL, capped "
                           "at 20); 57.8 GFLOPs, the second highest."],
            ["Reason for selection", "Represents optimisation-unfolding Retinex models; journal extension of "
                                     "URetinex-Net from Assignment 2."]]),
        ("3.4 HVI-CIDNet (CVPR 2025)", [
            ["Paper", "Q. Yan, Y. Feng, C. Zhang, G. Pang, K. Shi, P. Wu, W. Dong, J. Sun, Y. Zhang, “HVI: A New "
                      "Color Space for Low-light Image Enhancement”, CVPR 2025, pp. 5678–5687 [4]. Code: "
                      "github.com/Fediory/HVI-CIDNet."],
            ["Year", "2025"],
            ["Method", "A new colour space, HVI: hue and saturation are mapped to a horizontal/vertical plane and "
                       "scaled by a trainable intensity-collapse function, which removes HSV's red discontinuity and "
                       "the noise of near-black colours. CIDNet (Color and Intensity Decoupling Network) processes the "
                       "HV (colour) and I (intensity) maps in two branches linked by Lighten Cross-Attention blocks, "
                       "then maps back to sRGB."],
            ["Datasets (paper)", "LOL-v1, LOL-v2-real, LOL-v2-synthetic, LOL-Blur, and the unpaired DICM, LIME, MEF, "
                                 "NPE and VV sets (repository)."],
            ["Main result", "LOL-v2-real 24.11 dB / 0.868 SSIM without GT-mean correction and 28.14 dB / 0.892 with "
                            "it (official README)."],
            ["Strength", "Most accurate on UHD-LL (22.26 dB, SSIM 0.870, LPIPS 0.219), best SSIM and LPIPS on "
                         "SDSD-indoor, and the lowest colour cast on all three datasets."],
            ["Limitation", "Seed-sensitive training: some initialisations collapse to black outputs (our trial: 2 of 3 "
                           "seeds), which needed a restart rule; the official test code applies dataset-specific "
                           "brightness/saturation scaling (switched off here) and the official script selects the "
                           "checkpoint on the test set; strong tile seams at 4K."],
            ["Reason for selection", "Newest model (CVPR 2025); decouples intensity from colour in a colour space, a "
                                     "Retinex-like separation that targets the colour errors of LLIE."]]),
        ("3.5 R2RNet (JVCIR 2023)", [
            ["Paper", "J. Hai, Z. Xuan, R. Yang, Y. Hao, F. Zou, F. Lin, S. Han, “R2RNet: Low-light image enhancement "
                      "via Real-low to Real-normal Network”, J. Visual Communication and Image Representation 90, "
                      "103712, 2023 [5]. Code: github.com/JianghaiSCU/R2RNet."],
            ["Year", "2023"],
            ["Method", "Three sub-networks trained one after another: Decom-Net splits the image into a reflectance "
                       "and a one-channel illumination (Retinex); Denoise-Net removes noise from the reflectance; "
                       "Relight-Net raises contrast with spatial information and restores detail with frequency (FFT) "
                       "information."],
            ["Datasets (paper)", "Introduces LSRW, a large real-world paired low/normal-light dataset (camera and "
                                 "smartphone), and evaluates on public LLIE datasets and low-light face detection."],
            ["Main result", "The authors report that R2RNet outperforms the state of the art quantitatively and "
                            "visually and improves low-light face detection (abstract)."],
            ["Strength", "Explicit denoising and a frequency-domain detail branch; its full official schedule fits our "
                         "budget on LOL-v2-Real and SDSD-indoor."],
            ["Limitation", "By far the heaviest model (21.0 M parameters, 611.6 GFLOPs, 37.7 s per 4K image; a "
                           "1024×1024 tile needs 12.3 GB). Fragile training: decomposition collapse for 3 of 4 "
                           "initialisations on SDSD-indoor, a dead (all-zero) Relight output for about 70 % of "
                           "initialisations, and near-greyscale outputs on every dataset (Section 7.1). The code "
                           "contains nn.LeakyReLU(True), which sets the negative slope to 1 (an identity), probably "
                           "meant as inplace=True."],
            ["Reason for selection", "The classic multi-stage Retinex decomposition design, plus the LSRW dataset used "
                                     "in Assignment 2."]]),
        ("3.6 LYT-Net (IEEE SPL 2025)", [
            ["Paper", "A. Brateanu, R. Balmez, A. Avram, C. Orhei, C. Ancuti, “LYT-NET: Lightweight YUV "
                      "Transformer-Based Network for Low-Light Image Enhancement”, IEEE Signal Processing Letters 32, "
                      "pp. 2065–2069, 2025 [6]. Code: github.com/albrateanu/LYT-Net."],
            ["Year", "2025"],
            ["Method", "Works in YUV: the luminance Y and the chrominance U, V follow separate paths. The chroma "
                       "paths use a Channel-Wise Denoiser; the luminance path uses multi-head self-attention; a "
                       "Multi-Stage Squeeze-and-Excite Fusion block merges them. About 45 k parameters."],
            ["Datasets (paper)", "LOL-v1, LOL-v2-real, LOL-v2-synthetic."],
            ["Main result", "LOL-v2-real 27.80 dB / 0.873 (TensorFlow) and 28.41 dB / 0.878 (PyTorch), 3.49 GFLOPs, "
                            "0.045 M parameters (official README). The official evaluation applies GT-mean "
                            "correction and selects checkpoints on the test set."],
            ["Strength", "Tiny (2.8 % of Retinexformer's parameters) and the fastest supervised model at 600×400 (0.032 s), "
                         "yet second on SDSD-indoor (28.03 dB)."],
            ["Limitation", "Its self-attention covers the whole 1/8-resolution feature map, so its cost grows with the "
                           "square of the image area: 18.4 s per 4K image, 2.7× Retinexformer; the PyTorch code is not "
                           "the paper's TensorFlow implementation; published scores use GT-mean correction."],
            ["Reason for selection", "Represents lightweight transformers and luminance/chrominance decoupling in a "
                                     "colour space, the efficiency-oriented end of recent LLIE."]]),
    ]
    for title, fields in entries:
        H(title, 2)
        field_table(fields)


def dataset_entries():
    H("4. Selected Datasets", 1)
    rows = [["Dataset", "Venue", "Pairs (train / test)", "Resolution", "Scenes", "Our split (train / val / test)"],
            ["LOL-v2-Real", "IEEE TIP 2021", "689 / 100", "600×400", "indoor + outdoor", "639 / 50 / 100"],
            ["SDSD-indoor", "ICCV 2021", "1,655 / 308 frames", "1920×1080 → 960×512", "indoor video",
             "1,505 / 150 / 308"],
            ["UHD-LL", "ICLR 2023", "2,000 / 150", "3840×2160", "indoor + outdoor", "1,900 / 100 / 150"]]
    caption("Table", "The three datasets. Validation sets are held out from the official training sets (SDSD-indoor: "
                     "three whole scenes, so no validation scene appears in training).")
    table(rows, [1.05, 0.95, 1.2, 1.25, 1.0, 1.15], align_right_from=1)
    entries = [
        ("4.1 LOL-v2-Real", [
            ["Source", "W. Yang, W. Wang, H. Huang, S. Wang, J. Liu, “Sparse Gradient Regularized Deep Retinex "
                       "Network for Robust Low-Light Image Enhancement”, IEEE TIP 30, pp. 2072–2086, 2021 [7]."],
            ["Size", "789 real pairs: 689 training and 100 test, 600×400 PNG."],
            ["Classes / tasks", "No semantic classes. Task: paired low-light enhancement of indoor and outdoor "
                                "scenes."],
            ["Characteristics", "Real captures in which only the exposure time and ISO change between the low-light "
                                "and the normal-light shot; real sensor noise in the dark images."],
            ["Advantages", "The standard LLIE benchmark, so results connect to the literature; small enough for fast "
                           "experiments."],
            ["Limitations", "Small training set; low resolution; the brightness of the references varies, so the "
                            "correct output brightness is ambiguous: every supervised model over-brightened its test "
                            "outputs (channel gains 1.16–1.51), and the literature often hides this with GT-mean "
                            "correction."]]),
        ("4.2 SDSD-indoor", [
            ["Source", "R. Wang, X. Xu, C.-W. Fu, J. Lu, B. Yu, J. Jia, “Seeing Dynamic Scene in the Dark: A "
                       "High-Quality Video Dataset with Mechatronic Alignment”, ICCV 2021, pp. 9680–9689 [8]. We use "
                       "the static-frame version released with SNR-Aware [9] and used by Retinexformer."],
            ["Size", "Indoor subset: 1,655 training and 308 test frames (6 test scenes, each with two clips: pairs 1, "
                     "4, 9, 11, 19, 21); 1920×1080, resized by us to 960×512."],
            ["Classes / tasks", "No semantic classes. Task: paired low-light enhancement of video frames; indoor "
                                "scenes with camera motion."],
            ["Characteristics", "A mechatronic system repeats the same camera trajectory for the low-light and the "
                                "normal-light video, so dynamic sequences are pixel-aligned."],
            ["Advantages", "Well-aligned pairs, temporal sequences (usable for video LLIE), many frames per scene."],
            ["Limitations", "Frames of one clip are highly correlated, so the number of independent scenes is small "
                            "(validation must hold out whole scenes); indoor only in this subset; the lowest colour "
                            "difficulty of the three (input colour shift 1.4), and the highest scores (up to 28.9 dB)."]]),
        ("4.3 UHD-LL", [
            ["Source", "C. Li, C.-L. Guo, M. Zhou, Z. Liang, S. Zhou, R. Feng, C. C. Loy, “Embedding Fourier for "
                       "Ultra-High-Definition Low-Light Image Enhancement”, ICLR 2023 (arXiv:2302.11831) [10]."],
            ["Size", "2,150 pairs of 4K (3840×2160) 8-bit sRGB images: 2,000 training and 150 test."],
            ["Classes / tasks", "No semantic classes. Task: joint low-light enhancement and denoising at UHD "
                                "resolution."],
            ["Characteristics", "Tripod captures with two cameras (Sony α7 and α6300). References at ISO 100–800 in "
                                "bright scenes; low-light images at ISO 1,000–20,000 with shorter exposure, some with "
                                "neutral-density filters to vary darkness and noise; indoor and outdoor."],
            ["Advantages", "The only 4K paired benchmark here; strong real high-ISO noise; tests whether a model "
                           "scales in memory and runtime."],
            ["Limitations", "4K images do not fit a 12 GB GPU for most models, so training uses crops and testing "
                            "uses tiles, which leaves seams; JPEG compression; large files (data loading limited "
                            "URetinex-Net++); the test set is harder than the training data (input PSNR 9.93 dB vs "
                            "11.06 dB on our validation crops)."]]),
    ]
    for title, fields in entries:
        H(title, 2)
        field_table(fields)


def protocol():
    H("5. Experimental Protocol", 1)
    P("The protocol was fixed before any training result was seen. Everything except the training length is "
      "official: architecture, loss and loss weights, optimiser and learning rate, batch and patch size, augmentation. "
      "No official LLIE checkpoint was used; only the frozen ImageNet VGG networks inside some official perceptual "
      "losses are pretrained.")
    H("5.1 Equal compute budget", 2)
    B("**Budget.** Every run gets 4 GPU-hours on one RTX 3060 (12 GB), validation included, and never more than the "
      "official schedule. A timing benchmark converted the 4 hours into a fixed number of iterations or epochs per "
      "run before training, so the budget is an amount of training, not a wall-clock limit.")
    B("**Schedules.** Learning-rate schedules are compressed to the shorter run (milestones, periods and T_max scaled "
      "by the same factor); warm-ups keep their official length because they stabilise training. Multi-stage models "
      "give every stage the same fraction of its official length.")
    B("**Datasets without an official configuration.** Each model uses its own LOL-v2-Real settings (Retinexformer "
      "has official SDSD settings and uses them).")
    B("**Seed 42** for splits, crops and initialisation; no mixed precision.")
    rows = [["Model", "Official schedule"] + [SHORT[d] for d in DATASETS]]
    for m in ALL:
        rows.append([m, OFFICIAL_TXT[m]] + [f"{100 * frac(m, d):.1f} % / {STATE[m, d]['elapsed_s'] / 3600:.2f} h"
                                            for d in DATASETS])
    caption("Table", "Share of the official schedule that fits the 4-hour budget / logged training time of "
                     "the run that was kept (validation included). Times above 4 h come from slower data loading or "
                     "health checks during training; the amount of training is fixed by the iteration count.")
    table(rows, [1.15, 1.75, 1.2, 1.2, 1.2], align_right_from=2)
    H("5.2 Validation and checkpoint selection", 2)
    P("Validation splits are held out from the official training sets (Table 1); the test sets are never used for "
      "selection. Each run saves and validates about 20 checkpoints. Supervised models keep the checkpoint with the "
      "best validation PSNR; multi-stage models pass the final checkpoint of each stage to the next and select in the "
      "last stage. SCI, which is unsupervised and has no reference-based objective, keeps its final checkpoint. "
      "URetinex-Net++ needs a brightness ratio at test time; its official test takes it from the ground truth, so we "
      "chose one fixed ratio per dataset on validation (best of 2–15: 5 on LOL-v2-Real, 4 on SDSD-indoor, 3 on "
      "UHD-LL).")
    H("5.3 Testing and metrics", 2)
    P("PSNR and SSIM [11] on 8-bit RGB outputs and LPIPS [12] (AlexNet), with no GT-mean correction, no "
      "self-ensemble and no test-time tuning (HVI-CIDNet's dataset-specific scaling is switched off). LOL-v2-Real and "
      "SDSD-indoor images are processed whole. UHD-LL images are processed in 1024×1024 tiles with a 128-pixel "
      "overlap, averaged in the overlaps, identically for all models (R2RNet: 768×768 tiles, because one 1024 tile "
      "needs 12.3 GB). Complexity covers the networks used at test time: parameters, FLOPs at 256×256 (fvcore, one "
      "multiply-add counted as one FLOP) and GPU runtime for a 600×400 image and a tiled 3840×2160 image.")
    H("5.4 Training-health rules", 2)
    P("Several official recipes failed silently for some random initialisations: the loss kept decreasing while the "
      "outputs were black or grey. Because each run was trained once, we added automatic, method-specific checks that "
      "restart a run from a new initialisation when such a failure is detected (Appendix B). They never change the "
      "method; they only decide which initialisation is kept. Their frequency is itself a result about the methods "
      "(Section 7.1).")
    P("**Hardware and software.** NVIDIA RTX 3060 12 GB, Intel i5-10500, 16 GB RAM, Windows 11; PyTorch 2.7.1 "
      "(CUDA 11.8), Python 3.10; official code of every model, unmodified, run through our training wrappers.")


def results():
    H("6. Results", 1)
    H("6.1 Model–dataset comparison", 2)
    rows = [["Model"] + [f"{SHORT[d]} {k}" for d in DATASETS for k in ("PSNR", "SSIM", "LPIPS")]]
    best = {}
    for d in DATASETS:
        best[d, "psnr"] = max(ALL, key=lambda m: f(m, d, "psnr"))
        best[d, "ssim"] = max(ALL, key=lambda m: f(m, d, "ssim"))
        best[d, "lpips"] = min(ALL, key=lambda m: f(m, d, "lpips"))
    bold = set()
    for i, m in enumerate(ALL, start=1):
        row = [m]
        for j, d in enumerate(DATASETS):
            for k, (key, fmt) in enumerate((("psnr", "{:.2f}"), ("ssim", "{:.3f}"), ("lpips", "{:.3f}"))):
                row.append(fmt.format(f(m, d, key)))
                if best[d, key] == m:
                    bold.add((i, 1 + 3 * j + k))
        rows.append(row)
    caption("Table", "Test results of the 18 runs (PSNR in dB ↑, SSIM ↑, LPIPS ↓). Best value per column in bold. "
                     "All models trained from scratch under the same 4-hour budget; no GT-mean correction.")
    table(rows, [1.15] + [0.59] * 9, size=8.5, bold_cells=bold, align_right_from=1)
    P("Retinexformer leads on LOL-v2-Real (20.88 dB) and SDSD-indoor (28.86 dB) and has the best mean PSNR over the "
      "three datasets (23.87 dB). HVI-CIDNet leads on UHD-LL in all three metrics and has the best SSIM and LPIPS on "
      "SDSD-indoor and the best LPIPS on LOL-v2-Real, so it is the strongest model perceptually. LYT-Net is close "
      "behind on LOL-v2-Real and SDSD-indoor (−1.28 dB and −0.83 dB against Retinexformer) but drops on UHD-LL "
      "(20.06 dB). R2RNet reaches a reasonable PSNR on SDSD-indoor (25.34 dB) but has the worst or second-worst LPIPS "
      "everywhere, a sign of its colour loss (Section 6.5). URetinex-Net++ and SCI trail on PSNR; URetinex-Net++ "
      "still reaches a competitive SSIM on UHD-LL (0.807).")
    figure("fig_test_metrics", "Test metrics of the six models on the three datasets (from Table 3).")

    H("6.2 Complexity and efficiency", 2)
    rows = [["Model", "Params (M)", "GFLOPs (256×256)", "600×400 (s)", "4K tiled (s)", "Mean PSNR (dB)"]]
    for m in ALL:
        c = CX[m]
        mean = sum(f(m, d, "psnr") for d in DATASETS) / 3
        rows.append([m, f"{float(c['params_M']):.4f}", f"{float(c['GFLOPs_256']):.2f}", f"{float(c['s_600x400']):.3f}",
                     f"{float(c['s_4K_tiled']):.2f}", f"{mean:.2f}"])
    caption("Table", "Complexity of the test-time networks on the RTX 3060 (mean of timed runs after warm-up). "
                     "fvcore skips some element-wise operations (listed in results/complexity.csv), e.g. R2RNet's FFTs.")
    table(rows, [1.4, 0.95, 1.15, 0.95, 0.95, 1.1], align_right_from=1)
    P("Parameter counts and FLOPs at 256×256 do not predict the cost at 4K. LYT-Net has 0.045 M parameters and is the "
      "fastest supervised model at 600×400 (0.032 s), yet needs 18.4 s for a 4K image, 2.7 times Retinexformer, because "
      "its self-attention spans the whole feature map of a 1024×1024 tile (16,384 positions at 1/8 resolution) and its "
      "cost grows with the square of that number. Retinexformer's channel-wise attention grows linearly and costs "
      "6.8 s. R2RNet is the heaviest on every measure (21.0 M parameters, 611.6 GFLOPs, 37.7 s per 4K image) without "
      "being among the most accurate. SCI is two orders of magnitude cheaper than everything else.")
    figure("fig_tradeoff", "Accuracy against cost: mean test PSNR over the three datasets against the 4K runtime (left) "
                           "and the number of parameters (right), both on log scales.")

    H("6.3 Training dynamics", 2)
    P("Figure 3 shows the validation PSNR over each run. On UHD-LL, Retinexformer, HVI-CIDNet and LYT-Net are still "
      "improving at the end of the budget (they ran 4–26 % of their official schedules), so longer training would "
      "likely help them most there. SCI's curve is flat: its unsupervised objective does not target the reference "
      "images, so more training does not raise PSNR. URetinex-Net++'s adjustment stage oscillates strongly on "
      "SDSD-indoor (between 9 and 20 dB). R2RNet's Relight phase peaks early on SDSD-indoor and then declines.")
    figure("fig_val_curves", "Validation PSNR over the training of the validated (last) stage. Filled dots: the "
                             "selected checkpoint (best validation PSNR; SCI: final). URetinex-Net++ is validated at "
                             "ratio 5 during training; the open diamond is its validation PSNR after the ratio is "
                             "chosen. Its UHD-LL adjustment stage is one epoch long, hence a single checkpoint.")

    H("6.4 Visual comparison", 2)
    P("Figures 4–6 show two test scenes per dataset. To avoid hand-picking, the scenes are the test images at the "
      "40th and 60th percentile of the mean PSNR over the six models, i.e. typical cases. Per-model figures with the "
      "input, output and reference on each dataset are in Appendix A.")
    for d in DATASETS:
        figure(f"fig_compare_{d}", width=5.7, text=f"{d}: input, the six models and the ground truth for two typical test scenes "
                                   f"(PSNR / SSIM under each output)." +
               (" Images are shown downscaled from 4K." if d == "UHD-LL" else ""))
    P("The figures show the failure modes the metrics only hint at: SCI's green tint and dark output on LOL-v2-Real "
      "(scene 00738); R2RNet's nearly colourless outputs (LOL-v2 scene 00768 and UHD-LL scene 2142); URetinex-Net++'s "
      "over-bright, over-saturated LOL-v2 results; and Retinexformer, HVI-CIDNet and LYT-Net producing natural colours "
      "close to the references.")

    H("6.5 Colour fidelity", 2)
    rows = [["Model"] + [f"{SHORT[d]} shift" for d in DATASETS] + [f"{SHORT[d]} chroma" for d in DATASETS]]
    for m in ["input"] + ALL:
        rows.append(["Low-light input" if m == "input" else m] +
                    [f"{float(CHECKS[m, d]['cast']):.1f}" for d in DATASETS] +
                    [f"{float(CHECKS[m, d]['chroma_ratio']):.2f}" for d in DATASETS])
    caption("Table", "Colour checks against the ground truth. *Shift*: distance between the mean CIELAB a*b* colour "
                     "of output and reference (about 5 or more is clearly visible). *Chroma*: mean CIELAB chroma of "
                     "the output divided by that of the reference (1 = same saturation, below 1 = washed out).")
    table(rows, [1.4] + [0.85] * 6, align_right_from=1)
    P("HVI-CIDNet has the smallest colour shift on every dataset, with Retinexformer and LYT-Net close behind "
      "(all ≤ 3.6); all three remove the bluish cast of the UHD-LL inputs (input shift 7.0). SCI **adds** a green cast on LOL-v2-Real (shift 11.9, visible in "
      "96 % of the images) although its inputs are balanced: its channel gains are 0.43 / 0.66 / 0.50 (R/G/B), because "
      "each colour channel gets its own illumination estimate and nothing in its loss ties them together. R2RNet "
      "keeps only 40–50 % of the reference saturation on every dataset, against 72–176 % for the other supervised "
      "models; Section 7.1 traces this to its decomposition. On LOL-v2-Real, URetinex-Net++ and SCI over-saturate "
      "(chroma 1.76 and 1.94).")
    figure("fig_colour_cast", "Mean colour shift against the ground truth for each model and dataset, with the "
                              "low-light input as a baseline.")

    H("6.6 Tiled 4K inference", 2)
    P("Averaging overlapping tiles leaves seams for every model that uses statistics of the whole tile: at tile edges "
      "the step between neighbouring pixel columns is 2.6–3.8 times larger than at other positions of the same "
      "output, in 95–100 % of the UHD-LL test images. SCI, which works pixel by pixel, shows none. Feathered blending "
      "(weights ramping across the overlap) changed PSNR by less than 0.1 dB on ten test images (HVI-CIDNet 23.57 → "
      "23.56 dB, Retinexformer 22.53 → 22.51 dB), so the seams are a visual artefact and do not explain the lower "
      "UHD-LL test scores. The gap between validation (e.g. Retinexformer 25.34 dB) and test (21.86 dB) comes from the "
      "data: the test inputs are darker relative to their references (input PSNR 9.93 vs 11.06 dB; reference/input "
      "brightness ratio 2.98 vs 2.65), and the three most accurate models under-brighten them (channel gains "
      "0.91–0.98).")
    figure("fig_tile_seams", "Seams at a tile corner (UHD-LL image 1558, 320×320 crop, enlarged). Brighter bands mark "
                             "the 128-pixel overlaps of HVI-CIDNet and LYT-Net.")


def discussion():
    H("7. Critical Analysis", 1)
    H("7.1 Explicit Retinex decomposition is fragile to train", 2)
    P("The two models that split the image explicitly into reflectance and illumination in separate stages caused "
      "most of the training failures; the one-stage Retinexformer, which uses Retinex only as a prior inside one "
      "network, trained cleanly on every dataset.")
    B("**R2RNet.** (i) Its decomposition loss (reconstruction, mutual-consistency and VGG terms) has no "
      "reflectance-consistency or smoothness term like that of RetinexNet, on whose code it builds, so the sigmoid "
      "reflectance of the low-light image can saturate at 1 and leave all the content to the illumination; this "
      "happened for 3 of 4 initialisations on SDSD-indoor and for the first run on LOL-v2-Real. (ii) Relight-Net ends "
      "in a convolution followed by ReLU; for about 70 % of random initialisations this output is zero everywhere from "
      "the first step, so no gradient flows and the network never learns (a black image, 6.27 dB). (iii) Even in "
      "healthy runs the decomposition is almost colourless: on LOL-v2 scene 00768 the normalised chroma falls from 1.00 "
      "in the input to 0.105 in the reflectance and 0.069 in the output (reference 0.43), and the reflectance of the "
      "*reference* image is equally grey (0.058), so Denoise-Net is trained towards a grey target. With a one-channel "
      "illumination all colour must be carried by the reflectance, but the L1 reconstruction of a dark image hardly "
      "penalises colour errors, whose absolute size is tiny. LOL-v2-Real ran the full official schedule, so this is "
      "not a budget effect.")
    B("**URetinex-Net++.** Its illumination network also ends in a ReLU and died at initialisation in one run "
      "(SDSD-indoor run 1, validation 7.2 dB), and its adjustment stage computes a brightness ratio that explodes on "
      "near-black patches (up to 159 on UHD-LL, diverging to NaN until capped at 20). At test time its output depends "
      "strongly on the ratio: on UHD-LL validation 19.1 dB at ratio 3 against 13.6 dB at ratio 5. The official test "
      "avoids the problem by reading the ratio from the reference image, which is not available in practice.")
    P("These failures are silent: losses keep decreasing while outputs are grey or black, and a grey output can still "
      "score a moderate PSNR (R2RNet's grey decomposition reached 23.3 dB on SDSD validation). Without visual and colour "
      "checks, such runs would have entered the comparison unnoticed.")
    H("7.2 Where colour is handled matters", 2)
    P("The two models that separate intensity from colour in a colour space, HVI-CIDNet (HVI) and LYT-Net (YUV), and "
      "Retinexformer, which predicts a three-channel light-up map with a learned restorer, keep colours closest to the "
      "references. The two that tie colour to the illumination or reflectance model fail in opposite ways: SCI's "
      "per-channel illumination, trained without references, drifts green, and R2RNet's one-channel illumination "
      "forces colour into a reflectance its loss does not protect. Colour fidelity is a design property, not a "
      "by-product of PSNR: R2RNet ranks fourth in PSNR on SDSD-indoor but shares the worst LPIPS with SCI.")
    H("7.3 Efficiency claims depend on the image size", 2)
    P("Efficiency is usually reported as parameters and FLOPs on a small input. At 4K the ranking changes: LYT-Net "
      "(0.045 M parameters) is 2.7 times slower than Retinexformer (1.61 M) because global self-attention scales with "
      "the square of the number of positions, and R2RNet's full-resolution FFT branch makes it the slowest. For UHD "
      "applications the runtime at the target resolution, and the memory needed for one tile, are the relevant "
      "measures.")
    H("7.4 Reported versus reproduced results", 2)
    P("Our LOL-v2-Real scores are below the published ones: Retinexformer 20.88 dB (paper 22.80), HVI-CIDNet 19.66 dB "
      "(24.11 without GT-mean), LYT-Net 19.60 dB (27.80–28.41 with GT-mean and test-set selection). Three factors "
      "explain this: our runs used 17–30 % of the official LOL-v2 schedules; we select checkpoints on a held-out "
      "validation split, never on the test set; and we apply no GT-mean correction, which alone adds about 4–5 dB "
      "according to the official READMEs. The ranking under equal conditions is therefore the meaningful result here, "
      "not the absolute values. Equal compute also favours fast learners: Retinexformer on SDSD-indoor and R2RNet on "
      "LOL-v2-Real and SDSD-indoor ran their complete official schedules, whereas URetinex-Net++ ran 0.5 % of its "
      "schedule on UHD-LL.")
    H("7.5 What the datasets reveal", 2)
    B("**SDSD-indoor** gives the highest scores and the smallest colour errors: its inputs are nearly neutral and its "
      "frames come from few scenes. Holding out whole scenes for validation was essential; random frames would have "
      "leaked near-duplicates into validation.")
    B("**LOL-v2-Real** has ambiguous target brightness: every supervised model over-brightened its outputs (channel "
      "gains 1.16–1.51), which is why GT-mean correction is so common in the literature, and why it inflates scores.")
    B("**UHD-LL** tests scalability. It forced memory workarounds (smaller tiles for R2RNet, sub-images for "
      "URetinex-Net++, crops for SCI), introduced tile seams, and its test set is harder than a random part of its "
      "training set, so validation scores overestimate test scores by about 3 dB.")
    H("7.6 Limitations of this study", 2)
    B("One seed per run; given the seed sensitivity found above, differences below about 1 dB should not be "
      "over-interpreted.")
    B("The 4-hour budget covers very different fractions of the official schedules (0.5–100 %), which favours models "
      "that learn quickly; longer schedules could change the order among the middle models.")
    B("Models without official settings for SDSD-indoor and UHD-LL used their LOL-v2-Real settings; Retinexformer used "
      "batch 4 instead of 8 on LOL-v2-Real and UHD-LL because of GPU memory.")
    B("4K testing uses tiles with uniform blending; R2RNet uses smaller tiles than the other models.")


def conclusion():
    H("8. Conclusion", 1)
    P("Under the same training budget and evaluation rules, Retinexformer is the most accurate model on LOL-v2-Real "
      "and SDSD-indoor, and HVI-CIDNet on 4K UHD-LL, where it also has the most faithful colours. LYT-Net offers most "
      "of that accuracy at a fraction of the size for small images, but not at 4K. SCI remains the choice only when "
      "speed outweighs quality. The multi-stage decomposition models, R2RNet and URetinex-Net++, were the least "
      "reliable: their quality depended on lucky initialisations, on a brightness ratio unknown at test time, or was "
      "lost to an achromatic reflectance. Practical recommendations follow: report scores without GT-mean "
      "correction and with validation-based selection; check colour, not only PSNR; measure runtime at the target "
      "resolution; and add explicit colour and reflectance constraints to decomposition losses. Natural next steps "
      "are several seeds per run, longer schedules for the models still improving on UHD-LL, and feathered tile "
      "blending for 4K output.")


def references():
    H("References", 1)
    refs = [
        "Y. Cai, H. Bian, J. Lin, H. Wang, R. Timofte, and Y. Zhang, “Retinexformer: One-stage Retinex-based "
        "Transformer for Low-light Image Enhancement,” in Proc. IEEE/CVF Int. Conf. Computer Vision (ICCV), 2023, "
        "pp. 12470–12479. doi:10.1109/ICCV51070.2023.01149",
        "L. Ma, T. Ma, C. Xu, J. Liu, X. Fan, Z. Luo, and R. Liu, “Learning With Self-Calibrator for Fast and Robust "
        "Low-Light Image Enhancement,” IEEE Trans. Pattern Anal. Mach. Intell., vol. 47, no. 10, pp. 9095–9112, 2025. "
        "doi:10.1109/TPAMI.2025.3586712",
        "W. Wu, J. Weng, P. Zhang, X. Wang, W. Yang, and J. Jiang, “Interpretable Optimization-Inspired Unfolding "
        "Network for Low-Light Image Enhancement,” IEEE Trans. Pattern Anal. Mach. Intell., vol. 47, no. 4, "
        "pp. 2545–2562, 2025. doi:10.1109/TPAMI.2024.3524538",
        "Q. Yan, Y. Feng, C. Zhang, G. Pang, K. Shi, P. Wu, W. Dong, J. Sun, and Y. Zhang, “HVI: A New Color Space for "
        "Low-light Image Enhancement,” in Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR), 2025, "
        "pp. 5678–5687. doi:10.1109/CVPR52734.2025.00533",
        "J. Hai, Z. Xuan, R. Yang, Y. Hao, F. Zou, F. Lin, and S. Han, “R2RNet: Low-light image enhancement via "
        "Real-low to Real-normal Network,” J. Visual Communication and Image Representation, vol. 90, 103712, 2023. "
        "doi:10.1016/j.jvcir.2022.103712",
        "A. Brateanu, R. Balmez, A. Avram, C. Orhei, and C. Ancuti, “LYT-NET: Lightweight YUV Transformer-Based "
        "Network for Low-Light Image Enhancement,” IEEE Signal Processing Letters, vol. 32, pp. 2065–2069, 2025. "
        "doi:10.1109/LSP.2025.3563125",
        "W. Yang, W. Wang, H. Huang, S. Wang, and J. Liu, “Sparse Gradient Regularized Deep Retinex Network for Robust "
        "Low-Light Image Enhancement,” IEEE Trans. Image Processing, vol. 30, pp. 2072–2086, 2021. "
        "doi:10.1109/TIP.2021.3050850",
        "R. Wang, X. Xu, C.-W. Fu, J. Lu, B. Yu, and J. Jia, “Seeing Dynamic Scene in the Dark: A High-Quality Video "
        "Dataset with Mechatronic Alignment,” in Proc. IEEE/CVF Int. Conf. Computer Vision (ICCV), 2021, "
        "pp. 9680–9689. doi:10.1109/ICCV48922.2021.00956",
        "X. Xu, R. Wang, C.-W. Fu, and J. Jia, “SNR-Aware Low-light Image Enhancement,” in Proc. IEEE/CVF Conf. "
        "Computer Vision and Pattern Recognition (CVPR), 2022, pp. 17693–17703. doi:10.1109/CVPR52688.2022.01719",
        "C. Li, C.-L. Guo, M. Zhou, Z. Liang, S. Zhou, R. Feng, and C. C. Loy, “Embedding Fourier for "
        "Ultra-High-Definition Low-Light Image Enhancement,” in Proc. Int. Conf. Learning Representations (ICLR), "
        "2023. arXiv:2302.11831",
        "Z. Wang, A. C. Bovik, H. R. Sheikh, and E. P. Simoncelli, “Image quality assessment: from error visibility to "
        "structural similarity,” IEEE Trans. Image Processing, vol. 13, no. 4, pp. 600–612, 2004. "
        "doi:10.1109/TIP.2003.819861",
        "R. Zhang, P. Isola, A. A. Efros, E. Shechtman, and O. Wang, “The Unreasonable Effectiveness of Deep Features "
        "as a Perceptual Metric,” in Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR), 2018, "
        "pp. 586–595. doi:10.1109/CVPR.2018.00068",
    ]
    for i, r in enumerate(refs, 1):
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(0.9)
        p.paragraph_format.first_line_indent = Cm(-0.9)
        p.paragraph_format.space_after = Pt(4)
        run = p.add_run(f"[{i}]\t{r}")
        run.font.size = Pt(9.5)


def appendices():
    page_break()
    H("Appendix A. Per-model results", 1)
    P("For each model: one typical test scene per dataset (the first scene of Figures 4–6) with the low-light input, "
      "the model's output (PSNR / SSIM) and the ground truth.")
    for m in ALL:
        figure(f"fig_model_{m.replace('+', 'p')}", f"{m}: input, output and ground truth on LOL-v2-Real, "
                                                   f"SDSD-indoor and UHD-LL.", width=5.6)
    page_break()
    H("Appendix B. Training incidents and how they were handled", 1)
    rows = [["Model", "What happened", "Handling"],
            ["HVI-CIDNet", "Some initialisations push the intensity output below zero early on; its clamp then blocks "
                           "all gradients and the model outputs black (trial: 2 of 3 seeds).",
             "Restart from a new seed if validation SSIM < 0.05 after the warm-up; the final runs passed at seed 42."],
            ["URetinex-Net++", "SDSD-indoor run 1: the illumination network's ReLU output was zero from "
                               "initialisation, the adjustment ratio exploded, validation 7.2 dB.",
             "Restart of the unfolding stage when its smoothness loss is exactly zero; run repeated."],
            ["URetinex-Net++", "UHD-LL: the adjustment-stage brightness ratio reached 159 on near-black patches and "
                               "training diverged to NaN.", "Ratio capped at 20 (8 patches affected); stage repeated."],
            ["R2RNet", "Decomposition collapse: the low-light reflectance saturates at 1 and every output is grey "
                       "(LOL-v2 and SDSD first runs; SDSD tries 1–3).",
             "Check at each Decom checkpoint (saturation) and at its end (flatness); up to 4 initialisations, the last "
             "kept and reported."],
            ["R2RNet", "Dead Relight output: zero on every pixel from step 0 for ~70 % of initialisations (LOL-v2 "
                       "run 2 scored 6.27 dB).",
             "Before training, Relight-Net is re-drawn until its output is alive (SDSD: 7 dead draws); checked again at "
             "every checkpoint."],
            ["R2RNet", "Validation inside the training process kept the training graphs on the GPU (5.2 GB) and "
                       "spilled into slow shared memory.",
             "Graphs freed before validation (no weight change); the SDSD run was resumed from its checkpoint."],
            ["Retinexformer", "The official LOL-v2 setting needs 12.5 GB.", "Batch 4 instead of 8 on LOL-v2-Real "
                                                                           "and UHD-LL."],
            ["SCI, URetinex-Net++", "4K images do not fit in memory (SCI) or load too slowly (URetinex-Net++).",
             "SCI trains on 600×400 crops; URetinex-Net++ on 960×540 sub-images of the same UHD-LL pairs."]]
    caption("Table", "Training incidents and their handling. Every rule only decides which initialisation is kept; "
                     "no method was modified (official repositories unchanged).")
    table(rows, [1.15, 2.85, 2.5], size=8.5)
    H("Appendix C. Selected checkpoints", 1)
    rows = [["Model"] + [f"{SHORT[d]} checkpoint (val PSNR)" for d in DATASETS]]
    for m in ALL:
        row = [m]
        for d in DATASETS:
            b = STATE[m, d]["best"] or {"checkpoint": SUMMARY[m, d]["checkpoint"]}
            ck = str(b.get("checkpoint", "")).replace("\\", "/")
            mt = re.search(r"ep(\d+)\.pth$", ck)
            if m == "URetinex-Net++" and mt:
                ck = f"adjust epoch {mt.group(1)}, ratio {b.get('ratio')}"
            elif m != "R2RNet":
                ck = ck.split("/")[-1]
            v = b.get("val_psnr") or b.get("psnr")
            row.append(f"{ck}" + (f" ({float(v):.2f} dB)" if v else ""))
        rows.append(row)
    caption("Table", "Checkpoint used for testing in each run and its validation PSNR (SCI: final checkpoint).")
    table(rows, [1.15, 1.8, 1.8, 1.8], size=8)
    P("Code and data handling scripts: scripts/ (training wrappers, run_queue.py, test_models.py, "
      "measure_complexity.py, check_outputs.py, make_figures.py, make_report.py); protocol: docs/protocol.md.", size=9.5)


def main():
    setup()
    title_page()
    abstract_toc()
    introduction()
    selection()
    model_entries()
    dataset_entries()
    protocol()
    results()
    discussion()
    conclusion()
    references()
    appendices()
    cp = doc.core_properties
    cp.author = cp.last_modified_by = "Ammar Saad"
    cp.title = "Retinex-Centred Low-Light Image Enhancement under an Equal Compute Budget"
    cp.subject = "Advanced Machine Learning - Assignment 4"
    cp.comments = ""
    cp.keywords = "low-light image enhancement; Retinex; benchmark"
    OUT.parent.mkdir(exist_ok=True)
    doc.save(OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
