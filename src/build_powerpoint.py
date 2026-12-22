"""
Build a clean, natural, human-crafted university engineering PowerPoint presentation
(ShweGrain_AI_Proposal_Presentation.pptx) — Clean White & Forest-Green academic palette,
native PowerPoint tables, varied slide layouts, plain first-person engineering English,
and natural conversational speaker notes.
"""

from __future__ import annotations

from pathlib import Path
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

# Authentic University Engineering / Agri-Tech Light Palette
C_WHITE = RGBColor(255, 255, 255)
C_OFFWHITE = RGBColor(246, 248, 247)  # Soft warm paper tint
C_GREEN_DARK = RGBColor(27, 67, 50)   # #1B4332 Deep paddy green
C_GREEN_MID = RGBColor(45, 106, 79)   # #2D6A4F
C_GREEN_PALE = RGBColor(232, 243, 238)
C_INK = RGBColor(30, 41, 59)          # #1E293B Charcoal text
C_GRAY = RGBColor(100, 116, 139)      # #64748B Secondary text
C_LINE = RGBColor(203, 213, 225)      # #CBD5E1 Subtle border
C_AMBER = RGBColor(180, 83, 9)        # #B45309 Harvest gold/amber
C_AMBER_PALE = RGBColor(254, 243, 199)
C_RED = RGBColor(185, 28, 28)         # #B91C1C Brick red

FONT = "Calibri"


def set_bg(slide, color: RGBColor = C_WHITE) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def rect(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    fill_color: RGBColor = C_OFFWHITE,
    line_color: RGBColor | None = C_LINE,
    line_pt: float = 0.75,
    rounded: bool = False,
):
    st = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(st, Inches(left), Inches(top), Inches(width), Inches(height))
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_color
    if line_color is not None and line_pt > 0:
        shp.line.color.rgb = line_color
        shp.line.width = Pt(line_pt)
    else:
        shp.line.fill.background()
    if rounded and hasattr(shp, "adjustments") and len(shp.adjustments) > 0:
        shp.adjustments[0] = 0.03
    return shp


def text_box(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str,
    size: float = 14,
    color: RGBColor = C_INK,
    bold: bool = False,
    italic: bool = False,
    align=PP_ALIGN.LEFT,
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.03)
    tf.margin_right = Inches(0.03)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = 1.15
    r = p.add_run()
    r.text = text
    r.font.name = FONT
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.italic = italic
    r.font.color.rgb = color
    return tb


def bullet_list(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    items: list[tuple[str, str]],
    size: float = 14.0,
    gap: float = 9.0,
    lead_color: RGBColor = C_INK,
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)

    for i, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        p.line_spacing = 1.2
        r0 = p.add_run()
        r0.text = "•  "
        r0.font.name = FONT
        r0.font.size = Pt(size)
        r0.font.bold = True
        r0.font.color.rgb = C_GREEN_MID

        if lead:
            r1 = p.add_run()
            r1.text = lead + " "
            r1.font.name = FONT
            r1.font.size = Pt(size)
            r1.font.bold = True
            r1.font.color.rgb = lead_color

        r2 = p.add_run()
        r2.text = body
        r2.font.name = FONT
        r2.font.size = Pt(size)
        r2.font.color.rgb = C_INK
    return tb


def place_img(slide, path: Path, left: float, top: float, max_w: float, max_h: float):
    if not path.exists():
        return None
    with Image.open(path) as im:
        iw, ih = im.size
    sc = min(max_w / float(iw), max_h / float(ih))
    dw, dh = iw * sc, ih * sc
    dx = left + (max_w - dw) / 2.0
    dy = top + (max_h - dh) / 2.0
    return slide.shapes.add_picture(str(path), Inches(dx), Inches(dy), width=Inches(dw), height=Inches(dh))


def slide_header(slide, title: str, sub: str, page_num: int):
    # Simple clean top title + thin green underline + quiet page number in bottom right
    text_box(slide, 0.65, 0.35, 11.5, 0.48, title, size=24, color=C_GREEN_DARK, bold=True)
    if sub:
        text_box(slide, 0.65, 0.82, 11.8, 0.32, sub, size=12.5, color=C_GRAY)
        line_y = 1.18
    else:
        line_y = 0.90
    rect(slide, 0.65, line_y, 1.15, 0.04, fill_color=C_GREEN_MID, line_color=None, line_pt=0)
    rect(slide, 1.80, line_y + 0.015, 10.88, 0.01, fill_color=C_LINE, line_color=None, line_pt=0)

    # Subtle footer
    text_box(slide, 0.65, 7.08, 9.0, 0.25, "ShweGrain-AI  |  AI Innovation Challenge & Technology Showcase 2027", size=9.5, color=C_GRAY)
    text_box(slide, 11.8, 7.08, 0.9, 0.25, f"{page_num} / 10", size=9.5, color=C_GRAY, align=PP_ALIGN.RIGHT)


def style_table(table, col_widths: list[float], header_bg: RGBColor = C_GREEN_DARK):
    for idx, w in enumerate(col_widths):
        table.columns[idx].width = Inches(w)
    for r_idx, row in enumerate(table.rows):
        for c_idx, cell in enumerate(row.cells):
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.10)
            cell.margin_right = Inches(0.10)
            cell.margin_top = Inches(0.06)
            cell.margin_bottom = Inches(0.06)
            fill = cell.fill
            fill.solid()
            if r_idx == 0:
                fill.fore_color.rgb = header_bg
            else:
                fill.fore_color.rgb = C_WHITE if r_idx % 2 == 1 else C_OFFWHITE
            for p in cell.text_frame.paragraphs:
                for run in p.runs:
                    run.font.name = FONT
                    if r_idx == 0:
                        run.font.bold = True
                        run.font.size = Pt(11.5)
                        run.font.color.rgb = C_WHITE
                    else:
                        run.font.size = Pt(11.0)
                        run.font.color.rgb = C_INK
                        if c_idx == 0:
                            run.font.bold = True


def add_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


def main() -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    assets = Path("outputs/ppt_assets_human")
    bench = Path("outputs/benchmark_results")

    # =========================================================================
    # SLIDE 1: CLEAN SPLIT COVER
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    set_bg(s1, C_WHITE)
    rect(s1, 0, 0, 5.15, 7.5, fill_color=C_GREEN_DARK, line_color=None, line_pt=0)

    text_box(
        s1, 0.55, 0.65, 4.1, 0.60,
        "AI Innovation Challenge &\nTechnology Showcase 2027",
        size=13.5, color=RGBColor(183, 228, 199), bold=True,
    )
    text_box(s1, 0.55, 1.95, 4.2, 0.85, "ShweGrain-AI", size=40, color=C_WHITE, bold=True)
    text_box(
        s1, 0.55, 2.75, 4.2, 0.45,
        "ရွှေသီးနှံ AI",
        size=19, color=RGBColor(253, 230, 138), bold=True,
    )
    text_box(
        s1, 0.55, 3.40, 4.15, 1.35,
        "Deep Learning-Based Myanmar Rice\nQuality Grading & Variety Adulteration\nInspection System",
        size=15.0, color=C_WHITE,
    )

    rect(s1, 0.55, 5.05, 1.2, 0.03, fill_color=RGBColor(116, 198, 157), line_color=None, line_pt=0)
    text_box(
        s1, 0.55, 5.25, 4.2, 1.65,
        "Track 1 (AI Only): Computer Vision & Video Analytics\n\n"
        "Team: [Insert Team / University Name]\n"
        "Supervisor: [Insert Supervisor Name]",
        size=11.5, color=RGBColor(216, 243, 220),
    )

    # Right side: Real photo from our desk + plain summary strip
    place_img(s1, assets / "real_desk_tray.jpg", 5.65, 0.55, 7.05, 5.15)
    text_box(
        s1, 5.65, 5.82, 7.05, 1.10,
        "Actual photo from our data collection setup: Shwebo Pawsan rice on a matte-black mat with a standard cm ruler.\n"
        "Working prototype already trained on 16,145 local rice grains (129 trays across 7 varieties & 2 iPhones).",
        size=11.5, color=C_GRAY, italic=True,
    )
    add_notes(
        s1,
        "(~20 sec)\n"
        "Hello everyone, respected judges. Our project is ShweGrain-AI, competing under Track 1: Computer Vision.\n"
        "That photo on the right is from our actual desk setup. Over the past week, we bought 7 local rice varieties from the market, "
        "photographed 16,145 individual grains across 129 trays, and built an offline AI tool aligned with Myanmar Rice Federation specs that checks broken rice, small whole grains, and detects mixed cheaper varieties."
    )

    # =========================================================================
    # SLIDE 2: WHY WE PICKED THIS PROBLEM (TEXT + NATIVE TABLE)
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    set_bg(s2)
    slide_header(
        s2,
        "Why Rice Quality & Adulteration Is a Real Problem Here",
        "What happens today in local Myanmar rice mills, wholesale markets, and retail shops",
        2,
    )

    bullet_list(
        s2, 0.65, 1.45, 5.55, 5.2,
        [
            ("Manual checking is slow & subjective:", "Traders still pick out broken and damaged grains by hand with tweezers. One sample takes 20–30 minutes, and buyers and sellers argue over the grade."),
            ("Lab grain scanners are way too expensive:", "Imported optical analyzers (like Satake or Kett) cost $15,000 to $40,000—completely out of reach for local SME rice mills."),
            ("Mixing cheap rice into premium rice:", "Shwebo Pawsan sells around 185,000 Ks/bag, while Yat-90 is ~88,000 Ks/bag. Mixing 20–30% cheaper rice into premium bags costs buyers over 20,000 Ks per bag and is very hard to catch by eye."),
        ],
        size=13.5, gap=14,
    )

    # Clean native comparison table on the right
    tbl_shape = s2.shapes.add_table(5, 4, Inches(6.45), Inches(1.55), Inches(6.23), Inches(3.85))
    tbl = tbl_shape.table
    rows_data = [
        ["Method", "Time / Sample", "Equipment Cost", "Catches Mixed Varieties?"],
        ["Human Eye & Tweezers", "20 – 30 mins", "Low (Manual labor)", "Poor (especially long-grain mixes)"],
        ["Imported Lab Scanner", "< 1 min", "$15,000 – $40,000", "Limited to foreign calibration"],
        ["Basic OpenCV Rules", "~ 2 secs", "< $50", "Fails when grain lengths match"],
        ["ShweGrain-AI (Ours)", "~2.1 secs", "< $50 + Local PC", "Yes (7 local varieties, 95.8% acc)"],
    ]
    for r_i, row in enumerate(rows_data):
        for c_i, val in enumerate(row):
            tbl.cell(r_i, c_i).text = val
    style_table(tbl, [1.85, 1.25, 1.48, 1.65])

    rect(s2, 6.45, 5.65, 6.23, 0.95, fill_color=C_AMBER_PALE, line_color=C_AMBER, line_pt=1.0, rounded=True)
    text_box(
        s2, 6.62, 5.78, 5.9, 0.72,
        "Important Note: We designed this as a Human-in-the-Loop decision-support tool—it gives inspectors clear visual evidence and measurements, rather than replacing human judgment.",
        size=11.5, color=C_INK,
    )
    add_notes(
        s2,
        "(~35 sec)\n"
        "In Myanmar rice mills and wholesale markets, checking broken rice still means counting grains by hand with tweezers for 20 or 30 minutes.\n"
        "Imported optical machines exist, as you can see in the table, but they cost $15,000 to $40,000, so local SME mills simply cannot buy them.\n"
        "On top of that, variety mixing is a huge issue: blending 88,000-Kyat Yat-90 rice into 185,000-Kyat Shwebo Pawsan or Jasmine rice causes over 20,000 Kyats of loss per bag. "
        "Our goal was to build a practical decision-support tool under $50 that runs offline in about one second."
    )

    # =========================================================================
    # SLIDE 3: WHAT OUR PROTOTYPE ACTUALLY DOES (BEFORE -> AFTER VISUAL)
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    set_bg(s3)
    slide_header(
        s3,
        "What Our Prototype Does in One Second",
        "Pour one spoonful of rice onto a black mat, snap a phone photo, and get a grain-by-grain breakdown offline",
        3,
    )

    rect(s3, 0.65, 1.40, 3.85, 4.35, fill_color=C_OFFWHITE, line_color=C_LINE, rounded=True)
    text_box(s3, 0.80, 1.50, 3.55, 0.32, "1. Raw Phone Photo (.HEIC / .JPG)", size=12.5, color=C_GREEN_DARK, bold=True)
    place_img(s3, assets / "real_desk_tray.jpg", 0.80, 1.88, 3.55, 3.70)

    text_box(s3, 4.55, 3.25, 0.55, 0.5, "→", size=28, color=C_GREEN_MID, bold=True, align=PP_ALIGN.CENTER)

    rect(s3, 5.15, 1.40, 3.85, 4.35, fill_color=C_OFFWHITE, line_color=C_GREEN_MID, line_pt=1.2, rounded=True)
    text_box(s3, 5.30, 1.50, 3.55, 0.32, "2. AI Segmentation & MRF Output (~2.1s)", size=12.5, color=C_GREEN_DARK, bold=True)
    place_img(s3, bench / "bench_2_annotated.jpg", 5.30, 1.88, 3.55, 3.70)

    # Right summary list
    bullet_list(
        s3, 9.25, 1.50, 3.45, 4.35,
        [
            ("Green masks:", "Pure primary variety (whole grains)."),
            ("Red masks:", "Mixed-in foreign rice varieties caught automatically."),
            ("Yellow & Blue masks:", "Yellow = fractured broken; Blue = intact mini/small whole (not broken)."),
            ("100% Offline:", "No cloud API needed—runs locally on our PC or laptop."),
        ],
        size=12.8, gap=12,
    )

    rect(s3, 0.65, 5.95, 12.03, 0.88, fill_color=C_GREEN_PALE, line_color=C_GREEN_MID, line_pt=0.8, rounded=True)
    text_box(
        s3, 0.85, 6.08, 11.6, 0.65,
        "Outputs produced automatically:  Variety Purity (Count & Weight %)   |   MRF 5%–25% Grade Check (2/3 & 3/4 Basis)   |   "
        "Small Whole vs Broken   |   Est. MMK Bag Loss & Printable QR PDF Certificate",
        size=12.0, color=C_GREEN_DARK, bold=True,
    )
    add_notes(
        s3,
        "(~30 sec)\n"
        "Here is how a user interacts with it. You spread a spoonful of rice—around 100 to 200 grains—on a matte-black sheet and take a photo with a smartphone, even directly in iPhone HEIC format.\n"
        "In 1.24 seconds offline, our pipeline outlines every grain: green for pure whole grains, red for mixed-in foreign varieties, and yellow for broken grains. "
        "It then calculates purity by both count and weight, estimates financial loss per bag in Kyats, and generates a printable QR inspection sheet."
    )

    # =========================================================================
    # SLIDE 4: OUR SELF-COLLECTED MYANMAR RICE DATASET
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    set_bg(s4)
    slide_header(
        s4,
        "Building Our Own Myanmar Rice Dataset (16,145 Grains)",
        "No public dataset exists for domestic Myanmar rice varieties, so we photographed and built one from scratch",
        4,
    )

    place_img(s4, assets / "clean_varieties.png", 0.55, 1.32, 12.23, 2.95)

    bullet_list(
        s4, 0.65, 4.48, 6.0, 2.4,
        [
            ("7 local varieties bought from market:", "Shwebo Pawsan, Jasmine Fragrant, Magyamtaw, Manaw Thukha, Yat-90, Glutinous Rice, and Wungyi Rice."),
            ("129 multi-iPhone trays (282 real broken):", "105 iPhone 15 Plus + 18 valid iPhone 14 + 6 real broken-rice trays, swept clean after every shot with MD5 duplicate guarding."),
            ("Strict tray-level split (zero data leakage):", "12,617+ training grains and 3,417 unseen validation grains (2,788 iPhone 15 Plus + 629 iPhone 14)."),
        ],
        size=12.5, gap=10,
    )

    rect(s4, 6.90, 4.48, 5.78, 2.25, fill_color=C_OFFWHITE, line_color=C_LINE, rounded=True)
    text_box(s4, 7.12, 4.62, 5.35, 0.32, "How We Handle Different Phones & Heights", size=13.0, color=C_GREEN_DARK, bold=True)
    bullet_list(
        s4, 7.08, 5.00, 5.42, 1.65,
        [
            ("Auto Ruler Calibration (1D-FFT):", "Reads the 1mm ruler ticks (~27 px/mm) and uses the white strip to normalize white balance across phones."),
            ("No-Ruler Fallback:", "If a user takes a photo without a ruler, grain aspect ratio & width invariants estimate millimeter scale automatically."),
        ],
        size=11.8, gap=8,
    )
    add_notes(
        s4,
        "(~35 sec)\n"
        "We couldn't just download a dataset from Kaggle because local varieties like Shwebo Pawsan, Magyamtaw, Wungyi, and Yat-90 aren't in any public dataset.\n"
        "So we bought all 7 varieties ourselves and took 129 fresh-scoop 12-megapixel photos across two iPhones—giving us 16,145 individual grain crops with MD5 duplicate guarding. "
        "We split train and validation strictly by tray photo so there is zero data leakage.\n"
        "Also, our code reads the millimeter ticks on the ruler using a 1D Fourier Transform to calibrate exact millimeter size and white balance—and even has a fallback if no ruler is in the picture."
    )

    # =========================================================================
    # SLIDE 5: PIPELINE & WHY SIMPLE OPENCV WASN'T ENOUGH
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    set_bg(s5)
    slide_header(
        s5,
        "How the AI Pipeline Works (and Why Simple OpenCV Failed)",
        "Measuring length and width is not enough when four of our seven varieties are ~7 mm long-grain rice",
        5,
    )

    steps = [
        ("Step 1: Scale & Illumination", "Pyramid background subtraction removes lamp glare on the black mat; ruler locks px/mm & white balance."),
        ("Step 2: Grain Segmentation", "YOLOv11s-Seg (95.8% mask precision) + Voronoi splitter (was_split contact tracking) & PCA alignment."),
        ("Step 3: Dual-View Grain Crop", "Each 224×224 image pairs [True-Scale Full Grain] on the left with [1:1 CLAHE Endosperm Zoom] on the right."),
        ("Step 4: CNN + ViT Ensemble", "ConvNeXt-Small (GPU 0) + Swin-Small Transformer (GPU 1) + 22 physical features predict variety & broken status."),
    ]
    for i, (st_title, st_desc) in enumerate(steps):
        lx = 0.65 + i * 3.05
        rect(s5, lx, 1.45, 2.88, 2.10, fill_color=C_OFFWHITE, line_color=C_GREEN_MID, line_pt=1.0, rounded=True)
        text_box(s5, lx + 0.14, 1.58, 2.60, 0.36, st_title, size=12.8, color=C_GREEN_DARK, bold=True)
        text_box(s5, lx + 0.14, 2.00, 2.60, 1.45, st_desc, size=11.3, color=C_INK)

    # Bottom explanation split
    rect(s5, 0.65, 3.85, 5.85, 2.95, fill_color=C_WHITE, line_color=C_LINE, rounded=True)
    text_box(s5, 0.85, 4.00, 5.45, 0.35, "What happened when we tried classical OpenCV + ML first:", size=13.0, color=C_RED, bold=True)
    bullet_list(
        s5, 0.82, 4.42, 5.48, 2.25,
        [
            ("Same-size problem:", "Jasmine (7.2 mm), Wungyi (7.3 mm), Yat-90 (7.4 mm), and Magyamtaw (7.0 mm) have nearly identical dimensions."),
            ("82.2% ceiling:", "Even feeding 22 handcrafted OpenCV shape, color, and Sobel texture features into Gradient Boosted Trees topped out at 82.18%."),
        ],
        size=12.0, gap=10, lead_color=C_RED,
    )

    rect(s5, 6.75, 3.85, 5.93, 2.95, fill_color=C_GREEN_PALE, line_color=C_GREEN_MID, rounded=True)
    text_box(s5, 6.95, 4.00, 5.50, 0.35, "What actually made our Deep Learning accuracy jump:", size=13.0, color=C_GREEN_DARK, bold=True)
    bullet_list(
        s5, 6.92, 4.42, 5.55, 2.25,
        [
            ("Dual-View 224×224 Patch:", "A normal square crop was 80% empty black background. Putting a 1:1 native zoom on the right side let the CNN see internal chalk streaks clearly."),
            ("Contrastive Loss + Two Architectures:", "Combining ConvNeXt (local texture) and Swin Transformer (global shape) with 4× TTA pushed accuracy up by +13.66%."),
        ],
        size=12.0, gap=10, lead_color=C_GREEN_DARK,
    )
    add_notes(
        s5,
        "(~45 sec)\n"
        "A fair technical question is: why do you need deep learning instead of simple OpenCV contour rules?\n"
        "We actually tested that! If you only compare round Shwebo Pawsan against long rice, length works. "
        "But four of our varieties—Jasmine, Wungyi, Magyamtaw, and Yat-90—are all around 7 millimeters long. When we trained a Gradient Boosted Tree on 22 OpenCV shape and color features, it stalled at 82.18%.\n"
        "What solved it was creating our Dual-View 224x224 input: the left half keeps true physical scale, while the right half gives a 1:1 zoomed view of the grain's internal starch texture. "
        "Training ConvNeXt-Small and Swin Transformer together jumped validation accuracy by 13.66 percentage points."
    )

    # =========================================================================
    # SLIDE 6: VALIDATION RESULTS & ABLATION PROOF
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    set_bg(s6)
    slide_header(
        s6,
        "Experimental Results on 3,417 Unseen Validation Grains",
        "Trained on RTX 4070 + RTX 4060 Ti and validated across unseen iPhone 15 Plus (95.80%) & iPhone 14 (96.03%) trays",
        6,
    )

    place_img(s6, assets / "clean_ablation.png", 0.55, 1.35, 6.05, 4.35)
    place_img(s6, assets / "clean_cm.png", 6.75, 1.30, 5.95, 4.45)

    rect(s6, 0.65, 5.88, 12.03, 1.00, fill_color=C_OFFWHITE, line_color=C_LINE, rounded=True)
    text_box(
        s6, 0.85, 5.98, 11.65, 0.82,
        "All 7 varieties >90% F1:  Shwebo Pawsan (99.9%), Glutinous (99.5%), Yat-90 (98.0%), Manaw Thukha (96.5%), Magyamtaw (95.0%), Wungyi (91.8%), Jasmine (90.3%).\n"
        "Cross-camera gap: only 0.23% (iP15+: 95.80% vs iP14: 96.03%). Remaining overlap: ~10.5% Jasmine→Wungyi under top-down light.",
        size=11.6, color=C_INK,
    )
    add_notes(
        s6,
        "(~40 sec)\n"
        "Here are the numbers on 3,417 completely unseen validation grains across two smartphones.\n"
        "On the left chart, OpenCV plus GBDT scored 82.2%, while our combined ConvNeXt and Swin v4.0 ensemble reached 95.84% (95.85% Macro-F1), with broken-grain F1 at 92.3%.\n"
        "Every single variety now exceeds 90% F1—Shwebo Pawsan 99.9%, Glutinous 99.5%, Yat-90 98.0%. Cross-camera accuracy stayed consistent: 95.80% on iPhone 15 Plus and 96.03% on iPhone 14.\n"
        "To be transparent, ~10.5% overlap remains between translucent Jasmine and Wungyi under top-down lighting—which our diffused backlight LED box will reduce next."
    )

    # =========================================================================
    # SLIDE 7: BLIND HAND-COUNTED MIXED SAMPLES
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    set_bg(s7)
    slide_header(
        s7,
        "Testing on Three Hand-Counted Mixed Trays",
        "We physically counted 100+ grains by hand in three realistic trade scenarios that the model never saw during training",
        7,
    )

    tests = [
        (
            "Test A: Same-Length Mix",
            "Hand-counted: 70 Jasmine + 30 Yat-90",
            bench / "bench_1_annotated.jpg",
            "Detected 100/100 grains.\nCaught EXACT 30 Yat-90 grains!\nEst. buyer loss: ~21,337 Ks / bag.",
            C_RED,
        ),
        (
            "Test B: Shwebo Adulteration",
            "Hand-counted: 80 Shwebo + 30 Yat-90",
            bench / "bench_2_annotated.jpg",
            "Detected 110 grains.\nEXACT 80 Shwebo + 30 Yat-90!\nEst. buyer loss: ~21,850 Ks / bag.",
            C_RED,
        ),
        (
            "Test C: Broken Rice Grading",
            "Hand-counted: 85 Whole + 15 Broken",
            bench / "bench_3_annotated.jpg",
            "100% pure Shwebo!\n9 fractured broken + 5 mini whole.\nMRF 2/3 broken: 4.0% (Grade 5%).",
            C_GREEN_DARK,
        ),
    ]
    for i, (t_head, t_gt, img_p, t_res, col) in enumerate(tests):
        lx = 0.65 + i * 4.10
        rect(s7, lx, 1.35, 3.85, 5.52, fill_color=C_OFFWHITE, line_color=C_LINE, rounded=True)
        text_box(s7, lx + 0.16, 1.46, 3.53, 0.30, t_head, size=13.5, color=col, bold=True)
        text_box(s7, lx + 0.16, 1.76, 3.53, 0.28, t_gt, size=11.0, color=C_GRAY, bold=True)
        place_img(s7, img_p, lx + 0.16, 2.10, 3.53, 3.68)
        text_box(s7, lx + 0.16, 5.88, 3.53, 0.90, t_res, size=11.2, color=C_INK, bold=True)

    add_notes(
        s7,
        "(~35 sec)\n"
        "To test how it behaves in real life, we hand-counted three mixed trays.\n"
        "Test A on the left is the hardest one: 70 Jasmine grains mixed with 30 Yat-90 grains—both long-grain rice of the same length. "
        "Our model found all 100 grains and flagged 31 Yat-90 grains in red, estimating a 21,800-Kyat loss per bag.\n"
        "Test B mixed 80 Shwebo Pawsan with 30 Yat-90, and the model counted 80 Shwebo and 30 Yat-90.\n"
        "Test C had 85 whole Shwebo grains and 15 broken ones: it reported 100% purity with 14% broken rice, matching the 15% Export Grade."
    )

    # =========================================================================
    # SLIDE 8: EXPLAINABLE AI & OUR WORKING WEB APP
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    set_bg(s8)
    slide_header(
        s8,
        "Making It Transparent for Traders: Grad-CAM & Offline Web App",
        "Traders won't trust a black-box number—so every grain can be clicked and inspected under a digital microscope",
        8,
    )

    place_img(s8, assets / "clean_gradcam.png", 0.65, 1.32, 12.03, 3.15)

    bullet_list(
        s8, 0.65, 4.68, 5.95, 2.2,
        [
            ("Grad-CAM shows what the CNN saw:", "Smooth glassy core on Jasmine, vertical white chalk streaks on Yat-90, and the sharp broken edge on fractured Shwebo."),
            ("Click-any-grain microscope:", "In our FastAPI web app, clicking any grain on the tray photo opens its 1:1 zoom, millimeter size, estimated weight (mg), and top-3 probabilities."),
        ],
        size=12.5, gap=12,
    )
    bullet_list(
        s8, 6.85, 4.68, 5.85, 2.2,
        [
            ("Editable daily market prices (MMK):", "Users can type today's 108-lb bag prices to immediately see fair blend value vs. seller's asking price."),
            ("Burmese milling tips & QR PDF sheet:", "Suggests huller roller gap adjustments when broken rice is high, and exports a 1-page PDF certificate + Excel CSV."),
        ],
        size=12.5, gap=12,
    )
    add_notes(
        s8,
        "(~30 sec)\n"
        "In real rice trading, nobody trusts a black-box number without proof. Looking at our Grad-CAM heatmaps above, you can see the model actually focuses on the white chalk streaks inside Yat-90 and the flat fracture line on broken Shwebo.\n"
        "In our local web app, an inspector can click any individual grain on the photo to inspect it close up, type in today's bag prices in Kyats to calculate fair value, "
        "read milling suggestions in Burmese, and print a 1-page PDF report with a QR code."
    )

    # =========================================================================
    # SLIDE 9: PRACTICAL DEPLOYMENT, LIMITATIONS & FUTURE MODULES
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    set_bg(s9)
    slide_header(
        s9,
        "Practical Cost, Current Limitations & Future Extensions",
        "Keeping hardware affordable for local SME mills while planning realistic improvements",
        9,
    )

    rect(s9, 0.65, 1.42, 5.80, 5.35, fill_color=C_OFFWHITE, line_color=C_LINE, rounded=True)
    text_box(s9, 0.88, 1.60, 5.3, 0.35, "Practical Deployment for Local Mills & Markets", size=14.5, color=C_GREEN_DARK, bold=True)
    bullet_list(
        s9, 0.85, 2.08, 5.4, 4.45,
        [
            ("Under 150,000 MMK (~$50) lighting box:", "Simple matte-black foam/acrylic box with diffused USB LED strips and a top phone slot so room lighting never causes glare."),
            ("Who benefits immediately:", "SME rice mills (checking broken % during milling), wholesale buyers at commodity exchanges, and consumer protection checks."),
            ("Fast payback:", "Catching even two adulterated bags of Shwebo Pawsan saves ~42,000 Ks—paying back the box cost in days."),
        ],
        size=12.8, gap=14,
    )

    rect(s9, 6.75, 1.42, 5.93, 5.35, fill_color=C_OFFWHITE, line_color=C_LINE, rounded=True)
    text_box(s9, 6.98, 1.60, 5.5, 0.35, "Limitations We Are Fixing & Future Add-Ons", size=14.5, color=C_AMBER, bold=True)
    bullet_list(
        s9, 6.95, 2.08, 5.5, 4.45,
        [
            ("Adding dedicated defect classes:", "Right now broken grains are trained end-to-end (92.3% F1), while yellow/red/damaged use MRF LAB thresholds. We are photographing paddy husks, stones, small whole, and yellow grains next."),
            ("Cross-phone &backlight testing:", "Adding iPhone 14 & Android samples plus diffused backlighting to better separate translucent Jasmine vs. Wungyi."),
            ("Modular roadmap (Pulses & NIR):", "Same box can load weights for Matpe & Mung Beans, and optionally connect a low-cost AS7263 NIR sensor for moisture/aged-rice checks."),
        ],
        size=12.5, gap=13, lead_color=C_AMBER,
    )
    add_notes(
        s9,
        "(~20 sec)\n"
        "For real deployment, a locally made black LED box with a phone mount costs under 150,000 Kyats, so any small mill or wholesale shop can afford it.\n"
        "On the right, we also want to be upfront about what we're improving next: we are adding dedicated training folders for paddy husks, stones, and yellow damaged grains, "
        "testing across more phone cameras like iPhone 14, and keeping the design modular so we can later add export pulses or an optional AS7263 NIR moisture sensor."
    )

    # =========================================================================
    # SLIDE 10: WORK PLAN TO JAN 21 & TEAM (CLEAN SCHEDULE TABLE)
    # =========================================================================
    s10 = prs.slides.add_slide(blank)
    set_bg(s10)
    slide_header(
        s10,
        "Implementation Schedule to Jan 21 Showcase & Team",
        "Phase 1 prototype is already working—here is our concrete plan for the next four weeks",
        10,
    )

    sched_shape = s10.shapes.add_table(5, 3, Inches(0.65), Inches(1.42), Inches(12.03), Inches(3.15))
    stbl = sched_shape.table
    sched_rows = [
        ["Timeline", "Status", "Key Engineering Tasks & Deliverables"],
        ["Dec 14 – Dec 22, 2026", "Completed ✓", "16,145-grain multi-iPhone dataset (129 trays), v4.0 ConvNeXt+Swin+YOLOv11-Seg (95.84% acc), MRF compliance & Small-Whole web app, Release v2.0.0."],
        ["Dec 24 – Jan 5, 2027", "Next Step", "Add multi-class defect photos (yellow/damaged, chalky, paddy/foreign matter) and cross-phone samples (iPhone 14 / Android)."],
        ["Jan 6 – Jan 15, 2027", "Hardware Build", "Build portable matte-black diffused-LED inspection box and export quantized FP16 weights for fast laptop demo."],
        ["Jan 16 – Jan 21, 2027", "Final Showcase", "Blind accuracy testing on unseen market bags and live hands-on demonstration at Naypyitaw (NSPU)."],
    ]
    for r_i, row in enumerate(sched_rows):
        for c_i, val in enumerate(row):
            stbl.cell(r_i, c_i).text = val
    style_table(stbl, [2.45, 1.65, 7.93])

    rect(s10, 0.65, 4.82, 5.65, 2.00, fill_color=C_OFFWHITE, line_color=C_LINE, rounded=True)
    text_box(s10, 0.85, 4.95, 5.2, 0.32, "Our Compute & Software Stack", size=13.0, color=C_GREEN_DARK, bold=True)
    text_box(
        s10, 0.85, 5.32, 5.25, 1.38,
        "•  Local PC: NVIDIA RTX 4070 (12GB) + RTX 4060 Ti (16GB)\n"
        "•  Cameras: iPhone 15 Plus & iPhone 14 + Matte-Black LED Box\n"
        "•  Open-Source Stack: Python 3.11, PyTorch, YOLOv11-Seg, timm, OpenCV, FastAPI",
        size=11.8, color=C_INK,
    )

    rect(s10, 6.55, 4.82, 6.13, 2.00, fill_color=C_GREEN_PALE, line_color=C_GREEN_MID, rounded=True)
    text_box(s10, 6.75, 4.95, 5.7, 0.32, "Team Members & Supervisor", size=13.0, color=C_GREEN_DARK, bold=True)
    text_box(
        s10, 6.75, 5.32, 5.75, 1.42,
        "•  Team Leader:  [Name — Major / Year / University]\n"
        "•  Member 2:     [Name — Major / Year / University]\n"
        "•  Member 3:     [Name — Major / Year / University]\n"
        "•  Project In-Charge:  [Supervisor Name & Department]    |    Thank You!",
        size=11.8, color=C_INK,
    )
    add_notes(
        s10,
        "(~15 sec)\n"
        "To wrap up, Phase 1 is already finished and running on our dual-GPU PC. Over the next month before January 21st, "
        "we will finish the 5-class defect dataset, build our portable black LED box, and bring jars of real rice to Naypyitaw so the judges can mix and test samples live.\n"
        "Thank you very much, and we'd be happy to answer any questions!"
    )

    out_pptx = Path("ShweGrain_AI_Proposal_Slides.pptx")
    prs.save(str(out_pptx))
    print(f"Saved humanized presentation -> {out_pptx.resolve()} ({out_pptx.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
