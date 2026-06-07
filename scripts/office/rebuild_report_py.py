from pathlib import Path
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.oxml.shared import OxmlElement as SharedOxmlElement
from docx.shared import Inches, Pt, RGBColor
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml.ns import nsmap
from docx.enum.text import WD_BREAK
from docx.enum.section import WD_ORIENT
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls

BASE = Path(__file__).resolve().parents[2]
OUT = BASE / "outputs" / "report" / "TM02HRO_Technical_Report.docx"
FIG = BASE / "outputs" / "report" / "figures"

FONT = "Arial"
BLUE = "2E75B6"
GRAY = "555555"
LIGHT_GRAY = "F5F5F5"
HEADER_GRAY = "CCCCCC"


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    shd.set(qn("w:val"), "clear")
    tc_pr.append(shd)


def set_cell_border(cell, **kwargs):
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_borders = tc_pr.first_child_found_in("w:tcBorders")
    if tc_borders is None:
        tc_borders = OxmlElement("w:tcBorders")
        tc_pr.append(tc_borders)
    for edge in ("left", "top", "right", "bottom", "insideH", "insideV"):
        if edge in kwargs:
            edge_data = kwargs.get(edge)
            tag = "w:" + edge
            element = tc_borders.find(qn(tag))
            if element is None:
                element = OxmlElement(tag)
                tc_borders.append(element)
            for key in ["val", "sz", "space", "color"]:
                if key in edge_data:
                    element.set(qn("w:" + key), str(edge_data[key]))


def set_cell_margins(cell, top=80, bottom=80, start=120, end=120):
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tcMar = tc_pr.first_child_found_in("w:tcMar")
    if tcMar is None:
        tcMar = OxmlElement("w:tcMar")
        tc_pr.append(tcMar)
    for m, v in (("top", top), ("bottom", bottom), ("start", start), ("end", end)):
        node = tcMar.find(qn(f"w:{m}"))
        if node is None:
            node = OxmlElement(f"w:{m}")
            tcMar.append(node)
        node.set(qn("w:w"), str(v))
        node.set(qn("w:type"), "dxa")


def set_repeat_table_header(row):
    trPr = row._tr.get_or_add_trPr()
    tblHeader = OxmlElement("w:tblHeader")
    tblHeader.set(qn("w:val"), "true")
    trPr.append(tblHeader)


def add_page_number(paragraph):
    run = paragraph.add_run()
    fldChar1 = OxmlElement("w:fldChar")
    fldChar1.set(qn("w:fldCharType"), "begin")
    instrText = OxmlElement("w:instrText")
    instrText.set(qn("xml:space"), "preserve")
    instrText.text = " PAGE "
    fldChar2 = OxmlElement("w:fldChar")
    fldChar2.set(qn("w:fldCharType"), "end")
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)


def add_paragraph(doc, text="", *, style=None, align=None, bold=False, italic=False, size=12, color=None, space_after=0, space_before=0):
    p = doc.add_paragraph()
    if style:
        p.style = style
    if align is not None:
        p.alignment = align
    if text:
        r = p.add_run(text)
        r.font.name = FONT
        r.font.size = Pt(size)
        r.bold = bold
        r.italic = italic
        if color:
            r.font.color.rgb = RGBColor.from_string(color)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.space_before = Pt(space_before)
    return p


def add_formula(doc, text):
    return add_paragraph(doc, text, align=WD_ALIGN_PARAGRAPH.CENTER, italic=True, size=11, space_after=4)


def add_placeholder(doc, text, width_inches=7.0):
    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    cell = table.cell(0, 0)
    cell.width = Inches(width_inches)
    set_cell_shading(cell, "CCCCCC")
    set_cell_border(
        cell,
        left={"val": "single", "sz": 4, "color": HEADER_GRAY},
        right={"val": "single", "sz": 4, "color": HEADER_GRAY},
        top={"val": "single", "sz": 4, "color": HEADER_GRAY},
        bottom={"val": "single", "sz": 4, "color": HEADER_GRAY},
    )
    set_cell_margins(cell)
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(text)
    r.font.name = FONT
    r.font.size = Pt(11)
    r.italic = True
    r.font.color.rgb = RGBColor.from_string("333333")
    return table


def add_caption(doc, text):
    return add_paragraph(doc, text, align=WD_ALIGN_PARAGRAPH.CENTER, italic=True, size=10, color=GRAY, space_after=6)


def add_image_with_caption(doc, img_name, width_inches, caption):
    img_path = FIG / img_name
    if not img_path.exists():
        raise FileNotFoundError(img_path)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run()
    r.add_picture(str(img_path), width=Inches(width_inches))
    add_caption(doc, caption)


def build_table(doc, headers, rows, widths):
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    table.style = "Table Grid"
    hdr = table.rows[0]
    set_repeat_table_header(hdr)
    for i, header in enumerate(headers):
        cell = hdr.cells[i]
        cell.width = Inches(widths[i])
        set_cell_shading(cell, BLUE)
        set_cell_border(
            cell,
            left={"val": "single", "sz": 4, "color": HEADER_GRAY},
            right={"val": "single", "sz": 4, "color": HEADER_GRAY},
            top={"val": "single", "sz": 4, "color": HEADER_GRAY},
            bottom={"val": "single", "sz": 4, "color": HEADER_GRAY},
        )
        set_cell_margins(cell)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(header)
        r.font.name = FONT
        r.font.size = Pt(10)
        r.bold = True
        r.font.color.rgb = RGBColor.from_string("FFFFFF")
    for row_idx, row_data in enumerate(rows):
        row = table.add_row()
        for i, value in enumerate(row_data):
            cell = row.cells[i]
            cell.width = Inches(widths[i])
            set_cell_shading(cell, LIGHT_GRAY if row_idx % 2 else "FFFFFF")
            set_cell_border(
                cell,
                left={"val": "single", "sz": 4, "color": HEADER_GRAY},
                right={"val": "single", "sz": 4, "color": HEADER_GRAY},
                top={"val": "single", "sz": 4, "color": HEADER_GRAY},
                bottom={"val": "single", "sz": 4, "color": HEADER_GRAY},
            )
            set_cell_margins(cell)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if i == 0 else WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(str(value))
            r.font.name = FONT
            r.font.size = Pt(10)
    return table


def style_document(doc):
    sec = doc.sections[0]
    sectPr = sec._sectPr
    pgSz = sectPr.find(qn("w:pgSz"))
    if pgSz is None:
        pgSz = OxmlElement("w:pgSz")
        sectPr.append(pgSz)
    pgSz.set(qn("w:w"), "11906")
    pgSz.set(qn("w:h"), "16838")

    pgMar = sectPr.find(qn("w:pgMar"))
    if pgMar is None:
        pgMar = OxmlElement("w:pgMar")
        sectPr.append(pgMar)
    pgMar.set(qn("w:top"), "1440")
    pgMar.set(qn("w:right"), "1440")
    pgMar.set(qn("w:bottom"), "1440")
    pgMar.set(qn("w:left"), "1440")
    pgMar.set(qn("w:header"), "708")
    pgMar.set(qn("w:footer"), "708")
    pgMar.set(qn("w:gutter"), "0")

    styles = doc.styles
    styles["Normal"].font.name = FONT
    styles["Normal"].font.size = Pt(12)
    styles["Normal"].font.color.rgb = RGBColor.from_string("000000")
    styles["Heading 1"].font.name = FONT
    styles["Heading 1"].font.size = Pt(14)
    styles["Heading 1"].font.bold = True
    styles["Heading 1"].font.color.rgb = RGBColor.from_string(BLUE)
    styles["Heading 2"].font.name = FONT
    styles["Heading 2"].font.size = Pt(12)
    styles["Heading 2"].font.bold = True
    styles["Heading 2"].font.color.rgb = RGBColor.from_string(BLUE)

    footer = sec.footer
    fp = footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    fp.clear()
    fp.add_run("Page ").font.name = FONT
    add_page_number(fp)


def add_bullet(doc, text):
    p = doc.add_paragraph(style="Normal")
    p.paragraph_format.left_indent = Inches(0.25)
    p.paragraph_format.first_line_indent = Inches(-0.18)
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run("• ")
    r.font.name = FONT
    r.font.size = Pt(12)
    r = p.add_run(text)
    r.font.name = FONT
    r.font.size = Pt(12)
    return p


def add_numbered(doc, idx, text):
    p = doc.add_paragraph(style="Normal")
    p.paragraph_format.left_indent = Inches(0.25)
    p.paragraph_format.first_line_indent = Inches(-0.18)
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run(f"{idx}. ")
    r.font.name = FONT
    r.font.size = Pt(12)
    r.bold = False
    r = p.add_run(text)
    r.font.name = FONT
    r.font.size = Pt(12)
    return p


def build_doc():
    doc = Document()
    style_document(doc)

    # Cover page
    add_paragraph(doc, "Hella Forvia Timișoara", align=WD_ALIGN_PARAGRAPH.CENTER, bold=True, size=14, color=BLUE, space_after=6, space_before=120)
    add_paragraph(doc, "", align=WD_ALIGN_PARAGRAPH.CENTER)
    add_paragraph(doc, "TM02HRO", align=WD_ALIGN_PARAGRAPH.CENTER, bold=True, size=36, color="000000", space_after=4)
    add_paragraph(doc, "Radar-Camera Validation Pipeline", align=WD_ALIGN_PARAGRAPH.CENTER, bold=True, size=20, color=GRAY, space_after=8)
    add_paragraph(doc, "", align=WD_ALIGN_PARAGRAPH.CENTER)
    add_paragraph(doc, "", align=WD_ALIGN_PARAGRAPH.CENTER)
    add_paragraph(doc, "Technical Report", align=WD_ALIGN_PARAGRAPH.CENTER, italic=True, size=16, space_after=14)
    for _ in range(4):
        add_paragraph(doc, "", align=WD_ALIGN_PARAGRAPH.CENTER)
    add_paragraph(doc, "Author: Azer", align=WD_ALIGN_PARAGRAPH.CENTER)
    add_paragraph(doc, "Programme: M.Eng Automotive Embedded Software", align=WD_ALIGN_PARAGRAPH.CENTER)
    add_paragraph(doc, "University: Politehnica University of Timișoara", align=WD_ALIGN_PARAGRAPH.CENTER)
    add_paragraph(doc, "", align=WD_ALIGN_PARAGRAPH.CENTER)
    add_paragraph(doc, "Supervisor: Andrei-Adelin Popescu", align=WD_ALIGN_PARAGRAPH.CENTER)
    add_paragraph(doc, "Company Supervisor: Mihai", align=WD_ALIGN_PARAGRAPH.CENTER)
    add_paragraph(doc, "", align=WD_ALIGN_PARAGRAPH.CENTER)
    add_paragraph(doc, "Date: May 2026", align=WD_ALIGN_PARAGRAPH.CENTER)
    doc.add_page_break()

    # TOC placeholder
    add_paragraph(doc, "Table of Contents", style="Heading 1")
    toc_lines = [
        "Chapter 1 - Introduction .................................................. 3",
        "1.1 Project Overview ...................................................... 3",
        "1.2 Sensor Configuration .................................................. 4",
        "1.3 Camera Parameters ..................................................... 5",
        "Chapter 2 - V1: Depth Estimation Pipeline ................................ 6",
        "2.1 Overview .............................................................. 6",
        "2.2 Object Detection and Tracking ......................................... 7",
        "2.3 Depth Estimation ...................................................... 7",
        "2.4 Output Format ......................................................... 8",
        "Chapter 3 - V2: Pedestrian Depth Validation .............................. 9",
        "3.1 Dataset ............................................................... 9",
        "3.2 Results .............................................................. 10",
        "3.3 Limitations Identified ............................................... 10",
        "Chapter 4 - V3: Radar-Camera Validation Pipeline ........................ 11",
        "4.1 Overview ............................................................. 11",
        "4.2 Temporal Synchronization ............................................. 12",
        "4.3 Radar-to-Image Projection ............................................ 12",
        "4.4 Depth Method Selection ............................................... 13",
        "4.5 Association Algorithm ................................................ 14",
        "4.6 Association Gate Development ........................................ 14",
        "4.7 Lateral Bias Correction .............................................. 15",
        "4.8 Final Results - FC Sensor ........................................... 16",
        "4.9 FL and FR Sensor Analysis ........................................... 17",
        "4.10 Known Limitations ................................................... 18",
        "Chapter 5 - Depth Method Comparison Study ............................... 19",
        "5.1 Motivation .......................................................... 19",
        "5.2 Methods Evaluated .................................................... 20",
        "5.3 Results ............................................................. 21",
        "5.4 Spatial Analysis ..................................................... 22",
        "5.5 Key Findings ......................................................... 23",
        "Chapter 6 - Conclusions and Future Work ................................. 24",
        "6.1 Summary ............................................................. 24",
        "6.2 Pipeline Architecture Summary ........................................ 25",
        "6.3 Future Work .......................................................... 25",
    ]
    for line in toc_lines:
        add_paragraph(doc, line)
    doc.add_page_break()

    # Chapter 1
    add_paragraph(doc, "1. Introduction", style="Heading 1")
    add_paragraph(doc, "1.1 Project Overview", style="Heading 2")
    add_paragraph(doc, "This report documents the development and evaluation of a radar-camera validation pipeline for project TM02HRO at Hella Forvia Timișoara. The pipeline processes recordings from 5 automotive radar sensors and 4 rectified fisheye cameras to assess spatial correspondence, depth accuracy, and classification agreement between sensor modalities. The work was carried out as part of an M.Eng internship at Hella Forvia Timișoara under the supervision of Andrei-Adelin Popescu.")
    add_paragraph(doc, "1.2 Sensor Configuration", style="Heading 2")
    add_paragraph(doc, "The platform includes five radar units and four camera streams, with the FC, FL, and FR front-facing radar sensors cross-validated against the front camera stream and rear sensors prepared for extension in future phases.")
    build_table(doc, ["Sensor", "Type", "Position", "Camera Pair"], [["FC", "Radar", "Front center", "Doc-L (Front)"], ["FL", "Radar", "Front left", "Doc-L (Front)"], ["FR", "Radar", "Front right", "Doc-L (Front)"], ["RL", "Radar", "Rear left", "Doc-B (Rear)"], ["RR", "Radar", "Rear right", "Doc-B (Rear)"]], [1.2, 1.2, 1.6, 2.0])
    add_paragraph(doc, "1.3 Camera Parameters", style="Heading 2")
    add_paragraph(doc, "All sessions used rectified fisheye cameras processed as pinhole cameras with the following intrinsics.")
    build_table(doc, ["Parameter", "Value", "Description"], [["FX", "336.296 px", "Focal length X"], ["FY", "335.481 px", "Focal length Y"], ["CX", "649.672 px", "Principal point X"], ["CY", "483.029 px", "Principal point Y"], ["Resolution", "1280 x 960 px", "Image dimensions"], ["CAM_Z", "1.26 m", "Camera height above ground"], ["CAM_PITCH", "27° (nose-up)", "Camera pitch angle"], ["RADAR_Z", "0.45 m", "Radar height above ground"]], [1.3, 1.8, 3.4])

    # Chapter 2
    doc.add_page_break()
    add_paragraph(doc, "2. V1 - Depth Estimation Pipeline (City Run)", style="Heading 1")
    add_paragraph(doc, "2.1 Overview", style="Heading 2")
    add_paragraph(doc, "The first pipeline iteration (V1) processes 5 rectified front camera videos from a city run in Timișoara. Each frame is processed through two parallel paths: neural depth colormap generation and geometric distance estimation with object tracking.")
    add_paragraph(doc, "2.2 Object Detection and Tracking", style="Heading 2")
    add_paragraph(doc, "YOLOv8n with ByteTrack assigns persistent track IDs across frames. Detected YOLO classes: person (0), bicycle (1), car (2), motorcycle (3), bus (5), truck (7). Confidence threshold: 0.40. Hood mask at Y=840px excludes the ego vehicle from all detections.")
    add_paragraph(doc, "2.3 Depth Estimation", style="Heading 2")
    add_paragraph(doc, "Depth Anything V2 ViT-Small generates a per-frame depth colormap in the Inferno palette (black=near, yellow/white=far) for visual reference. This provides relative (non-metric) depth and is used for visualization only.")
    add_paragraph(doc, "For metric distance, the classical geometric formula is applied using the bounding box bottom pixel as the ground contact point.")
    add_formula(doc, "d = CAM_Z / tan( arctan((y_bottom - CY) / FY) - CAM_PITCH_RAD )")
    add_formula(doc, "pos_y = d x (x_center - CX) / FX")
    add_paragraph(doc, "Reliable range: 3m to 30m.")
    add_paragraph(doc, "2.4 Output Format", style="Heading 2")
    add_paragraph(doc, "Per video outputs include a side-by-side MP4 (original frame left, depth colormap right) and a CSV with columns: timestamp, track_id, class, confidence, pos_x_m, pos_y_m, euclidean_m.")
    add_placeholder(doc, "[Figure 2.1: Screenshot - V1 side-by-side output (original frame left, depth colormap right)]")

    # Chapter 3
    doc.add_page_break()
    add_paragraph(doc, "3. V2 - Pedestrian Depth Validation", style="Heading 1")
    add_paragraph(doc, "3.1 Dataset", style="Heading 2")
    add_paragraph(doc, "V2 applies the V1 pipeline to 4 pedestrian recording sessions captured on 2026-04-29 in a parking lot with a stationary ego vehicle. FC radar detections of pedestrian dummies serve as ground truth distances.")
    build_table(doc, ["Session", "Timestamp", "Video", "Notes"], [["1", "20260429_144725", "1_rectified.mp4", ""], ["2", "20260429_144825", "2_rectified.mp4", "Best result"], ["3", "20260429_144925", "3_rectified.mp4", ""], ["4", "20260429_145025", "4_rectified.mp4", ""]], [1.0, 2.5, 2.5, 2.0])
    add_paragraph(doc, "Video specifications: 1280x960px, 20 FPS, 60 seconds.")
    add_paragraph(doc, "Radar class distribution: 99.1% Ped class (4985/5029 rows), confirming a clean pedestrian-only dataset.")
    add_paragraph(doc, "3.2 Results", style="Heading 2")
    add_paragraph(doc, "Best result achieved on Session 2 (video 2):")
    build_table(doc, ["Metric", "Value"], [["MAE", "1.88m - 2.94m"], ["Lateral bias", "0.36m - 0.46m"], ["Depth detection rate", "74% - 93%"], ["Radar detection rate", "13% - 100%"]], [2.5, 2.5])
    add_paragraph(doc, "3.3 Limitations Identified", style="Heading 2")
    add_paragraph(doc, "The geometric formula (bounding box bottom) performs well for pedestrians at close range but saturates at distances beyond 15m. Bounding box bottom pixels cluster near the hood mask (Y=840px) for distant objects, producing depth readings of 3-5m regardless of actual distance. This observation motivated the depth method comparison study in Chapter 5.")
    add_placeholder(doc, "[Figure 3.1: Screenshot - V2 annotated video frame with depth overlay]")

    # Chapter 4
    doc.add_page_break()
    add_paragraph(doc, "4. V3 - Radar-Camera Validation Pipeline", style="Heading 1")
    add_paragraph(doc, "4.1 Overview", style="Heading 2")
    add_paragraph(doc, "V3 is the primary validation pipeline comparing FC radar detections against front camera YOLO detections on a 60-second city run (session 20260424_131754). The ego vehicle is moving. The pipeline implements temporal synchronization, radar-to-image projection, spatial association, and KPI computation.")
    add_paragraph(doc, "4.2 Temporal Synchronization", style="Heading 2")
    add_paragraph(doc, "Radar CSV timestamps (Unix nanoseconds, value >1e18) are converted to relative time in seconds. Camera frame numbers are derived as: frame_number = round(time_s x FPS). Video: 1800 frames at 30 FPS, 60 seconds duration.")
    add_paragraph(doc, "4.3 Radar-to-Image Projection", style="Heading 2")
    add_paragraph(doc, "FC radar detections are projected onto the camera image using known extrinsic geometry. The radar lateral sign is negated to convert from left-positive (radar) to right-positive (camera) convention. Camera upward pitch (27°) is applied via rotation matrix:")
    add_formula(doc, "X0 = -pos_y_m,  Y0 = CAM_Z - RADAR_Z = 0.81m,  Z0 = pos_x_m")
    add_formula(doc, "X_c = X0")
    add_formula(doc, "Y_c = Z0*sin(theta) + Y0*cos(theta)")
    add_formula(doc, "Z_c = Z0*cos(theta) - Y0*sin(theta)")
    add_formula(doc, "u = FX * X_c / Z_c + CX,   v = FY * Y_c / Z_c + CY")
    add_paragraph(doc, "4.4 Depth Method Selection", style="Heading 2")
    add_paragraph(doc, "Three camera depth methods were evaluated before selecting the object size formula as the primary approach.")
    build_table(doc, ["Method", "YOLO STD", "Notes", "Decision"], [["Depth Anything V2", "0.703m", "Saturates at 3-5m for all detections", "Rejected"], ["Geometric (bbox bottom)", "0.703m", "2x systematic underestimation", "Rejected"], ["Object size formula", "5.261m", "Realistic depth spread confirmed", "Selected"]], [2.0, 1.2, 3.1, 1.2])
    add_paragraph(doc, "The selected object size formula:")
    add_formula(doc, "pos_x = (known_height_m x FY) / box_height_px")
    build_table(doc, ["Class", "Known Height (m)"], [["Car", "1.50"], ["Bus", "3.20"], ["Truck", "3.50"], ["Person", "1.70"], ["Motorcycle", "1.20"], ["Bicycle", "1.10"]], [2.5, 2.5])
    add_paragraph(doc, "4.5 Association Algorithm", style="Heading 2")
    add_paragraph(doc, "For each radar detection, YOLO candidates in the matched frame are filtered by two gates applied in AND:")
    add_bullet(doc, "Pixel gate: Euclidean pixel distance from projected radar point to YOLO bounding box center <= 150px")
    add_bullet(doc, "Ratio gate: 0.25 x radar_x <= camera_pos_x <= 2.0 x radar_x")
    add_paragraph(doc, "The best candidate (minimum pixel distance) is selected. One-to-one matching is enforced per radar detection.")
    add_paragraph(doc, "4.6 Association Gate Development", style="Heading 2")
    add_paragraph(doc, "Three gate configurations were evaluated to find the optimal balance between association rate and accuracy.")
    add_image_with_caption(doc, "fig1_gate_comparison.png", 6.0, "Figure 4.1: Association gate configuration comparison across four KPI metrics.")
    build_table(doc, ["Gate Config", "Associations", "Assoc Rate", "MAE", "Class Agree"], [["Abs distance gate", "333", "6.73%", "2.678m", "87.39%"], ["No gate", "1765", "58.19%", "12.336m", "72.97%"], ["Ratio gate (selected)", "1697", "55.95%", "7.437m", "73.84%"]], [2.0, 1.2, 1.2, 1.2, 1.5])
    add_paragraph(doc, "The absolute distance gate was too restrictive (6.73% association rate), as the camera depth formula systematically underestimates by approximately 2x. Removing the gate entirely inflated false positives (MAE jumped to 12.336m). The ratio gate provides the best balance.")
    add_paragraph(doc, "4.7 Lateral Bias Correction", style="Heading 2")
    add_paragraph(doc, "Initial KPI computation reported lateral bias of -3.317m. Diagnostic analysis revealed a sign convention mismatch: radar lateral (pos_y_m, left-positive) and camera lateral (right-positive) were directly subtracted. Fix applied: lateral_bias = camera_pos_y + radar_pos_y. Corrected lateral bias: -0.761m.")
    add_paragraph(doc, "4.8 Final Results - FC Sensor", style="Heading 2")
    add_image_with_caption(doc, "fig2_v3_per_class.png", 5.5, "Figure 4.2: V3 FC sensor per-class KPI summary.")
    build_table(doc, ["KPI", "Value"], [["Total associations", "1697"], ["MAE", "7.437m"], ["RMSE", "9.298m"], ["Association rate", "55.95%"], ["Class agreement", "73.84%"], ["Lateral bias", "-0.761m"], ["YOLO depth STD", "5.261m"]], [2.5, 2.5])
    build_table(doc, ["Class", "N Assoc", "MAE", "RMSE", "Lat Bias", "Class Agree"], [["Car", "1408", "7.901m", "9.865m", "-0.756m", "85.51%"], ["Bus", "111", "4.896m", "5.673m", "-0.109m", "0.00%"], ["Truck", "152", "4.925m", "5.270m", "-1.068m", "32.24%"]], [1.0, 1.0, 1.0, 1.0, 1.2, 1.6])
    add_image_with_caption(doc, "fig3_v3_depth_scatter.png", 5.0, "Figure 4.3: V3 FC - Radar vs camera distance scatter. Points near the red diagonal indicate accurate depth.")
    add_placeholder(doc, "[Figure 4.4: Screenshot - V3 annotated video frame showing radar projections and YOLO associations]")
    add_placeholder(doc, "[Figure 4.5: Screenshot - V3 KPI dashboard]")
    add_paragraph(doc, "4.9 FL and FR Sensor Analysis", style="Heading 2")
    add_paragraph(doc, "FL and FR sensors were projected onto the same front camera and associated using the same pipeline.")
    build_table(doc, ["Sensor", "Associations", "Assoc Rate", "Class Agree", "Assessment"], [["FL", "939", "73.3%", "2.24%", "False positives"], ["FR", "1325", "57.91%", "0.75%", "False positives"], ["FC", "1697", "55.95%", "73.84%", "Valid"]], [0.8, 1.2, 1.2, 1.2, 2.5])
    add_paragraph(doc, "The high association rates combined with near-zero class agreement indicate systematic false positives for FL and FR. Root cause: FL and FR sensors detect cyclists and motorcyclists in adjacent lanes. These project onto the front camera at similar pixel positions as YOLO car detections straight ahead. A single front camera cannot spatially disambiguate objects at different lateral offsets that project to the same image region. Dedicated side cameras are required for FL/FR validation.")
    add_paragraph(doc, "4.10 Known Limitations", style="Heading 2")
    add_bullet(doc, "Object size depth formula assumes known vehicle heights, introducing error for partially occluded vehicles.")
    add_bullet(doc, "Bus class agreement is 0% due to radar classifying buses as Long_Vehicle - a sensor taxonomy mismatch.")
    add_bullet(doc, "Camera lateral accuracy is depth-coupled: lateral accuracy improves proportionally with depth accuracy.")
    add_bullet(doc, "FL and FR validation requires dedicated side cameras.")

    # Chapter 5
    doc.add_page_break()
    add_paragraph(doc, "5. Depth Method Comparison Study", style="Heading 1")
    add_paragraph(doc, "5.1 Motivation", style="Heading 2")
    add_paragraph(doc, "Following the V3 pipeline evaluation, a systematic comparison of four depth estimation methods was conducted on the V2 pedestrian dataset (session 20260429_144825) using FC radar as metric ground truth. The study was initiated based on recommendations from the project data supervisor Andrei-Adelin Popescu, who suggested evaluating MonoCD, Depth Anything, DMD, and Depth Pro approaches.")
    add_paragraph(doc, "5.2 Methods Evaluated", style="Heading 2")
    build_table(doc, ["Method", "Type", "Model", "Inference Time"], [["Geometric (Object Size)", "Classical formula", "Known heights + FY", "~0ms/frame"], ["Depth Anything V2", "Neural (metric)", "ViT-Small Outdoor", "~930ms/frame"], ["Apple Depth Pro", "Neural (metric)", "Depth Pro v1", "~15s/frame"], ["Marigold LCM", "Neural (relative)", "LCM v1.0", "~1.7s/frame"]], [2.0, 1.6, 2.2, 1.8])
    add_paragraph(doc, "Geometric: Uses d = (known_height_m x FY) / box_height_px. No GPU required. Requires known object class and height.")
    add_paragraph(doc, "DAV2: Pre-trained metric depth. Depth sampled at 75% lower-center of bounding box using 7x7 median patch.")
    add_paragraph(doc, "Depth Pro: Zero-shot metric depth. Known focal length passed explicitly (f_px=336.296px). Processed only on radar-matched frames due to inference time constraints on RTX 2050 (4GB VRAM).")
    add_paragraph(doc, "Marigold: Affine-invariant relative depth. Least-squares scale alignment was applied against radar ground truth: scale=2.651, offset=12.999, R^2=0.0099. Excluded from comparison (R^2<0.1, no metric correlation).")
    add_paragraph(doc, "5.3 Results", style="Heading 2")
    add_image_with_caption(doc, "fig4_depth_method_comparison.png", 5.0, "Figure 5.1: MAE comparison across depth methods. Lower is better. Marigold excluded due to unreliable alignment.")
    add_image_with_caption(doc, "fig8_assoc_rates.png", 5.0, "Figure 5.2: Association rate and total associations by depth method.")
    build_table(doc, ["Method", "N Assoc", "MAE", "RMSE", "Assoc Rate", "Result"], [["Geometric", "3205", "10.961m", "12.197m", "63.73%", ""], ["DAV2", "1749", "10.481m", "12.564m", "34.78%", "45% filtered"], ["Depth Pro", "3205", "7.353m", "8.996m", "64.14%", "BEST"], ["Marigold", "-", "-", "-", "-", "Excluded R^2=0.009"]], [1.2, 1.0, 1.0, 1.0, 1.2, 2.0])
    add_paragraph(doc, "5.4 Spatial Analysis", style="Heading 2")
    add_paragraph(doc, "X-Y spatial scatter plots visualize detected object positions in the vehicle coordinate frame (X=forward, Y=lateral). Camera positions (blue circles) should overlap with radar positions (red crosses) for accurate depth estimation.")
    add_image_with_caption(doc, "fig5_xy_geometric.png", 5.5, "Figure 5.3: X-Y spatial scatter - Geometric method. Camera positions cluster at low X values (depth underestimation).")
    add_image_with_caption(doc, "fig6_xy_dav2.png", 5.5, "Figure 5.4: X-Y spatial scatter - Depth Anything V2. Camera positions spread beyond radar range (overestimation artifacts).")
    add_image_with_caption(doc, "fig7_xy_depthpro.png", 5.5, "Figure 5.5: X-Y spatial scatter - Depth Pro. Camera positions show closest clustering to radar ground truth.")
    add_placeholder(doc, "[Figure 5.6: Screenshot - Depth comparison dashboard showing all method KPIs and scatter plots]")
    add_paragraph(doc, "5.5 Key Findings", style="Heading 2")
    add_bullet(doc, "Depth Pro achieves best MAE (7.353m), outperforming Geometric by 3.6m and DAV2 by 3.1m at 13-20m range.")
    add_bullet(doc, "DAV2 filtered 45% of detections as out-of-range, indicating reliability failures on this dataset.")
    add_bullet(doc, "Marigold (affine-invariant) requires scene-specific metric calibration and cannot be directly compared against absolute ground truth without it.")
    add_bullet(doc, "Depth Pro is recommended for future pipeline iterations subject to inference time optimization.")

    # Chapter 6
    doc.add_page_break()
    add_paragraph(doc, "6. Conclusions and Future Work", style="Heading 1")
    add_paragraph(doc, "6.1 Summary", style="Heading 2")
    add_paragraph(doc, "The TM02HRO pipeline successfully validates FC radar against the front camera achieving 55.95% association rate and 73.84% class agreement. Car detections achieve 85.51% class agreement across 1408 associations - the primary vehicle class in the city run dataset. The depth comparison study identifies Apple Depth Pro as the most accurate depth estimation method for this sensor configuration, with MAE=7.353m on the pedestrian dataset.")
    add_paragraph(doc, "6.2 Pipeline Architecture Summary", style="Heading 2")
    add_numbered(doc, 1, "Radar CSV cleaning and timestamp normalization")
    add_numbered(doc, 2, "YOLO object detection with object-size depth estimation")
    add_numbered(doc, 3, "Radar-to-image projection using known camera extrinsics")
    add_numbered(doc, 4, "Temporal synchronization (frame_number = round(t x FPS))")
    add_numbered(doc, 5, "Spatial association (pixel gate 150px + ratio gate 0.25-2.0)")
    add_numbered(doc, 6, "Lateral bias correction (sign convention alignment)")
    add_numbered(doc, 7, "KPI computation and HTML dashboard generation")
    add_paragraph(doc, "6.3 Future Work", style="Heading 2")
    add_bullet(doc, "Replace object size depth formula with Apple Depth Pro for improved metric accuracy in V3 city run pipeline.")
    add_bullet(doc, "Implement zone-based association for FL/FR sensors (left image zone for FL, right for FR) to reduce false positives from lateral FOV overlap.")
    add_bullet(doc, "Extend pipeline to RL and RR rear sensors using the confirmed 180° coordinate pre-transform.")
    add_bullet(doc, "Collect dedicated side camera recordings to enable proper FL/FR spatial validation.")
    add_bullet(doc, "Investigate bus classification mismatch between radar Long_Vehicle class and YOLO bus class.")
    add_bullet(doc, "Apply Depth Pro to full V3 video using radar-matched frame subsampling to manage inference time.")

    return doc


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc = build_doc()
    doc.save(OUT)
    print(f"Saved: {OUT}")
    print(f"Size bytes: {OUT.stat().st_size}")


if __name__ == "__main__":
    main()
