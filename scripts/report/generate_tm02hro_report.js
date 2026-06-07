const fs = require("fs");
const path = require("path");
const { execSync } = require("child_process");

function loadDocx() {
    try {
        return require("docx");
    } catch (err) {
        const globalRoot = execSync("npm root -g", { encoding: "utf8" }).trim();
        return require(path.join(globalRoot, "docx"));
    }
}

const {
    AlignmentType,
    Document,
    Footer,
    HeadingLevel,
    LevelFormat,
    Packer,
    PageNumber,
    Paragraph,
    Table,
    TableCell,
    TableOfContents,
    TableRow,
    TextRun,
    WidthType,
} = loadDocx();

const OUTPUT_PATH = path.resolve(
    process.cwd(),
    "outputs",
    "report",
    "TM02HRO_Technical_Report.docx",
);

fs.mkdirSync(path.dirname(OUTPUT_PATH), { recursive: true });

const FONT = "Arial";
const SIZE_12PT = 24;
const TABLE_WIDTH_DXA = 9026;

function run(text, extras = {}) {
    return new TextRun({ text, font: FONT, size: SIZE_12PT, ...extras });
}

function p(text, options = {}) {
    const { children, ...rest } = options;
    return new Paragraph({
        children: children || [run(text)],
        ...rest,
    });
}

function heading1(text, pageBreakBefore = false) {
    return p(text, {
        heading: HeadingLevel.HEADING_1,
        thematicBreak: false,
        pageBreakBefore,
        spacing: { before: 240, after: 140 },
    });
}

function heading2(text) {
    return p(text, {
        heading: HeadingLevel.HEADING_2,
        spacing: { before: 180, after: 100 },
    });
}

function bullet(text) {
    return p(text, {
        numbering: {
            reference: "bullet-list",
            level: 0,
        },
        spacing: { after: 80 },
    });
}

function tableHeaderCell(text, width) {
    return new TableCell({
        width: { size: width, type: WidthType.DXA },
        shading: { fill: "2E75B6" },
        children: [
            p("", {
                alignment: AlignmentType.CENTER,
                children: [run(text, { color: "FFFFFF", bold: true })],
            }),
        ],
    });
}

function tableBodyCell(text, width, alignment = AlignmentType.LEFT) {
    return new TableCell({
        width: { size: width, type: WidthType.DXA },
        children: [p(text, { alignment })],
    });
}

function buildTable(columnWidths, header, rows) {
    return new Table({
        width: { size: TABLE_WIDTH_DXA, type: WidthType.DXA },
        rows: [
            new TableRow({
                tableHeader: true,
                children: header.map((h, i) => tableHeaderCell(h, columnWidths[i])),
            }),
            ...rows.map(
                (row) =>
                    new TableRow({
                        children: row.map((cell, i) =>
                            tableBodyCell(
                                String(cell),
                                columnWidths[i],
                                i === 0 ? AlignmentType.LEFT : AlignmentType.CENTER,
                            ),
                        ),
                    }),
            ),
        ],
    });
}

const footer = new Footer({
    children: [
        p("", {
            alignment: AlignmentType.CENTER,
            children: [new TextRun({ text: "Page ", font: FONT, size: SIZE_12PT }), new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: SIZE_12PT })],
        }),
    ],
});

const chapter4GateTable = buildTable(
    [2100, 1450, 1450, 1450, 2576],
    ["Gate Config", "Associations", "Assoc Rate", "MAE", "Class Agree"],
    [
        ["Abs distance", "333", "6.73%", "2.678m", "87.39%"],
        ["No gate", "1765", "58.19%", "12.336m", "72.97%"],
        ["Ratio gate", "1697", "55.95%", "7.437m", "73.84%"],
    ],
);

const chapter4ClassTable = buildTable(
    [1400, 1300, 1500, 1500, 1500, 1826],
    ["Class", "N Assoc", "MAE", "RMSE", "Lat Bias", "Class Agree"],
    [
        ["Car", "1408", "7.901m", "9.865m", "-0.756m", "85.51%"],
        ["Bus", "111", "4.896m", "5.673m", "-0.109m", "0.00%"],
        ["Truck", "152", "4.925m", "5.270m", "-1.068m", "32.24%"],
    ],
);

const chapter5ResultsTable = buildTable(
    [1650, 1200, 1350, 1350, 1476, 2000],
    ["Method", "N Assoc", "MAE", "RMSE", "Assoc Rate", "Notes"],
    [
        ["Geometric", "3205", "10.961m", "12.197m", "63.73%", ""],
        ["DAV2", "1749", "10.481m", "12.564m", "34.78%", "45% filtered"],
        ["Depth Pro", "3205", "7.353m", "8.996m", "64.14%", "BEST"],
        ["Marigold", "-", "-", "-", "-", "R^2=0.009, excl."],
    ],
);

const doc = new Document({
    styles: {
        default: {
            document: {
                run: {
                    font: FONT,
                    size: SIZE_12PT,
                },
                paragraph: {
                    spacing: {
                        after: 120,
                        line: 276,
                    },
                },
            },
        },
    },
    numbering: {
        config: [
            {
                reference: "bullet-list",
                levels: [
                    {
                        level: 0,
                        format: LevelFormat.BULLET,
                        text: "•",
                        alignment: AlignmentType.LEFT,
                        style: {
                            paragraph: {
                                indent: { left: 720, hanging: 260 },
                            },
                            run: {
                                font: FONT,
                            },
                        },
                    },
                ],
            },
        ],
    },
    sections: [
        {
            properties: {
                page: {
                    size: {
                        width: 11906,
                        height: 16838,
                    },
                    margin: {
                        top: 1440,
                        right: 1440,
                        bottom: 1440,
                        left: 1440,
                    },
                },
            },
            footers: {
                default: footer,
            },
            children: [
                p("TM02HRO - Radar-Camera Validation Pipeline", {
                    alignment: AlignmentType.CENTER,
                    spacing: { before: 2200, after: 300 },
                    children: [run("TM02HRO - Radar-Camera Validation Pipeline", { bold: true, size: 40 })],
                }),
                p("Technical Report", {
                    alignment: AlignmentType.CENTER,
                    spacing: { after: 700 },
                    children: [run("Technical Report", { italics: true, size: 30 })],
                }),
                p("Author: Azer - M.Eng Automotive Embedded Software", { alignment: AlignmentType.CENTER }),
                p("Institution: Politehnica University of Timisoara", { alignment: AlignmentType.CENTER }),
                p("Company: Hella Forvia Timisoara", { alignment: AlignmentType.CENTER }),
                p("Supervisor: Mihai", { alignment: AlignmentType.CENTER }),
                p("Date: May 2026", { alignment: AlignmentType.CENTER, spacing: { after: 1200 } }),

                p("", { pageBreakBefore: true }),
                p("Table of Contents", {
                    heading: HeadingLevel.HEADING_1,
                    spacing: { after: 200 },
                }),
                new TableOfContents("", {
                    hyperlink: true,
                    headingStyleRange: "1-2",
                }),

                heading1("CHAPTER 1 - Introduction", true),
                heading2("1.1 Project Overview"),
                p("This project validates 5 automotive radar sensors against front-facing fisheye cameras mounted on a test vehicle. The goal is to assess how accurately radar detections correspond to camera-based object detections in real driving conditions. The pipeline processes raw sensor recordings and produces quantitative KPIs measuring spatial accuracy, association rate, and classification agreement between radar and camera."),

                heading2("1.2 Sensors and Hardware"),
                bullet("5 FC radar sensors: FC (front center), FL (front left), FR (front right), RL (rear left), RR (rear right)"),
                bullet("4 rectified fisheye cameras: Doc-F, Doc-L, Doc-R, Doc-B"),
                bullet("Test vehicle: stationary ego (parking lot) and moving ego (city run Timisoara)"),
                bullet("GPU: NVIDIA RTX 2050 (CUDA 12.1)"),

                heading2("1.3 Camera Parameters"),
                p("FX=336.296px, FY=335.481px, CX=649.672px, CY=483.029px"),
                p("Image resolution: 1280x960px"),
                p("Camera height: CAM_Z=1.26m, Pitch: 27 degrees nose-up"),
                p("Radar height: RADAR_Z=0.45m"),

                heading2("1.4 Radar Data Format"),
                p("CSV files, comma-delimited. Timestamp column: Unix nanoseconds (value > 1e18). Position columns: posXInM (forward, +X ahead), posYInM (lateral, +Y left). Class confidence columns per class ID 0-11. Dominant class selected by highest confidence."),
                p("Radar class mapping:"),
                p("0=Unknown, 1=Other, 2=Ped, 3=PedestrianGroup, 4=Bike, 5=Motorbike, 6=Car, 7=Vehicle_With_Trailer, 8=Long_Vehicle, 9=Animal, 10=Vulnerable_Road_User, 11=Non_Vulnerable_Road_User"),

                heading1("CHAPTER 2 - V1: Depth Estimation Pipeline (City Run)", true),
                heading2("2.1 Overview"),
                p("V1 is the first pipeline iteration processing 5 rectified front camera videos from a city run in Timisoara. Each video is processed through two parallel paths: depth estimation and object detection/tracking."),

                heading2("2.2 Object Detection and Tracking"),
                p("YOLOv8n with ByteTrack tracker detects and tracks all vehicle classes (cars, trucks, buses, motorcycles, bicycles, persons) assigning persistent track IDs across frames. Detected classes: 0=person, 1=bicycle, 2=car, 3=motorcycle, 5=bus, 7=truck."),

                heading2("2.3 Depth Estimation - Depth Anything V2"),
                p("Depth Anything V2 ViT-Small generates a per-frame depth colormap rendered in the Inferno palette (black=near, yellow=far). This provides a visual depth reference but outputs relative (non-metric) depth values."),

                heading2("2.4 Geometric Distance Formula"),
                p("For metric distance, a classical camera geometry formula is applied using the bounding box bottom pixel (y_bottom) as the ground contact point:"),
                p("d = CAM_Z / tan(atan((y_bottom - CY) / FY) - CAM_PITCH_RAD)"),
                p("Where CAM_PITCH_RAD = radians(27 degrees) = 0.4712 rad."),
                p("Lateral offset: pos_y = d * (x_center - CX) / FX"),
                p("Reliable range: 3m to 30m. A hood mask at Y=840px excludes the ego vehicle from detections."),

                heading2("2.5 Output"),
                p("Per video: side-by-side MP4 (original frame left, depth colormap right) and CSV with columns: timestamp, track ID, class, confidence, pos_x_m, pos_y_m, euclidean_m."),

                heading1("CHAPTER 3 - V2: Pedestrian Depth Validation", true),
                heading2("3.1 Overview"),
                p("V2 applies the V1 pipeline to 4 pedestrian recordings captured in a parking lot with a stationary ego vehicle and pedestrian test subjects. The FC radar provides ground truth distances for evaluation."),

                heading2("3.2 Dataset"),
                p("4 sessions recorded on 2026-04-29:"),
                bullet("Session 1: 20260429_144725"),
                bullet("Session 2: 20260429_144825 (best result)"),
                bullet("Session 3: 20260429_144925"),
                bullet("Session 4: 20260429_145025"),
                p("Radar class distribution: 99.1% Ped class (clean dataset)."),
                p("Video: 1280x960, 20 FPS, 60 seconds per session."),

                heading2("3.3 Results"),
                p("Best result achieved on Session 2 (video 2):"),
                bullet("MAE: 1.88m to 2.94m across 4 runs"),
                bullet("Lateral bias: 0.36m to 0.46m"),
                bullet("Detection rate: 74-93% (depth) / 13-100% (radar)"),

                heading2("3.4 Limitations Identified"),
                p("The geometric formula (bounding box bottom) performs well for pedestrians at close range but shows increasing error at distances beyond 15m where bounding box bottom pixels cluster near the hood mask, causing depth saturation."),

                heading1("CHAPTER 4 - V3: Radar-Camera Validation Pipeline", true),
                heading2("4.1 Overview"),
                p("V3 is the primary validation pipeline comparing FC radar detections against front camera YOLO detections on a 60-second city run recording (session 20260424_131754). The pipeline implements temporal synchronization, radar-to-image projection, spatial association, and KPI computation."),

                heading2("4.2 Temporal Synchronization"),
                p("Radar CSV timestamps (nanoseconds) are converted to relative time in seconds. Camera frame numbers are derived as:"),
                p("frame_number = round(time_s * FPS)"),
                p("Video: 1800 frames at 30 FPS, 60 seconds duration."),

                heading2("4.3 Radar-to-Image Projection"),
                p("FC radar detections (pos_x_m forward, pos_y_m lateral) are projected onto the camera image using the following transform:"),
                p("Pre-rotation camera frame:"),
                p("X0 = -pos_y_m (lateral, sign flip: radar left+ -> camera right+)"),
                p("Y0 = CAM_Z - RADAR_Z = 0.81m (height offset)"),
                p("Z0 = pos_x_m (forward distance)"),
                p("Apply camera upward pitch rotation (theta = 27 degrees):"),
                p("X_c = X0"),
                p("Y_c = Z0*sin(theta) + Y0*cos(theta)"),
                p("Z_c = Z0*cos(theta) - Y0*sin(theta)"),
                p("Project to image:"),
                p("u = FX * X_c / Z_c + CX"),
                p("v = FY * Y_c / Z_c + CY"),
                p("Detections projecting outside [0,1280] x [0,960] are discarded."),

                heading2("4.4 Depth Method Selection"),
                p("Three camera depth methods were evaluated:"),
                p("Method 1 - Depth Anything V2 Metric Outdoor: Neural depth network producing metric depth per pixel. Depth sampled at lower-center (75%) of bounding box. Result: YOLO STD=0.703m (saturated - camera returned approximately 3-5m for all detections regardless of actual distance). Discarded as primary depth method."),
                p("Method 2 - Geometric Formula (Bounding Box Bottom): Classical formula using bounding box bottom as ground contact point (same as V1/V2). Result: YOLO STD=0.703m, systematic 2x underestimation. Camera reads approximately 3.5m for objects at 7.6m radar distance. Discarded due to bounding box saturation at street level."),
                p("Method 3 - Object Size Formula (Selected): Uses known vehicle height and bounding box height in pixels: pos_x = (known_height_m * FY) / box_height_px. Known heights: car=1.50m, bus=3.20m, truck=3.50m, person=1.70m, motorcycle=1.20m, bicycle=1.10m. Result: YOLO STD=5.261m (realistic range confirmed). Selected as primary depth method."),

                heading2("4.5 Association Algorithm"),
                p("For each radar detection, candidate YOLO detections in the matched frame are filtered by two gates:"),
                bullet("Pixel gate: pixel distance from projected radar point to YOLO bounding box center <= 150px."),
                bullet("Ratio gate: 0.25 * radar_x <= camera_pos_x <= 2.0 * radar_x"),
                p("The ratio gate accounts for systematic camera depth underestimation while rejecting clearly wrong matches (for example, radar@20m matched to camera@3.5m). Best candidate (minimum pixel distance) selected per radar detection. One-to-one matching enforced."),

                heading2("4.6 Association Gate Development"),
                p("Three gate configurations were evaluated:"),
                chapter4GateTable,
                p("The ratio gate was selected as the best balance between coverage and accuracy."),

                heading2("4.7 Lateral Bias Correction"),
                p("Initial KPI computation showed lateral bias of -3.317m."),
                p("Root cause: radar lateral (pos_y_m, left-positive convention) and camera lateral (right-positive convention) were subtracted directly."),
                p("Fix applied: lateral_bias = camera_pos_y + radar_pos_y"),
                p("Corrected lateral bias: -0.761m."),

                heading2("4.8 Final V3 KPIs - FC Sensor"),
                p("Overall: MAE=7.437m, RMSE=9.298m, Association rate=55.95%, Class agreement=73.84%, Lateral bias=-0.761m, Total associations=1697, YOLO STD=5.261m"),
                chapter4ClassTable,

                heading2("4.9 FL and FR Sensor Analysis"),
                p("FL radar: 939 associations, 73.3% association rate, 2.24% class agreement."),
                p("FR radar: 1325 associations, 57.91% association rate, 0.75% class agreement."),
                p("The very high association rates combined with near-zero class agreement indicate systematic false positives. Root cause: FL and FR sensors have a wider lateral field of view, detecting cyclists and motorcyclists in adjacent lanes. These project onto the front camera at similar pixel positions as cars detected by YOLO straight ahead. A single front camera cannot spatially disambiguate objects at different lateral offsets that project to similar image regions. FL/FR validation requires dedicated side cameras."),

                heading2("4.10 Known Limitations"),
                bullet("Object size depth formula assumes known vehicle heights which introduces error for partially occluded vehicles."),
                bullet("Bus class agreement is 0% due to radar classifying buses as Long_Vehicle - a sensor taxonomy mismatch, not a pipeline error."),
                bullet("Geometric depth and camera lateral are coupled: lateral accuracy improves proportionally with depth accuracy."),

                heading1("CHAPTER 5 - Depth Method Comparison Study", true),
                heading2("5.1 Overview"),
                p("Following evaluation of the V3 pipeline, a systematic comparison of four depth estimation methods was conducted on the V2 pedestrian dataset (session 20260429_144825) using FC radar as metric ground truth. This study was conducted to identify the most accurate depth method for future pipeline improvements."),

                heading2("5.2 Methods Evaluated"),
                p("Method 1 - Geometric Formula (Object Size): d = (known_height_m * FY) / box_height_px. Known person height: 1.70m. No neural network required."),
                p("Method 2 - Depth Anything V2 Metric Outdoor (ViT-Small): Pre-trained metric depth network. Depth sampled at 75% lower-center of bounding box using 7x7 median patch."),
                p("Method 3 - Apple Depth Pro: Zero-shot metric depth model. Known focal length passed explicitly: f_px=336.296px. Processed only on radar-matched frames due to 15s/frame inference time on RTX 2050."),
                p("Method 4 - Marigold (LCM v1.0): Affine-invariant relative depth model. Least-squares scale alignment applied against radar ground truth. Scale fit: scale=2.651, offset=12.999, R^2=0.0099. Excluded from comparison (R^2 < 0.1 indicates no meaningful metric correlation without calibration data)."),

                heading2("5.3 Association Method"),
                p("Pixel gate only (150px), no ratio gate applied. YOLO bounding box bottom-center used for pixel matching (ground contact consistency with radar projection). FPS=20 used for frame number computation."),

                heading2("5.4 Results"),
                chapter5ResultsTable,

                heading2("5.5 Key Findings"),
                p("Depth Pro achieves the lowest MAE (7.353m), outperforming Geometric by 3.6m and DAV2 by 3.1m at 13-20m pedestrian range."),
                p("DAV2 filtered 45% of detections as out-of-range, indicating reliability failures on this pedestrian dataset in addition to accuracy issues."),
                p("Marigold requires scene-specific metric calibration and cannot be used for direct radar comparison without ground truth alignment data."),
                p("The X-Y spatial scatter analysis (top-down vehicle coordinate view) confirms Depth Pro produces camera positions that cluster closest to radar ground truth positions."),

                heading2("5.6 Recommendation"),
                p("Depth Pro is recommended as the depth estimation method for future pipeline iterations. The primary constraint is inference time (15s/frame on RTX 2050), which requires frame subsampling strategies for full-video processing."),

                heading1("CHAPTER 6 - Conclusions and Future Work", true),
                heading2("6.1 Summary of Results"),
                p("The TM02HRO pipeline successfully validates FC radar against the front camera with 55.95% association rate and 73.84% class agreement. Car detection achieves 85.51% class agreement across 1408 associations. The depth comparison study identifies Apple Depth Pro as the most accurate depth estimation method for this sensor configuration."),

                heading2("6.2 Pipeline Architecture"),
                p("The final pipeline consists of:"),
                bullet("Radar CSV cleaning and timestamp normalization"),
                bullet("YOLO object detection with object-size depth estimation"),
                bullet("Radar-to-image projection using known camera extrinsics"),
                bullet("Temporal synchronization and spatial association"),
                bullet("KPI computation and dashboard generation"),

                heading2("6.3 Future Work"),
                bullet("Replace object size depth formula with Depth Pro for improved metric accuracy in the full V3 pipeline"),
                bullet("Implement zone-based association for FL/FR sensors (left zone for FL, right zone for FR) to reduce false positives from lateral FOV overlap"),
                bullet("Extend pipeline to RL and RR rear sensors using the confirmed 180-degree coordinate pre-transform"),
                bullet("Collect dedicated side camera recordings to enable proper FL/FR validation"),
                bullet("Investigate bus classification mismatch between radar (Long_Vehicle) and YOLO (bus) taxonomy"),
            ],
        },
    ],
});

Packer.toBuffer(doc)
    .then((buffer) => {
        fs.writeFileSync(OUTPUT_PATH, buffer);
        const stats = fs.statSync(OUTPUT_PATH);
        console.log(`Report generated: ${OUTPUT_PATH}`);
        console.log(`Size bytes: ${stats.size}`);
    })
    .catch((err) => {
        console.error("Failed to generate report:", err);
        process.exit(1);
    });
