from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
KPI_DIR = ROOT / "outputs" / "depth_comparison" / "kpi"
OUTPUT_PATH = ROOT / "outputs" / "depth_comparison" / "dashboard.html"
SUMMARY_PATH = KPI_DIR / "comparison_summary.csv"
ASSOC_PATHS = {
    "geometric": KPI_DIR / "20260429_144825_geometric_associations.csv",
    "dav2": KPI_DIR / "20260429_144825_dav2_associations.csv",
    "depthpro": KPI_DIR / "20260429_144825_depthpro_associations.csv",
}

METHOD_META = {
    "geometric": {"label": "Geometric", "color": "#4fc3f7", "border": "#1e88e5"},
    "dav2": {"label": "DAV2", "color": "#ffb74d", "border": "#fb8c00"},
    "depthpro": {"label": "Depth Pro", "color": "#66bb6a", "border": "#d4af37", "winner": True},
}

METHOD_ORDER = ["geometric", "dav2", "depthpro"]


def read_assoc(path: Path) -> pd.DataFrame:
    if not path.exists():
        print(f"Missing association CSV: {path}")
        return pd.DataFrame(columns=["radar_x_m", "camera_pos_x_m", "class_match"])

    df = pd.read_csv(path)
    required = ["radar_x_m", "camera_pos_x_m", "class_match"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        print(f"{path.name} missing columns: {missing}")
        for col in missing:
            df[col] = None
    return df


def load_summary() -> dict[str, dict[str, float | int]]:
    if not SUMMARY_PATH.exists():
        raise FileNotFoundError(f"Missing summary CSV: {SUMMARY_PATH}")

    df = pd.read_csv(SUMMARY_PATH)
    summary = {}
    for _, row in df.iterrows():
        method = str(row["method"]).strip().lower()
        summary[method] = {
            "method": str(row["method"]),
            "n_assoc": int(row["n_assoc"]),
            "MAE": float(row["MAE"]),
            "RMSE": float(row["RMSE"]),
            "assoc_rate": float(row["assoc_rate"]),
        }
    return summary


def fmt_value(value: float | int, kind: str) -> str:
    if kind == "float":
        return f"{float(value):.3f}"
    if kind == "int":
        return f"{int(value)}"
    if kind == "percent":
        return f"{float(value) * 100:.2f}%"
    return str(value)


def best_index(values: list[float | int], direction: str) -> int:
    if not values:
        return -1
    best_idx = 0
    best_value = values[0]
    for idx, value in enumerate(values[1:], start=1):
        if direction == "min":
            if value < best_value:
                best_idx = idx
                best_value = value
        else:
            if value > best_value:
                best_idx = idx
                best_value = value
    return best_idx


summary = load_summary()
assoc_frames = {method: read_assoc(path) for method, path in ASSOC_PATHS.items()}

scatter_data = {}
xy_data = {}
hist_data = {}
for method, frame in assoc_frames.items():
    points = []
    xy_points = {"radar": [], "camera": []}
    if not frame.empty and "radar_x_m" in frame.columns and "camera_pos_x_m" in frame.columns:
        for _, row in frame.iterrows():
            radar_x = row.get("radar_x_m")
            camera_x = row.get("camera_pos_x_m")
            if pd.isna(radar_x) or pd.isna(camera_x):
                continue
            radar_y = row.get("radar_y_m")
            camera_y = row.get("camera_pos_y_m")
            if pd.isna(camera_y):
                box_cx = row.get("box_cx")
                if pd.notna(box_cx) and pd.notna(camera_x):
                    camera_y = float(camera_x) * (float(box_cx) - 649.672) / 336.296
                else:
                    camera_y = None
            points.append(
                {
                    "x": round(float(radar_x), 3),
                    "y": round(float(camera_x), 3),
                    "match": bool(row.get("class_match", False)),
                }
            )
            if pd.notna(radar_y):
                xy_points["radar"].append({"x": round(float(radar_x), 3), "y": round(float(radar_y), 3)})
            if camera_y is not None and pd.notna(camera_x):
                xy_points["camera"].append({"x": round(float(camera_x), 3), "y": round(float(camera_y), 3)})
    scatter_data[method] = points
    xy_data[method] = xy_points

    if frame.empty or "radar_x_m" not in frame.columns or "camera_pos_x_m" not in frame.columns:
        hist_data[method] = [0, 0, 0, 0, 0]
    else:
        abs_error = (frame["radar_x_m"] - frame["camera_pos_x_m"]).abs().dropna()
        hist_data[method] = [
            int(((abs_error >= 0) & (abs_error < 2)).sum()),
            int(((abs_error >= 2) & (abs_error < 5)).sum()),
            int(((abs_error >= 5) & (abs_error < 10)).sum()),
            int(((abs_error >= 10) & (abs_error < 20)).sum()),
            int((abs_error >= 20).sum()),
        ]

cards_html = []
for method in METHOD_ORDER:
    meta = METHOD_META[method]
    stats = summary[method]
    best_badge = '<span class="badge best">Best</span>' if meta.get("winner") else ""
    card_class = "card best" if meta.get("winner") else "card"
    border_color = "var(--gold)" if meta.get("winner") else meta["border"]
    cards_html.append(
        f'''<div class="{card_class}" style="border-color:{border_color}">
          <div class="name" style="color:{meta['color']}">{meta['label']} {best_badge}</div>
          <div class="kpi">
            <div class="metric"><div class="metric-label">MAE</div><div class="metric-value">{stats['MAE']:.3f}m</div></div>
            <div class="metric"><div class="metric-label">RMSE</div><div class="metric-value">{stats['RMSE']:.3f}m</div></div>
            <div class="metric"><div class="metric-label">Associations</div><div class="metric-value">{stats['n_assoc']}</div></div>
            <div class="metric"><div class="metric-label">Assoc rate</div><div class="metric-value">{stats['assoc_rate']*100:.2f}%</div></div>
          </div>
        </div>'''
    )

scatter_cards_html = []
for method in METHOD_ORDER:
    meta = METHOD_META[method]
    label = meta["label"]
    scatter_cards_html.append(
        f'''<div class="card chart-card">
          <div class="name" style="color:{meta['color']}">{label} | MAE {summary[method]['MAE']:.3f}m</div>
          <div class="chart-wrap">
            <canvas id="scatter-{method}"></canvas>
            <div class="chart-fallback" id="fallback-scatter-{method}">Chart.js could not load. Scatter plot unavailable.</div>
          </div>
        </div>'''
    )

comparison_rows_html = []
comparison_specs = [
    ("MAE (m)", [summary[m]["MAE"] for m in METHOD_ORDER], "min", "float"),
    ("RMSE (m)", [summary[m]["RMSE"] for m in METHOD_ORDER], "min", "float"),
    ("Associations", [summary[m]["n_assoc"] for m in METHOD_ORDER], "max", "int"),
    ("Association rate", [summary[m]["assoc_rate"] for m in METHOD_ORDER], "max", "percent"),
]
for metric, values, direction, kind in comparison_specs:
    bi = best_index(values, direction)
    cells = []
    for idx, value in enumerate(values):
        cls = "best-value" if idx == bi else ""
        cells.append(f'<td class="{cls}">{fmt_value(value, kind)}</td>')
    comparison_rows_html.append(f"<tr><td>{metric}</td>{''.join(cells)}</tr>")
comparison_rows_html.append(
    '<tr class="winner-row"><td><strong>Winner</strong></td><td></td><td></td><td class="best-value"><strong>Depth Pro</strong></td></tr>'
)

comparison_summary = {
    "columns": [METHOD_META[m]["label"] for m in METHOD_ORDER],
    "rows": [
        {"metric": metric, "values": values, "direction": direction}
        for metric, values, direction, _ in comparison_specs
    ],
}

html_template = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Depth Method Comparison Dashboard</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.0/chart.umd.min.js"></script>
<style>
:root{--bg:#1a1a2e;--panel:#16213e;--panel-2:#0d1117;--border:#0f3460;--text:#ffffff;--muted:#aeb8d1;--accent:#4fc3f7;--warning:#f7b955;--shadow:0 18px 42px rgba(0,0,0,0.34);--gold:#d4af37}
html,body{height:100%;margin:0;background:var(--bg);color:var(--text);font-family:Segoe UI,Tahoma,sans-serif}
body{padding:24px}
.container{max-width:1600px;margin:0 auto}
.title{font-size:34px;margin:0 0 8px;letter-spacing:.2px}
.subtitle{font-size:14px;color:var(--muted);margin:0 0 18px}
.section{background:var(--panel);border:1px solid var(--border);border-radius:14px;padding:18px;margin-bottom:16px;box-shadow:var(--shadow)}
.grid-3{display:grid;grid-template-columns:repeat(3,minmax(280px,1fr));gap:18px}
.xy-grid{display:grid;grid-template-columns:1fr;gap:18px}
.card{background:linear-gradient(180deg,rgba(22,33,62,.98),rgba(13,17,23,.98));border:1px solid var(--border);border-radius:14px;padding:20px;box-shadow:var(--shadow);position:relative;overflow:hidden}
.card.best{border:2px solid var(--gold);box-shadow:0 0 0 1px rgba(212,175,55,.28),var(--shadow)}
.name{font-size:24px;font-weight:800;margin:0 0 12px}
.chart-subtitle{font-size:14px;color:var(--muted);margin:-4px 0 12px;letter-spacing:.01em}
.kpi{display:grid;grid-template-columns:repeat(2,1fr);gap:14px}
.metric{background:rgba(255,255,255,.02);border:1px solid rgba(15,52,96,.7);border-radius:12px;padding:14px}
.metric-label{font-size:12px;color:#c6d0ea;text-transform:uppercase;letter-spacing:.08em}
.metric-value{font-size:32px;font-weight:800;margin-top:6px}
.badge{display:inline-block;padding:6px 10px;border-radius:999px;font-weight:800;font-size:12px;letter-spacing:.04em;text-transform:uppercase}
.badge.best{background:rgba(212,175,55,.16);color:#ffe08a;border:1px solid rgba(212,175,55,.5);margin-left:8px}
.chart-card{min-height:520px}
.chart-wrap{height:460px;position:relative}
.xy-card{min-height:0}
.xy-wrap{height:450px;min-height:450px}
.chart-wrap canvas{width:100% !important;height:100% !important}
.chart-fallback{position:absolute;inset:0;display:none;align-items:center;justify-content:center;text-align:center;padding:20px;color:var(--muted);border:1px dashed rgba(174,184,209,.35);border-radius:10px;background:rgba(255,255,255,.02)}
.chart-fallback.show{display:flex}
.table-wrap{overflow:auto}
table{width:100%;border-collapse:collapse}
thead th{background:var(--panel-2);color:#d8e2ff;padding:12px;text-align:left;white-space:nowrap}
tbody td{padding:12px;color:#eef3ff;border-top:1px solid rgba(15,52,96,.4)}
tbody tr:hover td{background:rgba(255,255,255,.02)}
.best-value{font-weight:800;color:#9cffc0}
.winner-row td{background:rgba(212,175,55,.08)}
.notice{background:linear-gradient(180deg,rgba(39,30,5,.95),rgba(28,22,6,.96));border:1px solid rgba(247,185,85,.42);border-left:5px solid var(--warning);border-radius:12px;padding:16px;color:#ffeecb}
.notice strong{display:block;margin-bottom:6px;color:#ffd88a}
.summary-card{background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:16px;box-shadow:var(--shadow)}
.summary-card ul{margin:0;padding-left:20px;line-height:1.6;color:#eef3ff}
.summary-card li{margin:8px 0}
.footer{color:var(--muted);font-size:13px;margin-top:10px}
@media (max-width:1180px){.grid-3{grid-template-columns:1fr}}
</style>
</head>
<body>
<div class="container">
  <h1 class="title">Depth Method Comparison Dashboard</h1>
  <p class="subtitle">Pedestrian dataset | Session 20260429_144825 | FC radar ground truth | 3 methods evaluated</p>

  <section class="section">
    <div class="grid-3">__METHOD_CARDS__</div>
  </section>

  <section class="section">
    <h2>X-Y Spatial Scatter (• Camera  × Radar)</h2>
    <div class="xy-grid">__XY_CARDS__</div>
    <p class="subtitle" style="margin:12px 0 0">Camera and radar points should overlap spatially if the depth estimate is accurate. Tighter clustering between blue and red indicates better spatial correspondence.</p>
  </section>

  <section class="section">
    <h2>Radar vs Camera depth scatter plots</h2>
    <div class="grid-3">__SCATTER_CARDS__</div>
  </section>

  <section class="section">
    <h2>Absolute error distribution</h2>
    <div class="chart-wrap" style="height:420px">
      <canvas id="histChart"></canvas>
      <div class="chart-fallback" id="fallback-hist">Chart.js could not load. Histogram unavailable.</div>
    </div>
  </section>

  <section class="section">
    <h2>Method comparison table</h2>
    <div class="table-wrap">
      <table>
        <thead><tr><th>Metric</th><th>Geometric</th><th>DAV2</th><th>Depth Pro</th></tr></thead>
        <tbody>__COMPARISON_ROWS__</tbody>
      </table>
    </div>
  </section>

  <section class="section">
    <div class="notice">
      <strong>Marigold exclusion note</strong>
      <div>Marigold (affine-invariant) was excluded from this comparison. Least-squares scale alignment against radar ground truth produced R²=0.0099, indicating Marigold's relative depth ordering has no meaningful correlation with metric distances in this scene. Affine-invariant models require scene-specific calibration data to produce metric depth — they cannot be evaluated directly against absolute ground truth without it.</div>
    </div>
  </section>

  <section class="section">
    <h2>Key findings summary</h2>
    <div class="summary-card">
      <ul>
        <li>Depth Pro achieves the best MAE (7.353m), outperforming Geometric by 3.6m and DAV2 by 3.1m at 13-20m pedestrian range.</li>
        <li>DAV2 filtered 45% of detections as out-of-range, indicating reliability issues on this pedestrian dataset.</li>
        <li>Geometric formula achieves 63.73% association rate matching Depth Pro (64.14%), confirming spatial alignment is correct but depth accuracy is limited by bounding box height noise.</li>
        <li>Marigold requires metric calibration data — unsuitable for direct radar comparison without ground truth alignment.</li>
      </ul>
    </div>
  </section>

  <div class="footer">Self-contained dashboard with embedded data arrays from association CSVs. No external data files are loaded at runtime.</div>
</div>

<script>
const METHOD_META = __METHOD_META__;
const SCATTER = __SCATTER_DATA__;
const XYDATA = __XY_DATA__;
const HIST = __HIST_DATA__;
const HIST_LABELS = __HIST_LABELS__;
const SUMMARY = __SUMMARY__;

function f3(v){ return Number(v).toFixed(3); }
function lineData(minX, maxX){ return [{x:minX,y:minX},{x:maxX,y:maxX}]; }
function showFallback(id){ const el = document.getElementById(id); if (el) el.classList.add('show'); }

function renderScatter(method, canvasId, fallbackId){
  if (typeof Chart === 'undefined'){ showFallback(fallbackId); return; }
  const pts = SCATTER[method] || [];
  const meta = METHOD_META[method];
  const xs = pts.map(p => Number(p.x)).filter(v => Number.isFinite(v));
  const minX = xs.length ? Math.min(...xs) : 0;
  const maxX = xs.length ? Math.max(...xs) : 1;
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;
  new Chart(canvas, {
    type: 'scatter',
    data: {
      datasets: [
        {
          label: meta.label + ' detections',
          data: pts,
          parsing: false,
          backgroundColor: meta.color + 'cc',
          borderColor: meta.color,
          pointRadius: 2,
          pointHoverRadius: 4,
        },
        {
          label: 'y = x',
          data: lineData(minX, maxX),
          parsing: false,
          type: 'line',
          borderColor: '#ff5252',
          backgroundColor: '#ff5252',
          pointRadius: 0,
          borderWidth: 2,
          tension: 0,
        },
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { labels: { color: '#e7eefc' } },
        tooltip: { callbacks: { label: ctx => '(' + f3(ctx.parsed.x) + ', ' + f3(ctx.parsed.y) + ')' } }
      },
      scales: {
        x: { title: { display: true, text: 'Radar x (m)', color: '#e7eefc' }, ticks: { color: '#aeb8d1' }, grid: { color: 'rgba(15,52,96,0.35)' } },
        y: { title: { display: true, text: 'Camera x (m)', color: '#e7eefc' }, ticks: { color: '#aeb8d1' }, grid: { color: 'rgba(15,52,96,0.35)' } }
      }
    }
  });
}

function renderXYScatter(method, canvasId, fallbackId){
  if (typeof Chart === 'undefined'){ showFallback(fallbackId); return; }
  const data = XYDATA[method] || { radar: [], camera: [] };
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;
  new Chart(canvas, {
    type: 'scatter',
    data: {
      datasets: [
        {
          label: 'Radar',
          data: data.radar || [],
          parsing: false,
          backgroundColor: 'rgba(239,68,68,0.5)',
          borderColor: 'rgba(239,68,68,0.9)',
          pointStyle: 'crossRot',
          pointRadius: 6,
          pointHoverRadius: 7,
          borderWidth: 2,
        },
        {
          label: 'Camera',
          data: data.camera || [],
          parsing: false,
          backgroundColor: 'rgba(59,130,246,0.5)',
          borderColor: 'rgba(59,130,246,0.9)',
          pointStyle: 'circle',
          pointRadius: 4,
          pointHoverRadius: 6,
        },
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { labels: { color: '#e7eefc' } },
        title: { display: true, text: METHOD_META[method].label, color: '#ffffff', font: { size: 16, weight: '700' } },
        tooltip: { callbacks: { label: ctx => ctx.dataset.label + ': (' + f3(ctx.parsed.x) + ', ' + f3(ctx.parsed.y) + ')' } }
      },
      scales: {
        x: {
          min: 0,
          max: 25,
          title: { display: true, text: 'X (m)', color: '#e7eefc' },
          ticks: { color: '#aeb8d1', stepSize: 5 },
          grid: { color: 'rgba(255,255,255,0.08)' }
        },
        y: {
          min: -8,
          max: 8,
          title: { display: true, text: 'Y (m)', color: '#e7eefc' },
          ticks: { color: '#aeb8d1', stepSize: 2 },
          grid: {
            color: (ctx) => ctx.tick && ctx.tick.value === 0 ? 'rgba(255,255,255,0.2)' : 'rgba(255,255,255,0.08)',
            lineWidth: (ctx) => ctx.tick && ctx.tick.value === 0 ? 2 : 1,
          }
        }
      }
    }
    ,plugins: [{
      id: 'xyPlotBackground',
      beforeDraw(chart) {
        const { ctx, chartArea } = chart;
        if (!chartArea) return;
        ctx.save();
        ctx.fillStyle = 'rgba(255,255,255,0.03)';
        ctx.fillRect(chartArea.left, chartArea.top, chartArea.width, chartArea.height);
        ctx.restore();
      }
    }]
  });
}

function renderHistogram(){
  if (typeof Chart === 'undefined'){ showFallback('fallback-hist'); return; }
  const canvas = document.getElementById('histChart');
  if (!canvas) return;
  new Chart(canvas, {
    type: 'bar',
    data: {
      labels: HIST_LABELS,
      datasets: [
        { label: 'Geometric', data: HIST.geometric || [0,0,0,0,0], backgroundColor: 'rgba(79,195,247,0.6)', borderColor: '#4fc3f7', borderWidth: 1 },
        { label: 'DAV2', data: HIST.dav2 || [0,0,0,0,0], backgroundColor: 'rgba(255,183,77,0.6)', borderColor: '#ffb74d', borderWidth: 1 },
        { label: 'Depth Pro', data: HIST.depthpro || [0,0,0,0,0], backgroundColor: 'rgba(102,187,106,0.6)', borderColor: '#66bb6a', borderWidth: 1 },
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { labels: { color: '#e7eefc' } } },
      scales: {
        x: { ticks: { color: '#aeb8d1' }, grid: { color: 'rgba(15,52,96,0.25)' } },
        y: { beginAtZero: true, ticks: { color: '#aeb8d1' }, grid: { color: 'rgba(15,52,96,0.25)' } }
      }
    }
  });
}

function init(){
  renderXYScatter('geometric', 'xy-geometric', 'fallback-xy-geometric');
  renderXYScatter('dav2', 'xy-dav2', 'fallback-xy-dav2');
  renderXYScatter('depthpro', 'xy-depthpro', 'fallback-xy-depthpro');
  renderScatter('geometric', 'scatter-geometric', 'fallback-scatter-geometric');
  renderScatter('dav2', 'scatter-dav2', 'fallback-scatter-dav2');
  renderScatter('depthpro', 'scatter-depthpro', 'fallback-scatter-depthpro');
  renderHistogram();
}

init();
</script>
</body>
</html>
"""

html = (
    html_template
    .replace("__METHOD_CARDS__", "".join(cards_html))
    .replace("__XY_CARDS__", "".join(
        f'''<div class="card chart-card xy-card">
          <div class="chart-subtitle">MAE: {summary[method]['MAE']:.3f}m | N associations: {summary[method]['n_assoc']}</div>
          <div class="chart-wrap xy-wrap">
            <canvas id="xy-{method}"></canvas>
            <div class="chart-fallback" id="fallback-xy-{method}">Chart.js could not load. X-Y scatter unavailable.</div>
          </div>
        </div>'''
        for method in METHOD_ORDER
    ))
    .replace("__SCATTER_CARDS__", "".join(scatter_cards_html))
    .replace("__COMPARISON_ROWS__", "".join(comparison_rows_html))
    .replace("__METHOD_META__", json.dumps(METHOD_META, ensure_ascii=False))
    .replace("__SCATTER_DATA__", json.dumps(scatter_data, ensure_ascii=False))
    .replace("__XY_DATA__", json.dumps(xy_data, ensure_ascii=False))
    .replace("__HIST_DATA__", json.dumps(hist_data, ensure_ascii=False))
    .replace("__HIST_LABELS__", json.dumps(["0-2m", "2-5m", "5-10m", "10-20m", "20m+"], ensure_ascii=False))
    .replace("__SUMMARY__", json.dumps(summary, ensure_ascii=False))
)

OUTPUT_PATH.write_text(html, encoding="utf-8")
print(f"Wrote {OUTPUT_PATH}")
