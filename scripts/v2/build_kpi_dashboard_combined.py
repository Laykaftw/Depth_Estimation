import csv
import json
import math
from pathlib import Path

MERGED_REQUIRED_COLS = {"run_id", "time_s", "radar_x", "radar_y", "depth_x", "depth_y"}
SUMMARY_REQUIRED_COLS = {
    "run_id",
    "KPI1_MAE",
    "KPI1_RMSE",
    "KPI2_radar_std",
    "KPI2_depth_std",
    "KPI3_radar_det_pct",
    "KPI3_depth_det_pct",
    "KPI4_lateral_bias_m",
}


def _is_int_string(v):
    try:
        if v is None:
            return False
        s = str(v).strip()
        if s == "":
            return False
        int(s)
        return True
    except Exception:
        return False


def _to_float(v, default=0.0):
    try:
        return float(v)
    except Exception:
        return default


def load_csv(path: Path):
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        cols = reader.fieldnames or []
    return cols, rows


def validate_inputs(merged_path: Path, summary_path: Path):
    print("Validation results:")
    merged_exists = merged_path.is_file()
    summary_exists = summary_path.is_file()
    print(f"- kpi_merged.csv exists: {merged_exists}")
    print(f"- kpi_summary.csv exists: {summary_exists}")
    if not merged_exists or not summary_exists:
        return False, None, None

    merged_cols, merged_rows = load_csv(merged_path)
    summary_cols, summary_rows = load_csv(summary_path)

    merged_missing = sorted(MERGED_REQUIRED_COLS.difference(set(merged_cols)))
    summary_missing = sorted(SUMMARY_REQUIRED_COLS.difference(set(summary_cols)))

    print(f"- kpi_merged.csv required columns present: {len(merged_missing) == 0}")
    if merged_missing:
        print(f"  Missing in kpi_merged.csv: {', '.join(merged_missing)}")

    print(f"- kpi_summary.csv required columns present: {len(summary_missing) == 0}")
    if summary_missing:
        print(f"  Missing in kpi_summary.csv: {', '.join(summary_missing)}")

    valid = len(merged_missing) == 0 and len(summary_missing) == 0
    return valid, merged_rows, summary_rows


def build_summary_map(summary_rows):
    by_run = {}
    skipped = 0
    for r in summary_rows:
        run_raw = r.get("run_id", "")
        if not _is_int_string(run_raw):
            skipped += 1
            print(f"- Skipping summary row with invalid run_id: {run_raw}")
            continue
        run_id = int(str(run_raw).strip())
        # prepare formatted display values and raw numbers for thresholds
        kpi1_mae = _to_float(r.get("KPI1_MAE"))
        kpi1_rmse = _to_float(r.get("KPI1_RMSE"))
        kpi2_radar_std = _to_float(r.get("KPI2_radar_std"))
        kpi2_depth_std = _to_float(r.get("KPI2_depth_std"))
        kpi3_radar_det_pct = _to_float(r.get("KPI3_radar_det_pct"))
        kpi3_depth_det_pct = _to_float(r.get("KPI3_depth_det_pct"))
        kpi4_lateral_bias = _to_float(r.get("KPI4_lateral_bias_m"))

        by_run[run_id] = {
            "KPI1_MAE": {"raw": kpi1_mae, "disp": f"{kpi1_mae:.2f}m"},
            "KPI1_RMSE": {"raw": kpi1_rmse, "disp": f"{kpi1_rmse:.2f}m"},
            "KPI2_radar_std": {"raw": kpi2_radar_std, "disp": f"{kpi2_radar_std:.2f}m"},
            "KPI2_depth_std": {"raw": kpi2_depth_std, "disp": f"{kpi2_depth_std:.2f}m"},
            "KPI3_radar_det_pct": {"raw": kpi3_radar_det_pct, "disp": f"{kpi3_radar_det_pct:.1f}%"},
            "KPI3_depth_det_pct": {"raw": kpi3_depth_det_pct, "disp": f"{kpi3_depth_det_pct:.1f}%"},
            "KPI4_lateral_bias_m": {"raw": kpi4_lateral_bias, "disp": f"{kpi4_lateral_bias:.2f}m"},
        }

    print(f"- Summary rows parsed: {len(by_run)} valid, {skipped} skipped")
    return by_run


def prepare_per_run_data(merged_rows):
    runs = {}
    for r in merged_rows:
        run_raw = r.get("run_id", "")
        if not _is_int_string(run_raw):
            continue
        run_id = int(str(run_raw).strip())
        rec = runs.setdefault(run_id, {"time_s": [], "radar_x": [], "radar_y": [], "depth_x": [], "depth_y": []})
        rec["time_s"].append(_to_float(r.get("time_s")))
        rec["radar_x"].append(_to_float(r.get("radar_x")))
        rec["radar_y"].append(_to_float(r.get("radar_y")))
        rec["depth_x"].append(_to_float(r.get("depth_x")))
        rec["depth_y"].append(_to_float(r.get("depth_y")))

    # compute errors
    for run_id, rec in runs.items():
        rx = rec["radar_x"]
        ry = rec["radar_y"]
        dx = rec["depth_x"]
        dy = rec["depth_y"]
        rec["x_err"] = [d - r for d, r in zip(dx, rx)]
        rec["y_err"] = [d - r for d, r in zip(dy, ry)]
        rec["err_2d"] = [math.sqrt((d - r) ** 2 + (dyi - ryi) ** 2) for d, r, dyi, ryi in zip(dx, rx, dy, ry)]
    return runs


def build_combined_html(data_by_run, summary_by_run):
    # data_by_run: {run: {arrays...}}, summary_by_run: {run: {...}}
    # prepare JSON
    payload = {}
    for run in [1, 2, 3, 4]:
        run_data = data_by_run.get(run, {"time_s": [], "radar_x": [], "radar_y": [], "depth_x": [], "depth_y": [], "x_err": [], "y_err": [], "err_2d": []})
        summary = summary_by_run.get(run, None)
        payload[str(run)] = {"data": run_data, "summary": summary}

    payload["all"] = {
      "runs": [
        {
          "run_id": run,
          "data": data_by_run.get(run, {"time_s": [], "radar_x": [], "radar_y": [], "depth_x": [], "depth_y": [], "x_err": [], "y_err": [], "err_2d": []}),
          "summary": summary_by_run.get(run, None),
        }
        for run in [1, 2, 3, 4]
      ]
    }

    data_json = json.dumps(payload)

    # Use a placeholder in a plain string to avoid Python f-string brace interpolation
    html_template = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>Camera vs Radar Position KPI Dashboard</title>
  <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
  <style>
    html,body {{ height:100%; margin:0; background:#1a1a2e; color:#ffffff; font-family:Segoe UI, Tahoma, sans-serif; }}
    body {{ padding:20px; box-sizing:border-box; }}
    .container {{ padding:0; box-sizing:border-box; min-height:100vh; display:flex; flex-direction:column; gap:10px; width:100% }}
    .title {{ font-size:22px; margin:0 0 4px 0; color:#ffffff }}
    .subtitle {{ font-size:13px; color:#aaaaaa; margin:0 0 16px 0 }}
    .tabs {{ display:flex; gap:8px; margin-top:6px; background:#0d1117; padding:8px; border-radius:6px }}
    .tab {{ background:#0d1117; padding:10px 24px; border-radius:6px 6px 0 0; cursor:pointer; color:#aaaaaa }}
    .tab.active {{ background:#1a1a2e; color:#ffffff; border-bottom:3px solid #4fc3f7 }}
    #content {{ background:#1a1a2e; padding:12px; border-radius:8px }}
    .kpi-panel {{ display:flex; gap:10px; flex-wrap:wrap; margin-top:8px }}
    .kpi-box {{ background:#16213e; border:1px solid #0f3460; border-radius:8px; padding:16px; min-width:120px; cursor:help }}
    .kpi-value {{ font-size:20px; font-weight:700; color:#ffffff }}
    .kpi-label {{ font-size:12px; color:#c8c8c8; margin-top:6px }}
    /* Plot grid: 3 rows, each row has 2 plots using flex so plots expand */
    .plot-grid {{ display:flex; flex-direction:column; gap:12px; margin-top:8px; width:100% }}
    .plot-row {{ display:flex; width:100%; gap:12px }}
    .plot {{ flex:1; min-width:0; background:transparent; border-radius:8px; border:1px solid #0f3460; padding:6px; }}
    @media(max-width:1000px) {{ .plot-row {{ flex-direction:column }} .kpi-panel {{ overflow:auto; }} }}
  </style>
</head>
<body>
  <div class="container">
    <h1 class="title">Camera vs Radar Position KPI Dashboard</h1>
    <p class="subtitle">FC Radar vs Depth Pipeline | Pedestrian Detection Test</p>

    <div class="tabs" id="tabs"></div>

    <div id="content">
      <div class="kpi-panel" id="kpi-panel"></div>

      <div class="plot-grid" id="plot-grid">
        <div class="plot-row"><div id="plot1" class="plot"></div><div id="plot2" class="plot"></div></div>
        <div class="plot-row"><div id="plot3" class="plot"></div><div id="plot4" class="plot"></div></div>
        <div class="plot-row"><div id="plot5" class="plot"></div><div id="plot6" class="plot"></div></div>
      </div>
    </div>
  </div>

  <script>
    try {
      const ALL = @@DATA_JSON@@;
      const RUN_COLORS = ['#1f77b4', '#d62728', '#2ca02c', '#9467bd'];
      const RUN_NAMES = ['Run 1', 'Run 2', 'Run 3', 'Run 4'];

      function makeKPIPanel(summary) {
      if(!summary) return '<div style="color:#d3d3d3">No summary available</div>';
      const boxes = [
        {{ val: summary.KPI1_MAE.disp, label: 'MAE', tip: 'Average distance error between the depth pipeline and the radar across the full run. Lower is better. A value of 2m means on average the pipeline was 2 meters off from what the radar measured.' }},
        {{ val: summary.KPI1_RMSE.disp, label: 'RMSE', tip: 'Root Mean Square Error. Similar to MAE but penalizes large errors more heavily. If RMSE is much higher than MAE, it means there were some moments where the pipeline was very far off.' }},
        {{ val: summary.KPI2_radar_std.disp, label: 'Radar Stability', tip: 'How much the radar distance readings fluctuated over time. Lower means smoother, more consistent readings.' }},
        {{ val: summary.KPI2_depth_std.disp, label: 'Pipeline Stability', tip: 'How much the depth pipeline distance readings fluctuated over time. Compare with Radar Stability to see which sensor was noisier.' }},
        {{ val: summary.KPI3_radar_det_pct.disp, label: 'Radar Detection Rate', tip: 'Percentage of radar cycles where the pedestrian was successfully detected. A low value means the radar frequently lost track.' }},
        {{ val: summary.KPI3_depth_det_pct.disp, label: 'Pipeline Detection Rate', tip: 'Percentage of video frames where the depth pipeline successfully detected a person. Compare with Radar Detection Rate.' }},
        {{ val: summary.KPI4_lateral_bias_m.disp, label: 'Lateral Bias', tip: 'Systematic left-right offset between depth pipeline and radar. After roll correction (+7°), this was reduced from ~0.58m to ~0.40m. The remaining offset is attributed to camera yaw of 3°.' }},
      ];
      return boxes.map(b => `<div class="kpi-box" title="${b.tip}"><div class="kpi-value">${b.val}</div><div class="kpi-label">${b.label}</div></div>`).join('');
    }}

    function clearPlots() {{
      ['plot1','plot2','plot3','plot4','plot5','plot6'].forEach(id => {{
        const el = document.getElementById(id);
        if(el) el.innerHTML = '';
      }});
    }}

    function renderAllRuns() {{
      const kpiPanel = document.getElementById('kpi-panel');
      kpiPanel.innerHTML = '<div class="kpi-box" style="min-width:260px"><div class="kpi-value">All Runs</div><div class="kpi-label">Overlay comparison across Runs 1-4</div></div>';

      const allRuns = (ALL.all && ALL.all.runs) ? ALL.all.runs : [];
      if (!allRuns.length) {{
        clearPlots();
        const grid = document.getElementById('plot-grid');
        grid.innerHTML = '<div style="color:#d3d3d3; grid-column:1/-1; padding:20px;">No data available for all-runs comparison</div>';
        return;
      }}

      const buildLineTraces = (metricKey) => allRuns.map((entry, idx) => ({{
        x: (entry.data && entry.data.time_s) ? entry.data.time_s : [],
        y: (entry.data && entry.data[metricKey]) ? entry.data[metricKey] : [],
        mode: 'lines',
        name: RUN_NAMES[idx],
        line: {{ color: RUN_COLORS[idx] }},
      }}));

      const layoutBase = {{
        height: 380,
        autosize: true,
        template: 'plotly_dark',
        paper_bgcolor: '#0d1117',
        plot_bgcolor: '#0d1117',
        font: {{ color: '#ffffff' }},
        margin: {{ l: 60, r: 40, t: 50, b: 60 }},
        legend: {{ x: 0.01, y: 0.99, bgcolor: 'rgba(0,0,0,0.5)' }},
      }};

      Plotly.react('plot1', buildLineTraces('radar_x'), {{ ...layoutBase, title: 'Forward Distance over Time (All Runs)', xaxis: {{ title: 'Time (s)', gridcolor: 'rgba(255,255,255,0.05)' }}, yaxis: {{ title: 'Position (m)', gridcolor: 'rgba(255,255,255,0.05)' }} }}, {{responsive:true}});
      Plotly.react('plot2', buildLineTraces('radar_y'), {{ ...layoutBase, title: 'Lateral Position over Time (All Runs)', xaxis: {{ title: 'Time (s)', gridcolor: 'rgba(255,255,255,0.05)' }}, yaxis: {{ title: 'Lateral Position (m)', gridcolor: 'rgba(255,255,255,0.05)' }} }}, {{responsive:true}});
      Plotly.react('plot3', buildLineTraces('x_err'), {{ ...layoutBase, title: 'Forward Distance Error over Time (All Runs)', xaxis: {{ title: 'Time (s)', gridcolor: 'rgba(255,255,255,0.05)' }}, yaxis: {{ title: 'Error (m)', gridcolor: 'rgba(255,255,255,0.05)' }} }}, {{responsive:true}});
      Plotly.react('plot4', buildLineTraces('y_err'), {{ ...layoutBase, title: 'Lateral Error over Time (All Runs)', xaxis: {{ title: 'Time (s)', gridcolor: 'rgba(255,255,255,0.05)' }}, yaxis: {{ title: 'Error (m)', gridcolor: 'rgba(255,255,255,0.05)' }} }}, {{responsive:true}});
      Plotly.react('plot5', buildLineTraces('err_2d'), {{ ...layoutBase, title: '2D Euclidean Error over Time (All Runs)', xaxis: {{ title: 'Time (s)', gridcolor: 'rgba(255,255,255,0.05)' }}, yaxis: {{ title: '2D Error (m)', gridcolor: 'rgba(255,255,255,0.05)' }} }}, {{responsive:true}});

      const scatterTraces = [];
      allRuns.forEach((entry, idx) => {{
        const d = entry.data || {{}};
        scatterTraces.push({{ x: d.radar_x || [], y: d.radar_y || [], mode: 'markers', name: `${{RUN_NAMES[idx]}} Radar`, marker: {{ color: RUN_COLORS[idx], size: 6, symbol: 'circle' }} }});
        scatterTraces.push({{ x: d.depth_x || [], y: d.depth_y || [], mode: 'markers', name: `${{RUN_NAMES[idx]}} Depth`, marker: {{ color: RUN_COLORS[idx], size: 6, symbol: 'x' }} }});
      }});
      Plotly.react('plot6', scatterTraces, {{ ...layoutBase, title: 'X-Y Position Scatter (All Runs)', xaxis: {{ title: 'X Position (m)', gridcolor: 'rgba(255,255,255,0.05)' }}, yaxis: {{ title: 'Y Position (m)', gridcolor: 'rgba(255,255,255,0.05)' }} }}, {{responsive:true}});
    }}

    function renderRun(run) {{
      const key = String(run);
      const payload = ALL[key];
      const summary = payload && payload.summary;
      const d = payload && payload.data;

      const kpiPanel = document.getElementById('kpi-panel');
      kpiPanel.innerHTML = makeKPIPanel(summary);

      if(!d || !d.time_s || d.time_s.length === 0) {{
        clearPlots();
        const grid = document.getElementById('plot-grid');
        grid.innerHTML = '<div style="color:#d3d3d3; grid-column:1/-1; padding:20px;">No data available for this run</div>';
        return;
      }}

      // Plot 1
      Plotly.react('plot1', [
        {{ x: d.time_s, y: d.radar_x, mode:'lines', name:'FC Radar', line:{{color:'#1f77b4'}} }},
        {{ x: d.time_s, y: d.depth_x, mode:'lines', name:'Depth Pipeline', line:{{color:'#d62728'}} }},
      ], {{ title:'Forward Distance over Time', height:380, autosize:true, template:'plotly_dark', paper_bgcolor:'#0d1117', plot_bgcolor:'#0d1117', font:{{color:'#ffffff'}}, margin:{{l:60,r:40,t:50,b:60}}, legend:{{x:0.01,y:0.99,bgcolor:'rgba(0,0,0,0.5)'}}, xaxis:{{title:'Time (s)', gridcolor:'rgba(255,255,255,0.05)'}}, yaxis:{{title:'Position (m)', gridcolor:'rgba(255,255,255,0.05)'}}, shapes:[{{type:'line', xref:'paper', x0:0, x1:1, y0:0, y1:0, line:{{color:'#aaaaaa', dash:'dot'}}}}] }}, {{responsive:true}});

      // Plot 2
      Plotly.react('plot2', [
        {{ x: d.time_s, y: d.radar_y, mode:'lines', name:'FC Radar', line:{{color:'#1f77b4'}} }},
        {{ x: d.time_s, y: d.depth_y, mode:'lines', name:'Depth Pipeline', line:{{color:'#d62728'}} }},
      ], {{ title:'Lateral Position over Time', height:380, autosize:true, template:'plotly_dark', paper_bgcolor:'#0d1117', plot_bgcolor:'#0d1117', font:{{color:'#ffffff'}}, margin:{{l:60,r:40,t:50,b:60}}, legend:{{x:0.01,y:0.99,bgcolor:'rgba(0,0,0,0.5)'}}, xaxis:{{title:'Time (s)', gridcolor:'rgba(255,255,255,0.05)'}}, yaxis:{{title:'Lateral Position (m)', gridcolor:'rgba(255,255,255,0.05)'}}, shapes:[{{type:'line', xref:'paper', x0:0, x1:1, y0:0, y1:0, line:{{color:'#aaaaaa', dash:'dot'}}}}] }}, {{responsive:true}});

      // Plot 3
      Plotly.react('plot3', [
        {{ x: d.time_s, y: d.x_err, mode:'lines', name:'X Error', line:{{color:'#d62728'}} }},
        {{ x: d.time_s, y: d.time_s.map(()=> summary ? summary.KPI1_MAE.raw : 0), mode:'lines', name:'MAE', line:{{color:'#2ecc71', dash:'dash'}} }},
      ], {{ title:'Forward Distance Error over Time (Depth - Radar)', height:380, autosize:true, template:'plotly_dark', paper_bgcolor:'#0d1117', plot_bgcolor:'#0d1117', font:{{color:'#ffffff'}}, margin:{{l:60,r:40,t:50,b:60}}, legend:{{x:0.01,y:0.99,bgcolor:'rgba(0,0,0,0.5)'}}, xaxis:{{title:'Time (s)', gridcolor:'rgba(255,255,255,0.05)'}}, yaxis:{{title:'Error (m)', gridcolor:'rgba(255,255,255,0.05)'}}, shapes:[{{type:'line', xref:'paper', x0:0, x1:1, y0:0, y1:0, line:{{color:'#aaaaaa', dash:'dot'}}}}] }}, {{responsive:true}});

      // Plot 4
      Plotly.react('plot4', [
        {{ x: d.time_s, y: d.y_err, mode:'lines', name:'Y Error', line:{{color:'#ff7f0e'}} }},
        {{ x: d.time_s, y: d.time_s.map(()=> summary ? summary.KPI4_lateral_bias_m.raw : 0), mode:'lines', name:'Lateral Bias', line:{{color:'#2ecc71', dash:'dash'}} }},
      ], {{ title:'Lateral Error over Time (Depth - Radar)', height:380, autosize:true, template:'plotly_dark', paper_bgcolor:'#0d1117', plot_bgcolor:'#0d1117', font:{{color:'#ffffff'}}, margin:{{l:60,r:40,t:50,b:60}}, legend:{{x:0.01,y:0.99,bgcolor:'rgba(0,0,0,0.5)'}}, xaxis:{{title:'Time (s)', gridcolor:'rgba(255,255,255,0.05)'}}, yaxis:{{title:'Error (m)', gridcolor:'rgba(255,255,255,0.05)'}}, shapes:[{{type:'line', xref:'paper', x0:0, x1:1, y0:0, y1:0, line:{{color:'#aaaaaa', dash:'dot'}}}}] }}, {{responsive:true}});

      // Plot 5
      Plotly.react('plot5', [
        {{ x: d.time_s, y: d.err_2d, mode:'lines', name:'2D Error', line:{{color:'#9467bd'}} }},
        {{ x: d.time_s, y: d.time_s.map(()=> summary ? summary.KPI1_RMSE.raw : 0), mode:'lines', name:'RMSE', line:{{color:'#2ecc71', dash:'dash'}} }},
      ], {{ title:'2D Euclidean Error over Time', height:380, autosize:true, template:'plotly_dark', paper_bgcolor:'#0d1117', plot_bgcolor:'#0d1117', font:{{color:'#ffffff'}}, margin:{{l:60,r:40,t:50,b:60}}, legend:{{x:0.01,y:0.99,bgcolor:'rgba(0,0,0,0.5)'}}, xaxis:{{title:'Time (s)', gridcolor:'rgba(255,255,255,0.05)'}}, yaxis:{{title:'2D Error (m)', gridcolor:'rgba(255,255,255,0.05)'}} }}, {{responsive:true}});

      // Plot 6
      Plotly.react('plot6', [
        {{ x: d.radar_x, y: d.radar_y, mode:'markers', name:'FC Radar', marker:{{color:'#1f77b4', size:6}} }},
        {{ x: d.depth_x, y: d.depth_y, mode:'markers', name:'Depth Pipeline', marker:{{color:'#d62728', size:6}} }},
      ], {{ title:'X-Y Position Scatter (Radar vs Depth)', height:380, autosize:true, template:'plotly_dark', paper_bgcolor:'#0d1117', plot_bgcolor:'#0d1117', font:{{color:'#ffffff'}}, margin:{{l:60,r:40,t:50,b:60}}, legend:{{x:0.01,y:0.99,bgcolor:'rgba(0,0,0,0.5)'}}, xaxis:{{title:'X Position (m)', gridcolor:'rgba(255,255,255,0.05)'}}, yaxis:{{title:'Y Position (m)', gridcolor:'rgba(255,255,255,0.05)'}} }}, {{responsive:true}});
    }}

    function makeTabs() {{
      const tabs = document.getElementById('tabs');
      for(let i=1;i<=4;i++){{
        const t = document.createElement('div');
        t.className = 'tab';
        t.id = 'tab-'+i;
        t.innerText = 'Run '+i;
        t.onclick = ()=>{{ setActive(i); renderRun(i); }};
        tabs.appendChild(t);
      }}
      const tAll = document.createElement('div');
      tAll.className = 'tab';
      tAll.id = 'tab-all';
      tAll.innerText = 'All Runs';
      tAll.onclick = ()=>{{ setActive('all'); renderAllRuns(); }};
      tabs.appendChild(tAll);
    }}

    function setActive(i) {{
      for(let j=1;j<=4;j++){{
        const el = document.getElementById('tab-'+j);
        if(!el) continue;
        if(j===i) el.classList.add('active'); else el.classList.remove('active');
      }}
      const allTab = document.getElementById('tab-all');
      if (allTab) {{
        if (i === 'all') allTab.classList.add('active'); else allTab.classList.remove('active');
      }}
    }}

      // init
      makeTabs();
      setActive(1);
      renderRun(1);
    } catch(e) {
      console.error('DASHBOARD_ERROR', e && e.stack ? e.stack : e);
      window.__DASHBOARD_ERROR__ = e && e.stack ? e.stack : String(e);
    }
  </script>
</body>
</html>"""

    # First convert the doubled-brace template markers back to single braces
    tpl_fixed = html_template.replace('{{', '{').replace('}}', '}')
    # Then insert the JSON payload (don't touch data_json contents)
    html = tpl_fixed.replace('@@DATA_JSON@@', data_json)
    return html


def main():
    root = Path(__file__).resolve().parent
    merged_path = root / 'outputs' / 'v2' / 'csv' / 'kpi_merged.csv'
    summary_path = root / 'outputs' / 'v2' / 'csv' / 'kpi_summary.csv'
    out_file = root / 'outputs' / 'v2' / 'dashboard.html'

    valid, merged_rows, summary_rows = validate_inputs(merged_path, summary_path)
    if not valid:
        print('Validation failed. Exiting without generating dashboard.')
        return

    summary_map = build_summary_map(summary_rows)
    per_run = prepare_per_run_data(merged_rows)

    html = build_combined_html(per_run, summary_map)
    print(f'Generated HTML length: {len(html)}')
    print('Preview (first 200 chars):')
    print(html[:200])
    out_file.write_text(html, encoding='utf-8')
    print('Saved: dashboard.html')


if __name__ == '__main__':
    main()
