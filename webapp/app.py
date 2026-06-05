"""
Local web dashboard for Hybrid QC-CNN experiment results.

Usage:
    python webapp/app.py
    python webapp/app.py --port 8050
    python webapp/app.py --no-serve
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import os
from datetime import datetime
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import yaml


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
WEBAPP_DIR = ROOT / "webapp"
OUTPUT_HTML = WEBAPP_DIR / "index.html"


def read_json(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def read_yaml(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def encode_image(path: Path) -> str:
    try:
        mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        data = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"data:{mime};base64,{data}"
    except Exception:
        return ""


def format_number(value: Any) -> str:
    if isinstance(value, float):
        if abs(value) <= 1:
            return f"{value:.4f}"
        return f"{value:,.3f}"
    if isinstance(value, int):
        return f"{value:,}"
    return html.escape(str(value))


def flatten_config(data: dict[str, Any], prefix: str = "") -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    for key, value in data.items():
        full_key = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            rows.extend(flatten_config(value, full_key))
        else:
            rows.append((full_key, format_number(value)))
    return rows


def discover_experiments() -> list[dict[str, Any]]:
    experiments = []
    if not RESULTS_DIR.exists():
        return experiments

    for exp_dir in sorted([p for p in RESULTS_DIR.iterdir() if p.is_dir()]):
        history = read_json(exp_dir / "training_history.json")
        metrics = read_json(exp_dir / "test_results.json")
        config = read_yaml(exp_dir / "config.yaml")
        checkpoints = []
        ckpt_dir = exp_dir / "checkpoints"
        if ckpt_dir.exists():
            checkpoints = sorted(ckpt_dir.glob("*.pth"))

        images = []
        for name in ("training_curves.png", "confusion_matrix.png", "quantum_params.png"):
            image_path = exp_dir / name
            if image_path.exists():
                images.append(image_path)

        logs = sorted((exp_dir / "logs" / "tensorboard").glob("*")) if (exp_dir / "logs" / "tensorboard").exists() else []
        files = sorted([p for p in exp_dir.rglob("*") if p.is_file()])
        latest = max((p.stat().st_mtime for p in files), default=exp_dir.stat().st_mtime)

        experiments.append(
            {
                "name": exp_dir.name,
                "path": exp_dir,
                "history": history,
                "metrics": metrics,
                "config": config,
                "checkpoints": checkpoints,
                "images": images,
                "logs": logs,
                "files": files,
                "latest": latest,
            }
        )
    return experiments


def metric_cards(experiments: list[dict[str, Any]]) -> str:
    cards = []
    trained = sum(1 for exp in experiments if exp["history"])
    evaluated = sum(1 for exp in experiments if exp["metrics"])
    checkpoints = sum(len(exp["checkpoints"]) for exp in experiments)
    best_acc = max(
        [exp["metrics"].get("accuracy", 0.0) for exp in experiments if exp["metrics"]],
        default=0.0,
    )
    values = [
        ("Experiments", len(experiments)),
        ("Trained Runs", trained),
        ("Evaluated Runs", evaluated),
        ("Checkpoints", checkpoints),
        ("Best Test Accuracy", best_acc),
    ]
    for label, value in values:
        cards.append(
            f"""
            <section class="metric">
              <span>{html.escape(label)}</span>
              <strong>{format_number(value)}</strong>
            </section>
            """
        )
    return "\n".join(cards)


def history_chart(exp: dict[str, Any], include_js: bool) -> str:
    history = exp["history"]
    if not history:
        return '<p class="empty">No training history saved for this run.</p>'

    static_chart = exp["path"] / "training_curves.png"
    if static_chart.exists():
        src = encode_image(static_chart)
        return (
            '<figure class="inline-chart">'
            f'<img src="{src}" alt="Training curves for {html.escape(exp["name"])}">'
            "</figure>"
        )

    epochs = list(range(1, len(history.get("train_loss", [])) + 1))
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Loss", "Accuracy"),
        horizontal_spacing=0.12,
    )
    fig.add_trace(go.Scatter(x=epochs, y=history.get("train_loss", []), name="Train Loss", mode="lines+markers"), row=1, col=1)
    fig.add_trace(go.Scatter(x=epochs, y=history.get("val_loss", []), name="Val Loss", mode="lines+markers"), row=1, col=1)
    fig.add_trace(go.Scatter(x=epochs, y=history.get("train_acc", []), name="Train Acc", mode="lines+markers"), row=1, col=2)
    fig.add_trace(go.Scatter(x=epochs, y=history.get("val_acc", []), name="Val Acc", mode="lines+markers"), row=1, col=2)
    fig.update_layout(
        height=380,
        margin=dict(l=20, r=20, t=50, b=20),
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=-0.25),
    )
    fig.update_yaxes(range=[0, 1], row=1, col=2)
    return fig.to_html(full_html=False, include_plotlyjs="inline" if include_js else False)


def metrics_table(metrics: dict[str, Any]) -> str:
    if not metrics:
        return '<p class="empty">No evaluation metrics saved for this run.</p>'
    rows = "\n".join(
        f"<tr><td>{html.escape(str(key))}</td><td>{format_number(value)}</td></tr>"
        for key, value in metrics.items()
    )
    return f"<table><tbody>{rows}</tbody></table>"


def config_table(config: dict[str, Any]) -> str:
    if not config:
        return '<p class="empty">No config.yaml found for this run.</p>'
    rows = "\n".join(
        f"<tr><td>{html.escape(key)}</td><td>{value}</td></tr>"
        for key, value in flatten_config(config)
    )
    return f"<table><tbody>{rows}</tbody></table>"


def checkpoint_table(checkpoints: list[Path]) -> str:
    if not checkpoints:
        return '<p class="empty">No checkpoints saved for this run.</p>'
    rows = []
    for path in checkpoints:
        stat = path.stat()
        rel = path.relative_to(ROOT)
        rows.append(
            "<tr>"
            f"<td>{html.escape(path.name)}</td>"
            f"<td>{stat.st_size / (1024 * 1024):.2f} MB</td>"
            f"<td>{datetime.fromtimestamp(stat.st_mtime).strftime('%Y-%m-%d %H:%M:%S')}</td>"
            f"<td><code>{html.escape(str(rel))}</code></td>"
            "</tr>"
        )
    return (
        "<table><thead><tr><th>Name</th><th>Size</th><th>Modified</th><th>Path</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
    )


def image_gallery(images: list[Path]) -> str:
    if not images:
        return '<p class="empty">No generated PNG visualizations found for this run.</p>'
    blocks = []
    for path in images:
        src = encode_image(path)
        if not src:
            continue
        title = path.stem.replace("_", " ").title()
        blocks.append(
            f"""
            <figure class="image-panel">
              <img src="{src}" alt="{html.escape(title)}">
              <figcaption>{html.escape(title)}</figcaption>
            </figure>
            """
        )
    return "\n".join(blocks)


def experiment_section(exp: dict[str, Any], include_js: bool) -> str:
    config = exp["config"]
    model_cfg = config.get("model", {})
    quantum_cfg = config.get("quantum", {})
    train_cfg = config.get("training", {})
    subtitle = [
        f"model={model_cfg.get('type', 'unknown')}",
        f"quantum={model_cfg.get('use_quantum', 'unknown')}",
        f"epochs={train_cfg.get('epochs', 'unknown')}",
    ]
    if model_cfg.get("use_quantum"):
        subtitle.append(f"qubits={quantum_cfg.get('n_qubits', 'unknown')}")
        subtitle.append(f"layers={quantum_cfg.get('n_layers', 'unknown')}")

    latest = datetime.fromtimestamp(exp["latest"]).strftime("%Y-%m-%d %H:%M:%S")
    return f"""
    <article class="run" id="run-{html.escape(exp['name'])}">
      <header class="run-header">
        <div>
          <h2>{html.escape(exp['name'])}</h2>
          <p>{html.escape(' | '.join(subtitle))}</p>
        </div>
        <span class="stamp">Updated {latest}</span>
      </header>

      <div class="grid two">
        <section class="panel">
          <h3>Training Curves</h3>
          {history_chart(exp, include_js)}
        </section>
        <section class="panel">
          <h3>Evaluation Metrics</h3>
          {metrics_table(exp["metrics"])}
        </section>
      </div>

      <section class="panel">
        <h3>Generated Visualizations</h3>
        <div class="gallery">{image_gallery(exp["images"])}</div>
      </section>

      <div class="grid two">
        <section class="panel">
          <h3>Checkpoints</h3>
          {checkpoint_table(exp["checkpoints"])}
        </section>
        <section class="panel scroll">
          <h3>Configuration</h3>
          {config_table(exp["config"])}
        </section>
      </div>
    </article>
    """


def build_html(experiments: list[dict[str, Any]]) -> str:
    generated = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    first_chart_run = next(
        (exp["name"] for exp in experiments if exp.get("history")),
        None,
    )
    nav = "\n".join(
        f'<a href="#run-{html.escape(exp["name"])}">{html.escape(exp["name"])}</a>'
        for exp in experiments
    )
    if not nav:
        nav = '<span class="empty">No experiments yet</span>'

    sections = []
    for exp in experiments:
        sections.append(
            experiment_section(exp, include_js=exp["name"] == first_chart_run)
        )

    empty_state = """
      <section class="panel">
        <h2>No Results Found</h2>
        <p class="empty">Run training first, then refresh this dashboard.</p>
        <pre>python experiments/train.py --mode train --epochs 1 --exp_name quick_quantum</pre>
      </section>
    """

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Hybrid QC-CNN Results Dashboard</title>
  <link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'%3E%3Crect width='64' height='64' rx='12' fill='%230f766e'/%3E%3Cpath d='M16 42V22h8v20h-8zm12 0V14h8v28h-8zm12 0V28h8v14h-8z' fill='white'/%3E%3C/svg%3E">
  <style>
    :root {{
      --bg: #f6f7f9;
      --ink: #15202b;
      --muted: #667085;
      --line: #d9dee7;
      --panel: #ffffff;
      --accent: #0f766e;
      --accent-2: #b42318;
      --shadow: 0 10px 25px rgba(21, 32, 43, 0.08);
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: Inter, Segoe UI, Arial, sans-serif;
      background: var(--bg);
      color: var(--ink);
    }}
    header.app {{
      position: sticky;
      top: 0;
      z-index: 10;
      background: rgba(255, 255, 255, 0.95);
      border-bottom: 1px solid var(--line);
      backdrop-filter: blur(12px);
    }}
    .bar {{
      max-width: 1440px;
      margin: 0 auto;
      padding: 16px 22px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 18px;
    }}
    h1, h2, h3 {{ margin: 0; letter-spacing: 0; }}
    h1 {{ font-size: 22px; }}
    h2 {{ font-size: 20px; }}
    h3 {{ font-size: 15px; margin-bottom: 14px; }}
    .bar p, .run-header p {{
      color: var(--muted);
      margin: 5px 0 0;
      font-size: 13px;
    }}
    nav {{
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
      justify-content: flex-end;
    }}
    nav a {{
      color: var(--accent);
      text-decoration: none;
      border: 1px solid var(--line);
      padding: 7px 10px;
      border-radius: 6px;
      background: #fff;
      font-size: 13px;
    }}
    main {{
      max-width: 1440px;
      margin: 0 auto;
      padding: 22px;
    }}
    .metrics {{
      display: grid;
      grid-template-columns: repeat(5, minmax(150px, 1fr));
      gap: 12px;
      margin-bottom: 22px;
    }}
    .metric, .panel {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      box-shadow: var(--shadow);
    }}
    .metric {{
      padding: 16px;
      min-height: 86px;
    }}
    .metric span {{
      display: block;
      color: var(--muted);
      font-size: 12px;
      margin-bottom: 8px;
    }}
    .metric strong {{
      font-size: 26px;
      line-height: 1.1;
    }}
    .run {{
      margin-bottom: 26px;
      scroll-margin-top: 96px;
    }}
    .run-header {{
      display: flex;
      align-items: flex-end;
      justify-content: space-between;
      gap: 16px;
      margin: 10px 0 12px;
    }}
    .stamp {{
      color: var(--muted);
      font-size: 12px;
      white-space: nowrap;
    }}
    .grid {{
      display: grid;
      gap: 14px;
    }}
    .grid.two {{
      grid-template-columns: minmax(0, 1.4fr) minmax(360px, 0.6fr);
      margin-bottom: 14px;
    }}
    .panel {{
      padding: 16px;
      overflow: hidden;
    }}
    .scroll {{
      max-height: 470px;
      overflow: auto;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }}
    th, td {{
      padding: 9px 8px;
      border-bottom: 1px solid var(--line);
      text-align: left;
      vertical-align: top;
    }}
    th {{
      color: var(--muted);
      font-weight: 700;
      background: #fafbfc;
    }}
    code, pre {{
      font-family: Consolas, Monaco, monospace;
      font-size: 12px;
    }}
    pre {{
      padding: 14px;
      overflow: auto;
      background: #101828;
      color: #f2f4f7;
      border-radius: 6px;
    }}
    .gallery {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
      gap: 14px;
    }}
    .image-panel {{
      margin: 0;
      border: 1px solid var(--line);
      border-radius: 8px;
      overflow: hidden;
      background: #fff;
    }}
    .image-panel img {{
      display: block;
      width: 100%;
      height: auto;
    }}
    .inline-chart {{
      margin: 0;
    }}
    .inline-chart img {{
      display: block;
      width: 100%;
      max-height: 430px;
      object-fit: contain;
    }}
    figcaption {{
      padding: 10px 12px;
      color: var(--muted);
      border-top: 1px solid var(--line);
      font-size: 13px;
    }}
    .empty {{
      color: var(--muted);
      font-size: 13px;
    }}
    footer {{
      color: var(--muted);
      font-size: 12px;
      padding: 24px 0 8px;
    }}
    @media (max-width: 980px) {{
      .bar, .run-header {{ align-items: flex-start; flex-direction: column; }}
      nav {{ justify-content: flex-start; }}
      .metrics, .grid.two {{ grid-template-columns: 1fr; }}
      .gallery {{ grid-template-columns: 1fr; }}
      main {{ padding: 16px; }}
    }}
  </style>
</head>
<body>
  <header class="app">
    <div class="bar">
      <div>
        <h1>Hybrid QC-CNN Results Dashboard</h1>
        <p>Generated {generated} from <code>results/</code></p>
      </div>
      <nav>{nav}</nav>
    </div>
  </header>
  <main>
    <section class="metrics">{metric_cards(experiments)}</section>
    {''.join(sections) if sections else empty_state}
    <footer>Refresh by rerunning <code>python webapp/app.py --no-serve</code> after new training or evaluation runs.</footer>
  </main>
</body>
</html>
"""


def generate_dashboard() -> Path:
    WEBAPP_DIR.mkdir(parents=True, exist_ok=True)
    experiments = discover_experiments()
    OUTPUT_HTML.write_text(build_html(experiments), encoding="utf-8")
    return OUTPUT_HTML


def serve(port: int) -> None:
    os.chdir(WEBAPP_DIR)
    server = ThreadingHTTPServer(("127.0.0.1", port), SimpleHTTPRequestHandler)
    print(f"[Dashboard] Open http://127.0.0.1:{port}/index.html")
    print("[Dashboard] Press Ctrl+C to stop the server.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[Dashboard] Server stopped.")
    finally:
        server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate and serve the HQC-CNN web dashboard.")
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument("--no-serve", action="store_true", help="Generate index.html without starting a server.")
    args = parser.parse_args()

    path = generate_dashboard()
    print(f"[Dashboard] Generated {path}")
    if not args.no_serve:
        serve(args.port)


if __name__ == "__main__":
    main()
