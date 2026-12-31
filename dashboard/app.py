import html
import os

import psycopg2
import requests
from fastapi import FastAPI
from fastapi.responses import HTMLResponse

DB_CONFIG = {
    "host": os.getenv("POSTGRES_HOST", "localhost"),
    "dbname": os.getenv("POSTGRES_DB", "air"),
    "user": os.getenv("POSTGRES_USER", "postgres"),
    "password": os.getenv("POSTGRES_PASSWORD", "dev"),
}
MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MODEL_NAME = "air_anomaly"

app = FastAPI(title="Air Detection - Dashboard & Data Catalog")


def _fetch_db():
    conn = psycopg2.connect(**DB_CONFIG)
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                  count(*)::int,
                  coalesce(sum(is_anomaly::int), 0)::int,
                  coalesce(round(avg(pm2_5)::numeric, 2), 0)::float,
                  coalesce(round(max(pm2_5)::numeric, 2), 0)::float,
                  EXTRACT(EPOCH FROM (now() - max(ts)))::float
                FROM measurements
                """
            )
            summary = cur.fetchone()

            cur.execute(
                """
                SELECT sensor_id, count(*)::int,
                       round(avg(pm2_5)::numeric, 2)::float,
                       round(max(pm2_5)::numeric, 2)::float,
                       sum(is_anomaly::int)::int
                FROM measurements
                GROUP BY sensor_id ORDER BY sensor_id
                """
            )
            sensors = cur.fetchall()

            cur.execute(
                """
                SELECT minute::text, round(avg(pm2_5_moyen)::numeric, 2)::float, sum(nb_anomalies)::int
                FROM metrics_minute
                GROUP BY minute ORDER BY minute DESC LIMIT 30
                """
            )
            timeline = list(reversed(cur.fetchall()))

            # Dérive simple : moyenne des 100 dernières mesures vs moyenne globale
            cur.execute(
                "SELECT coalesce(avg(pm2_5), 0)::float FROM (SELECT pm2_5 FROM measurements ORDER BY ts DESC LIMIT 100) t"
            )
            recent_avg = cur.fetchone()[0]
            drift = round(recent_avg - summary[2], 2)

            cur.execute(
                "SELECT day::text, count(*)::int, sum(nb_mesures)::int, sum(nb_anomalies)::int "
                "FROM metrics_daily GROUP BY day ORDER BY day DESC LIMIT 10"
            )
            daily = cur.fetchall()

            cur.execute(
                "SELECT asset_name, asset_type, description, owner, schema_info "
                "FROM catalog_assets ORDER BY asset_type, asset_name"
            )
            assets = cur.fetchall()

            cur.execute(
                "SELECT source_asset, target_asset, transformation "
                "FROM catalog_lineage ORDER BY source_asset, target_asset"
            )
            lineage = cur.fetchall()

            cur.execute(
                "SELECT asset_name, row_count, completeness_pct, freshness_seconds, checked_at::text "
                "FROM catalog_quality ORDER BY asset_name"
            )
            quality = cur.fetchall()
    except Exception as err:
        return {"error": str(err)}
    finally:
        conn.close()

    return {
        "summary": {
            "total": summary[0],
            "anomalies": summary[1],
            "anomaly_rate": round(100.0 * summary[1] / summary[0], 2) if summary[0] else 0.0,
            "avg_pm25": summary[2],
            "max_pm25": summary[3],
            "freshness_sec": round(summary[4], 1) if summary[4] is not None else None,
            "recent_avg_pm25": round(recent_avg, 2),
            "drift_pm25": drift,
        },
        "sensors": sensors,
        "timeline": timeline,
        "daily": daily,
        "assets": assets,
        "lineage": lineage,
        "quality": quality,
    }


def _fetch_mlflow():
    aliases = {}
    runs = []
    try:
        for alias in ("champion", "staging"):
            r = requests.get(
                f"{MLFLOW_URI}/api/2.0/mlflow/registered-models/alias",
                params={"name": MODEL_NAME, "alias": alias},
                timeout=3,
            )
            if r.status_code == 200:
                aliases[alias] = r.json()["model_version"]

        exp_r = requests.get(
            f"{MLFLOW_URI}/api/2.0/mlflow/experiments/get-by-name",
            params={"experiment_name": "air_quality"},
            timeout=3,
        )
        if exp_r.status_code == 200:
            exp_id = exp_r.json()["experiment"]["experiment_id"]
            runs_r = requests.post(
                f"{MLFLOW_URI}/api/2.0/mlflow/runs/search",
                json={"experiment_ids": [exp_id], "max_results": 10, "order_by": ["start_time DESC"]},
                timeout=3,
            )
            if runs_r.status_code == 200:
                for run in runs_r.json().get("runs", []):
                    metrics = {m["key"]: m["value"] for m in run["data"].get("metrics", [])}
                    runs.append({
                        "run_name": run["info"].get("run_name", run["info"]["run_id"][:8]),
                        "status": run["info"]["status"],
                        "f1": round(metrics.get("f1", 0.0), 3),
                        "precision": round(metrics.get("precision", 0.0), 3),
                        "recall": round(metrics.get("recall", 0.0), 3),
                        "roc_auc": round(metrics["roc_auc"], 3) if "roc_auc" in metrics else "-",
                    })
    except Exception as err:
        return {"error": str(err), "aliases": aliases, "runs": runs}
    return {"aliases": aliases, "runs": runs}


def _svg_line_chart(timeline):
    if not timeline:
        return "<p>Aucune donnée temporelle.</p>"
    w, h, pad = 760, 180, 28
    vals = [p[1] for p in timeline]
    vmax = max(max(vals), 50.0)
    n = len(timeline)
    pts = []
    for i, (_, v, _) in enumerate(timeline):
        x = pad + (i / max(n - 1, 1)) * (w - 2 * pad)
        y = h - pad - (v / vmax) * (h - 2 * pad)
        pts.append(f"{x:.1f},{y:.1f}")
    polyline = " ".join(pts)
    return (
        f'<svg viewBox="0 0 {w} {h}" class="chart">'
        f'<line x1="{pad}" y1="{h-pad}" x2="{w-pad}" y2="{h-pad}" stroke="#cbd5e1"/>'
        f'<line x1="{pad}" y1="{pad}" x2="{pad}" y2="{h-pad}" stroke="#cbd5e1"/>'
        f'<polyline fill="none" stroke="#0284c7" stroke-width="2.5" points="{polyline}"/>'
        f'<text x="{pad+4}" y="{pad+10}" font-size="11" fill="#475569">Max {vmax:.1f} µg/m³</text>'
        f'<text x="{pad+4}" y="{h-pad-6}" font-size="11" fill="#475569">0</text>'
        f'</svg>'
    )


def _esc(val):
    return html.escape(str(val))


@app.get("/api/overview")
def api_overview():
    return {"database": _fetch_db(), "mlflow": _fetch_mlflow()}


@app.get("/", response_class=HTMLResponse)
def index():
    db = _fetch_db()
    ml = _fetch_mlflow()

    if "error" in db:
        return HTMLResponse(f"<h1>Erreur base de données</h1><pre>{_esc(db['error'])}</pre>", status_code=500)

    s = db["summary"]
    fresh_label = f"{s['freshness_sec']} s" if s["freshness_sec"] is not None else "n/a"

    champ = ml["aliases"].get("champion")
    stag = ml["aliases"].get("staging")
    champ_txt = f"v{champ['version']}" if champ else "aucun"
    stag_txt = f"v{stag['version']}" if stag else "aucun"

    sensor_rows = "".join(
        f"<tr><td>{_esc(r[0])}</td><td>{r[1]}</td><td>{r[2]}</td><td>{r[3]}</td><td>{r[4]}</td></tr>"
        for r in db["sensors"]
    )
    run_rows = "".join(
        f"<tr><td>{_esc(r['run_name'])}</td><td>{_esc(r['status'])}</td>"
        f"<td>{r['f1']}</td><td>{r['precision']}</td><td>{r['recall']}</td><td>{r['roc_auc']}</td></tr>"
        for r in ml["runs"]
    ) or "<tr><td colspan='6'>Aucun run MLflow trouvé.</td></tr>"
    daily_rows = "".join(
        f"<tr><td>{_esc(r[0])}</td><td>{r[1]}</td><td>{r[2]}</td><td>{r[3]}</td></tr>"
        for r in db["daily"]
    ) or "<tr><td colspan='4'>Aucun batch quotidien exécuté.</td></tr>"
    asset_rows = "".join(
        f"<tr><td><b>{_esc(a[0])}</b></td><td><span class='badge'>{_esc(a[1])}</span></td>"
        f"<td>{_esc(a[2])}</td><td>{_esc(a[3])}</td><td><code>{_esc(a[4])}</code></td></tr>"
        for a in db["assets"]
    )
    lineage_rows = "".join(
        f"<tr><td>{_esc(l[0])}</td><td>&rarr;</td><td>{_esc(l[1])}</td><td>{_esc(l[2])}</td></tr>"
        for l in db["lineage"]
    )
    quality_rows = "".join(
        f"<tr><td>{_esc(q[0])}</td><td>{q[1]}</td><td>{q[2]}%</td>"
        f"<td>{q[3] if q[3] is not None else 'n/a'} s</td><td>{_esc(q[4][:19])}</td></tr>"
        for q in db["quality"]
    )

    page = f"""<!doctype html>
<html lang="fr">
<head>
  <meta charset="utf-8">
  <title>Air Detection - Dashboard &amp; Catalogue</title>
  <style>
    body {{ font-family: system-ui, sans-serif; margin: 0; background: #f8fafc; color: #0f172a; }}
    header {{ background: #0f172a; color: #fff; padding: 16px 28px; display: flex; justify-content: space-between; align-items: center; }}
    header a {{ color: #7dd3fc; margin-left: 16px; text-decoration: none; font-size: 14px; }}
    main {{ max-width: 1120px; margin: 24px auto; padding: 0 20px 48px; }}
    .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-bottom: 24px; }}
    .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 14px; }}
    .card .label {{ font-size: 12px; color: #64748b; text-transform: uppercase; }}
    .card .val {{ font-size: 24px; font-weight: 700; margin-top: 4px; }}
    section {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 18px; margin-bottom: 20px; }}
    h2 {{ margin: 0 0 12px; font-size: 18px; border-bottom: 1px solid #f1f5f9; padding-bottom: 8px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid #e2e8f0; }}
    th {{ background: #f1f5f9; font-weight: 600; }}
    .badge {{ background: #e0f2fe; color: #0369a1; padding: 2px 8px; border-radius: 99px; font-size: 11px; }}
    .chart {{ width: 100%; height: auto; background: #f8fafc; border-radius: 6px; }}
    code {{ font-size: 12px; color: #334155; }}
  </style>
</head>
<body>
  <header>
    <div><strong>Plateforme Qualité de l'Air</strong> &mdash; DataOps / MLOps</div>
    <nav>
      <a href="http://localhost:8080" target="_blank">Airflow</a>
      <a href="http://localhost:5000" target="_blank">MLflow</a>
      <a href="http://localhost:8000/docs" target="_blank">API FastAPI</a>
    </nav>
  </header>
  <main>
    <div class="cards">
      <div class="card"><div class="label">Mesures totales</div><div class="val">{s['total']}</div></div>
      <div class="card"><div class="label">Anomalies</div><div class="val">{s['anomalies']} ({s['anomaly_rate']}%)</div></div>
      <div class="card"><div class="label">PM2.5 moyen / max</div><div class="val">{s['avg_pm25']} / {s['max_pm25']}</div></div>
      <div class="card"><div class="label">Dérive (100 dern.)</div><div class="val">{s['drift_pm25']:+}</div></div>
      <div class="card"><div class="label">Modèle @champion / @staging</div><div class="val">{champ_txt} / {stag_txt}</div></div>
      <div class="card"><div class="label">Fraîcheur mesures</div><div class="val">{fresh_label}</div></div>
    </div>

    <section>
      <h2>1. Surveillance qualité de l'air (PM2.5 par minute)</h2>
      {_svg_line_chart(db['timeline'])}
      <table>
        <thead><tr><th>Capteur</th><th>Mesures</th><th>PM2.5 moyen</th><th>PM2.5 max</th><th>Anomalies</th></tr></thead>
        <tbody>{sensor_rows}</tbody>
      </table>
    </section>

    <section>
      <h2>2. Performance des modèles (MLflow)</h2>
      <table>
        <thead><tr><th>Run</th><th>Statut</th><th>F1</th><th>Précision</th><th>Rappel</th><th>ROC-AUC</th></tr></thead>
        <tbody>{run_rows}</tbody>
      </table>
    </section>

    <section>
      <h2>3. Métriques DataOps (batch quotidien)</h2>
      <table>
        <thead><tr><th>Jour</th><th>Capteurs</th><th>Mesures</th><th>Anomalies</th></tr></thead>
        <tbody>{daily_rows}</tbody>
      </table>
    </section>

    <section>
      <h2>4. Data Catalog &mdash; Assets</h2>
      <table>
        <thead><tr><th>Asset</th><th>Type</th><th>Description</th><th>Owner</th><th>Schéma</th></tr></thead>
        <tbody>{asset_rows}</tbody>
      </table>
    </section>

    <section>
      <h2>5. Data Catalog &mdash; Lignée des données</h2>
      <table>
        <thead><tr><th>Source</th><th></th><th>Cible</th><th>Transformation</th></tr></thead>
        <tbody>{lineage_rows}</tbody>
      </table>
    </section>

    <section>
      <h2>6. Data Catalog &mdash; Qualité &amp; fraîcheur</h2>
      <table>
        <thead><tr><th>Table / Vue</th><th>Lignes</th><th>Complétude</th><th>Fraîcheur</th><th>Vérifié le</th></tr></thead>
        <tbody>{quality_rows}</tbody>
      </table>
    </section>
  </main>
</body>
</html>"""
    return HTMLResponse(page)
