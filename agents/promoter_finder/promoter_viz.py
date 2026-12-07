"""Render analyst-friendly Promoter graph HTML (ego-first, not full hairball)."""

import json
from pathlib import Path
from typing import Any


def write_promoter_graph_html(
    payload: dict[str, Any],
    html_path: Path,
    focus_customer_id: str = "",
    view: str = "ego",
) -> Path:
    """Write an interactive analysis page. Default view is ego-network, not full graph."""
    html_path.parent.mkdir(parents=True, exist_ok=True)
    focus = focus_customer_id.strip()
    analysis_view = view if view in {"ego", "full"} else "ego"
    title = (
        "Promoter Ego-Network Inspector"
        if analysis_view == "ego"
        else "Promoter Full Graph (advanced)"
    )
    nodes, edges = _vis_nodes_and_edges(payload, focus)
    leaderboard = list(payload.get("scores") or [])[:8]
    communities = list(payload.get("communities") or [])[:6]
    survey = payload.get("survey_overlap") or {}
    focus_row = None
    for row in payload.get("scores") or []:
        if row.get("customer_id") == focus:
            focus_row = row
            break
    if focus_row is None and payload.get("focus"):
        focus_row = payload["focus"]

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{title}</title>
  <script src="https://unpkg.com/vis-network/standalone/umd/vis-network.min.js"></script>
  <style>
    :root {{
      --bg: #140f0a; --yellow: #ffc61a; --red: #c8102e; --paper: #f3e6c4;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; height: 100vh; display: grid; grid-template-rows: auto 1fr;
      font-family: "IBM Plex Sans", "Helvetica Neue", sans-serif;
      background: radial-gradient(circle at top left, #3a2a14, var(--bg)); color: var(--paper);
    }}
    header {{
      padding: 14px 18px; border-bottom: 3px solid var(--yellow);
      background: linear-gradient(90deg, #111 0%, #2a1c0f 55%, #3b140f 100%);
      display: flex; justify-content: space-between; gap: 16px; align-items: center;
    }}
    h1 {{ margin: 0; font-size: 22px; letter-spacing: 0.04em; text-transform: uppercase; color: var(--yellow); }}
    .meta {{ font-size: 12px; opacity: 0.85; }}
    .pill {{ display:inline-block; padding:2px 8px; border:1px solid var(--yellow); color:var(--yellow); font-size:11px; letter-spacing:0.08em; text-transform:uppercase; }}
    .layout {{ display: grid; grid-template-columns: 340px 1fr; min-height: 0; }}
    aside {{ background: rgba(0,0,0,0.35); border-right: 1px solid rgba(255,198,26,0.25); padding: 14px; overflow: auto; }}
    #network {{ min-height: 0; height: 100%; background: #0d0b09; }}
    .row {{ margin: 8px 0; font-size: 13px; line-height: 1.4; }}
    .card {{ background: rgba(255,198,26,0.08); border: 1px solid rgba(255,198,26,0.25); padding: 10px; margin: 10px 0; }}
    .list-item {{ padding: 6px 0; border-bottom: 1px solid rgba(255,255,255,0.08); font-size: 12px; }}
    .legend span {{ display:inline-block; width:10px; height:10px; margin-right:6px; }}
    #details {{ white-space: pre-wrap; font-size: 12px; min-height: 90px; }}
    code {{ color: var(--yellow); }}
  </style>
</head>
<body>
  <header>
    <div>
      <div class="pill">{analysis_view.upper()} VIEW</div>
      <h1>{title}</h1>
      <div class="meta">Industry pattern: rank → explain → inspect local ego-network (not the full hairball)</div>
    </div>
    <div class="meta">Nodes {payload.get("stats", {}).get("node_count", len(nodes))} · Edges {payload.get("stats", {}).get("edge_count", len(edges))}</div>
  </header>
  <div class="layout">
    <aside>
      <div class="card">
        <div class="row"><strong>Focus customer</strong></div>
        <div id="focus-box" class="row">{_focus_summary(focus_row, focus)}</div>
      </div>
      <div class="card">
        <div class="row"><strong>Survey overlap (validation)</strong></div>
        <div class="row">Surveyed: {survey.get("surveyed_count", 0)}</div>
        <div class="row">Precision: {survey.get("precision", "-")} · Recall: {survey.get("recall", "-")} · F1: {survey.get("f1", "-")}</div>
        <div class="row meta">{survey.get("note", "")}</div>
      </div>
      <div class="card">
        <div class="row"><strong>Leaderboard</strong></div>
        {_leaderboard_html(leaderboard)}
      </div>
      <div class="card">
        <div class="row"><strong>Communities</strong></div>
        {_communities_html(communities)}
      </div>
      <div class="row"><strong>Legend</strong></div>
      <div class="row legend"><span style="background:#ffc61a"></span>Promoter</div>
      <div class="row legend"><span style="background:#7dd3fc"></span>Customer</div>
      <div class="row legend"><span style="background:#f97316"></span>Merchant (CC)</div>
      <div class="row legend"><span style="background:#e879f9"></span>Bridge customer</div>
      <div class="row"><strong>Selection</strong></div>
      <div id="details" class="card">Click any node…</div>
    </aside>
    <div id="network"></div>
  </div>
  <script>
    const focusId = {json.dumps(focus)};
    const nodes = new vis.DataSet({json.dumps(nodes)});
    const edges = new vis.DataSet({json.dumps(edges)});
    const network = new vis.Network(
      document.getElementById("network"),
      {{ nodes, edges }},
      {{
        physics: {{ barnesHut: {{ gravitationalConstant: -9000, springLength: 95, springConstant: 0.03 }} }},
        interaction: {{ hover: true }},
        edges: {{ smooth: {{ type: "continuous" }} }}
      }}
    );
    if (focusId) {{
      network.once("stabilizationIterationsDone", () => {{
        network.focus(focusId, {{ scale: 1.2, animation: true }});
        network.selectNodes([focusId]);
      }});
    }}
    network.on("click", (params) => {{
      const box = document.getElementById("details");
      if (!params.nodes.length) {{ box.textContent = "Click any node…"; return; }}
      box.textContent = JSON.stringify(nodes.get(params.nodes[0]), null, 2);
    }});
  </script>
</body>
</html>
"""
    html_path.write_text(html, encoding="utf-8")
    return html_path


def _focus_summary(focus_row: dict[str, Any] | None, focus_id: str) -> str:
    """Render a short HTML summary for the focused customer."""
    if not focus_row:
        return f"No focus selected ({focus_id or 'n/a'})."
    return (
        f"<div><code>{focus_row.get('customer_id')}</code> · {focus_row.get('name')}</div>"
        f"<div>Score {focus_row.get('promoter_score')} · "
        f"Centrality {focus_row.get('centrality_score')} · "
        f"Quality {focus_row.get('quality_score')}</div>"
        f"<div>Community {focus_row.get('community_id')} · "
        f"Bridge={focus_row.get('is_bridge')} · Survey={focus_row.get('survey_label')}</div>"
    )


def _leaderboard_html(rows: list[dict[str, Any]]) -> str:
    """Render top promoter rows for the sidebar."""
    if not rows:
        return '<div class="list-item">No scores yet.</div>'
    chunks = []
    for row in rows:
        chunks.append(
            '<div class="list-item">'
            f"<strong>{row.get('name')}</strong> ({row.get('customer_id')}) · "
            f"score {row.get('promoter_score')} · comm {row.get('community_id')}"
            "</div>"
        )
    return "".join(chunks)


def _communities_html(rows: list[dict[str, Any]]) -> str:
    """Render community summaries for the sidebar."""
    if not rows:
        return '<div class="list-item">No communities yet.</div>'
    chunks = []
    for row in rows:
        top = ", ".join(
            f"{item.get('customer_id')}" for item in (row.get("top_members") or [])[:2]
        )
        chunks.append(
            '<div class="list-item">'
            f"<strong>{row.get('community_id')}</strong> · size {row.get('size')} · "
            f"promoters {row.get('promoter_count')} · top {top}"
            "</div>"
        )
    return "".join(chunks)


def _vis_nodes_and_edges(
    payload: dict[str, Any],
    focus_customer_id: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Convert exported KG payload into vis-network node/edge lists."""
    nodes: list[dict[str, Any]] = []
    for node in payload.get("nodes", []):
        node_type = node.get("node_type", "Other")
        is_promoter = bool(node.get("is_promoter"))
        is_bridge = bool(node.get("is_bridge"))
        color = _node_color(node_type, is_promoter, is_bridge)
        size = 28 if is_promoter else 18
        if node_type != "Customer":
            size = 14
        if focus_customer_id and node["id"] == focus_customer_id:
            size += 12
        nodes.append(
            {
                "id": node["id"],
                "label": node.get("label") or node["id"],
                "title": f"{node_type}: {node.get('label', node['id'])}",
                "color": color,
                "size": size,
                "node_type": node_type,
                "promoter_score": node.get("promoter_score"),
                "is_promoter": is_promoter,
                "is_bridge": is_bridge,
                "community_id": node.get("community_id"),
                "survey_label": node.get("survey_label"),
                "segment": node.get("segment"),
            }
        )

    edges: list[dict[str, Any]] = []
    for index, edge in enumerate(payload.get("edges", [])):
        layer = edge.get("layer", "")
        edges.append(
            {
                "id": index,
                "from": edge["source"],
                "to": edge["target"],
                "label": edge.get("edge_type", ""),
                "title": f"{edge.get('edge_type')} ({layer})",
                "value": float(edge.get("weight") or 1.0),
                "color": _edge_color(layer),
                "arrows": "to",
            }
        )
    return nodes, edges


def _node_color(node_type: str, is_promoter: bool, is_bridge: bool) -> str:
    """Pick a stable color for each node type in the inspector."""
    if node_type == "Customer" and is_bridge:
        return "#e879f9"
    if node_type == "Customer":
        return "#ffc61a" if is_promoter else "#7dd3fc"
    if node_type == "Merchant":
        return "#f97316"
    return "#a3e635"


def _edge_color(layer: str) -> str:
    """Pick edge colors by knowledge-graph layer."""
    if layer == "friend_zone":
        return "#ffc61a"
    if layer == "credit_card":
        return "#f97316"
    return "#94a3b8"
