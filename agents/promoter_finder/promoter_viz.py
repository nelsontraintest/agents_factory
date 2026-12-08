"""Render one interactive vis-network page for any Promoter Finder graph view."""

import html
import json
from typing import Any

PALETTE = [
    "#ffc61a", "#7dd3fc", "#f97316", "#a3e635", "#e879f9",
    "#f43f5e", "#2dd4bf", "#c4b5fd", "#facc15", "#60a5fa",
]
MISSING_COLOR = "#6b7280"
LAYER_COLORS = {"friend_zone": "#ffc61a", "credit_card": "#f97316"}


def render_graph_html(
    nodes: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    color_by: str,
    title: str,
    subtitle: str = "",
    table: dict[str, Any] | None = None,
    focus_id: str = "",
) -> str:
    """Return a standalone page; nodes are coloured by the `color_by` field."""
    colors = _legend_colors(nodes, color_by)
    vis_nodes = [_vis_node(node, color_by, colors, focus_id) for node in nodes]
    vis_edges = [_vis_edge(index, edge) for index, edge in enumerate(edges)]
    legend = "".join(
        f'<div class="row"><span class="swatch" style="background:{color}"></span>'
        f"{html.escape(value)}</div>"
        for value, color in colors.items()
    )
    return PAGE_TEMPLATE.format(
        title=html.escape(title),
        subtitle=html.escape(subtitle),
        color_by=html.escape(color_by),
        node_count=len(nodes),
        edge_count=len(edges),
        legend=legend,
        table=_table_html(table),
        focus_json=_script_json(focus_id),
        nodes_json=_script_json(vis_nodes),
        edges_json=_script_json(vis_edges),
    )


def _legend_colors(nodes: list[dict[str, Any]], color_by: str) -> dict[str, str]:
    """Give each distinct value of the colour field a palette colour, n/a in grey."""
    values = sorted({_group(node, color_by) for node in nodes} - {"n/a"})
    colors = {value: PALETTE[index % len(PALETTE)] for index, value in enumerate(values)}
    if any(_group(node, color_by) == "n/a" for node in nodes):
        colors["n/a"] = MISSING_COLOR
    return colors


def _group(node: dict[str, Any], color_by: str) -> str:
    """Return the node's colour group as text, or n/a when it has none."""
    value = node.get(color_by)
    return "n/a" if value is None or value == "" else str(value)


def _vis_node(
    node: dict[str, Any],
    color_by: str,
    colors: dict[str, str],
    focus_id: str,
) -> dict[str, Any]:
    """Convert one view node into a vis-network node; clicks show all its fields."""
    node_type = node.get("node_type", "")
    size = 26 if node.get("is_promoter") else (12 if node_type == "Merchant" else 16)
    if node["id"] == focus_id:
        size += 12
    return {
        "id": node["id"],
        "label": str(node.get("label") or node["id"]),
        "title": f"{node_type} {node['id']} · {color_by}: {_group(node, color_by)}",
        "color": colors[_group(node, color_by)],
        "size": size,
        "shape": "square" if node_type == "Merchant" else "dot",
        "details": node,
    }


def _vis_edge(index: int, edge: dict[str, Any]) -> dict[str, Any]:
    """Convert one view edge into a vis-network edge sized by its weight."""
    weight = float(edge.get("weight") or 1.0)
    return {
        "id": index,
        "from": edge["source"],
        "to": edge["target"],
        "value": weight,
        "title": f"{edge.get('edge_type', 'link')} · weight {weight:g}",
        "color": LAYER_COLORS.get(edge.get("layer", ""), "#94a3b8"),
        "arrows": "to" if edge.get("edge_type") in ("PAYME_TRANSFER", "SPENT_AT") else "",
    }


def _table_html(table: dict[str, Any] | None) -> str:
    """Render the sidebar table, escaping every cell."""
    if not table or not table.get("rows"):
        return ""
    head = "".join(f"<th>{html.escape(str(column))}</th>" for column in table["columns"])
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(cell))}</td>" for cell in row) + "</tr>"
        for row in table["rows"]
    )
    return f'<div class="card"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def _script_json(value: Any) -> str:
    """Encode data for an inline <script> so text like </script> cannot end it."""
    return json.dumps(value, default=str).replace("</", "<\\/")


PAGE_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{title}</title>
  <script src="https://unpkg.com/vis-network/standalone/umd/vis-network.min.js"></script>
  <style>
    :root {{ --bg: #140f0a; --yellow: #ffc61a; --paper: #f3e6c4; }}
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
    .layout {{ display: grid; grid-template-columns: 360px 1fr; min-height: 0; }}
    aside {{ background: rgba(0,0,0,0.35); border-right: 1px solid rgba(255,198,26,0.25); padding: 14px; overflow: auto; }}
    #network {{ min-height: 0; height: 100%; background: #0d0b09; }}
    .row {{ margin: 6px 0; font-size: 13px; }}
    .card {{ background: rgba(255,198,26,0.08); border: 1px solid rgba(255,198,26,0.25); padding: 10px; margin: 10px 0; overflow-x: auto; }}
    .swatch {{ display: inline-block; width: 10px; height: 10px; margin-right: 6px; }}
    table {{ border-collapse: collapse; font-size: 11px; white-space: nowrap; }}
    th {{ color: var(--yellow); text-align: left; padding: 3px 6px; }}
    td {{ padding: 3px 6px; border-top: 1px solid rgba(255,255,255,0.08); }}
    #details {{ white-space: pre-wrap; font-size: 12px; min-height: 90px; }}
  </style>
</head>
<body>
  <header>
    <div>
      <h1>{title}</h1>
      <div class="meta">{subtitle}</div>
    </div>
    <div class="meta">Nodes {node_count} · Edges {edge_count}</div>
  </header>
  <div class="layout">
    <aside>
      <div class="row"><strong>Colour: {color_by}</strong></div>
      <div class="card">{legend}</div>
      {table}
      <div class="row"><strong>Selection</strong></div>
      <div id="details" class="card">Click any node…</div>
    </aside>
    <div id="network"></div>
  </div>
  <script>
    const focusId = {focus_json};
    const nodes = new vis.DataSet({nodes_json});
    const edges = new vis.DataSet({edges_json});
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
      box.textContent = JSON.stringify(nodes.get(params.nodes[0]).details, null, 2);
    }});
  </script>
</body>
</html>
"""
