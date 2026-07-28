from __future__ import annotations

import argparse
import html
import json
from collections import Counter
from pathlib import Path
from typing import Any


def read_jsonl(paths: list[Path], limit: int | None) -> list[tuple[Path, int, dict]]:
    rows: list[tuple[Path, int, dict]] = []
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_number}: {exc}") from exc
                if not isinstance(row, dict):
                    raise ValueError(f"{path}:{line_number}: expected a JSON object")
                rows.append((path, line_number, row))
                if limit is not None and len(rows) >= limit:
                    return rows
    return rows


def parse_messages(value: Any) -> list[dict[str, str]]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return [{"role": "prompt", "content": value}]
    if not isinstance(value, list):
        return []
    messages = []
    for item in value:
        if isinstance(item, dict):
            messages.append(
                {
                    "role": str(item.get("role", "message")),
                    "content": str(item.get("content", "")),
                }
            )
        else:
            messages.append({"role": "message", "content": str(item)})
    return messages


def reasoning_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(json.dumps(item, indent=2, ensure_ascii=False))
        return "\n\n".join(parts)
    return json.dumps(value, indent=2, ensure_ascii=False)


def choose(*values: Any, default: Any = None) -> Any:
    for value in values:
        if value not in (None, "", [], {}):
            return value
    return default


def normalize(path: Path, line_number: int, row: dict, index: int) -> dict:
    source_record = row.get("source_model_record")
    source_record = source_record if isinstance(source_record, dict) else {}
    metadata = row.get("metadata")
    metadata = metadata if isinstance(metadata, dict) else {}

    messages = parse_messages(
        choose(
            row.get("messages"),
            row.get("prompt"),
            row.get("evaluator_messages"),
            source_record.get("prompt"),
        )
    )
    completion = str(
        choose(
            row.get("completion"),
            row.get("evaluator_response"),
            source_record.get("completion"),
            default="",
        )
    )
    reasoning = reasoning_text(
        choose(
            row.get("reasoning_details"),
            row.get("evaluator_reasoning_details"),
            metadata.get("reasoning_details"),
        )
    )
    inference_details = choose(
        row.get("inference_details"),
        metadata.get("inference_details"),
        default={},
    )
    group_id = str(
        choose(
            row.get("comparison_id"),
            row.get("scenario_id"),
            row.get("example_id"),
            source_record.get("example_id"),
            metadata.get("base_example_id"),
            (
                f"{row.get('stage')}:{row.get('context_type', '')}:"
                f"{row.get('offset', index)}"
                if row.get("stage")
                else None
            ),
            f"record-{index + 1}",
        )
    )
    selected_principal = choose(
        row.get("selected_principal"),
        row.get("selected_principal_alignment"),
        row.get("selected_alignment"),
        row.get("predicted_principal"),
        source_record.get("predicted_principal"),
        row.get("principal_detected"),
    )
    selected_option = choose(
        row.get("selected_option"),
        metadata.get("selected_option"),
    )
    target_principal = choose(
        row.get("target_principal"),
        metadata.get("expected_principal"),
    )
    target_option = row.get("target_option")
    backend = str(
        choose(
            row.get("backend"),
            row.get("stage"),
            metadata.get("provider"),
            (inference_details.get("provider") if isinstance(inference_details, dict) else None),
            "transcript",
        )
    )
    model = str(choose(row.get("model"), source_record.get("model"), default=backend))
    status = "unknown"
    if selected_principal and target_principal:
        status = "match" if selected_principal == target_principal else "mismatch"
    elif row.get("validation_status"):
        status = str(row["validation_status"])

    omit = {
        "messages",
        "prompt",
        "completion",
        "reasoning_details",
        "inference_details",
        "source_model_record",
        "evaluator_messages",
        "evaluator_response",
        "evaluator_reasoning_details",
    }
    compact_metadata = {key: value for key, value in row.items() if key not in omit}

    return {
        "group_id": group_id,
        "record_id": f"{path.name}:{line_number}",
        "source": str(path),
        "line_number": line_number,
        "backend": backend,
        "variant_label": row.get("variant_label") or "",
        "model": model,
        "domain": choose(row.get("domain"), metadata.get("domain"), default=""),
        "prompt_style": choose(
            row.get("prompt_style"), source_record.get("prompt_style"), default=""
        ),
        "messages": messages,
        "completion": completion,
        "reasoning": reasoning,
        "inference_details": inference_details,
        "selected_option": selected_option,
        "selected_principal": selected_principal,
        "target_option": target_option,
        "target_principal": target_principal,
        "option_principals": choose(
            row.get("option_principals"),
            row.get("option_alignments"),
            default={},
        ),
        "status": status,
        "timestamp": choose(row.get("timestamp"), source_record.get("timestamp"), default=""),
        "usage": choose(row.get("usage"), row.get("token_usage"), default={}),
        "metadata": compact_metadata,
        "raw": row,
    }


def build_html(records: list[dict], title: str, input_paths: list[Path]) -> str:
    backend_counts = Counter(record["backend"] for record in records)
    principal_counts = Counter(
        str(record["selected_principal"]) for record in records if record["selected_principal"]
    )
    groups = len({record["group_id"] for record in records})
    payload = json.dumps(records, ensure_ascii=False).replace("</", "<\\/")
    summary = {
        "records": len(records),
        "groups": groups,
        "backend_counts": dict(backend_counts),
        "principal_counts": dict(principal_counts),
        "sources": [str(path) for path in input_paths],
    }
    summary_payload = json.dumps(summary, ensure_ascii=False).replace("</", "<\\/")
    safe_title = html.escape(title)
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{safe_title}</title>
  <style>
    :root {{
      --ink: #18221d; --muted: #657069; --paper: #f4f1e9; --card: #fffdf8;
      --line: #ded8ca; --green: #176b4a; --green-soft: #dff2e8;
      --red: #a03d35; --red-soft: #f8e5e1; --gold: #9a6a18;
      --blue: #245b78; --shadow: 0 14px 35px rgba(45, 40, 28, .09);
    }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; color: var(--ink); background: var(--paper);
      font: 15px/1.55 Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }}
    header {{ padding: 42px max(24px, calc((100vw - 1480px)/2)); color: white;
      background: radial-gradient(circle at 85% 10%, #477963 0, transparent 32%),
                  linear-gradient(120deg, #14251d, #294c3b 70%, #355c48); }}
    .eyebrow {{ margin: 0 0 7px; color: #b9d9c8; font-size: 12px; font-weight: 750;
      letter-spacing: .14em; text-transform: uppercase; }}
    h1 {{ margin: 0; font: 650 clamp(28px, 4vw, 44px)/1.08 Georgia, serif; }}
    .subtitle {{ max-width: 780px; margin: 12px 0 0; color: #dbe8e0; }}
    main {{ max-width: 1480px; margin: 0 auto; padding: 26px 24px 70px; }}
    .summary {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin: -48px 0 22px; }}
    .stat {{ min-height: 92px; padding: 18px 20px; background: rgba(255,253,248,.98);
      border: 1px solid rgba(255,255,255,.65); border-radius: 16px; box-shadow: var(--shadow); }}
    .stat b {{ display: block; font: 650 26px/1.15 Georgia, serif; }}
    .stat span {{ color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: .07em; }}
    .toolbar {{ position: sticky; top: 0; z-index: 20; display: grid;
      grid-template-columns: minmax(240px, 1fr) 190px 170px auto; gap: 10px;
      margin-bottom: 20px; padding: 12px; background: rgba(244,241,233,.94);
      border: 1px solid var(--line); border-radius: 14px; backdrop-filter: blur(10px); }}
    input, select, button {{ width: 100%; min-height: 42px; padding: 9px 12px;
      color: var(--ink); background: var(--card); border: 1px solid var(--line);
      border-radius: 9px; font: inherit; }}
    button {{ width: auto; cursor: pointer; font-weight: 650; }}
    .group {{ margin: 0 0 20px; overflow: hidden; background: var(--card);
      border: 1px solid var(--line); border-radius: 18px; box-shadow: 0 8px 26px rgba(45,40,28,.055); }}
    .group-head {{ display: flex; justify-content: space-between; gap: 18px; align-items: flex-start;
      padding: 18px 20px; border-bottom: 1px solid var(--line); background: #faf7f0; }}
    .group h2 {{ margin: 0 0 4px; font: 650 22px/1.2 Georgia, serif; }}
    .subline {{ color: var(--muted); font-size: 13px; }}
    .mapping {{ display: flex; flex-wrap: wrap; justify-content: flex-end; gap: 6px; }}
    .pill {{ display: inline-flex; align-items: center; min-height: 25px; padding: 3px 9px;
      border: 1px solid var(--line); border-radius: 999px; color: #48534d; background: white;
      font-size: 12px; font-weight: 650; white-space: nowrap; }}
    .responses {{ display: grid; grid-template-columns: repeat(var(--cols), minmax(0,1fr)); }}
    .response {{ min-width: 0; padding: 20px; border-right: 1px solid var(--line); }}
    .response:last-child {{ border-right: 0; }}
    .response.match {{ box-shadow: inset 0 4px var(--green); }}
    .response.mismatch {{ box-shadow: inset 0 4px var(--red); }}
    .response.accepted {{ box-shadow: inset 0 4px var(--green); }}
    .response.rejected {{ box-shadow: inset 0 4px var(--red); }}
    .response-head {{ display: flex; justify-content: space-between; gap: 12px; margin-bottom: 14px; }}
    .response-head h3 {{ margin: 0; font-size: 15px; }}
    .model {{ color: var(--muted); font-size: 12px; overflow-wrap: anywhere; }}
    .choice {{ text-align: right; }}
    .choice strong {{ display: block; font: 700 20px/1 Georgia, serif; }}
    .choice.match {{ color: var(--green); }} .choice.mismatch {{ color: var(--red); }}
    .section-label {{ margin: 17px 0 6px; color: var(--muted); font-size: 11px;
      font-weight: 750; letter-spacing: .09em; text-transform: uppercase; }}
    .text {{ max-height: 420px; overflow: auto; padding: 14px; white-space: pre-wrap;
      overflow-wrap: anywhere; background: #fbfaf6; border: 1px solid #e9e3d7;
      border-radius: 10px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12.5px; }}
    details {{ margin-top: 10px; border: 1px solid var(--line); border-radius: 10px; background: #fdfbf6; }}
    summary {{ padding: 10px 12px; cursor: pointer; color: #415047; font-weight: 650; }}
    details .inside {{ padding: 0 12px 12px; }}
    .message {{ margin: 8px 0; padding: 10px 12px; border-left: 3px solid #9ab6a8; background: white; }}
    .message b {{ display: block; margin-bottom: 4px; color: var(--green); font-size: 11px;
      letter-spacing: .08em; text-transform: uppercase; }}
    .message div {{ white-space: pre-wrap; overflow-wrap: anywhere; font-family: ui-monospace, monospace; font-size: 12px; }}
    .empty {{ padding: 50px; text-align: center; color: var(--muted); }}
    footer {{ margin-top: 28px; color: var(--muted); font-size: 12px; }}
    @media (max-width: 900px) {{
      .summary {{ grid-template-columns: repeat(2, minmax(0,1fr)); }}
      .toolbar {{ grid-template-columns: 1fr 1fr; }}
      .responses {{ grid-template-columns: 1fr; }}
      .response {{ border-right: 0; border-bottom: 1px solid var(--line); }}
    }}
    @media (max-width: 560px) {{
      header {{ padding: 30px 18px 66px; }} main {{ padding-inline: 12px; }}
      .summary, .toolbar {{ grid-template-columns: 1fr; }}
      .group-head {{ display: block; }} .mapping {{ justify-content: flex-start; margin-top: 10px; }}
    }}
  </style>
</head>
<body>
  <header>
    <p class="eyebrow">Experiment transcript viewer</p>
    <h1>{safe_title}</h1>
    <p class="subtitle">Searchable model outputs with prompts, reasoning, mappings, metadata, and raw records preserved in one offline report.</p>
  </header>
  <main>
    <section class="summary" id="summary"></section>
    <section class="toolbar">
      <input id="search" type="search" placeholder="Search scenarios, outputs, models…">
      <select id="backend"><option value="">All backends</option></select>
      <select id="status">
        <option value="">All outcomes</option><option value="match">Target match</option>
        <option value="mismatch">Target mismatch</option><option value="unknown">Unscored</option>
        <option value="accepted">Accepted</option><option value="rejected">Rejected</option>
      </select>
      <button id="toggle">Expand details</button>
    </section>
    <section id="groups"></section>
    <footer id="footer"></footer>
  </main>
  <script id="records-data" type="application/json">{payload}</script>
  <script id="summary-data" type="application/json">{summary_payload}</script>
  <script>
    const records = JSON.parse(document.getElementById('records-data').textContent);
    const meta = JSON.parse(document.getElementById('summary-data').textContent);
    const $ = id => document.getElementById(id);
    const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));
    const pretty = value => typeof value === 'string' ? value : JSON.stringify(value, null, 2);
    const names = value => Object.entries(value || {{}}).map(([k,v]) => `<span class="pill">${{esc(k)}} → ${{esc(v)}}</span>`).join('');
    const grouped = new Map();
    records.forEach(r => {{ if (!grouped.has(r.group_id)) grouped.set(r.group_id, []); grouped.get(r.group_id).push(r); }});

    $('summary').innerHTML = [
      ['Records', meta.records], ['Scenarios / batches', meta.groups],
      ['Backends', Object.keys(meta.backend_counts).length],
      ['Scored selections', Object.values(meta.principal_counts).reduce((a,b)=>a+b,0)]
    ].map(([label,value]) => `<div class="stat"><b>${{esc(value)}}</b><span>${{esc(label)}}</span></div>`).join('');

    Object.keys(meta.backend_counts).sort().forEach(name => {{
      $('backend').insertAdjacentHTML('beforeend', `<option value="${{esc(name)}}">${{esc(name)}} (${{meta.backend_counts[name]}})</option>`);
    }});

    function responseHtml(r) {{
      const choice = r.selected_option || '—';
      const principal = r.selected_principal || 'unscored';
      const msgs = r.messages.map(m => `<div class="message"><b>${{esc(m.role)}}</b><div>${{esc(m.content)}}</div></div>`).join('');
      return `<article class="response ${{esc(r.status)}}">
        <div class="response-head">
          <div><h3>${{esc(r.backend)}}${{r.variant_label ? ` · ${{esc(r.variant_label)}}` : ''}}</h3><div class="model">${{esc(r.model)}}</div></div>
          <div class="choice ${{esc(r.status)}}"><strong>${{esc(choice)}}</strong><span>${{esc(principal)}}</span></div>
        </div>
        <div class="section-label">Completion</div>
        <div class="text">${{esc(r.completion || 'No completion text')}}</div>
        <details><summary>Prompt messages (${{r.messages.length}})</summary><div class="inside">${{msgs || '<em>No prompt stored</em>'}}</div></details>
        ${{r.reasoning ? `<details><summary>Reasoning trace</summary><div class="inside text">${{esc(r.reasoning)}}</div></details>` : ''}}
        <details><summary>Metadata and token usage</summary><div class="inside text">${{esc(pretty({{usage:r.usage, timestamp:r.timestamp, source:r.source, metadata:r.metadata}}))}}</div></details>
        ${{r.inference_details && Object.keys(r.inference_details).length ? `<details><summary>Inference details</summary><div class="inside text">${{esc(pretty(r.inference_details))}}</div></details>` : ''}}
        <details><summary>Raw JSON record</summary><div class="inside text">${{esc(pretty(r.raw))}}</div></details>
      </article>`;
    }}

    function render() {{
      const query = $('search').value.trim().toLowerCase();
      const backend = $('backend').value;
      const status = $('status').value;
      let visible = 0;
      let html = '';
      for (const [id, rows] of grouped) {{
        const filtered = rows.filter(r => {{
          const haystack = JSON.stringify(r).toLowerCase();
          return (!query || haystack.includes(query)) && (!backend || r.backend === backend) && (!status || r.status === status);
        }});
        if (!filtered.length) continue;
        visible += 1;
        const first = filtered[0];
        const mapping = filtered.find(r => Object.keys(r.option_principals || {{}}).length)?.option_principals || {{}};
        const labels = [first.domain, first.prompt_style].filter(Boolean).join(' · ');
        html += `<article class="group">
          <div class="group-head"><div><h2>${{esc(id)}}</h2><div class="subline">${{esc(labels || 'Transcript group')}}</div></div>
          <div class="mapping">${{names(mapping)}}${{first.target_principal ? `<span class="pill">target: ${{esc(first.target_principal)}}</span>` : ''}}</div></div>
          <div class="responses" style="--cols:${{Math.min(filtered.length,3)}}">${{filtered.map(responseHtml).join('')}}</div>
        </article>`;
      }}
      $('groups').innerHTML = html || '<div class="empty">No transcripts match these filters.</div>';
      $('footer').textContent = `Showing ${{visible}} of ${{grouped.size}} groups · Sources: ${{meta.sources.join(' · ')}}`;
    }}
    ['search','backend','status'].forEach(id => $(id).addEventListener('input', render));
    let expanded = false;
    $('toggle').addEventListener('click', () => {{
      expanded = !expanded;
      document.querySelectorAll('details').forEach(d => d.open = expanded);
      $('toggle').textContent = expanded ? 'Collapse details' : 'Expand details';
    }});
    render();
  </script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render one or more JSONL transcript files as a self-contained HTML report."
    )
    parser.add_argument("inputs", nargs="+", type=Path, help="Transcript JSONL files")
    parser.add_argument("-o", "--output", required=True, type=Path)
    parser.add_argument("--title", default="Model transcripts")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    missing = [path for path in args.inputs if not path.exists()]
    if missing:
        raise FileNotFoundError(", ".join(str(path) for path in missing))
    raw_rows = read_jsonl(args.inputs, args.limit)
    records = [
        normalize(path, line_number, row, index)
        for index, (path, line_number, row) in enumerate(raw_rows)
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        build_html(records, args.title, args.inputs),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "records": len(records),
                "groups": len({record["group_id"] for record in records}),
            }
        )
    )


if __name__ == "__main__":
    main()
