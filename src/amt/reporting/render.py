"""Render a RunSession as one self-contained HTML file (images and charts are embedded)."""
from __future__ import annotations

import html
import re

from .charts import render_chart
from .events import Badge, Event, Image, Section, Table

LEVEL_LABEL = {"info": ("ℹ", "Info"), "success": ("✓", "Success"), "warning": ("⚠", "Warning"), "error": ("✕", "Error")}


def _e(s) -> str:
    return html.escape(str(s), quote=True)


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-") or "section"


def _paragraphs(text: str) -> str:
    return "".join(f"<p>{_e(p).replace(chr(10), '<br>')}</p>" for p in re.split(r"\n\s*\n", text.strip()) if p.strip())


def _cell(v) -> str:
    if isinstance(v, Badge):
        return f'<span class="badge {_e(v.kind)}">{_e(v.text)}</span>'
    if isinstance(v, float):
        return _e(f"{v:.3f}".rstrip("0").rstrip(".") if abs(v) < 1000 else f"{v:,.0f}")
    return _e(v)


def _table(t: Table) -> str:
    head = "".join(f"<th>{_e(c)}</th>" for c in t.columns)
    body = "".join("<tr>" + "".join(f"<td>{_cell(c)}</td>" for c in row) + "</tr>" for row in t.rows)
    title = f"<h5>{_e(t.title)}</h5>" if t.title else ""
    note = f'<p class="table-note">{_e(t.note)}</p>' if t.note else ""
    return f'<div class="tablebox">{title}<div class="tablewrap"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>{note}</div>'


def _facts(facts: dict) -> str:
    if not facts:
        return ""
    return '<dl class="facts">' + "".join(f"<div><dt>{_e(k)}</dt><dd>{_cell(v) if not isinstance(v, (list, tuple, dict)) else _e(v)}</dd></div>" for k, v in facts.items()) + "</dl>"


def _images(images: list[Image]) -> str:
    if not images:
        return ""
    figs = "".join(
        f'<figure class="photo"><img loading="lazy" src="{i.uri}" alt="{_e(i.caption)}" data-zoom>'
        f'<figcaption><strong>{_e(i.caption)}</strong>{("<br>" + _e(i.note)) if i.note else ""}</figcaption></figure>'
        for i in images
    )
    return f'<div class="photos n{min(len(images), 3)}">{figs}</div>'


def _blocks(blocks: list[tuple[str, str]]) -> str:
    return "".join(
        f'<details class="block"><summary>{_e(label)} <span class="muted">({len(text):,} characters)</span></summary><pre>{_e(text)}</pre></details>'
        for label, text in blocks
    )


def _event(ev: Event) -> str:
    icon, label = LEVEL_LABEL[ev.level]
    if ev.kind == "phase":
        return (
            f'<section class="phase" id="e{ev.seq}" data-phase="{_e(ev.phase)}"><div class="phase-meta">#{ev.seq} · +{ev.t:.1f} s</div>'
            f"<h2>{_e(ev.title)}</h2>{_paragraphs(ev.text)}</section>"
        )
    dur = f'<span class="dur" title="how long this step took">{ev.duration:.2f} s</span>' if ev.duration is not None else ""
    return (
        f'<article class="ev lvl-{ev.level}" id="e{ev.seq}" data-level="{ev.level}" data-phase="{_e(ev.phase)}">'
        f'<div class="rail"><span class="seq">#{ev.seq}</span><span class="time" title="{_e(ev.ts)}">+{ev.t:.1f} s</span></div>'
        f'<div class="card"><header><span class="lvl {ev.level}"><span aria-hidden="true">{icon}</span> {label}</span><h3>{_e(ev.title)}</h3>{dur}</header>'
        f"{_paragraphs(ev.text)}{_facts(ev.facts)}{''.join(_table(t) for t in ev.tables)}{_images(ev.images)}{_blocks(ev.blocks)}</div></article>"
    )


def _timeline(events: list[Event]) -> str:
    out, last_group = [], ""
    for ev in events:
        if ev.kind == "event" and ev.group != last_group and ev.group:
            out.append(f'<div class="group" data-phase="{_e(ev.phase)}">{_e(ev.group)}</div>')
        if ev.kind == "phase":
            last_group = ""
        elif ev.group != last_group:
            last_group = ev.group
        out.append(_event(ev))
    return "".join(out)


def _section(sec: Section, n: int) -> str:
    charts = "".join(render_chart(c, f"chart-{n}-{i}") for i, c in enumerate(sec.charts))
    bullets = "<ul class='bullets'>" + "".join(f"<li>{_e(b)}</li>" for b in sec.bullets) + "</ul>" if sec.bullets else ""
    return (
        f'<section class="result" id="result-{n}"><h3>{_e(sec.title)}</h3>{_paragraphs(sec.text)}{bullets}{_facts(sec.facts)}'
        f"{charts}{''.join(_table(t) for t in sec.tables)}{_images(sec.images)}</section>"
    )


def _tiles(summary: dict) -> str:
    tiles = []
    for label, value in summary.items():
        value, note = value if isinstance(value, tuple) else (value, "")
        tiles.append(f'<div class="tile"><div class="tile-label">{_e(label)}</div><div class="tile-value">{_cell(value)}</div>{f"<div class=tile-note>{_e(note)}</div>" if note else ""}</div>')
    return '<div class="tiles">' + "".join(tiles) + "</div>"


def _nav(session) -> str:
    phases: list[tuple[str, int, str]] = []
    for ev in session.log.events:
        if ev.kind == "phase":
            phases.append((ev.title, ev.seq, ev.phase))
    counts: dict[str, dict[str, int]] = {}
    for ev in session.log.events:
        if ev.kind == "event":
            counts.setdefault(ev.phase, {}).setdefault(ev.level, 0)
            counts[ev.phase][ev.level] += 1
    items = []
    for title, seq, phase in phases:
        c = counts.get(phase, {})
        flags = (f'<span class="flag error" title="errors">✕ {c["error"]}</span>' if c.get("error") else "") + (
            f'<span class="flag warning" title="warnings">⚠ {c["warning"]}</span>' if c.get("warning") else ""
        )
        items.append(f'<li><a href="#e{seq}">{_e(title)}</a>{flags}</li>')
    return "<ol class='toc'>" + "".join(items) + "</ol>"


def render_report(session) -> str:
    log = session.log
    counts = {lv: log.count(lv) for lv in ("info", "success", "warning", "error")}
    status_kind = "error" if counts["error"] else ("warning" if counts["warning"] else "success")
    icon, _ = LEVEL_LABEL[status_kind]
    meta = "".join(f"<span><b>{_e(k)}</b> {_e(v)}</span>" for k, v in session.meta.items() if not isinstance(v, (dict, list)))
    filters = "".join(
        f'<label class="chip {lv}"><input type="checkbox" data-filter="{lv}" checked> <span aria-hidden="true">{LEVEL_LABEL[lv][0]}</span> {LEVEL_LABEL[lv][1]} <b>{counts[lv]}</b></label>'
        for lv in ("info", "success", "warning", "error")
    )
    results = "".join(_section(s, i) for i, s in enumerate(session.sections))
    results_nav = '<li><a href="#results">Final results</a></li>' if session.sections else ""
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_e(session.title)}</title><style>{CSS}</style></head>
<body>
<header class="top">
  <div class="top-inner">
    <div><h1>{_e(session.title)}</h1><p class="sub">{_e(session.subtitle)}</p><div class="meta">{meta}<span><b>Started</b> {_e(log.started_at.strftime("%Y-%m-%d %H:%M:%S"))}</span><span><b>Duration</b> {log.elapsed:.1f} s</span></div></div>
    <div class="top-side"><div class="status {status_kind}"><span aria-hidden="true">{icon}</span> {_e(session.status)}</div><button id="theme" type="button" title="Switch light / dark">◐ Theme</button></div>
  </div>
</header>
<div class="layout">
<nav class="side" aria-label="Contents">
  <h2>Contents</h2>
  <ol class="toc"><li><a href="#glance">At a glance</a></li><li><a href="#how">How to read this</a></li></ol>
  <h2>Timeline</h2>{_nav(session)}
  <ol class="toc">{results_nav}</ol>
  <h2>Show events</h2><div class="filters">{filters}</div>
  <div class="tools"><button type="button" id="open-all">Expand all</button><button type="button" id="close-all">Collapse all</button><button type="button" id="problems">Problems only</button></div>
</nav>
<main>
<section id="glance"><h2>At a glance</h2>{_tiles(session.summary)}</section>
<section id="how" class="how"><h2>How to read this</h2>
<p>Everything below is in the exact order it happened. Each card says <b>what</b> happened and <b>why</b>; numbers, tables and pictures are the evidence. Click any photo to enlarge it.</p>
<ul>
<li><span class="lvl info">ℹ Info</span> a normal step <span class="lvl success">✓ Success</span> a step that worked <span class="lvl warning">⚠ Warning</span> something to be aware of <span class="lvl error">✕ Error</span> something failed.</li>
<li>On the before/after photos, <b style="color:var(--ok-ink)">green</b> boxes mean YOLO found the object again where expected, <b style="color:var(--bad-ink)">red</b> boxes mean YOLO missed it after the change, <b style="color:var(--warn-ink)">orange</b> boxes mean YOLO found something that was not there before.</li>
<li>Rewards in the learning stages are <b>simulated</b>. They show that the learning works, not that real YOLO faults were found.</li>
</ul></section>
<section id="timeline"><h2>Timeline</h2><div class="timeline">{_timeline(log.events)}</div></section>
<section id="results"><h2>Final results</h2>{results or "<p>No result sections were recorded.</p>"}</section>
<footer>Generated by the amt run reporter. {len(log.events)} events, {counts["warning"]} warnings, {counts["error"]} errors.</footer>
</main></div>
<dialog id="lightbox"><img alt=""><p></p></dialog>
<script>{JS}</script>
</body></html>"""


CSS = """
:root{color-scheme:light;--page:#f9f9f7;--surface:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--muted:#898781;--grid:#e1e0d9;--axis:#c3c2b7;--border:rgba(11,11,11,.10);
--s1:#2a78d6;--s2:#eb6834;--s3:#1baf7a;--ok:#0ca30c;--ok-ink:#006300;--warn:#fab219;--warn-ink:#b35c00;--bad:#d03b3b;--bad-ink:#b02a2a;--info:#2a78d6;--wash:rgba(11,11,11,.04)}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])){color-scheme:dark;--page:#0d0d0d;--surface:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;--muted:#898781;--grid:#2c2c2a;--axis:#383835;--border:rgba(255,255,255,.10);
--s1:#3987e5;--s2:#d95926;--s3:#199e70;--ok:#0ca30c;--ok-ink:#4ccf4c;--warn-ink:#fab219;--bad:#d03b3b;--bad-ink:#ff7b7b;--info:#3987e5;--wash:rgba(255,255,255,.05)}}
:root[data-theme="dark"]{color-scheme:dark;--page:#0d0d0d;--surface:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;--muted:#898781;--grid:#2c2c2a;--axis:#383835;--border:rgba(255,255,255,.10);
--s1:#3987e5;--s2:#d95926;--s3:#199e70;--ok:#0ca30c;--ok-ink:#4ccf4c;--warn-ink:#fab219;--bad:#d03b3b;--bad-ink:#ff7b7b;--info:#3987e5;--wash:rgba(255,255,255,.05)}
*{box-sizing:border-box}html{scroll-behavior:smooth}
body{margin:0;background:var(--page);color:var(--ink);font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
h1,h2,h3,h4,h5{line-height:1.25;margin:0}p{margin:.4em 0}.muted{color:var(--muted);font-weight:400}
.top{background:var(--surface);border-bottom:1px solid var(--border)}
.top-inner{max-width:1320px;margin:0 auto;padding:20px 24px;display:flex;gap:24px;justify-content:space-between;align-items:flex-start;flex-wrap:wrap}
h1{font-size:26px}.sub{color:var(--ink2);margin:4px 0 10px}.meta{display:flex;flex-wrap:wrap;gap:6px 20px;color:var(--ink2);font-size:13px}.meta b{color:var(--ink);font-weight:600;margin-right:4px}
.top-side{display:flex;gap:10px;align-items:center}
.status{padding:6px 12px;border-radius:999px;font-weight:600;border:1px solid var(--border)}
.status.success{border-color:var(--ok)}.status.warning{border-color:var(--warn)}.status.error{border-color:var(--bad)}
button{font:inherit;color:var(--ink);background:var(--surface);border:1px solid var(--axis);border-radius:8px;padding:6px 12px;cursor:pointer}button:hover{background:var(--wash)}
.layout{max-width:1320px;margin:0 auto;padding:0 24px 60px;display:grid;grid-template-columns:240px minmax(0,1fr);gap:28px}
.side{position:sticky;top:0;align-self:start;max-height:100vh;overflow:auto;padding:20px 0}
.side h2{font-size:12px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);margin:18px 0 6px}
.toc{list-style:none;padding:0;margin:0}.toc li{display:flex;gap:6px;align-items:center;justify-content:space-between;padding:3px 0}
.toc a{color:var(--ink);text-decoration:none;font-size:14px}.toc a:hover{text-decoration:underline}
.flag{font-size:12px;border-radius:999px;padding:0 7px;border:1px solid var(--border);white-space:nowrap}.flag.error{border-color:var(--bad)}.flag.warning{border-color:var(--warn)}
.filters{display:grid;gap:6px}.chip{display:flex;align-items:center;gap:6px;font-size:14px;cursor:pointer}.chip b{margin-left:auto;color:var(--ink2);font-weight:600}
.tools{display:grid;gap:6px;margin-top:12px}
main{padding-top:8px;min-width:0}section{scroll-margin-top:12px}
main>section>h2{font-size:21px;margin:30px 0 12px;padding-bottom:8px;border-bottom:1px solid var(--border)}
.tiles{display:grid;grid-template-columns:repeat(auto-fill,minmax(190px,1fr));gap:12px}
.tile{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:14px 16px}
.tile-label{color:var(--ink2);font-size:13px}.tile-value{font-size:26px;font-weight:650;margin-top:2px}.tile-note{color:var(--muted);font-size:12px;margin-top:2px}
.how{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:4px 18px 12px;margin-top:22px}.how h2{border:0!important}.how li{margin:6px 0}
.lvl{display:inline-flex;gap:4px;align-items:center;font-size:12px;font-weight:600;padding:1px 9px;border-radius:999px;border:1px solid var(--border);white-space:nowrap}
.lvl.success{border-color:var(--ok)}.lvl.warning{border-color:var(--warn)}.lvl.error{border-color:var(--bad)}.lvl.info{border-color:var(--info)}
.timeline{display:grid;gap:12px}
.phase{margin:26px 0 4px;padding:14px 18px;border-left:5px solid var(--s1);background:var(--surface);border-radius:0 12px 12px 0;border-top:1px solid var(--border);border-right:1px solid var(--border);border-bottom:1px solid var(--border)}
.phase h2{font-size:19px}.phase-meta{color:var(--muted);font-size:12px;margin-bottom:2px}
.group{margin:14px 0 0;font-weight:650;color:var(--ink2);font-size:14px;text-transform:uppercase;letter-spacing:.05em;display:flex;align-items:center;gap:10px}.group:after{content:"";flex:1;height:1px;background:var(--grid)}
.ev{display:grid;grid-template-columns:78px minmax(0,1fr);gap:12px}
.rail{text-align:right;color:var(--muted);font-size:12px;padding-top:12px;display:grid;align-content:start;gap:2px}.seq{font-weight:650;color:var(--ink2)}
.card{background:var(--surface);border:1px solid var(--border);border-left:4px solid var(--info);border-radius:10px;padding:12px 16px}
.lvl-success .card{border-left-color:var(--ok)}.lvl-warning .card{border-left-color:var(--warn)}.lvl-error .card{border-left-color:var(--bad);background:color-mix(in srgb,var(--bad) 6%,var(--surface))}
.card header{display:flex;gap:10px;align-items:center;flex-wrap:wrap}.card h3{font-size:16px;flex:1;min-width:200px}.dur{color:var(--muted);font-size:12px}
.card p{color:var(--ink2)}
.facts{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:6px 18px;margin:10px 0 4px}.facts div{display:flex;flex-direction:column}.facts dt{font-size:12px;color:var(--muted)}.facts dd{margin:0;font-weight:550;overflow-wrap:anywhere}
.tablebox{margin:10px 0}.tablebox h5{font-size:13px;color:var(--ink2);margin-bottom:4px}.tablewrap{overflow:auto;border:1px solid var(--border);border-radius:8px}
table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:6px 10px;text-align:left;vertical-align:top;border-bottom:1px solid var(--grid)}
thead th{background:var(--wash);font-weight:600;position:sticky;top:0}tbody tr:last-child td,tbody tr:last-child th{border-bottom:0}td{font-variant-numeric:tabular-nums}
.table-note{color:var(--muted);font-size:12px}
.badge{display:inline-block;font-size:12px;font-weight:600;padding:0 8px;border-radius:999px;border:1px solid var(--axis);white-space:nowrap}
.facts .badge{white-space:normal;border-radius:10px}
.badge.good{border-color:var(--ok);color:var(--ok-ink)}.badge.bad{border-color:var(--bad);color:var(--bad-ink)}.badge.warn{border-color:var(--warn);color:var(--warn-ink)}
.photos{display:grid;gap:12px;margin:12px 0 4px;grid-template-columns:repeat(auto-fit,minmax(260px,1fr))}
.photo{margin:0;background:var(--wash);border:1px solid var(--border);border-radius:10px;overflow:hidden}.photo img{display:block;width:100%;height:auto;cursor:zoom-in}
.photo figcaption{padding:8px 10px;font-size:12.5px;color:var(--ink2)}.photo figcaption strong{color:var(--ink)}
details.block,details.table-view{margin-top:8px;border:1px solid var(--border);border-radius:8px}
details summary{cursor:pointer;padding:7px 12px;font-size:13px;font-weight:550}details[open]>summary{border-bottom:1px solid var(--border)}
pre{margin:0;padding:10px 12px;white-space:pre-wrap;overflow-wrap:anywhere;font:12.5px/1.5 ui-monospace,SFMono-Regular,Consolas,monospace;max-height:420px;overflow:auto;color:var(--ink2)}
.result{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:6px 20px 16px;margin:14px 0}.result h3{font-size:18px;margin:12px 0 4px}
.bullets{margin:6px 0 6px 18px;padding:0;color:var(--ink2)}.bullets li{margin:3px 0}
.chart{margin:16px 0;padding:0}.chart h4{font-size:14px;margin-bottom:6px}.chart-note{color:var(--muted);font-size:12px}
.plot{position:relative}.svg-chart{width:100%;height:auto;display:block;overflow:visible}
.svg-chart .grid{stroke:var(--grid);stroke-width:1}.svg-chart .axis{stroke:var(--axis);stroke-width:1}.svg-chart .tick{fill:var(--muted);font-size:11px;font-variant-numeric:tabular-nums}
.svg-chart .axis-label{fill:var(--muted);font-size:11px}.svg-chart .end-label,.svg-chart .bar-label,.svg-chart .bar-value{fill:var(--ink);font-size:12px}
.svg-chart .line{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}.svg-chart .dot{stroke:var(--surface);stroke-width:2}
.s1.line,.s1.bar,.s1.key{stroke:var(--s1);fill:var(--s1)}.s2.line,.s2.key{stroke:var(--s2);fill:var(--s2)}.s3.line,.s3.key{stroke:var(--s3);fill:var(--s3)}
.line{fill:none!important}.svg-chart .dot.s1{fill:var(--s1)}.svg-chart .dot.s2{fill:var(--s2)}.svg-chart .dot.s3{fill:var(--s3)}.svg-chart .bar-row:hover .bar,.svg-chart .bar-row:focus .bar{opacity:.78}
.svg-chart .xhair{stroke:var(--muted);stroke-width:1}
.legend{display:flex;flex-wrap:wrap;gap:4px 18px;list-style:none;padding:0;margin:0 0 4px;font-size:13px}.legend li{display:flex;align-items:center;gap:6px}
.key{display:inline-block;width:18px;height:0;border-top:3px solid;border-radius:2px}.key.s1{border-color:var(--s1)}.key.s2{border-color:var(--s2)}.key.s3{border-color:var(--s3)}
.tooltip{position:absolute;pointer-events:none;background:var(--surface);border:1px solid var(--axis);border-radius:8px;padding:8px 10px;font-size:12.5px;box-shadow:0 4px 14px rgba(0,0,0,.12);min-width:130px;z-index:5}
.tooltip .tt-x{color:var(--muted);margin-bottom:3px}.tooltip .row{display:flex;align-items:center;gap:6px}.tooltip .row b{font-size:14px}.tooltip .row span.n{color:var(--ink2)}
.heat td{text-align:right}.heat th{white-space:nowrap}.none{color:var(--muted)}
footer{color:var(--muted);font-size:12px;margin-top:40px}
dialog{border:0;border-radius:12px;padding:10px;background:var(--surface);color:var(--ink);max-width:94vw;max-height:94vh}dialog::backdrop{background:rgba(0,0,0,.7)}dialog img{max-width:90vw;max-height:80vh;display:block;margin:0 auto}
body.hide-info [data-level=info],body.hide-success [data-level=success],body.hide-warning [data-level=warning],body.hide-error [data-level=error]{display:none}
@media (max-width:900px){.layout{grid-template-columns:1fr}.side{position:static;max-height:none}.ev{grid-template-columns:1fr}.rail{text-align:left;display:flex;gap:10px;padding:0}}
@media print{.side,.tools,#theme{display:none}.layout{display:block}}
"""

JS = """
(function(){
var root=document.documentElement;
try{var t=localStorage.getItem('amt-theme');if(t)root.setAttribute('data-theme',t)}catch(e){}
document.getElementById('theme').addEventListener('click',function(){
  var dark=getComputedStyle(root).colorScheme==='dark';var next=dark?'light':'dark';root.setAttribute('data-theme',next);
  try{localStorage.setItem('amt-theme',next)}catch(e){}
});
document.querySelectorAll('[data-filter]').forEach(function(cb){cb.addEventListener('change',function(){
  document.body.classList.toggle('hide-'+cb.getAttribute('data-filter'),!cb.checked);
})});
function setAll(open){document.querySelectorAll('details').forEach(function(d){d.open=open})}
document.getElementById('open-all').addEventListener('click',function(){setAll(true)});
document.getElementById('close-all').addEventListener('click',function(){setAll(false)});
document.getElementById('problems').addEventListener('click',function(){
  document.querySelectorAll('[data-filter]').forEach(function(cb){var keep=cb.getAttribute('data-filter')==='warning'||cb.getAttribute('data-filter')==='error';
    cb.checked=keep;document.body.classList.toggle('hide-'+cb.getAttribute('data-filter'),!keep)});
});
var box=document.getElementById('lightbox');
document.addEventListener('click',function(e){var img=e.target.closest&&e.target.closest('img[data-zoom]');if(!img)return;
  box.querySelector('img').src=img.src;box.querySelector('p').textContent=img.alt;if(box.showModal)box.showModal()});
box.addEventListener('click',function(){box.close()});
document.querySelectorAll('.linechart').forEach(function(fig){
  var data=JSON.parse(fig.getAttribute('data-chart'));var plot=fig.querySelector('.plot');var svg=plot.querySelector('svg');
  var tip=plot.querySelector('.tooltip');var xh=svg.querySelector('.xhair');var hit=svg.querySelector('.hit');
  var vbw=data.w,plotW=vbw-data.ml-data.mr;
  function show(ev){
    var r=svg.getBoundingClientRect();var sx=(ev.clientX-r.left)/r.width*vbw;
    var xv=data.x0+Math.min(1,Math.max(0,(sx-data.ml)/plotW))*(data.x1-data.x0);
    var best=null;data.series[0].xs.forEach(function(x,i){if(best===null||Math.abs(x-xv)<Math.abs(data.series[0].xs[best]-xv))best=i});
    var x=data.series[0].xs[best];var px=data.ml+(x-data.x0)/((data.x1-data.x0)||1)*plotW;
    xh.setAttribute('x1',px);xh.setAttribute('x2',px);xh.setAttribute('visibility','visible');
    tip.textContent='';var h=document.createElement('div');h.className='tt-x';h.textContent='x = '+x;tip.appendChild(h);
    data.series.forEach(function(s){var j=0;s.xs.forEach(function(sx2,i){if(Math.abs(sx2-x)<Math.abs(s.xs[j]-x))j=i});
      var row=document.createElement('div');row.className='row';var key=document.createElement('span');key.className='key s'+s.slot;
      var val=document.createElement('b');val.textContent=Number(s.ys[j]).toFixed(data.decimals);var nm=document.createElement('span');nm.className='n';nm.textContent=s.name;
      row.appendChild(key);row.appendChild(val);row.appendChild(nm);tip.appendChild(row)});
    tip.hidden=false;var pr=plot.getBoundingClientRect();var left=(px/vbw)*r.width+12;
    if(left+160>r.width)left=(px/vbw)*r.width-170;tip.style.left=left+'px';tip.style.top='8px';
  }
  hit.addEventListener('pointermove',show);hit.addEventListener('pointerdown',show);
  hit.addEventListener('pointerleave',function(){tip.hidden=true;xh.setAttribute('visibility','hidden')});
});
})();
"""
