"""Save readable inputs and outputs from individual model calls."""

from contextlib import contextmanager
from contextvars import ContextVar
from html import escape
import json
from pathlib import Path
import re
from shutil import copyfile
from tempfile import mkdtemp
from urllib.parse import quote


_active_trace: ContextVar = ContextVar("model_trace", default=None)


class ModelCall:
    def __init__(self, path: Path, record: dict):
        self.path = path
        self.record = record
        self.inputs = record["inputs"]
        self.output = None
        self.input_files: list[Path] = []
        self.output_files: list[Path] = []

    def artifact(self, name: str, *, output: bool = False) -> Path:
        path = self.path.with_name(f"{self.path.stem}.{name}")
        files = self.output_files if output else self.input_files
        files.append(path)
        return path

    def image(self, name: str, image, *, output: bool = False) -> str:
        path = self.artifact(f"{name}.png", output=output)
        image.save(path)
        return path.name

    def copy_image(self, name: str, source: Path) -> str:
        path = self.artifact(f"{name}{source.suffix.lower()}")
        copyfile(source, path)
        return path.name


class ModelTrace:
    def __init__(self, directory: Path):
        self.directory = directory
        self.image_id = "unassigned"
        self.source_path = None
        self.call_count = 0
        self.model_call_count = 0
        self.cards: dict[str, list[str]] = {}

    @property
    def report_path(self) -> Path:
        return self.directory / "index.html"

    def progress(self, stage: str, model: str | None = None, *, running: bool = False) -> None:
        progress = {"imageId": self.image_id, "source": self.source_path,
                    "stage": stage, "model": model, "running": running}
        (self.directory / "progress.json").write_text(json.dumps(progress), encoding="utf-8")

    def add_call(self, call: ModelCall) -> None:
        record = call.record
        failure = record.get("error")
        error = f'<p class="error">{escape(failure["type"])}. {escape(failure["message"])}</p>' if failure else ""
        messages = call.inputs.get("messages", [])
        prompt = "".join(
            f'<h4>{escape(message["role"])}</h4><pre>{escape(message["content"])}</pre>'
            for message in messages
        )
        inputs = {key: value for key, value in call.inputs.items() if key != "messages"}
        status = ' <span class="error">Error</span>' if failure else ""
        raw = record.get("response_text")
        raw_panel = f'<details><summary>Exact response text</summary>{render_value(raw)}</details>' if raw is not None else ""
        if record["kind"] == "pipeline" and isinstance(call.output, dict):
            outcome = call.output.get("status")
            status = f' <span class="model">{escape(outcome)}</span>' if outcome else status
            if call.output.get("trace_source") == "cache":
                status += ' <span class="model">Cached</span>'
        json_url = self.artifact_url(call.path)
        self.cards.setdefault(record["image_id"], []).append(f"""
<details class="call"{' open' if failure else ''}>
  <summary><strong>{call.path.name.split('-', 1)[0]} · {escape(record['stage'])}</strong>{status}
    <span class="model">{escape(record['model'])} ({escape(record['kind'])})</span></summary>
  <div class="body">
    <a href="{json_url}">Full JSON record</a>
    <div class="pair">
      <section><h3>Inputs</h3>{self.render_files(call.input_files)}
        {f'<details><summary>Prompt messages</summary>{prompt}</details>' if prompt else ''}
        {render_value(inputs)}
      </section>
      <section><h3>Output</h3>{error}{self.render_files(call.output_files)}
        {render_value(call.output) if call.output is not None or not failure else ''}{raw_panel}
      </section>
    </div>
  </div>
</details>""")
        self.write_report()

    def artifact_url(self, path: Path) -> str:
        return quote(path.relative_to(self.directory).as_posix())

    def render_files(self, files: list[Path]) -> str:
        artifacts = []
        for path in files:
            if not path.is_file():
                continue
            url = self.artifact_url(path)
            label = escape(path.name.split(".", 1)[-1])
            preview = ""
            if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
                preview = f'<img src="{url}" alt="{label}" loading="lazy">'
            artifacts.append(f'<a class="artifact" href="{url}">{preview}{label}</a>')
        return '<div class="artifacts">' + "".join(artifacts) + '</div>' if artifacts else ""

    def write_report(self) -> None:
        nav = []
        sections = []
        for number, (image_id, cards) in enumerate(self.cards.items(), start=1):
            label = escape(image_id)
            nav.append(f'<a href="#image-{number}">{label} ({len(cards)})</a>')
            sections.append(f'<section id="image-{number}"><h2>{label}</h2>{"".join(cards)}</section>')
        temporary = self.report_path.with_suffix(".tmp")
        temporary.write_text(f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Model inputs and outputs</title>
  <style>
    * {{ box-sizing: border-box }}
    body {{ color: #1b2430; background: #f5f7fa; font: 16px system-ui, sans-serif;
            max-width: 84rem; margin: 2rem auto; padding: 0 1rem 2rem }}
    a {{ color: #174ea6 }}
    nav {{ display: flex; flex-wrap: wrap; gap: .5rem 1rem }}
    .call {{ background: white; border: 1px solid #d9e0e9; border-radius: .45rem; margin: .6rem 0 }}
    summary {{ cursor: pointer }}
    .call > summary, .body {{ padding: .8rem 1rem; overflow-wrap: anywhere }}
    .model {{ margin-left: .6rem; color: #455467 }}
    .pair {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 1rem }}
    pre {{ padding: .75rem; background: #f1f4f8; border-radius: .25rem; white-space: pre-wrap;
           overflow-wrap: anywhere; max-height: 28rem; overflow: auto }}
    .error {{ color: #a12620 }}
    .artifacts {{ display: flex; flex-wrap: wrap; gap: .75rem; margin-bottom: .6rem }}
    .artifact {{ display: grid; align-content: start; gap: .25rem; max-width: 100% }}
    img {{ display: block; max-width: min(100%, 18rem); max-height: 14rem; object-fit: contain }}
    @media (max-width: 48rem) {{ .pair {{ grid-template-columns: minmax(0, 1fr) }} }}
  </style>
</head>
<body>
  <h1>Model inputs and outputs</h1>
  <p>Model calls and pipeline results appear as they finish. Refresh during the run to see new entries.</p>
  <nav aria-label="Images">{"".join(nav)}</nav>
  {"".join(sections) or "<p>No steps recorded yet.</p>"}
</body>
</html>
""", encoding="utf-8")
        temporary.replace(self.report_path)


def render_value(value) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)
    return f"<pre>{escape(text or '(empty response)')}</pre>"


@contextmanager
def trace_models(output_path: Path):
    parent = output_path.with_suffix(".model-io")
    parent.mkdir(parents=True, exist_ok=True)
    trace = ModelTrace(Path(mkdtemp(prefix="run-", dir=parent)).resolve())
    trace.write_report()
    print(f"Model inputs and outputs: {trace.report_path}", flush=True)
    token = _active_trace.set(trace)
    try:
        yield
    finally:
        _active_trace.reset(token)
        if trace.model_call_count == 0:
            print("No model calls were made. Use a fresh --output path to run without cached results.", flush=True)


def trace_image(image_id: str, source_path: Path | None = None) -> None:
    trace = _active_trace.get()
    if trace is not None:
        trace.image_id = image_id
        trace.source_path = str(source_path.resolve()) if source_path is not None else None


def trace_progress(stage: str) -> None:
    trace = _active_trace.get()
    if trace is not None:
        trace.progress(stage, running=True)


@contextmanager
def model_call(stage: str, model: str, *, kind: str = "model", **inputs):
    trace = _active_trace.get()
    if trace is None:
        yield None
        return
    trace.call_count += 1
    trace.model_call_count += kind == "model"
    folder = trace.directory / f"image-{quote(trace.image_id, safe='')}"
    folder.mkdir(exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", stage.lower()).strip("-")
    path = folder / f"{trace.call_count:03d}-{slug}.json"
    record = {"image_id": trace.image_id, "source_image": trace.source_path,
              "kind": kind, "stage": stage, "model": model, "inputs": inputs}
    call = ModelCall(path, record)
    if kind == "model":
        trace.progress(stage, model, running=True)
    try:
        yield call
    except Exception as exc:
        record["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        record["output"] = call.output
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        trace.add_call(call)
        if kind == "model":
            trace.progress(stage, model)
        print(f"[{trace.image_id}] {stage} · {model} -> {path}", flush=True)


def trace_result(stage: str, result: dict, *, inputs: dict | None = None,
                 artifacts: dict[str, Path] | None = None) -> None:
    trace = _active_trace.get()
    if trace is None:
        return
    previous = trace.image_id, trace.source_path
    if result.get("image_id") and result["image_id"] != trace.image_id:
        trace_image(result["image_id"])
    try:
        trace.progress(stage)
        with model_call(stage, "Python", kind="pipeline", **(inputs or {})) as call:
            call.output = dict(result)
            for name, source in (artifacts or {}).items():
                if source.is_file():
                    path = call.artifact(f"{name}{source.suffix}", output=True)
                    copyfile(source, path)
    finally:
        trace.image_id, trace.source_path = previous
