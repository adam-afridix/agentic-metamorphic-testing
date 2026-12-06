"""Serve the local Testing Workspace and launch the existing VisDrone CLI."""
import argparse
import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from ipaddress import IPv4Interface, ip_address
from pathlib import Path
from threading import Thread
from time import monotonic, time
from urllib.parse import parse_qs, quote, unquote, urlencode, urlsplit
from urllib.request import urlopen
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs" / "mr_generation"
DATASETS = tuple(ROOT.glob("visdrone-dataset*")) + (ROOT / "VisDrone2019-DET-test-dev",)
TEST_IMAGES = tuple(
    folder for dataset in DATASETS
    for folder in dataset.glob("**/VisDrone2019-DET-test-dev/images")
) + (ROOT / "VisDrone2019-DET-test-dev" / "images",)
ASSETS = {"/": "index.html", "/new-run": "new-run.html", "/history": "history.html",
          "/app.js": "app.js", "/run-pages.js": "run-pages.js", "/style.css": "style.css"}
STAGES = {"": "Candidates", "selection": "MR selection", "code": "Code edit",
          "segmentation": "Mask preparation", "flux": "FLUX Fill",
          "instruct": "InstructPix2Pix", "scenario-alignment": "Scenario alignment",
          "clip-validation": "CLIP semantic validation",
          "manipulation-verification": "Manipulation verification",
          "logical-alignment": "Logical alignment", "validation-summary": "Combined validation",
          "flux-box-proposals": "Grounding DINO proposals", "detector-tests": "YOLO comparison",
          "reviewed-follow-up": "Annotation review"}
SELECTION_FILE = re.compile(r"(.+)\.selection-I(\d+)(?:\.([\w-]+))?")
PRESETS = {
    "generate": [],
    "select": ["--select", "--iteration", "1"],
    "code": ["--select", "--iteration", "1", "--execute-code", "--validate-scenario"],
    "flux": ["--select", "--iteration", "1", "--segment", "--flux", "--validate-scenario"],
    "instruct": ["--select", "--iteration", "1", "--instruct", "--validate-scenario"],
    "full": ["--select", "--iteration", "1", "--execute-code", "--segment", "--flux",
             "--instruct", "--validate-all", "--propose-flux-boxes", "--test-detector"],
}
PRESET_NAMES = {
    "full": "Full metamorphic test", "generate": "Generate candidates", "select": "Generate and select MR",
    "code": "Code edit and scenario validation", "flux": "OneFormer + FLUX and scenario validation",
    "instruct": "InstructPix2Pix and scenario validation",
}
PRESET_STEPS = {
    "--select": "Select an MR", "--execute-code": "Apply a deterministic edit", "--segment": "Prepare a OneFormer mask",
    "--flux": "Apply a FLUX masked edit", "--instruct": "Apply an InstructPix2Pix edit",
    "--validate-scenario": "Check scenario alignment", "--validate-all": "Run applicable validation checks",
    "--propose-flux-boxes": "Propose FLUX follow-up boxes", "--test-detector": "Compare eligible pairs with YOLO",
}
CHECKPOINTS = {
    "--segment": ("OneFormer", "segmentation", "checkpoint_dir"),
    "--flux": ("FLUX Fill", "flux", "checkpoint_dir"),
    "--instruct": ("InstructPix2Pix", "instruct", "checkpoint_dir"),
    "--validate-all": ("CLIP", "clip_validation", "checkpoint_dir"),
    "--propose-flux-boxes": ("Grounding DINO", "grounding_dino", "checkpoint"),
    "--test-detector": ("YOLO", "detector_test", "checkpoint"),
}
MODEL_ROLES = (
    ("model_modes.vision.model", "Scene description"),
    ("ensemble.models", "MR generation"),
    ("selector.model", "MR selection"),
    ("segmentation.model", "Mask preparation"),
    ("flux.model", "Masked edits"),
    ("instruct.model", "Whole-image edits"),
    ("scenario_alignment.model", "Scenario alignment"),
    ("clip_validation.model", "Semantic validation"),
    ("manipulation_verification.model", "Manipulation verification"),
    ("logical_alignment.model", "Logical alignment"),
    ("grounding_dino.checkpoint", "Box proposals"),
    ("detector_test.checkpoint", "Detector under test"),
)


def configured_models():
    try:
        import yaml
    except ImportError:
        return []
    settings = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))["mr_generation"]
    models = {}
    for path, role in MODEL_ROLES:
        value = settings
        for key in path.split("."):
            value = value.get(key) if isinstance(value, dict) else None
        for model in value if isinstance(value, list) else [value]:
            if isinstance(model, str) and model:
                models.setdefault(model, []).append(role)
    return [{"id": model, "roles": roles} for model, roles in models.items()]


def readiness(preset, portable):
    flags = PRESETS[preset]
    response = {"steps": ["Describe the image and generate MR candidates",
                          *(PRESET_STEPS[flag] for flag in flags if flag in PRESET_STEPS)],
                "checks": [], "dataset": None, "detector": None}
    checks = response["checks"]
    try:
        import yaml
        settings = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))["mr_generation"]
    except (ImportError, OSError, KeyError, TypeError, ValueError) as error:
        checks.append({"label": "Pipeline configuration", "state": "missing", "detail": str(error)})
        return response
    except yaml.YAMLError as error:
        checks.append({"label": "Pipeline configuration", "state": "missing", "detail": str(error)})
        return response
    dataset = ROOT / settings["dataset_root"]
    response["dataset"] = str(settings["dataset_root"])
    split = next((folder for folder in (dataset, *dataset.glob("**/VisDrone2019-DET-test-dev"))
                  if (folder / "images").is_dir() and (folder / "labels").is_dir()), None)
    checks.append({"label": "VisDrone dataset", "state": "ready" if split else "missing",
                   "detail": "Images and YOLO labels found." if split else "Could not find test-dev images/ and labels/."})
    if "--test-detector" in flags:
        response["detector"] = settings.get("detector_test", {}).get("checkpoint")
    for flag, (label, section, key) in CHECKPOINTS.items():
        if flag not in flags:
            continue
        value = settings.get(section, {}).get(key)
        path = ROOT / value if value else None
        present = path and (path.is_file() or path.is_dir() and any(path.iterdir()))
        checks.append({"label": label, "state": "ready" if present else "missing",
                       "detail": str(value or "Checkpoint path is unset.")})
    required = {settings["model_modes"]["vision"]["model"], *settings["ensemble"]["models"]}
    if "--select" in flags:
        required.add(settings["selector"]["model"])
    if "--validate-scenario" in flags or "--validate-all" in flags:
        required.add(settings["scenario_alignment"]["model"])
    if "--validate-all" in flags:
        required.update(settings[key]["model"] for key in ("logical_alignment", "manipulation_verification"))
    if portable:
        checks.append({"label": "Ollama", "state": "pending", "detail": "The portable launcher starts Ollama at run time."})
        return response
    host = os.environ.get("REPOFYP_OLLAMA_HOST", settings["ollama_host"])
    try:
        with urlopen(host.rstrip("/") + "/api/tags", timeout=1.5) as info:
            installed = {model["name"] for model in json.load(info)["models"]}
    except (OSError, ValueError, KeyError, TypeError):
        checks.append({"label": "Ollama", "state": "missing", "detail": f"Could not check installed models at {host}."})
    else:
        absent = sorted(required - installed)
        checks.append({"label": "Ollama", "state": "missing" if absent else "ready",
                       "detail": "Missing tags: " + ", ".join(absent) if absent else "Required model tags are installed."})
    return response


def within(path, folder):
    return path.resolve().is_relative_to(folder.resolve())


def image_url(value):
    if not isinstance(value, str):
        return None
    parts = value.replace(chr(92), "/").split("/")
    if ROOT.name in parts:
        parts = parts[parts.index(ROOT.name) + 1:]
    path = (ROOT / "/".join(parts)).resolve()
    if path.is_relative_to(ROOT) and readable_image(path):
        return "/image?" + urlencode({"path": path.relative_to(ROOT).as_posix()})
    return None


def readable_image(path):
    return (path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
            and any(within(path, folder) for folder in (OUTPUTS, *DATASETS))
            and path.is_file())


def records(path):
    if not within(path, OUTPUTS) or not path.is_file():
        return {}
    result = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict) and isinstance(record.get("image_id"), str):
            result[record["image_id"]] = record
    return result


def run_index():
    runs = {}
    for path in sorted(OUTPUTS.rglob("*.jsonl")):
        if not within(path, OUTPUTS):
            continue
        match = SELECTION_FILE.fullmatch(path.stem)
        if match:
            base, iteration, stage = match.groups()
            if stage is not None and stage not in STAGES:
                continue
            run = path.with_name(f"{base}.selection-I{iteration}")
            runs.setdefault(run, {"": path.with_name(f"{base}.jsonl")})[stage or "selection"] = path
        else:
            runs.setdefault(path.with_suffix(""), {"": path})
    attached = {files[""] for files in runs.values() if "selection" in files or len(files) > 1}
    run_folders = {files[""].parent for files in runs.values()}
    for manifest in (OUTPUTS / "workspace").glob("*/run.json"):
        if within(manifest, OUTPUTS) and manifest.parent not in run_folders:
            candidate = manifest.parent / "candidates"
            runs[candidate] = {"": candidate.with_suffix(".jsonl")}
    return {run.relative_to(OUTPUTS).as_posix(): files for run, files in runs.items()
            if len(files) > 1 or files[""] not in attached}


def run_detail(files):
    cases = {}
    for stage, title in STAGES.items():
        if stage not in files:
            continue
        for image_id, record in records(files[stage]).items():
            case = cases.setdefault(image_id, {"id": image_id, "stages": []})
            case["stages"].append({"key": stage or "candidates", "name": title, "record": record})
            if isinstance(record.get("iteration"), int):
                case["iteration"] = record["iteration"]
            if stage == "selection":
                case["mr"] = record.get("selected_mr")
            if stage == "scenario-alignment":
                case["validation"] = record
            if stage == "validation-summary":
                case["quality"] = record
            if stage == "detector-tests":
                case["detector"] = record
                follow_up = image_url(record.get("follow_up_path"))
                if follow_up:
                    case["followUp"] = follow_up
            source = image_url(record.get("source_path"))
            if source:
                case["original"] = source
            if stage in {"code", "flux", "instruct"}:
                follow_up = image_url(record.get("image_path"))
                if follow_up:
                    case["followUp"] = follow_up
            if stage == "segmentation":
                case["mask"] = image_url(record.get("mask_path"))
    for image_id, case in cases.items():
        if "original" not in case and re.fullmatch(r"[\w-]+", image_id):
            for folder in TEST_IMAGES:
                url = image_url(str(folder / f"{image_id}.jpg"))
                if url:
                    case["original"] = url
                    break
    return list(cases.values())


def trace_directory(candidate_path):
    parent = candidate_path.with_suffix(".model-io")
    reports = [path for path in parent.glob("*/index.html") if within(path, OUTPUTS)]
    return max(reports, key=lambda path: path.stat().st_mtime).parent if reports else None


def trace_asset(path):
    return (path.is_file() and within(path, OUTPUTS)
            and any(parent.name.endswith(".model-io") for parent in path.parents)
            and path.suffix.lower() in {".html", ".json", ".png", ".jpg", ".jpeg", ".webp", ".txt"})


def trace_url(path):
    return "/trace/" + quote(path.relative_to(OUTPUTS).as_posix())


def trace_calls(trace, image_id):
    if not trace or not image_id:
        return []
    folder = trace / ("image-" + quote(image_id, safe=""))
    calls = []
    for path in sorted(folder.glob("[0-9]*.json"), key=lambda path: int(path.name.split("-")[0])
                       if path.name.split("-")[0].isdigit() else -1):
        if not trace_asset(path):
            continue
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if record.get("kind") == "model":
            calls.append({"name": record["stage"], "model": record["model"],
                          "error": record.get("error", {}).get("message"), "url": trace_url(path)})
    return calls


def write_manifest(path, metadata):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    temp.replace(path)


def save_completion(process, path, metadata, started):
    code = process.wait()
    write_manifest(path, {**metadata, "exitCode": code, "elapsed": int(monotonic() - started)})


def run_history(runs, active_job):
    summaries = []
    for key, files in runs.items():
        candidate = files[""]
        path = candidate.parent / "run.json"
        try:
            meta = json.loads(path.read_text(encoding="utf-8")) if within(path, OUTPUTS) and path.is_file() else {}
        except (OSError, ValueError):
            meta = {}
        active = active_job and key.startswith(active_job["folder"] + "/")
        if active:
            meta.update(active_job)
        status = ("running" if active else "unknown") if "exitCode" in meta and meta["exitCode"] is None else "saved"
        if meta.get("exitCode") is not None:
            status = "complete" if meta["exitCode"] == 0 else "errors"
        images = set().union(*(records(file) for file in files.values()))
        detectors = records(files["detector-tests"]) if "detector-tests" in files else {}
        counts = {"passed": 0, "violations": 0, "inconclusive": 0}
        for record in detectors.values():
            verdict = record.get("status")
            if verdict == "satisfied":
                counts["passed"] += 1
            elif verdict in ("potential_violation", "violated"):
                counts["violations"] += 1
            elif verdict == "inconclusive":
                counts["inconclusive"] += 1
        trace = trace_directory(candidate)
        summaries.append({"id": key, "images": len(images), "status": status, **counts,
                          "preset": meta.get("preset"), "limit": meta.get("limit"),
                          "elapsed": meta.get("elapsed"), "date": meta.get("createdAt") or
                          max((file.stat().st_mtime for file in files.values() if file.is_file()), default=0),
                          "log": "/api/run-log?" + urlencode({"id": key})
                          if (candidate.parent / "run.log").is_file() else None,
                          "report": trace_url(trace / "index.html") if trace else None})
    return sorted(summaries, key=lambda record: record["date"], reverse=True)


class Workspace(HTTPServer):
    process = None
    run_folder = None
    portable = False
    shared_network = None

    def launch(self, preset, limit):
        if self.process is not None and self.process.poll() is None:
            raise RuntimeError("A pipeline run is already active.")
        folder = OUTPUTS / "workspace" / uuid4().hex[:12]
        if not within(folder, OUTPUTS):
            raise RuntimeError("Workspace output folder is outside the artifact directory.")
        folder.mkdir(parents=True)
        snapshot = folder / "config.yaml"
        shutil.copyfile(ROOT / "config.yaml", snapshot)
        manifest = folder / "run.json"
        metadata = {"preset": preset, "limit": limit, "createdAt": time(), "exitCode": None}
        write_manifest(manifest, metadata)
        command = (["bash", "scripts/portable.sh", "run"] if self.portable
                   else [sys.executable, "-u", "main.py"])
        command += ["--strategy", "ensemble", "--limit", str(limit),
                    "--output", str(folder / "candidates.jsonl"), "--config", str(snapshot),
                    "--show-model-io", *PRESETS[preset]]
        try:
            with (folder / "run.log").open("wb") as log:
                self.process = subprocess.Popen(command, cwd=ROOT, stdout=log,
                                                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        except OSError:
            write_manifest(manifest, {**metadata, "exitCode": 1, "elapsed": 0})
            raise
        self.run_folder = folder
        self.preset = preset
        self.limit = limit
        self.started = monotonic()
        self.finished = None
        Thread(target=save_completion, args=(self.process, manifest, metadata, self.started), daemon=True).start()

    def job(self):
        if self.process is None:
            return None
        exit_code = self.process.poll()
        if exit_code is not None and self.finished is None:
            self.finished = monotonic()
        with (self.run_folder / "run.log").open("rb") as log:
            log.seek(max(0, log.seek(0, 2) - 12000))
            tail = log.read().decode("utf-8", errors="replace")
        trace = trace_directory(self.run_folder / "candidates.jsonl")
        progress = None
        if trace and exit_code is None:
            try:
                progress = json.loads((trace / "progress.json").read_text(encoding="utf-8"))
                progress["original"] = image_url(progress.get("source"))
            except (OSError, ValueError):
                pass
        return {"folder": self.run_folder.relative_to(OUTPUTS).as_posix(), "limit": self.limit,
                "preset": self.preset,
                "elapsed": int((self.finished or monotonic()) - self.started),
                "exitCode": exit_code, "log": tail, "progress": progress}

    def active_job(self):
        job = self.job()
        return job if job and job["exitCode"] is None else None


class Handler(BaseHTTPRequestHandler):
    timeout = 5

    def respond(self, body, mime, status=200):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, value, status=200):
        self.respond(json.dumps(value).encode(), "application/json", status)

    def local_request(self):
        port = self.server.server_port
        return (ip_address(self.client_address[0]).is_loopback
                and self.headers.get("Host") in {f"localhost:{port}", f"127.0.0.1:{port}"})

    def valid_host(self):
        shared = self.server.shared_network
        return self.local_request() or (
            shared is not None
            and self.headers.get("Host") == f"{shared.ip}:{self.server.server_port}"
            and ip_address(self.client_address[0]) in shared.network
        )

    def do_GET(self):
        if not self.valid_host():
            self.send_error(403)
            return
        route = urlsplit(self.path)
        query = parse_qs(route.query)
        if route.path == "/api/runs":
            runs = run_index()
            self.send_json({"runs": list(runs), "job": self.server.job(),
                            "canLaunch": self.local_request(), "presets": PRESET_NAMES, "reports": {
                key: trace_url(trace / "index.html") for key, files in runs.items()
                if (trace := trace_directory(files[""])) is not None
            }})
            return
        if route.path == "/api/models":
            self.send_json(configured_models())
            return
        if route.path == "/api/history":
            self.send_json({"runs": run_history(run_index(), self.server.active_job()),
                            "canLaunch": self.local_request(), "presets": PRESET_NAMES})
            return
        if route.path == "/api/run-log":
            files = run_index().get(query.get("id", [""])[0])
            if files:
                log = files[""].parent / "run.log"
                if within(log, OUTPUTS) and log.is_file():
                    self.respond(log.read_bytes(), "text/plain; charset=utf-8")
                    return
            self.send_error(404)
            return
        if route.path == "/api/setup":
            if not self.local_request():
                self.send_error(403)
                return
            preset = query.get("preset", ["full"])[0]
            if preset not in PRESETS:
                self.send_error(400)
                return
            self.send_json({**readiness(preset, self.server.portable),
                            "running": self.server.active_job() is not None})
            return
        if route.path == "/api/run":
            files = run_index().get(query.get("id", [""])[0])
            if files is None:
                self.send_error(404)
            else:
                self.send_json(run_detail(files))
            return
        if route.path == "/api/calls":
            files = run_index().get(query.get("id", [""])[0])
            self.send_json(trace_calls(trace_directory(files[""]), query.get("image", [""])[0])
                           if files else [])
            return
        if route.path in ASSETS:
            path = ROOT / "ui" / ASSETS[route.path]
        elif route.path == "/image":
            path = (ROOT / query.get("path", [""])[0]).resolve()
            if not path.is_relative_to(ROOT) or not readable_image(path):
                self.send_error(404)
                return
        elif route.path.startswith("/trace/"):
            path = (OUTPUTS / unquote(route.path.removeprefix("/trace/"))).resolve()
            if not trace_asset(path):
                self.send_error(404)
                return
        else:
            self.send_error(404)
            return
        mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self.respond(path.read_bytes(), mime)

    def do_POST(self):
        if not self.local_request() or self.headers.get("Origin") != "http://" + self.headers["Host"]:
            self.send_error(403)
            return
        if self.path != "/api/run":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            if self.headers.get_content_type() != "application/json" or not 0 < length <= 1024:
                raise ValueError
            data = json.loads(self.rfile.read(length))
            preset, limit = data["preset"], data["limit"]
            if not isinstance(preset, str) or preset not in PRESETS or type(limit) is not int or not 1 <= limit <= 100:
                raise ValueError
            self.server.launch(preset, limit)
        except (ValueError, TypeError, KeyError):
            self.send_json({"error": "Choose a pipeline and an image limit from 1 to 100."}, 400)
        except RuntimeError as error:
            self.send_json({"error": str(error)}, 409)
        except OSError as error:
            self.send_json({"error": str(error)}, 500)
        else:
            self.send_json(self.server.job(), 202)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--share-on", type=IPv4Interface, metavar="IP/PREFIX",
                        help="allow read-only viewing from this LAN subnet")
    parser.add_argument("--portable", action="store_true", help="Run jobs through scripts/portable.sh")
    args = parser.parse_args()
    if args.portable and shutil.which("bash") is None:
        parser.error("--portable requires Bash in Linux or WSL")
    shared = args.share_on
    private_networks = [IPv4Interface(cidr).network for cidr in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")]
    if shared and not any(shared.network.subnet_of(network) for network in private_networks):
        parser.error("--share-on requires a private IPv4 address and LAN prefix")
    with Workspace(("0.0.0.0" if shared else "127.0.0.1", args.port), Handler) as server:
        server.portable = args.portable
        server.shared_network = shared
        print(f"Metamorph Testing Workspace at http://localhost:{server.server_port}", flush=True)
        if shared:
            print(f"Read-only LAN view at http://{shared.ip}:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
