"""Serve the local Testing Workspace and launch the existing VisDrone CLI."""
import argparse
import json
import mimetypes
import re
import shutil
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs" / "mr_generation"
DATASETS = tuple(ROOT.glob("visdrone-dataset*")) + (ROOT / "VisDrone2019-DET-test-dev",)
TEST_IMAGES = tuple(
    folder for dataset in DATASETS
    for folder in dataset.glob("**/VisDrone2019-DET-test-dev/images")
) + (ROOT / "VisDrone2019-DET-test-dev" / "images",)
ASSETS = {"/": "index.html", "/app.js": "app.js", "/style.css": "style.css"}
STAGES = {"": "Candidates", "selection": "MR selection", "code": "Code edit",
          "segmentation": "Mask preparation", "flux": "FLUX Fill",
          "instruct": "InstructPix2Pix", "scenario-alignment": "Scenario alignment"}
SELECTION_FILE = re.compile(r"(.+)\.selection-I(\d+)(?:\.([\w-]+))?")
PRESETS = {
    "generate": [],
    "select": ["--select", "--iteration", "1"],
    "code": ["--select", "--iteration", "1", "--execute-code", "--validate-scenario"],
    "flux": ["--select", "--iteration", "1", "--segment", "--flux", "--validate-scenario"],
    "instruct": ["--select", "--iteration", "1", "--instruct", "--validate-scenario"],
}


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
            run = path.with_name(f"{base}.selection-I{iteration}")
            runs.setdefault(run, {"": path.with_name(f"{base}.jsonl")})[stage or "selection"] = path
        else:
            runs.setdefault(path.with_suffix(""), {"": path})
    attached = {files[""] for files in runs.values() if "selection" in files or len(files) > 1}
    return {run.relative_to(OUTPUTS).as_posix(): files for run, files in runs.items()
            if len(files) > 1 or files[""] not in attached}


def run_detail(files):
    cases = {}
    for stage, title in STAGES.items():
        if stage not in files:
            continue
        for image_id, record in records(files[stage]).items():
            case = cases.setdefault(image_id, {"id": image_id, "stages": []})
            case["stages"].append({"name": title, "record": record})
            if stage == "selection":
                case["mr"] = record.get("selected_mr")
            if stage == "scenario-alignment":
                case["validation"] = record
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


class Workspace(HTTPServer):
    process = None
    run_folder = None
    portable = False

    def launch(self, preset, limit):
        if self.process is not None and self.process.poll() is None:
            raise RuntimeError("A pipeline run is already active.")
        folder = OUTPUTS / "workspace" / uuid4().hex[:12]
        if not within(folder, OUTPUTS):
            raise RuntimeError("Workspace output folder is outside the artifact directory.")
        folder.mkdir(parents=True)
        command = (["bash", "scripts/portable.sh", "run"] if self.portable
                   else [sys.executable, "-u", "main.py"])
        command += ["--strategy", "ensemble", "--limit", str(limit),
                    "--output", str(folder / "candidates.jsonl"), *PRESETS[preset]]
        with (folder / "run.log").open("wb") as log:
            self.process = subprocess.Popen(command, cwd=ROOT, stdout=log,
                                            stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        self.run_folder = folder

    def job(self):
        if self.process is None:
            return None
        exit_code = self.process.poll()
        with (self.run_folder / "run.log").open("rb") as log:
            log.seek(max(0, log.seek(0, 2) - 12000))
            tail = log.read().decode("utf-8", errors="replace")
        return {"folder": self.run_folder.relative_to(OUTPUTS).as_posix(),
                "exitCode": exit_code, "log": tail}


class Handler(BaseHTTPRequestHandler):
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

    def valid_host(self):
        port = self.server.server_port
        return self.headers.get("Host") in {f"localhost:{port}", f"127.0.0.1:{port}"}

    def do_GET(self):
        if not self.valid_host():
            self.send_error(403)
            return
        route = urlsplit(self.path)
        query = parse_qs(route.query)
        if route.path == "/api/runs":
            self.send_json({"runs": list(run_index()), "job": self.server.job()})
            return
        if route.path == "/api/run":
            files = run_index().get(query.get("id", [""])[0])
            if files is None:
                self.send_error(404)
            else:
                self.send_json(run_detail(files))
            return
        if route.path in ASSETS:
            path = ROOT / "ui" / ASSETS[route.path]
        elif route.path == "/image":
            path = (ROOT / query.get("path", [""])[0]).resolve()
            if not path.is_relative_to(ROOT) or not readable_image(path):
                self.send_error(404)
                return
        else:
            self.send_error(404)
            return
        mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self.respond(path.read_bytes(), mime)

    def do_POST(self):
        if not self.valid_host() or self.headers.get("Origin") != "http://" + self.headers["Host"]:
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
    parser.add_argument("--portable", action="store_true", help="Run jobs through scripts/portable.sh")
    args = parser.parse_args()
    if args.portable and shutil.which("bash") is None:
        parser.error("--portable requires Bash in Linux or WSL")
    with Workspace(("127.0.0.1", args.port), Handler) as server:
        server.portable = args.portable
        print(f"Metamorph Testing Workspace at http://localhost:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
