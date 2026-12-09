"""Serve the local Testing Workspace and launch the existing VisDrone CLI."""
import argparse
from base64 import b64decode
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from math import isfinite
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from ipaddress import IPv4Interface, ip_address
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from threading import Thread
from time import monotonic, time
from urllib.parse import parse_qs, quote, unquote, urlencode, urlsplit
from urllib.request import urlopen
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from amt.mr_generation.visdrone_test_loader import read_annotations
from amt.mr_generation.workspace_results import findings_csv, summarize_case, write_bundle, yolo_labels

OUTPUTS = ROOT / "outputs" / "mr_generation"
UPLOADS = OUTPUTS / "uploads"
DATASETS = tuple(ROOT.glob("visdrone-dataset*")) + (ROOT / "VisDrone2019-DET-test-dev",)
TEST_IMAGES = tuple(
    folder for dataset in DATASETS
    for folder in dataset.glob("**/VisDrone2019-DET-test-dev/images")
) + (ROOT / "VisDrone2019-DET-test-dev" / "images",)
ASSETS = {"/": "home.html", "/workspace": "index.html", "/new-run": "new-run.html", "/history": "history.html",
          "/results": "results.html", "/results.js": "results.js", "/results.css": "results.css",
          "/screenshot": "screenshot.html", "/screenshot.js": "screenshot.js",
          "/app.js": "app.js", "/home.js": "home.js", "/run-pages.js": "run-pages.js", "/style.css": "style.css"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
IMAGE_TYPES = {"image/png", "image/jpeg", "image/webp"}
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_LABEL_BYTES = 256 * 1024
MAX_IMAGE_PIXELS = 16_777_216
STAGES = {"": "Candidates", "selection": "MR selection", "code": "Code edit",
          "segmentation": "Mask preparation", "flux": "FLUX Fill",
          "instruct": "InstructPix2Pix", "scenario-alignment": "Scenario alignment",
          "clip-validation": "CLIP semantic validation",
          "manipulation-verification": "Manipulation verification",
          "logical-alignment": "Logical alignment", "validation-summary": "Combined validation",
          "flux-box-proposals": "Grounding DINO proposals", "detector-tests": "YOLO comparison",
          "reviewed-follow-up": "Follow-up label verification"}
SELECTION_FILE = re.compile(r"(.+)\.selection-I(\d+)(?:\.([\w-]+))?")
PRESETS = {
    "generate": [],
    "select": ["--select", "--iteration", "1", "--validate-all", "--test-detector"],
    "code": ["--select", "--iteration", "1", "--execute-code", "--validate-all", "--test-detector"],
    "flux": ["--select", "--iteration", "1", "--segment", "--flux", "--validate-all", "--test-detector"],
    "instruct": ["--select", "--iteration", "1", "--instruct", "--validate-all", "--test-detector"],
    "full": ["--select", "--iteration", "1", "--execute-code", "--segment", "--flux",
             "--instruct", "--validate-all", "--propose-flux-boxes", "--test-detector"],
}
PRESET_NAMES = {
    "full": "Full metamorphic test", "generate": "Generate candidates only",
    "select": "Select an MR and test with YOLO", "code": "Code edit, validation, and YOLO test",
    "flux": "OneFormer + FLUX, validation, and YOLO test",
    "instruct": "InstructPix2Pix, validation, and YOLO test",
}
PRESET_STEPS = {
    "--select": "Select an MR", "--execute-code": "Apply a deterministic edit", "--segment": "Prepare a OneFormer mask",
    "--flux": "Apply a FLUX masked edit", "--instruct": "Apply an InstructPix2Pix edit",
    "--validate-scenario": "Check scenario alignment", "--validate-all": "Run applicable validation checks",
    "--propose-flux-boxes": "Propose FLUX follow-up boxes", "--test-detector": "Test with YOLO",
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


def readiness(preset, portable, upload=None, detector=None):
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
    dataset = upload or ROOT / settings["dataset_root"]
    response["dataset"] = "Uploaded YOLO dataset" if upload else str(settings["dataset_root"])
    split = next((folder for folder in (dataset, *dataset.glob("**/VisDrone2019-DET-test-dev"))
                  if (folder / "images").is_dir() and (folder / "labels").is_dir()), None)
    checks.append({"label": "Uploaded YOLO dataset" if upload else "VisDrone dataset",
                   "state": "ready" if split else "missing",
                   "detail": "Images and YOLO labels found." if split else "Could not find test-dev images/ and labels/."})
    if upload and split:
        response["image_count"] = sum(1 for path in (split / "images").iterdir()
                                      if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
    if "--test-detector" in flags:
        response["detector"] = "Uploaded YOLO checkpoint" if detector else settings.get("detector_test", {}).get("checkpoint")
    for flag, (label, section, key) in CHECKPOINTS.items():
        if flag not in flags:
            continue
        value = settings.get(section, {}).get(key)
        if flag == "--test-detector" and detector:
            checks.append({"label": label, "state": "ready" if detector.is_file() else "missing",
                           "detail": "Uploaded YOLO checkpoint" if detector.is_file() else "Uploaded checkpoint is missing."})
            continue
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
    return (path.suffix.lower() in IMAGE_EXTENSIONS
            and any(within(path, folder) for folder in (OUTPUTS, *DATASETS))
            and path.is_file())


def uploaded_dataset(upload_id):
    if upload_id is None:
        return None
    if not isinstance(upload_id, str) or not re.fullmatch(r"[0-9a-f]{16}", upload_id):
        raise ValueError("This upload identifier is invalid.")
    dataset = UPLOADS / upload_id
    if not within(dataset, UPLOADS) or not (dataset / "images" / "upload.png").is_file() or not (
        dataset / "labels" / "upload.txt"
    ).is_file():
        raise ValueError("This upload is unavailable. Choose the image and labels again.")
    return dataset


def dataset_upload(upload_id):
    if not isinstance(upload_id, str) or not re.fullmatch(r"[0-9a-f]{16}", upload_id):
        raise ValueError("Choose a valid uploaded dataset.")
    folder = UPLOADS / upload_id
    if not within(folder, UPLOADS) or not (folder / "images").is_dir() or not (folder / "labels").is_dir():
        raise ValueError("The uploaded dataset is unavailable. Upload it again.")
    return folder


def uploaded_model(model_id):
    if not isinstance(model_id, str) or not re.fullmatch(r"[0-9a-f]{16}", model_id):
        raise ValueError("Choose a valid uploaded YOLO checkpoint.")
    path = (OUTPUTS / "uploaded-models" / f"{model_id}.pt").resolve()
    if not within(path, OUTPUTS / "uploaded-models") or not path.is_file():
        raise ValueError("The uploaded YOLO checkpoint is unavailable. Upload it again.")
    return path


def stream_upload(handler, folder, suffix):
    """Stream one bounded raw upload to disk without buffering a model in RAM."""
    name = unquote(handler.headers.get("X-Upload-Filename", ""))
    if Path(name).name != name or not name.lower().endswith(suffix):
        raise ValueError(f"Choose a {suffix} file.")
    try:
        length = int(handler.headers.get("Content-Length", "0"))
    except ValueError as error:
        raise ValueError("The upload size is invalid.") from error
    if length <= 0:
        raise ValueError("The selected file is empty.")
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    folder.chmod(0o700)
    identifier = uuid4().hex[:16]
    target = folder / f"{identifier}{suffix}"
    temporary = folder / f".{identifier}.upload"
    remaining = length
    try:
        with temporary.open("xb") as stream:
            while remaining:
                chunk = handler.rfile.read(min(1024 * 1024, remaining))
                if not chunk:
                    raise ValueError("The upload ended early. Please try again.")
                stream.write(chunk)
                remaining -= len(chunk)
        temporary.replace(target)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return identifier, target


def validate_yolo_dataset(archive_path, destination):
    import yaml
    from amt.mr_generation.visdrone_test_loader import CLASS_NAMES

    with zipfile.ZipFile(archive_path) as archive:
        entries = archive.infolist()
        for entry in entries:
            name = entry.filename.replace("\\", "/")
            parts = Path(name).parts
            mode = entry.external_attr >> 16
            if name.startswith("/") or ".." in parts or (mode & 0o170000) == 0o120000:
                raise ValueError("The ZIP contains an unsafe file path.")
        with TemporaryDirectory(dir=UPLOADS) as temp_name:
            root = Path(temp_name)
            archive.extractall(root)
            data_files = list(root.rglob("data.yaml")) + list(root.rglob("data.yml"))
            image_dirs = [path for path in root.rglob("images") if path.is_dir()]
            splits = [(images, images.parent / "labels") for images in image_dirs
                      if (images.parent / "labels").is_dir()]
            if not data_files or not splits:
                raise ValueError("Use a YOLO ZIP with data.yaml and matching images/ and labels/ folders.")
            test_splits = [pair for pair in splits if pair[0].parent.name.casefold() == "test"]
            root_splits = [pair for pair in splits if pair[0].parent == root]
            split = (test_splits[0] if len(test_splits) == 1 else root_splits[0] if len(root_splits) == 1
                     else splits[0] if len(splits) == 1 else None)
            if split is None:
                raise ValueError("The ZIP contains multiple splits. Upload one test split with images/ and labels/.")
            if data_files[0].stat().st_size > 1024 * 1024:
                raise ValueError("data.yaml must be smaller than 1 MB.")
            config = yaml.safe_load(data_files[0].read_text(encoding="utf-8"))
            names = config.get("names") if isinstance(config, dict) else None
            if isinstance(names, dict):
                names = [names.get(index, names.get(str(index))) for index in range(len(CLASS_NAMES))]
            if not isinstance(names, list) or names != CLASS_NAMES:
                raise ValueError("Class names and order in data.yaml must match the ten VisDrone classes shown in the format guide.")
            images, labels = split
            candidates = sorted(path for path in images.iterdir() if path.is_file()
                                and path.suffix.lower() in {".jpg", ".jpeg", ".png"})
            if not candidates:
                raise ValueError("The dataset has no supported images in images/.")
            if len({image.stem for image in candidates}) != len(candidates):
                raise ValueError("Each image must have a unique filename stem so its label file is unambiguous.")
            for image in candidates:
                label = labels / f"{image.stem}.txt"
                if not label.is_file():
                    raise ValueError(f"Missing label file for {image.name}.")
                try:
                    read_annotations(label, image.stem)
                    from PIL import Image
                    with Image.open(image) as pixels:
                        pixels.verify()
                except (ValueError, OSError) as error:
                    raise ValueError(f"Could not validate {image.name} and its YOLO labels: {error}") from error
                for line_number, line in enumerate(label.read_text(encoding="utf-8-sig").splitlines(), 1):
                    fields = line.split()
                    if not fields:
                        continue
                    try:
                        cls, *box = fields
                        values = [float(value) for value in box]
                        valid = (0 <= int(cls) < len(CLASS_NAMES) and len(values) == 4
                                 and all(isfinite(value) and 0 <= value <= 1 for value in values)
                                 and values[2] > 0 and values[3] > 0)
                    except (ValueError, OverflowError):
                        valid = False
                    if not valid:
                        raise ValueError(f"Invalid YOLO box in {label.name}, line {line_number}.")
            destination.mkdir(parents=True, mode=0o700)
            shutil.copytree(images, destination / "images")
            shutil.copytree(labels, destination / "labels")
            shutil.copy2(data_files[0], destination / "data.yaml")
            return len(candidates)


def save_dataset_archive(archive_path):
    UPLOADS.mkdir(parents=True, exist_ok=True, mode=0o700)
    identifier = uuid4().hex[:16]
    destination = UPLOADS / identifier
    if not zipfile.is_zipfile(archive_path):
        raise ValueError("The dataset upload is not a readable ZIP archive.")
    try:
        image_count = validate_yolo_dataset(archive_path, destination)
    except zipfile.BadZipFile as error:
        raise ValueError("The dataset ZIP is damaged or incomplete.") from error
    except Exception as error:
        shutil.rmtree(destination, ignore_errors=True)
        if error.__class__.__module__ == "yaml.error":
            raise ValueError(f"Could not read data.yaml: {error}") from error
        raise
    except BaseException:
        shutil.rmtree(destination, ignore_errors=True)
        raise
    return identifier, image_count


def decode_image(contents):
    try:
        from PIL import Image
    except ImportError as error:
        raise RuntimeError("Start the workspace with its model-enabled Python to upload images.") from error
    if not 0 < len(contents) <= MAX_IMAGE_BYTES:
        raise ValueError("Choose an image no larger than 10 MB.")
    try:
        with Image.open(BytesIO(contents), formats=("JPEG", "PNG", "WEBP")) as image:
            if image.width * image.height > MAX_IMAGE_PIXELS or getattr(image, "is_animated", False):
                raise ValueError("Choose a still image with at most 16.7 million pixels.")
            return image.convert("RGB")
    except (OSError, Image.DecompressionBombError) as error:
        raise ValueError("Choose a readable JPEG, PNG, or WebP image.") from error


def save_screenshot(contents):
    image = decode_image(contents)
    inbox = OUTPUTS / "screenshots"
    inbox.mkdir(parents=True, exist_ok=True, mode=0o700)
    identifier = uuid4().hex[:16]
    with TemporaryDirectory(dir=inbox) as name:
        temporary = Path(name) / "screenshot.png"
        image.save(temporary)
        temporary.replace(inbox / f"{identifier}.png")
    return identifier


def save_upload(data):
    encoded, labels = data.get("image"), data.get("labels")
    if not isinstance(encoded, str) or not isinstance(labels, str):
        raise ValueError("Choose an image and its YOLO labels file.")
    labels = labels.removeprefix("\ufeff")
    if len(labels.encode("utf-8")) > MAX_LABEL_BYTES:
        raise ValueError("The labels file must be 256 KB or smaller.")
    for number, line in enumerate(labels.splitlines(), 1):
        fields = line.split()
        if not fields:
            continue
        try:
            category, cx, cy, width, height = fields
            values = [float(value) for value in (cx, cy, width, height)]
            valid = (0 <= int(category) <= 9
                     and all(isfinite(value) and 0 <= value <= 1 for value in values)
                     and values[2] > 0 and values[3] > 0)
        except ValueError:
            valid = False
        if not valid:
            raise ValueError(f"Invalid YOLO label on line {number}. Use class ID 0–9 and normalized x, y, width, height.")
    try:
        contents = b64decode(encoded, validate=True)
    except ValueError as error:
        raise ValueError("The uploaded image could not be read.") from error
    pixels = decode_image(contents)
    UPLOADS.mkdir(parents=True, exist_ok=True)
    upload_id = uuid4().hex[:16]
    with TemporaryDirectory(dir=UPLOADS) as name:
        temp = Path(name)
        (temp / "images").mkdir()
        (temp / "labels").mkdir()
        pixels.save(temp / "images" / "upload.png")
        (temp / "labels" / "upload.txt").write_text(labels, encoding="utf-8")
        temp.rename(UPLOADS / upload_id)
    return upload_id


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
        if any(part.endswith(".retry-edits") for part in path.relative_to(OUTPUTS).parts[:-1]):
            continue
        if path.parent.name.startswith("tmp") and (path.parent.parent / "run.json").is_file():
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
            if stage == "flux-box-proposals" and record.get("status") == "needs_review" and isinstance(
                record.get("proposals"), list
            ):
                record = {**record, "status": "approved"}
            entry = {"key": stage or "candidates", "name": title, "record": record}
            case["stages"].append(entry)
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
                if follow_up or record.get("test_route") == "horizontal_flip_fallback":
                    case["followUp"] = follow_up
                if record.get("test_route") == "recovered_mr":
                    case["quality"] = record.get("recovery_validation")
                    case["mask"] = image_url(record.get("mask_path"))
            source = image_url(record.get("source_path"))
            if source:
                case["original"] = source
            if stage in {"code", "flux", "instruct"}:
                follow_up = image_url(record.get("image_path"))
                if follow_up:
                    entry["image"] = follow_up
                    case["followUp"] = follow_up
                    case["selectedEdit"] = follow_up
            if stage == "segmentation":
                case["mask"] = image_url(record.get("mask_path"))
                if case["mask"]:
                    entry["image"] = case["mask"]
    traces = None
    for image_id, case in cases.items():
        if "original" not in case and re.fullmatch(r"[\w-]+", image_id):
            for folder in TEST_IMAGES:
                url = image_url(str(folder / f"{image_id}.jpg"))
                if url:
                    case["original"] = url
                    break
        detector = case.get("detector", {})
        if case.get("selectedEdit") and detector.get("test_route") == "horizontal_flip_fallback":
            primary = detector.get("primary_test", {})
            if primary.get("status") == "inconclusive" and "follow_up_predictions" not in primary:
                if traces is None:
                    traces = trace_directories(files[""])
                primary = recorded_primary_detector(traces, image_id, case["selectedEdit"], primary)
            case["primaryDetector"] = primary
        add_missed_boxes(case)
    return list(cases.values())


def annotation_box(annotation):
    box = annotation.get("box_xywh_norm")
    if not isinstance(box, list) or len(box) != 4 or not all(
        isinstance(value, (int, float)) and isfinite(value) for value in box
    ):
        return None
    x, y, width, height = box
    left, top = max(0, x - width / 2), max(0, y - height / 2)
    right, bottom = min(1, x + width / 2), min(1, y + height / 2)
    if left < right and top < bottom:
        return {"box_xyxy_norm": [left, top, right, bottom], "class_name": annotation.get("class_name"),
                "instance_ref": annotation.get("instance_ref")}
    return None


def add_missed_boxes(case):
    detector = case.get("detector", {})
    stages = {stage["key"]: stage["record"] for stage in case["stages"]}
    mask_result = stages.get("segmentation", {})
    target_missed = mask_result.get("status") in {"needs_review", "unverified"} and any(
        reason in (mask_result.get("reason") or "") for reason in (
            "OneFormer found no instances",
            "No predicted instance matches the target annotation closely enough",
        )
    )
    has_matches = isinstance(detector.get("source_matches"), dict)
    if not case.get("original") or not (has_matches or target_missed):
        return
    annotations = source_annotations(case.get("original"))
    if annotations is None:
        return
    if target_missed:
        target_ref = (case.get("mr") or {}).get("parameters", {}).get("target_ref")
        target = next((a for a in annotations if a["instance_ref"] == target_ref), None)
        if target and (box := annotation_box(target)):
            case["oneFormerMissed"] = [box]
    if not has_matches:
        return

    lost = detector["source_matches"].keys() & set(detector.get("lost_instances", []))

    def missed(items, matches, failure_refs=()):
        return [{**box, "edit_failure": item["instance_ref"] in failure_refs}
                for item in items if item["instance_ref"] not in matches and (box := annotation_box(item))]

    follow_up = follow_up_annotations(case, detector, stages, annotations)
    case["missedBoxes"] = {
        "source": missed(annotations, detector["source_matches"]),
        "followUp": missed(follow_up or [], detector.get("follow_up_matches", {}), lost),
    }


def image_from_url(url):
    if not url:
        return None
    fields = parse_qs(urlsplit(url).query)
    if not fields.get("path"):
        return None
    path = (ROOT / fields["path"][0]).resolve()
    return path if path.is_relative_to(ROOT) and readable_image(path) else None


def source_annotations(url):
    source = image_from_url(url)
    if source is None or source.parent.name != "images":
        return None
    dataset = source.parent.parent
    labels = dataset / "labels" / f"{source.stem}.txt"
    if not within(labels, dataset):
        return None
    try:
        return read_annotations(labels, source.stem)
    except (OSError, ValueError):
        return None


def follow_up_annotations(case, detector, stages, annotations):
    if detector.get("test_route") == "recovered_mr":
        return detector.get("follow_up_annotations")
    if detector.get("test_route") == "horizontal_flip_fallback":
        return [{**item, "box_xywh_norm": [1 - x, y, width, height]}
                for item in annotations for x, y, width, height in [item["box_xywh_norm"]]]
    if detector.get("mr_type") == "code_image":
        edit = stages.get("code", {})
        if edit.get("mr_id") == detector.get("mr_id") and image_url(edit.get("image_path")) == case.get("followUp"):
            return edit.get("annotations")
        return None
    review = stages.get("reviewed-follow-up", {})
    if (review.get("status") == "approved" and review.get("mr_id") == detector.get("mr_id")
            and detector.get("detector_pair_sha256")
            and review.get("detector_pair_sha256") == detector.get("detector_pair_sha256")):
        return review.get("annotations")
    return None


def result_entries(files, ids=None, *, comparisons=None):
    """Read only the published comparison and the artifacts needed to interpret it."""
    from PIL import Image

    if "detector-tests" not in files:
        return []
    stages = {name: records(files[name]) for name in ("selection", "code", "reviewed-follow-up", "segmentation")
              if name in files}
    entries = []
    comparisons = records(files["detector-tests"]) if comparisons is None else comparisons
    for case_id, detector in comparisons.items():
        if ids is not None and case_id not in ids:
            continue
        if not isinstance(detector.get("source_matches"), dict):
            continue
        case = {"id": case_id, "original": image_url(detector.get("source_path")),
                "followUp": image_url(detector.get("follow_up_path"))}
        original = image_from_url(case["original"])
        source = source_annotations(case["original"])
        if source is None:
            continue
        case_stages = {name: entries.get(case_id, {}) for name, entries in stages.items()}
        follow_up = follow_up_annotations(case, detector, case_stages, source)
        selected = case_stages.get("selection", {}).get("selected_mr") or {}
        mr = detector.get("evaluated_mr") or selected
        mask = detector.get("mask_path")
        if detector.get("test_route") == "selected_mr" and detector.get("mr_type") == "flux_masked_edit":
            mask = mask or case_stages.get("segmentation", {}).get("mask_path")
        case["mask"] = image_url(mask)
        try:
            with Image.open(original) as image:
                size = image.size
        except (OSError, ValueError):
            size = None
        overview = summarize_case(case, detector, mr, source, follow_up, size)
        entries.append((overview, {"source": original, "followUp": image_from_url(case["followUp"]),
                                    "mask": image_from_url(case["mask"])},
                        {"source": yolo_labels(source), "followUp": yolo_labels(follow_up) if overview["followUpReady"] else None}))
    return entries


def trace_directories(candidate_path):
    parent = candidate_path.with_suffix(".model-io")
    reports = [path for path in parent.glob("*/index.html") if within(path, OUTPUTS)]
    return [path.parent for path in sorted(reports, key=lambda path: path.stat().st_mtime)]


def trace_directory(candidate_path):
    traces = trace_directories(candidate_path)
    return traces[-1] if traces else None


def recorded_primary_detector(traces, image_id, follow_up_url, primary):
    for trace in reversed(traces):
        folder = trace / ("image-" + quote(image_id, safe=""))
        for path in sorted(folder.glob("*-selected-mr-detector-result.json"), reverse=True):
            if not trace_asset(path):
                continue
            try:
                record = json.loads(path.read_text(encoding="utf-8")).get("output", {})
            except (OSError, ValueError):
                continue
            if (isinstance(record, dict) and record.get("detector_pair_sha256") == primary.get("detector_pair_sha256")
                    and image_url(record.get("follow_up_path")) == follow_up_url
                    and isinstance(record.get("follow_up_predictions"), list)):
                return {**primary, "source_predictions": record.get("source_predictions"),
                        "follow_up_predictions": record["follow_up_predictions"]}
    return primary


def trace_asset(path):
    return (path.is_file() and within(path, OUTPUTS)
            and any(parent.name.endswith(".model-io") for parent in path.parents)
            and path.suffix.lower() in {".html", ".json", ".png", ".jpg", ".jpeg", ".webp", ".txt"})


def trace_url(path):
    return "/trace/" + quote(path.relative_to(OUTPUTS).as_posix())


def trace_attachment(folder, name, suffixes):
    if not isinstance(name, str) or Path(name).name != name:
        return None
    path = folder / name
    if path.suffix.lower() in suffixes and path.is_file() and within(path, folder) and within(path, OUTPUTS):
        return path
    return None


def trace_boxes(predictions, key):
    return [box for item in predictions if isinstance(item, dict)
            if isinstance(box := item.get(key), list) and len(box) == 4
            if all(isinstance(value, (int, float)) and isfinite(value) for value in box)]


def model_visuals(folder, record):
    output = record.get("output")
    inputs = record.get("inputs") or {}
    fields = output if isinstance(output, dict) else {}
    names = record.get("output_artifacts") or []
    images = {}
    for name in [fields.get("image"), *names]:
        if path := trace_attachment(folder, name, IMAGE_EXTENSIONS):
            images[path] = "Output image"
    result = [{"url": trace_url(path), "label": label} for path, label in images.items()]
    if (label_map := trace_attachment(folder, fields.get("label_map"), {".npy"})) and label_map_preview_allowed(label_map):
        result.append({"url": trace_url(label_map) + "?preview=labels", "label": "Segmentation label map"})
    for key, label in (("source", "Source detections"), ("follow_up", "Follow-up detections")):
        predictions = fields.get(key + "_predictions")
        if isinstance(predictions, list) and (path := trace_attachment(folder, inputs.get(key + "_image"), IMAGE_EXTENSIONS)):
            boxes = [{"box_xyxy_norm": box} for box in trace_boxes(predictions, "box_xyxy_norm")]
            result.append({"url": trace_url(path), "label": label, "boxes": boxes})
    if isinstance(output, list) and record.get("stage") == "Grounding DINO":
        crop = inputs.get("crop_xyxy")
        path = trace_attachment(folder, inputs.get("image"), IMAGE_EXTENSIONS)
        if (path and isinstance(crop, list) and len(crop) == 4
                and all(isinstance(value, (int, float)) and isfinite(value) for value in crop)):
            width, height = crop[2] - crop[0], crop[3] - crop[1]
            if width > 0 and height > 0:
                boxes = [{"box_xyxy_norm": [float(value) / (width if index % 2 == 0 else height)
                                          for index, value in enumerate(box)]}
                         for box in trace_boxes(output, "box_xyxy_crop_pixels")]
                result.append({"url": trace_url(path), "label": "Grounding DINO box proposals", "boxes": boxes})
    return result


def label_map_preview_allowed(path):
    return (path.is_file() and within(path, OUTPUTS) and path.name.endswith(".output-label-map.npy")
            and any(parent.name.endswith(".model-io") for parent in path.parents))


@lru_cache(maxsize=20)
def label_map_png(path, modified):
    import numpy as np
    from PIL import Image

    labels = np.load(path, mmap_mode="r", allow_pickle=False)
    if labels.ndim != 2 or not labels.size or labels.size > MAX_IMAGE_PIXELS or labels.dtype.kind not in "iu":
        raise ValueError("Unsupported label map.")
    stride = (max(labels.shape) + 799) // 800
    sampled = labels[::stride, ::stride].astype(np.int64)
    palette = np.stack([(sampled * channel + offset) % 177 + 54
                        for channel, offset in ((53, 25), (83, 120), (127, 55))], axis=-1).astype(np.uint8)
    palette[sampled < 0] = (22, 28, 30)
    stream = BytesIO()
    Image.fromarray(palette).save(stream, format="PNG")
    return stream.getvalue()


def model_summary(output):
    if isinstance(output, str):
        return " ".join(output.split())[:220]
    if not isinstance(output, dict):
        return ""
    for field in ("scene_summary", "gherkin", "consequence", "reason"):
        if isinstance(output.get(field), str):
            return " ".join(output[field].split())[:220]
    if isinstance(output.get("mr_ids"), list):
        return ("Retrieved " + ", ".join(map(str, output["mr_ids"])))[:220]
    return ""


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
                          "error": record.get("error", {}).get("message"), "url": trace_url(path),
                          "summary": model_summary(record.get("output")), "visuals": model_visuals(folder, record)})
        if record.get("stage") == "MR proposal parsing" and calls:
            outcome = record.get("output") or {}
            last = calls[-1]
            if (isinstance(outcome, dict) and outcome.get("status") == "rejected"
                    and outcome.get("model") == last["model"] and last["name"].startswith("MR generation")):
                last["rejection"] = outcome.get("reason")
    return calls


def write_manifest(path, metadata):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    temp.replace(path)


def save_completion(process, path, metadata, started):
    code = process.wait()
    write_manifest(path, {**metadata, "exitCode": code, "elapsed": int(monotonic() - started)})


def run_metadata(candidate):
    path = candidate.parent / "run.json"
    try:
        if within(path, OUTPUTS) and path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except (OSError, ValueError):
        pass
    return {}


def run_date(files, metadata):
    return metadata.get("createdAt") or max(
        (file.stat().st_mtime for file in files.values() if file.is_file()), default=0,
    )


def run_history(runs, active_job):
    summaries = []
    for key, files in runs.items():
        candidate = files[""]
        meta = run_metadata(candidate)
        active = active_job and key.startswith(active_job["folder"] + "/")
        if active:
            meta.update(active_job)
        status = ("running" if active else "unknown") if "exitCode" in meta and meta["exitCode"] is None else "saved"
        if meta.get("exitCode") is not None:
            status = "stopped" if meta.get("stopRequested") else "complete" if meta["exitCode"] == 0 else "errors"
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
                          "preset": meta.get("preset"), "limit": meta.get("limit"), "upload": meta.get("upload"),
                          "dataset": meta.get("dataset"), "model": meta.get("model"),
                          "elapsed": meta.get("elapsed"), "date": run_date(files, meta),
                          "log": "/api/run-log?" + urlencode({"id": key})
                          if (candidate.parent / "run.log").is_file() else None,
                          "report": trace_url(trace / "index.html") if trace else None})
    return sorted(summaries, key=lambda record: record["date"], reverse=True)


class Workspace(HTTPServer):
    process = None
    run_folder = None
    portable = False
    shared_network = None

    def launch(self, preset, limit, upload=None, detector=None):
        import yaml

        if self.process is not None and self.process.poll() is None:
            raise RuntimeError("A pipeline run is already active.")
        folder = OUTPUTS / "workspace" / uuid4().hex[:12]
        if not within(folder, OUTPUTS):
            raise RuntimeError("Workspace output folder is outside the artifact directory.")
        folder.mkdir(parents=True)
        snapshot = folder / "config.yaml"
        config_path = ROOT / "config.yaml"
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        settings = config["mr_generation"]
        detector_fallback = preset == "full" and settings.get("detector_test", {}).get("horizontal_flip_fallback", False)
        if upload:
            settings["dataset_root"] = upload.relative_to(ROOT).as_posix()
        if detector:
            settings["detector_test"]["checkpoint"] = detector.relative_to(ROOT).as_posix()
        if upload or detector:
            snapshot.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        else:
            shutil.copyfile(config_path, snapshot)
        manifest = folder / "run.json"
        metadata = {"preset": preset, "limit": limit, "createdAt": time(), "exitCode": None}
        if upload:
            if (upload / "images" / "upload.png").is_file():
                metadata["upload"] = upload.name
            else:
                metadata["dataset"] = upload.name
        if detector:
            metadata["model"] = detector.stem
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
        self.detector_fallback = detector_fallback
        self.limit = limit
        self.started = monotonic()
        self.finished = None
        self.stop_requested = False
        self.run_metadata = metadata
        self.manifest = manifest
        Thread(target=save_completion, args=(self.process, manifest, metadata, self.started), daemon=True).start()

    def stop(self):
        process = self.process
        if process is None or process.poll() is not None:
            return False
        self.stop_requested = True
        self.run_metadata["stopRequested"] = True
        try:
            process.terminate()
        except ProcessLookupError:
            return False
        Thread(target=self._force_stop, args=(process,), daemon=True).start()
        return True

    @staticmethod
    def _force_stop(process):
        try:
            process.wait(timeout=12)
        except subprocess.TimeoutExpired:
            process.kill()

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
                "preset": self.preset, "detectorFallback": self.detector_fallback,
                "elapsed": int((self.finished or monotonic()) - self.started),
                "exitCode": exit_code, "stopping": self.stop_requested and exit_code is None,
                "stopRequested": self.stop_requested, "log": tail, "progress": progress}

    def active_job(self):
        job = self.job()
        return job if job and job["exitCode"] is None else None


class Handler(BaseHTTPRequestHandler):
    timeout = 5

    def respond(self, body, mime, status=200, *, etag=None):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        if etag:
            self.send_header("ETag", etag)
        if status != 304:
            self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, value, status=200, *, etag=None):
        self.respond(json.dumps(value).encode(), "application/json", status, etag=etag)

    def download_results(self, data):
        run_id, case_ids = data.get("run"), data.get("cases")
        mode, kind = data.get("mode"), data.get("format")
        if (not isinstance(run_id, str) or not isinstance(case_ids, list) or not case_ids
                or not all(isinstance(item, str) for item in case_ids)
                or mode not in ("baseline", "robustness") or kind not in ("training", "findings", "evidence")):
            raise ValueError("Choose results and a download format.")
        files = run_index().get(run_id)
        if files is None:
            raise ValueError("This run is no longer available.")
        entries = result_entries(files, set(case_ids))
        if not entries:
            raise ValueError("No published cases match this selection.")
        if kind == "training":
            ready = "sourceReady" if mode == "baseline" else "followUpReady"
            entries = [entry for entry in entries if entry[0][ready]]
            if not entries:
                raise ValueError("This selection has no verified training labels.")
        with TemporaryFile() as download:
            if kind == "findings":
                filename, mime = "metamorph-findings.csv", "text/csv; charset=utf-8"
                small = True if data.get("small") is True else False if data.get("otherSizes") is True else None
                download.write(findings_csv((entry[0] for entry in entries), mode, data.get("className"), small))
            else:
                filename, mime = f"metamorph-{kind}.zip", "application/zip"
                write_bundle(download, entries, mode=mode, evidence=kind == "evidence", run_id=run_id)
            size = download.tell()
            download.seek(0)
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.send_header("Content-Length", str(size))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            shutil.copyfileobj(download, self.wfile)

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
            ordered_runs = sorted(runs, key=lambda key: run_date(runs[key], run_metadata(runs[key][""])), reverse=True)
            self.send_json({"runs": ordered_runs, "job": self.server.job(),
                            "canLaunch": self.local_request(), "canStop": True,
                            "presets": PRESET_NAMES, "reports": {
                key: trace_url(trace / "index.html") for key, files in runs.items()
                if (trace := trace_directory(files[""])) is not None
            }})
            return
        if route.path == "/api/models":
            self.send_json(configured_models())
            return
        if route.path == "/api/overview":
            runs = run_index()
            active = self.server.active_job()
            choices = [key for key in runs if "detector-tests" in runs[key]
                       or (active and active["preset"] == "full" and key.startswith(active["folder"] + "/"))]
            choices.sort(key=lambda key: run_date(runs[key], run_metadata(runs[key][""])), reverse=True)
            run_id = query.get("id", [None])[0] or next(iter(choices), None)
            files = runs.get(run_id)
            if files and run_id not in choices:
                choices.append(run_id)
            live = bool(active and run_id and run_id.startswith(active["folder"] + "/"))
            planned = active["limit"] if live else run_metadata(files[""]).get("limit") if files else None
            can_export = self.local_request()
            revision = [run_id, choices, live, planned, can_export]
            for stage in ("selection", "code", "reviewed-follow-up", "segmentation", "detector-tests"):
                if files and stage in files:
                    try:
                        stat = files[stage].stat()
                    except FileNotFoundError:
                        continue
                    revision.append((stage, stat.st_mtime_ns, stat.st_size))
            etag = '"' + sha256(json.dumps(revision).encode()).hexdigest() + '"'
            if self.headers.get("If-None-Match") == etag:
                self.respond(b"", "application/json", 304, etag=etag)
                return
            comparisons = records(files["detector-tests"]) if files and "detector-tests" in files else {}
            tested = sum(isinstance(row.get("source_predictions"), list)
                         and isinstance(row.get("follow_up_predictions"), list) for row in comparisons.values())
            self.send_json({"run": run_id if files else None, "runs": choices, "live": live,
                            "planned": planned, "canExport": can_export,
                            "tested": tested,
                            "cases": [entry[0] for entry in result_entries(files, comparisons=comparisons)] if files else []},
                           etag=etag)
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
            try:
                upload_id = query.get("upload", [None])[0]
                dataset_id = query.get("dataset", [None])[0]
                upload = uploaded_dataset(upload_id) if upload_id else dataset_upload(dataset_id) if dataset_id else None
                detector_id = query.get("model", [None])[0]
                detector = uploaded_model(detector_id) if detector_id else None
            except ValueError as error:
                self.send_json({"error": str(error)}, 400)
                return
            self.send_json({**readiness(preset, self.server.portable, upload, detector),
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
            image_id = query.get("image", [""])[0]
            self.send_json([call for trace in trace_directories(files[""]) for call in trace_calls(trace, image_id)]
                           if files else [])
            return
        if route.path == "/" and ("run" in query or "case" in query):
            path = ROOT / "ui" / "index.html"
        elif route.path in ASSETS:
            path = ROOT / "ui" / ASSETS[route.path]
        elif route.path == "/image":
            path = (ROOT / query.get("path", [""])[0]).resolve()
            if (not path.is_relative_to(ROOT) or not readable_image(path)
                    or (within(path, OUTPUTS / "screenshots") and not self.local_request())):
                self.send_error(404)
                return
        elif route.path.startswith("/trace/"):
            path = (OUTPUTS / unquote(route.path.removeprefix("/trace/"))).resolve()
            if query.get("preview") == ["labels"] and label_map_preview_allowed(path):
                try:
                    png = label_map_png(path, path.stat().st_mtime_ns)
                except (ImportError, OSError, ValueError):
                    self.send_error(404)
                else:
                    self.respond(png, "image/png")
                return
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
        if self.path not in {"/api/run", "/api/stop", "/api/upload", "/api/upload-dataset", "/api/upload-model",
                             "/api/screenshot", "/api/results-export"}:
            self.send_error(404)
            return
        try:
            if self.path in {"/api/upload-dataset", "/api/upload-model"}:
                if self.headers.get_content_type() != "application/octet-stream":
                    raise ValueError("Choose a ZIP dataset or a YOLO .pt checkpoint.")
                if self.path == "/api/upload-dataset":
                    UPLOADS.mkdir(parents=True, exist_ok=True, mode=0o700)
                    archive_id, archive_path = stream_upload(self, UPLOADS, ".zip")
                    try:
                        dataset_id, images = save_dataset_archive(archive_path)
                    finally:
                        archive_path.unlink(missing_ok=True)
                    self.send_json({"dataset": dataset_id, "images": images}, 201)
                else:
                    identifier, path = stream_upload(self, OUTPUTS / "uploaded-models", ".pt")
                    with path.open("rb") as stream:
                        signature = stream.read(4)
                    if not (signature.startswith(b"PK") or signature[:1] == b"\x80"):
                        path.unlink(missing_ok=True)
                        raise ValueError("That file does not look like a PyTorch YOLO checkpoint (.pt).")
                    self.send_json({"model": identifier, "filename": path.name}, 201)
                return
            length = int(self.headers.get("Content-Length", 0))
            if self.path == "/api/screenshot":
                if not 0 < length <= MAX_IMAGE_BYTES or self.headers.get_content_type() not in IMAGE_TYPES:
                    raise ValueError("Paste a PNG, JPEG, or WebP screenshot up to 10 MB.")
                self.send_json({"screenshot": save_screenshot(self.rfile.read(length))}, 201)
                return
            maximum = 4 * ((MAX_IMAGE_BYTES + 2) // 3) + 6 * MAX_LABEL_BYTES + 128 if self.path == "/api/upload" else 1024
            if self.path == "/api/results-export":
                maximum = 256 * 1024
            if self.headers.get_content_type() != "application/json" or not 0 < length <= maximum:
                raise ValueError("The request is empty, too large, or in an unsupported format.")
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise ValueError("Expected an object with the request fields.")
            if self.path == "/api/stop":
                if not self.server.stop():
                    raise RuntimeError("There is no active run to stop.")
                self.send_json({"stopping": True, "job": self.server.job()}, 202)
                return
            if self.path == "/api/upload":
                self.send_json({"upload": save_upload(data)}, 201)
                return
            if self.path == "/api/results-export":
                self.download_results(data)
                return
            preset, limit = data["preset"], data["limit"]
            if not isinstance(preset, str) or preset not in PRESETS or type(limit) is not int or not 1 <= limit <= 100:
                raise ValueError("Choose a pipeline and an image limit from 1 to 100.")
            dataset_id, model_id = data.get("dataset"), data.get("model")
            upload = uploaded_dataset(data.get("upload")) if data.get("upload") else dataset_upload(dataset_id) if dataset_id else None
            detector = uploaded_model(model_id) if model_id else None
            self.server.launch(preset, 1 if data.get("upload") else limit, upload, detector)
        except ValueError as error:
            self.send_json({"error": str(error)}, 400)
        except (TypeError, KeyError):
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
