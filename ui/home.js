const form = document.getElementById("upload-form");
const datasetInput = document.getElementById("dataset-file");
const modelInput = document.getElementById("model-file");
const submit = document.getElementById("upload-submit");
const status = document.getElementById("upload-status");
let busy = false;

function updateFiles() {
  const dataset = datasetInput.files[0];
  const model = modelInput.files[0];
  document.getElementById("dataset-name").textContent = dataset?.name || "ZIP your test split · images/, labels/, data.yaml";
  document.getElementById("model-name").textContent = model?.name || "Ultralytics YOLO checkpoint · .pt";
  submit.disabled = busy || !dataset || !model;
  status.textContent = "";
}

datasetInput.addEventListener("change", updateFiles);
modelInput.addEventListener("change", updateFiles);

function upload(path, file, label) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", path);
    xhr.setRequestHeader("Content-Type", "application/octet-stream");
    xhr.setRequestHeader("X-Upload-Filename", encodeURIComponent(file.name));
    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable) status.textContent = `Uploading ${label} · ${Math.round(event.loaded / event.total * 100)}%`;
    };
    xhr.onload = () => {
      let result = {};
      try { result = JSON.parse(xhr.responseText); } catch {}
      if (xhr.status >= 200 && xhr.status < 300) resolve(result);
      else reject(new Error(result.error || `${label} upload failed (${xhr.status}).`));
    };
    xhr.onerror = () => reject(new Error(`Could not upload ${label}. Check the connection and try again.`));
    xhr.send(file);
  });
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const dataset = datasetInput.files[0];
  const model = modelInput.files[0];
  if (busy || !dataset || !model) return;
  if (!dataset.name.toLowerCase().endsWith(".zip")) { status.textContent = "Choose the dataset as a .zip file."; return; }
  if (!model.name.toLowerCase().endsWith(".pt")) { status.textContent = "Choose an Ultralytics .pt checkpoint."; return; }
  busy = submit.disabled = true;
  try {
    status.textContent = "Uploading dataset…";
    const datasetResult = await upload("/api/upload-dataset", dataset, "dataset");
    status.textContent = "Dataset checked. Uploading detector…";
    const modelResult = await upload("/api/upload-model", model, "detector");
    status.textContent = "Both files are ready. Opening run setup…";
    location.assign("/new-run?" + new URLSearchParams({dataset: datasetResult.dataset, model: modelResult.model}));
  } catch (error) {
    busy = submit.disabled = false;
    status.textContent = error.message;
  }
});

fetch("/api/runs").then((response) => response.json()).then((workspace) => {
  if (workspace.canLaunch === false) {
    form.hidden = true;
    status.textContent = "This browser has read-only access. Upload from the GPU PC’s local workspace.";
  }
}).catch(() => {});
