const form = document.getElementById("upload-form");
const imageInput = document.getElementById("image-file");
const labelInput = document.getElementById("label-file");
const dropArea = document.getElementById("drop-area");
const preview = document.getElementById("upload-preview");
const submit = document.getElementById("upload-submit");
const status = document.getElementById("upload-status");
let previewUrl;
let busy = false;

function updateFiles() {
  const image = imageInput.files[0];
  const label = labelInput.files[0];
  document.getElementById("image-name").textContent = image?.name || "Choose an image";
  document.getElementById("label-name").textContent = label?.name || "Add YOLO labels";
  submit.disabled = busy || !image || !label;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = image ? URL.createObjectURL(image) : null;
  preview.hidden = !previewUrl;
  if (previewUrl) preview.src = previewUrl;
  else preview.removeAttribute("src");
  status.textContent = "";
}

function encodeImage(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.split(",", 2)[1]);
    reader.onerror = () => reject(new Error("The image file could not be read."));
    reader.readAsDataURL(file);
  });
}

imageInput.addEventListener("change", updateFiles);
labelInput.addEventListener("change", updateFiles);
for (const event of ["dragover", "dragleave"]) {
  dropArea.addEventListener(event, (interaction) => {
    interaction.preventDefault();
    dropArea.classList.toggle("drag-active", event === "dragover");
  });
}
dropArea.addEventListener("drop", (event) => {
  event.preventDefault();
  dropArea.classList.remove("drag-active");
  const [file] = event.dataTransfer.files;
  if (!file || busy) return;
  if (!["image/jpeg", "image/png", "image/webp"].includes(file.type)) {
    status.textContent = "Choose a JPG, PNG, or WebP image.";
    return;
  }
  const transfer = new DataTransfer();
  transfer.items.add(file);
  imageInput.files = transfer.files;
  updateFiles();
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const image = imageInput.files[0];
  const label = labelInput.files[0];
  if (busy || !image || !label) return;
  if (image.size > 10 * 1024 * 1024 || label.size > 256 * 1024) {
    status.textContent = "Use an image up to 10 MB and a label file up to 256 KB.";
    return;
  }
  busy = submit.disabled = true;
  status.textContent = "Preparing the upload…";
  try {
    const [encoded, labels] = await Promise.all([encodeImage(image), label.text()]);
    const response = await fetch("/api/upload", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image: encoded, labels }),
    });
    const result = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(result.error || (response.status === 403
      ? "Uploads use the GPU PC’s local workspace." : "The upload failed. Try again."));
    location.assign("/new-run?" + new URLSearchParams({ upload: result.upload }));
  } catch (error) {
    busy = submit.disabled = false;
    status.textContent = error.message;
  }
});

fetch("/api/runs").then((response) => response.json()).then((workspace) => {
  if (workspace.canLaunch === false) {
    form.hidden = true;
    status.textContent = "This browser has read-only access. Use the local workspace to upload.";
  }
}).catch(() => {});
