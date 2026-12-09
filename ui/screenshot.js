const status = document.getElementById("screenshot-status");
const preview = document.getElementById("screenshot-preview");
let busy = false;
let previewUrl;

document.addEventListener("paste", async (event) => {
  const file = Array.from(event.clipboardData?.files || []).find((item) => item.type.startsWith("image/"));
  if (!file) {
    status.textContent = "The clipboard has no image. Take a screenshot and try again.";
    return;
  }
  event.preventDefault();
  if (busy) return;
  if (file.size > 10 * 1024 * 1024) {
    status.textContent = "Paste a screenshot up to 10 MB.";
    return;
  }
  busy = true;
  status.textContent = "Saving screenshot…";
  try {
    const response = await fetch("/api/screenshot", { method: "POST", body: file });
    const result = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw new Error(result.error || (response.status === 403
        ? "Open this page through your local workspace connection." : "The screenshot could not be saved."));
    }
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = URL.createObjectURL(file);
    preview.src = previewUrl;
    preview.hidden = false;
    status.textContent = `Saved. Tell me screenshot ID ${result.screenshot}.`;
  } catch (error) {
    status.textContent = error.message;
  } finally {
    busy = false;
  }
});
