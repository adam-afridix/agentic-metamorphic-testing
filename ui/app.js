const byId = (id) => document.getElementById(id);
const run = byId("run");
const imageCase = byId("case");
const mask = byId("mask");
let cases = [];
let previousJob;
let loading = false;

async function request(path, options) {
  const response = await fetch(path, options);
  if (!response.ok) {
    const details = await response.json().catch(() => ({}));
    throw new Error(details.error || `Request failed (${response.status})`);
  }
  return response.json();
}

function fillSelect(select, choices, selected, emptyLabel) {
  select.replaceChildren(...choices.map(({ id, label }) => new Option(label, id)));
  if (!choices.length) select.add(new Option(emptyLabel, ""));
  if (choices.some(({ id }) => id === selected)) select.value = selected;
  select.disabled = !choices.length;
}

function showImage(id, url, label) {
  const area = byId(id);
  if (!url) {
    area.textContent = "Image unavailable";
    return;
  }
  const link = document.createElement("a");
  link.href = url;
  link.target = "_blank";
  link.rel = "noopener";
  const image = new Image();
  image.src = url;
  image.alt = label;
  image.addEventListener("error", () => { area.textContent = "Image unavailable"; });
  link.append(image);
  area.replaceChildren(link);
}

function showDetails(container, record, fallback) {
  container.replaceChildren();
  if (!record) {
    container.textContent = fallback;
    return;
  }
  const summary = document.createElement("p");
  summary.textContent = record.description || record.name || record.statement || record.mr_id || record.id || record.status || "";
  const details = document.createElement("details");
  const title = document.createElement("summary");
  title.textContent = "Record details";
  const data = document.createElement("pre");
  data.textContent = JSON.stringify(record, null, 2);
  details.append(title, data);
  container.append(summary, details);
}

function renderCase() {
  const current = cases.find(({ id }) => id === imageCase.value);
  mask.closest("label").hidden = !current?.mask;
  showImage("original", current?.original, "Original VisDrone image");
  showImage("follow-up", mask.checked && current?.mask ? current.mask : current?.followUp,
    mask.checked && current?.mask ? "Prepared edit mask" : "Transformed VisDrone image");
  showDetails(byId("relation"), current?.mr, "No selected relation recorded.");
  const validation = byId("validation");
  showDetails(validation, current?.validation, "No scenario alignment result recorded.");
  if (current?.validation?.reason) {
    const reason = document.createElement("p");
    reason.textContent = current.validation.reason;
    validation.prepend(reason);
  }
  byId("stages").replaceChildren(...(current?.stages || []).map(({ name, record }) => {
    const row = document.createElement("li");
    const status = document.createElement("span");
    status.className = record.status === "error" ? "badge error" : "badge";
    status.textContent = (record.status || "recorded").replaceAll("_", " ");
    row.append(name, status);
    const message = record.reason || record.error;
    if (typeof message === "string") {
      const reason = document.createElement("p");
      reason.className = "muted";
      reason.textContent = message;
      row.append(reason);
    }
    const details = document.createElement("details");
    const summary = document.createElement("summary");
    summary.textContent = "Stage record";
    const data = document.createElement("pre");
    data.textContent = JSON.stringify(record, null, 2);
    details.append(summary, data);
    row.append(details);
    return row;
  }));
}

async function refresh({ force = false } = {}) {
  if (loading) return;
  loading = true;
  try {
    const { runs, job } = await request("/api/runs");
    const jobRun = job && runs.find((id) => id.startsWith(job.folder + "/"));
    const newJob = jobRun && jobRun !== previousJob;
    const selected = newJob ? jobRun : run.value;
    fillSelect(run, runs.map((id) => ({ id, label: id })), selected, "No saved runs");
    const active = job && job.exitCode === null;
    byId("start").disabled = Boolean(active);
    byId("connection").textContent = "Local workspace";
    if (job) {
      byId("job-status").textContent = active ? "Pipeline running…" :
        job.exitCode === 0 ? "Pipeline finished. Review the stage results." :
          `Pipeline exited with code ${job.exitCode}. See the execution log.`;
      byId("log").textContent = job.log || "Waiting for pipeline output…";
    }
    const key = run.value;
    if (force || active || newJob || key !== refresh.loaded || job?.exitCode !== refresh.exitCode) {
      const nextCases = key ? await request("/api/run?" + new URLSearchParams({ id: key })) : [];
      if (key !== refresh.loaded || JSON.stringify(nextCases) !== JSON.stringify(cases)) {
        cases = nextCases;
        fillSelect(imageCase, cases.map(({ id }) => ({ id, label: id })), imageCase.value, "No image records");
        renderCase();
      }
      refresh.loaded = key;
      refresh.exitCode = job?.exitCode;
    }
    previousJob = jobRun;
  } catch (error) {
    byId("connection").textContent = error.message;
  } finally {
    loading = false;
  }
}

byId("launch").addEventListener("submit", async (event) => {
  event.preventDefault();
  byId("start").disabled = true;
  try {
    await request("/api/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ preset: byId("preset").value, limit: byId("limit").valueAsNumber }),
    });
    await refresh({ force: true });
  } catch (error) {
    byId("job-status").textContent = error.message;
    byId("start").disabled = false;
  }
});
run.addEventListener("change", () => refresh({ force: true }));
imageCase.addEventListener("change", renderCase);
mask.addEventListener("change", renderCase);
refresh();
setInterval(refresh, 2000);
