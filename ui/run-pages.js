const byId = (id) => document.getElementById(id);
const page = document.body.dataset.page;
const params = new URLSearchParams(location.search);
const connection = byId("connection");
const statusText = {
  saved: ["Saved artifacts", "neutral"], running: ["Running", "live"],
  complete: ["Finished", "positive"], stopped: ["Stopped", "neutral"], errors: ["Finished with errors", "negative"],
  unknown: ["Status unavailable", "review"],
};
let historyData;
let setupRequest = 0;

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function link(label, url, className) {
  const anchor = element("a", label, className);
  anchor.href = url;
  return anchor;
}

function chip(label, tone) {
  const badge = element("span", label, "badge");
  badge.dataset.tone = tone;
  return badge;
}

function connectionStatus(text, state) {
  connection.lastElementChild.textContent = text;
  connection.dataset.state = state;
}

async function request(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) {
    const details = await response.json().catch(() => ({}));
    throw new Error(details.error || `Request failed (${response.status})`);
  }
  return response.json();
}

function duration(seconds) {
  if (!Number.isFinite(seconds)) return "—";
  return `${Math.floor(seconds / 60)}m ${String(seconds % 60).padStart(2, "0")}s`;
}

function showHistory() {
  if (!historyData) return;
  const { runs, canLaunch, presets } = historyData;
  const filter = byId("run-search").value.trim().toLowerCase();
  const matches = runs.filter(({ id, preset, status }) =>
    [id, presets[preset], statusText[status]?.[0]].some((value) => value?.toLowerCase().includes(filter)));
  const rows = matches.map((run) => {
    const row = element("tr");
    const title = element("th");
    title.scope = "row";
    const liveUrl = "/workspace?" + new URLSearchParams({run: run.id});
    title.append(link(run.id, liveUrl), element("small", [
      presets[run.preset], run.date ? new Date(run.date * 1000).toLocaleString() : "",
    ].filter(Boolean).join(" · "), "muted"));
    const status = element("td");
    status.append(chip(...(statusText[run.status] || statusText.unknown)));
    const outcomes = element("td");
    outcomes.className = "history-verdicts";
    const resultChips = [
      [run.passed, "passed", "positive"], [run.violations, "potential violations", "negative"],
      [run.inconclusive, "inconclusive", "review"],
    ].filter(([count]) => count).map(([count, name, tone]) => chip(`${count} ${name}`, tone));
    outcomes.append(...(resultChips.length ? resultChips : [element("span", "No verdicts recorded", "muted")]));
    const actions = element("td");
    const links = element("div", undefined, "history-links");
    links.append(link("Open run", liveUrl));
    if (run.passed || run.violations || run.inconclusive) links.append(link("Results", "/results?" + new URLSearchParams({run: run.id})));
    for (const [label, url] of [["Model I/O", run.report], ["Execution log", run.log]]) {
      if (!url) continue;
      const artifact = link(label, url);
      artifact.target = "_blank";
      artifact.rel = "noopener";
      links.append(artifact);
    }
    if (canLaunch && presets[run.preset] && Number.isInteger(run.limit)) {
      const reuse = new URLSearchParams({preset: run.preset, limit: run.limit});
      if (run.upload) reuse.set("upload", run.upload);
      if (run.dataset) reuse.set("dataset", run.dataset);
      if (run.model) reuse.set("model", run.model);
      links.append(link("Reuse preset", "/new-run?" + reuse));
    }
    actions.append(links);
    row.append(title, status, element("td", String(run.images)), outcomes, element("td", duration(run.elapsed)), actions);
    return row;
  });
  byId("history-rows").replaceChildren(...rows);
  byId("history-table").hidden = !rows.length;
  byId("history-message").hidden = Boolean(rows.length);
  byId("history-message").textContent = runs.length ? "No runs match your search." : "No saved runs yet.";
}

async function loadHistory() {
  const refreshButton = byId("refresh-history");
  refreshButton.disabled = true;
  try {
    historyData = await request("/api/history");
    byId("new-tab").hidden = byId("new-run").hidden = !historyData.canLaunch;
    connectionStatus(historyData.canLaunch ? "Local workspace" : "LAN viewer", "online");
    showHistory();
  } catch (error) {
    byId("history-message").hidden = false;
    byId("history-message").textContent = error.message;
    connectionStatus("Unable to load history", "error");
  } finally {
    refreshButton.disabled = false;
  }
}

async function checkSetup() {
  const requestNumber = ++setupRequest;
  const select = byId("preset");
  const preset = select.value || "full";
  const start = byId("start");
  const check = byId("check-setup");
  start.disabled = check.disabled = true;
  byId("readiness").replaceChildren(element("p", "Checking setup…", "muted"));
  byId("launch-error").textContent = "";
  try {
    const query = new URLSearchParams({preset});
    if (params.has("upload")) query.set("upload", params.get("upload"));
    if (params.has("dataset")) query.set("dataset", params.get("dataset"));
    if (params.has("model")) query.set("model", params.get("model"));
    const setup = await request("/api/setup?" + query);
    if (requestNumber !== setupRequest) return;
    byId("setup-message").hidden = true;
    byId("setup-content").hidden = false;
    byId("setup-dataset").textContent = setup.dataset || "Unavailable";
    if (setup.image_count) byId("setup-dataset").textContent += ` · ${setup.image_count} images`;
    byId("setup-detector").textContent = setup.detector || "Not used by this preset";
    byId("setup-steps").replaceChildren(...setup.steps.map((step) => element("li", step)));
    const checks = setup.checks.map(({label, state, detail}) => {
      const item = element("div", undefined, "readiness-item");
      const heading = element("div", undefined, "section-heading");
      const info = {ready: ["Available", "positive"], missing: ["Action needed", "negative"], pending: ["At launch", "review"]};
      heading.append(element("strong", label), chip(...info[state]));
      item.append(heading, element("p", detail, "muted"));
      return item;
    });
    byId("readiness").replaceChildren(...checks);
    const needsSetup = setup.checks.some(({state}) => state === "missing");
    start.disabled = setup.running || needsSetup;
    if (setup.running) byId("launch-error").textContent = "A pipeline run is already active.";
    else if (needsSetup) byId("launch-error").textContent = "Resolve the readiness items before starting.";
    connectionStatus("Local workspace", "online");
  } catch (error) {
    if (requestNumber !== setupRequest) return;
    byId("setup-message").hidden = false;
    byId("setup-message").textContent = error.message;
    connectionStatus("Unable to check setup", "error");
  } finally {
    if (requestNumber === setupRequest) check.disabled = false;
  }
}

async function initSetup() {
  try {
    const summary = await request("/api/runs");
    if (summary.canLaunch === false) {
      byId("new-tab").hidden = true;
      byId("setup-message").textContent = "Start runs from the host PC’s local workspace.";
      connectionStatus("LAN viewer", "online");
      return;
    }
    const limit = Number(params.get("limit"));
    if (params.has("upload")) {
      byId("limit").value = 1;
      byId("limit").readOnly = true;
    } else if (params.has("dataset")) {
      byId("limit").value = 10;
    } else if (Number.isInteger(limit) && limit >= 1 && limit <= 100) {
      byId("limit").value = limit;
    }
    const select = byId("preset");
    select.replaceChildren(...Object.entries(summary.presets).map(([key, label]) => new Option(label, key)));
    select.value = Object.hasOwn(summary.presets, params.get("preset")) ? params.get("preset") : "full";
    await checkSetup();
  } catch (error) {
    byId("setup-message").textContent = error.message;
    connectionStatus("Unable to check setup", "error");
  }
}

if (page === "history") {
  byId("run-search").addEventListener("input", showHistory);
  byId("refresh-history").addEventListener("click", loadHistory);
  loadHistory();
} else {
  byId("preset").addEventListener("change", checkSetup);
  byId("check-setup").addEventListener("click", checkSetup);
  byId("launch").addEventListener("submit", async (event) => {
    event.preventDefault();
    const start = byId("start");
    if (start.disabled) return;
    start.disabled = true;
    byId("preset").disabled = byId("check-setup").disabled = true;
    try {
      const launched = await request("/api/run", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({preset: byId("preset").value, limit: byId("limit").valueAsNumber,
                              upload: params.get("upload"), dataset: params.get("dataset"), model: params.get("model")}),
      });
      location.assign("/workspace?" + new URLSearchParams({run: `${launched.folder}/candidates`}));
    } catch (error) {
      byId("launch-error").textContent = error.message;
      byId("preset").disabled = byId("check-setup").disabled = start.disabled = false;
    }
  });
  initSetup();
}
