"use strict";

const byId = (id) => document.getElementById(id);
const node = (tag, className, text) => {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
};
const state = {
  run: new URLSearchParams(location.search).get("run"),
  payload: null,
  mode: "baseline",
  size: "all",
  group: null,
  caseId: null,
  focused: true,
  request: 0,
};
const format = new Intl.NumberFormat();
const percent = new Intl.NumberFormat(undefined, { style: "percent", maximumFractionDigits: 1 });
const labels = {
  horizontal_flip_fallback: "Flip fallback",
  horizontal_flip: "Horizontal flip",
  vertical_flip: "Vertical flip",
  rotate: "Rotation",
  gaussian_noise: "Noise",
  gaussian_blur: "Blur",
  local_attribute_change: "Local attribute",
  small: "Small",
  other: "Other",
};
const title = (value) => labels[value] || value.replaceAll("_", " ").replace(/^./, (character) => character.toUpperCase());
const objectName = (value, count) => {
  if (value === "people" || value === "person") return count === 1 ? "person" : "people";
  const name = value === "motor" ? "motorcycle" : value.replaceAll("_", " ");
  return name + (count === 1 ? "" : "s");
};
const failure = (item) => state.mode === "baseline" ? !item.matched : item.lost;
const cellKey = (className, column) => JSON.stringify([className, column]);
const caseLink = (id) => "/workspace?" + new URLSearchParams({ run: state.run, case: id });
let resizePair = new ResizeObserver((entries) => {
  for (const { target } of entries) target.layoutPair?.();
});

function runLabel(value) {
  const pieces = value.split("/");
  return pieces[0] === "workspace" ? "Run " + pieces[1] : pieces[0].replaceAll("-", " ");
}

function renderRunPicker(payload) {
  const picker = byId("overview-run");
  if (picker.dataset.choices !== JSON.stringify(payload.runs)) {
    picker.replaceChildren();
    for (const run of payload.runs) {
      const option = node("option", "", runLabel(run));
      option.value = run;
      picker.append(option);
    }
    if (!payload.runs.length) picker.append(node("option", "", "No detector runs"));
    picker.dataset.choices = JSON.stringify(payload.runs);
    picker.disabled = !payload.runs.length;
  }
  if (payload.run) picker.value = payload.run;
  byId("live-run").href = payload.run ? "/workspace?" + new URLSearchParams({ run: payload.run }) : "/workspace";
  byId("overview-new-run").hidden = !payload.canExport;
}

function stat(value, caption, tone, mode) {
  const item = node(mode ? "button" : "div", "overview-stat");
  if (tone) item.dataset.tone = tone;
  if (mode) {
    item.type = "button";
    item.dataset.resultMetric = mode;
    item.setAttribute("aria-pressed", String(state.mode === mode));
  }
  item.append(node("span", "", caption), node("strong", "", value));
  return item;
}

function renderMetrics(payload) {
  const objects = payload.cases.flatMap((record) => record.objects);
  const eligible = objects.filter((item) => item.eligible).length;
  const lost = objects.filter((item) => item.lost).length;
  const tested = format.format(payload.tested) + (payload.planned ? " / " + format.format(payload.planned) : "");
  byId("overview-metrics").replaceChildren(
    stat(tested, "Images tested", "accent"),
    stat(eligible ? format.format(lost) + " / " + format.format(eligible) : "—", "Lost after edit", "negative", "robustness"),
    stat(format.format(payload.cases.filter((record) => state.mode === "baseline" ? record.sourceReady : record.followUpReady).length),
      state.mode === "baseline" ? "Export-ready originals" : "Export-ready edits"),
  );
}

function failureGroups(mode = state.mode, size = state.size, combineSizes = false) {
  const map = new Map();
  for (const record of state.payload.cases) {
    for (const item of record.objects) {
      if (size === "small" && !item.small) continue;
      if (mode === "robustness" && !item.eligible) continue;
      const column = mode === "baseline" ? (combineSizes ? "all" : item.small ? "small" : "other") : record.operation;
      const key = cellKey(item.className, column);
      if (!map.has(key)) map.set(key, { key, className: item.className, column, total: 0, failures: 0, cases: new Map() });
      const group = map.get(key);
      group.total++;
      const failed = mode === "baseline" ? !item.matched : item.lost;
      if (failed) group.failures++;
      if (!group.cases.has(record.id)) group.cases.set(record.id, { record, items: [], failures: 0 });
      const entry = group.cases.get(record.id);
      entry.items.push(item);
      if (failed) entry.failures++;
    }
  }
  return map;
}

function originalMisses(record, className) {
  return record.objects.filter((item) => !item.matched && item.className === className
    && (state.size !== "small" || item.small));
}

function topFinding(map) {
  return [...map.values()].sort((left, right) =>
    right.failures - left.failures || right.total - left.total || left.key.localeCompare(right.key))[0];
}

function renderInsights(payload) {
  const count = format.format(payload.tested) + (payload.planned ? " of " + format.format(payload.planned) : "");
  byId("overview-coverage").textContent = count + (payload.tested === 1 && !payload.planned ? " image tested" : " images tested") +
    (payload.live ? " · Run in progress" : "");
  const original = topFinding(failureGroups("baseline", "all", true));
  const edited = topFinding(failureGroups("robustness", "all"));
  byId("baseline-insight").textContent = original?.failures
    ? "Most misses: " + title(objectName(original.className, 2))
    : original ? "No missed objects" : "Waiting for results";
  byId("baseline-insight-count").textContent = original?.failures
    ? format.format(original.failures) + " of " + format.format(original.total) + " labeled " + objectName(original.className, original.total) + " were missed."
    : original ? "YOLO detected all evaluated objects in the originals." : "Original-image results will appear here.";
  byId("robustness-insight").textContent = edited?.failures
    ? title(objectName(edited.className, edited.failures)) + " missed after " + title(edited.column).toLowerCase()
    : edited ? "No detections lost" : "Waiting for edited-image results";
  byId("robustness-insight-count").textContent = edited?.failures
    ? format.format(edited.failures) + " of " + format.format(edited.total) + " previously detected " +
      objectName(edited.className, edited.total) + (edited.failures === 1 ? " was missed." : " were missed.")
    : edited ? "YOLO kept every comparable detection after editing." : "This check needs a detection in the original and a valid edit.";
  for (const button of document.querySelectorAll("[data-mode]")) {
    button.setAttribute("aria-pressed", String(button.dataset.mode === state.mode));
  }
}

function renderRateChart(containerId, rows, mode, emptyText) {
  const chart = byId(containerId);
  chart.dataset.mode = mode;
  if (!rows.length) {
    chart.replaceChildren(node("p", "insight-chart-empty", emptyText));
    return;
  }
  chart.replaceChildren(...rows.map((row) => {
    const rate = row.total ? row.failures / row.total : 0;
    const button = node("button", "insight-chart-row");
    button.type = "button";
    button.setAttribute("aria-label", `${title(row.label)}: ${row.failures} of ${row.total}, ${percent.format(rate)}${row.total < 5 ? ", limited sample" : ""}. Open matching results.`);
    button.title = `${format.format(row.failures)} of ${format.format(row.total)} · ${percent.format(rate)}`
      + (row.total < 5 ? " · Fewer than 5 examples" : "");
    button.append(node("span", "chart-label", title(row.label)));
    const track = node("span", "chart-track");
    track.setAttribute("aria-hidden", "true");
    const bar = node("i", "chart-bar");
    bar.style.setProperty("--bar-width", `${rate * 100}%`);
    track.append(bar);
    button.append(track);
    const value = node("span", "chart-value", `${format.format(row.failures)}/${format.format(row.total)}`);
    value.append(node("small", "", percent.format(rate)));
    if (row.total < 5) value.append(node("small", "chart-sample", "◇ n<5"));
    button.append(value);
    button.addEventListener("click", () => openChartFinding(mode, row));
    return button;
  }));
}

function chartRows(mode) {
  const aggregate = new Map();
  for (const record of state.payload.cases) {
    if (mode === "robustness" && record.route === "horizontal_flip_fallback") continue;
    for (const item of record.objects) {
      if (mode === "robustness" && !item.eligible) continue;
      const label = mode === "baseline" ? item.className : record.operation;
      if (!aggregate.has(label)) aggregate.set(label, { label, failures: 0, total: 0 });
      const row = aggregate.get(label);
      row.total++;
      if (mode === "baseline" ? !item.matched : item.lost) row.failures++;
    }
  }
  return [...aggregate.values()]
    .filter((row) => row.total > 0)
    .sort((a, b) => b.failures - a.failures || (b.failures / b.total) - (a.failures / a.total)
      || b.total - a.total || a.label.localeCompare(b.label))
    .slice(0, 6);
}

function openChartFinding(mode, row) {
  state.mode = mode;
  state.size = "all";
  byId("result-size").value = "all";
  const groups = [...failureGroups(mode, "all").values()].filter((group) =>
    mode === "baseline" ? group.className === row.label : group.column === row.label);
  const group = groups.sort((a, b) => b.failures - a.failures || b.total - a.total)[0];
  state.group = group?.key || null;
  state.caseId = null;
  render();
  byId("featured-finding").scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "start" });
}

function renderCharts() {
  renderRateChart("class-chart", chartRows("baseline"), "baseline", "Class results will appear after YOLO tests originals.");
  renderRateChart("operation-chart", chartRows("robustness"), "robustness", "No selected edited pairs have been tested yet.");
}

function currentSelection(map, defaultGroup) {
  const group = map.get(state.group) || defaultGroup || topFinding(map);
  if (!group) return { cases: [] };
  const cases = [...group.cases.values()].filter((entry) => !group.failures || entry.failures)
    .sort((left, right) => right.failures - left.failures);
  const active = cases.find((entry) => entry.record.id === state.caseId) || cases[0];
  state.caseId = active.record.id;
  return { group, cases, active };
}

function renderMap(map, group) {
  const surface = byId("failure-map");
  const { scrollTop, scrollLeft } = surface;
  if (!map.size) {
    surface.replaceChildren(node("p", "map-key", "No eligible objects for this view yet."));
    return;
  }
  const all = [...map.values()];
  const columns = [...new Set(all.map((entry) => entry.column))].sort((a, b) =>
    Number(a === "horizontal_flip_fallback") - Number(b === "horizontal_flip_fallback") || title(a).localeCompare(title(b)));
  const classes = [...new Set(all.map((entry) => entry.className))].sort();
  const table = node("table", "failure-table");
  const heading = table.createTHead().insertRow();
  const corner = node("th", "", "Class");
  corner.scope = "col";
  heading.append(corner);
  for (const column of columns) {
    const header = node("th", "", title(column));
    header.scope = "col";
    heading.append(header);
  }
  const body = table.createTBody();
  for (const [rowIndex, className] of classes.entries()) {
    const row = body.insertRow();
    const header = node("th", "", title(className));
    header.scope = "row";
    row.append(header);
    for (const [colIndex, column] of columns.entries()) {
      const cell = row.insertCell();
      const key = cellKey(className, column);
      const value = map.get(key);
      if (!value) {
        cell.append(node("span", "unavailable-cell", "—"));
        cell.setAttribute("aria-label", "No comparable objects");
        continue;
      }
      const rate = value.failures / value.total;
      const label = state.mode === "baseline" ? "already missed" : "lost after edit";
      const button = node("button", "failure-cell", format.format(value.failures) + "/" + format.format(value.total));
      button.type = "button";
      button.dataset.cell = key;
      button.dataset.row = rowIndex;
      button.dataset.column = colIndex;
      button.setAttribute("aria-pressed", String(key === group?.key));
      button.setAttribute("aria-label", title(className) + ", " + title(column) + ": " + value.failures + " of " + value.total + " " + label);
      button.title = percent.format(rate) + " " + label;
      if (value.total < 5) {
        button.append(node("span", "", "◇"));
        button.title += " · limited sample";
      }
      if (value.failures) {
        const depth = (value.total < 5 ? .47 : 1) * Math.min(1, .25 + rate);
        button.style.setProperty("--cell-tone", "color-mix(in srgb, " +
          (state.mode === "baseline" ? "#8b6636" : "#9c514a") + " " + Math.round(depth * 100) + "%, #253536)");
      }
      cell.append(button);
    }
  }
  surface.replaceChildren(table);
  surface.scrollTop = scrollTop;
  surface.scrollLeft = scrollLeft;
}

function linkBoxes(id) {
  for (const box of byId("overview-pair").querySelectorAll(".overview-box")) {
    box.dataset.linked = String(Boolean(id) && id === box.dataset.object);
  }
}

function renderFrame(name, url, items, featured, view, scale) {
  const frame = node("figure", "overview-frame");
  const viewport = node("div", "overview-viewport");
  frame.append(node("figcaption", "", name), viewport);
  if (!url) {
    viewport.append(node("span", "overview-unavailable", "Image unavailable"));
    return frame;
  }
  const plate = node("div", "overview-plate");
  const image = node("img");
  image.alt = name + " detector evidence";
  viewport.append(plate);
  plate.append(image);
  for (const item of items) {
    const geometry = item[view];
    if (!geometry || !geometry.every(Number.isFinite)) continue;
    const [x, y, width, height] = geometry;
    const tone = view === "source" ? (item.matched ? "matched" : "missed")
      : (item.lost ? "lost" : item.followMatched ? "matched" : !item.matched ? "missed" : null);
    if (!tone) continue;
    const box = node("button", "overview-box");
    box.type = "button";
    box.dataset.object = item.id;
    box.dataset.tone = tone;
    box.dataset.featured = String(item.id === featured?.id);
    box.tabIndex = item.id === featured?.id ? 0 : -1;
    const confidence = view === "source" ? item.sourceConfidence : item.followUpConfidence;
    const boxLabel = title(item.className) + ": " + { matched: "matched", missed: "already missed", lost: "lost after edit" }[tone] +
      (confidence == null ? "" : " · " + percent.format(confidence) + " confidence");
    box.setAttribute("aria-label", boxLabel);
    box.title = boxLabel;
    box.style.left = (x - width / 2) * 100 + "%";
    box.style.top = (y - height / 2) * 100 + "%";
    box.style.width = width * 100 + "%";
    box.style.height = height * 100 + "%";
    if (item.id === featured?.id) {
      const tag = node("span", "overview-box-label", title(item.className));
      tag.setAttribute("aria-hidden", "true");
      box.append(tag);
    }
    box.addEventListener("pointerenter", () => linkBoxes(item.id));
    box.addEventListener("pointerleave", () => linkBoxes(null));
    box.addEventListener("focus", () => linkBoxes(item.id));
    box.addEventListener("blur", () => linkBoxes(null));
    box.addEventListener("click", () => linkBoxes(item.id));
    plate.append(box);
  }
  viewport.layoutPair = () => {
    const width = viewport.clientWidth;
    const height = viewport.clientHeight;
    if (!width || !height || !image.naturalWidth) return;
    const anchor = featured?.[view];
    const zoom = anchor ? scale : 1;
    const fit = Math.min(width / image.naturalWidth, height / image.naturalHeight);
    const imageWidth = image.naturalWidth * fit * zoom;
    const imageHeight = image.naturalHeight * fit * zoom;
    const position = (size, imageSize, center) => imageSize <= size ? (size - imageSize) / 2
      : Math.max(size - imageSize, Math.min(0, size / 2 - center * imageSize));
    Object.assign(plate.style, { width: imageWidth + "px", height: imageHeight + "px",
      left: position(width, imageWidth, anchor?.[0] ?? .5) + "px",
      top: position(height, imageHeight, anchor?.[1] ?? .5) + "px" });
  };
  image.addEventListener("load", viewport.layoutPair);
  image.addEventListener("error", () => {
    plate.hidden = true;
    viewport.append(node("span", "overview-unavailable", "Image unavailable"));
  });
  image.src = url;
  resizePair.observe(viewport);
  return frame;
}

function renderFeature(selection) {
  const { group, active } = selection;
  const pair = byId("overview-pair");
  resizePair.disconnect();
  if (!active) {
    byId("feature-title").textContent = "Waiting for comparable cases";
    byId("feature-count").textContent = "";
    byId("inspect-case").hidden = true;
    byId("focus-pair").hidden = true;
    byId("example-original-misses").hidden = true;
    pair.replaceChildren();
    return;
  }
  const { record, items } = active;
  const target = items.find(failure) || items[0];
  const name = objectName(group.className, 1);
  const baseline = state.mode === "baseline";
  if (state.mode === "baseline") {
    byId("feature-title").textContent = active.failures ? "Example: a missed " + name : "Example: a detected " + name;
    byId("feature-count").textContent = active.failures
      ? format.format(active.failures) + " of " + format.format(items.length) + " labeled " + objectName(group.className, items.length) + " missed in this image."
      : "YOLO detected all " + objectName(group.className, 2) + " in this selection for the image.";
  } else {
    const edit = record.parameters?.angle_degrees != null && record.operation === "rotate"
      ? "a " + record.parameters.angle_degrees + "° rotation" : "the " + title(group.column).toLowerCase();
    byId("feature-title").textContent = "Example: " + title(name) + (active.failures ? " lost after editing" : " detected in both images");
    byId("feature-count").textContent = active.failures
      ? "YOLO detected this " + name + " in the original and missed it after " + edit + "."
      : "YOLO detected this " + name + " before and after " + edit + ".";
  }
  const boxes = [target?.source, target?.followUp].filter(Boolean);
  const bounds = Math.max(.08, ...boxes.map((box) => Math.max(box[2], box[3])));
  const zoom = state.focused ? Math.max(1, Math.min(3.75, .28 / bounds)) : 1;
  pair.classList.toggle("overview-single", baseline);
  const misses = baseline ? [] : originalMisses(record, group.className);
  const visibleBoxes = [...(state.focused && target ? [target] : items), ...misses];
  const originalCount = byId("example-original-misses");
  originalCount.hidden = baseline;
  originalCount.textContent = format.format(misses.length) + " " + objectName(group.className, misses.length) + " already missed in this image";
  const frames = [renderFrame("Original image", record.original, visibleBoxes, target, "source", zoom)];
  if (!baseline) frames.push(renderFrame("Edited image", record.followUp, visibleBoxes, target, "followUp", zoom));
  pair.replaceChildren(...frames);
  byId("legend-after").hidden = baseline;
  const focus = byId("focus-pair");
  focus.hidden = !target;
  focus.setAttribute("aria-pressed", String(state.focused));
  focus.title = state.focused ? "Turn off focus to see the full scene" : "Zoom both images to the same object";
  const inspect = byId("inspect-case");
  inspect.hidden = false;
  inspect.href = caseLink(record.id);
}

function renderCaseStrip(selection) {
  const wrapper = byId("matching-cases");
  const count = selection.cases.length;
  byId("matching-count").textContent = count ? format.format(count) + (count === 1 ? " case" : " cases") : "";
  if (!selection.cases.length) {
    wrapper.replaceChildren(node("p", "map-key", "Cases will appear as tests finish."));
    return;
  }
  const priorScroll = wrapper.scrollTop;
  const buttons = selection.cases.map(({ record, failures }) => {
    const button = node("button", "case-thumbnail");
    button.type = "button";
    button.dataset.case = record.id;
    button.setAttribute("aria-pressed", String(record.id === state.caseId));
    const thumbs = node("span", "case-thumbnail-pair");
    for (const url of [record.original, record.followUp]) {
      const thumb = node(url ? "img" : "span");
      if (url) {
        thumb.src = url;
        thumb.alt = "";
        thumb.loading = "lazy";
      }
      thumbs.append(thumb);
    }
    const description = node("span");
    const baseline = state.mode === "baseline";
    description.append(node("strong", "", failures ? failures + (baseline ? " already missed" : " lost after edit") : baseline ? "No misses" : "No losses"));
    if (!baseline) {
      const missed = originalMisses(record, selection.group.className).length;
      description.append(node("span", "case-original-misses", format.format(missed) + " already missed"));
    }
    description.append(node("small", "", record.id));
    button.append(thumbs, description);
    return button;
  });
  wrapper.replaceChildren(...buttons);
  wrapper.scrollTop = priorScroll;
}

let selection = { cases: [] };
function render() {
  if (!state.payload) return;
  renderRunPicker(state.payload);
  renderMetrics(state.payload);
  renderInsights(state.payload);
  renderCharts();
  const any = state.payload.cases.length > 0;
  byId("overview-content").hidden = !any;
  const empty = byId("overview-empty");
  empty.hidden = any;
  if (!any) empty.textContent = state.payload.live
    ? "Detector results will appear as soon as the first comparison finishes."
    : "Choose a detector run with published results.";
  const map = failureGroups();
  const defaultGroup = state.mode === "baseline" ? topFinding(failureGroups("baseline", state.size, true)) : undefined;
  selection = currentSelection(map, defaultGroup);
  renderMap(map, selection.group);
  renderFeature(selection);
  renderCaseStrip(selection);
  byId("open-export").hidden = !state.payload.canExport;
  byId("open-export").disabled = !state.payload.canExport || !selection.cases.length;
  if (byId("export-modal").open) updateExport();
}

async function refresh() {
  const request = ++state.request;
  try {
    const query = state.run ? "?" + new URLSearchParams({ id: state.run }) : "";
    const headers = state.etag ? { "If-None-Match": state.etag } : {};
    const response = await fetch("/api/overview" + query, { cache: "no-store", headers });
    if (request !== state.request) return;
    const status = byId("results-connection");
    if (response.status === 304) {
      status.dataset.state = "online";
      status.lastElementChild.textContent = state.payload?.live ? "Run in progress" : "Workspace";
      return;
    }
    if (!response.ok) throw new Error("Results are unavailable");
    const payload = await response.json();
    if (request !== state.request) return;
    state.etag = response.headers.get("ETag");
    status.dataset.state = "online";
    status.lastElementChild.textContent = payload.live ? "Run in progress" : "Workspace";
    const key = JSON.stringify(payload);
    if (key !== state.last) {
      state.last = key;
      if (payload.run) state.run = payload.run;
      state.payload = payload;
      render();
    }
  } catch {
    if (request !== state.request) return;
    const status = byId("results-connection");
    status.dataset.state = "error";
    status.lastElementChild.textContent = "Disconnected";
    if (!state.payload) byId("overview-empty").textContent = "Couldn’t load detector results. Reconnecting…";
  }
}

function switchGroup(key, focus = false) {
  state.group = key;
  state.caseId = null;
  render();
  if (focus) [...byId("failure-map").querySelectorAll("[data-cell]")]
    .find((button) => button.dataset.cell === key)?.focus({ preventScroll: true });
}
byId("failure-map").addEventListener("click", (event) => {
  const button = event.target.closest("[data-cell]");
  if (button) switchGroup(button.dataset.cell, event.detail === 0);
});
byId("failure-map").addEventListener("keydown", (event) => {
  const current = event.target.closest("[data-cell]");
  const delta = { ArrowLeft: [0, -1], ArrowRight: [0, 1], ArrowUp: [-1, 0], ArrowDown: [1, 0] }[event.key];
  if (!current || !delta) return;
  event.preventDefault();
  const [row, column] = [Number(current.dataset.row), Number(current.dataset.column)];
  const [dy, dx] = delta;
  const matches = [...byId("failure-map").querySelectorAll("[data-cell]")].filter((button) => dy
    ? Number(button.dataset.column) === column && (Number(button.dataset.row) - row) * dy > 0
    : Number(button.dataset.row) === row && (Number(button.dataset.column) - column) * dx > 0);
  (dy + dx > 0 ? matches[0] : matches.at(-1))?.focus();
});
byId("matching-cases").addEventListener("click", (event) => {
  const button = event.target.closest("[data-case]");
  if (!button) return;
  state.group = selection.group?.key;
  state.caseId = button.dataset.case;
  render();
  if (event.detail === 0) [...byId("matching-cases").querySelectorAll("[data-case]")]
    .find((row) => row.dataset.case === state.caseId)?.focus({ preventScroll: true });
  else if (matchMedia("(max-width: 635px)").matches) byId("featured-finding").scrollIntoView({ block: "start" });
});
byId("focus-pair").addEventListener("click", () => {
  state.focused = !state.focused;
  renderFeature(selection);
});
byId("overview-run").addEventListener("change", () => {
  state.run = byId("overview-run").value;
  state.etag = null;
  state.group = state.caseId = null;
  state.mode = "baseline";
  state.size = byId("result-size").value = "all";
  history.replaceState(null, "", "/results?" + new URLSearchParams({ run: state.run }));
  refresh();
});
byId("result-size").addEventListener("change", () => {
  state.size = byId("result-size").value;
  switchGroup(null);
});
for (const button of document.querySelectorAll("[data-mode]")) button.addEventListener("click", () => {
  state.mode = button.dataset.mode;
  if (button.classList.contains("overview-insight")) state.size = byId("result-size").value = "all";
  switchGroup(null);
});
byId("overview-metrics").addEventListener("click", (event) => {
  const metric = event.target.closest("[data-result-metric]");
  if (!metric) return;
  state.mode = metric.dataset.resultMetric;
  switchGroup(null);
  if (event.detail === 0) byId("overview-metrics").querySelector('[aria-pressed="true"]')?.focus({ preventScroll: true });
});

function selectedExports() {
  return byId("export-scope").value === "current" ? selection.cases.filter(({ record }) => record.id === state.caseId) : selection.cases;
}
function updateExport() {
  const entries = selectedExports();
  const readyForTraining = ({ record }) => state.mode === "baseline" ? record.sourceReady : record.followUpReady;
  const ready = entries.filter(readyForTraining).length;
  byId("export-summary").textContent = format.format(entries.length) + " selected · " + format.format(ready) + " training-ready" +
    (ready < entries.length ? " · " + format.format(entries.length - ready) + " without verified export labels" : "");
  const training = byId("export-form").querySelector('[value="training"]');
  training.disabled = ready === 0;
  if (ready === 0 && training.checked) byId("export-form").querySelector('[value="findings"]').checked = true;
  const trainingExport = training.checked;
  byId("export-case-list").replaceChildren(...entries.map((entry) => {
    const row = node("li");
    row.append(node("span", "", entry.record.id), node("span", "",
      trainingExport && !readyForTraining(entry) ? "Labels unverified" : "Included"));
    return row;
  }));
  byId("download-results").disabled = !entries.length || byId("download-results").dataset.busy === "true";
}
byId("open-export").addEventListener("click", () => {
  byId("export-feedback").textContent = "";
  byId("export-modal").showModal();
  updateExport();
});
byId("export-form").addEventListener("change", updateExport);
byId("download-results").addEventListener("click", async () => {
  const button = byId("download-results");
  const feedback = byId("export-feedback");
  const kind = new FormData(byId("export-form")).get("format");
  button.dataset.busy = "true";
  button.textContent = "Preparing…";
  feedback.textContent = "";
  updateExport();
  try {
    const response = await fetch("/api/results-export", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ run: state.run, cases: selectedExports().map(({ record }) => record.id),
        mode: state.mode, className: selection.group?.className, small: state.size === "small" ||
          (state.mode === "baseline" && selection.group?.column === "small"),
        otherSizes: state.mode === "baseline" && selection.group?.column === "other", format: kind }) });
    if (!response.ok) {
      const message = await response.json().catch(() => ({}));
      throw new Error(message.error || "Download unavailable");
    }
    const url = URL.createObjectURL(await response.blob());
    const link = node("a");
    link.href = url;
    link.download = "metamorph-" + kind + (kind === "findings" ? ".csv" : ".zip");
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 10000);
    byId("export-modal").close();
  } catch (error) {
    feedback.textContent = error.message;
  } finally {
    button.dataset.busy = "false";
    button.textContent = "Download";
    updateExport();
  }
});

refresh();
setInterval(() => { if (!document.hidden) refresh(); }, 2800);
document.addEventListener("visibilitychange", () => { if (!document.hidden) refresh(); });
