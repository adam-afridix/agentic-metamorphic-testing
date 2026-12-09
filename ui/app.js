const byId = (id) => document.getElementById(id);
const run = byId("run");
const mask = byId("mask");
const boxes = byId("boxes");
const misses = byId("misses");
const imagePreview = byId("image-preview");
const previewContent = byId("image-preview-content");
const palette = getComputedStyle(document.documentElement);
const overlayColor = (variable) => palette.getPropertyValue(variable).trim();
const locationState = new URLSearchParams(location.search);
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
let selectedRun = locationState.get("run") || "";
let selectedCase = locationState.get("case") || "";
let followLive = !selectedCase;
let cases = [];
let job;
let jobRun;
let progress;
let modelCalls = [];
let configuredModels = [];
let canControlRun = false;
let stopRequestActive = false;
const modelNodes = new Map();
let lastStageRender = "";
let lastDockRender = "";
let expandedResult = "";
let activeModelNode;
let currentRefresh;
let previousResults = new Map();
let previousResultsRun;
let previousDockCase;
let recentOutcomeTimer;
let renderedVerdict;
let connectedModel;
let hubCase;
let showHubSource = false;
let comparisonCase;
let showFallback = false;
const cardContent = new WeakMap();

const editStages = ["segmentation", "code", "flux", "instruct"];
const validationStages = ["scenario-alignment", "clip-validation", "manipulation-verification", "logical-alignment", "validation-summary"];
const detectionStages = ["flux-box-proposals", "reviewed-follow-up", "detector-tests"];
const pipelineSteps = [
  ["source", "Source"], ["scene", "Scene analysis"], ["generate", "MR generation"],
  ["select", "MR selection"], ["edit", "Image edit"], ["validate", "Validation"], ["detect", "YOLO test"],
];
const statuses = {
  pass: ["Passed", "positive"], fail: ["Failed", "negative"],
  error: ["Error", "negative"], ready: ["Ready", "positive"],
  accepted: ["Accepted", "positive"], approved: ["Approved", "positive"], selected: ["Selected", "positive"],
  edited: ["Edited", "positive"], executed: ["Executed", "positive"],
  edit_failed: ["Edit failed", "negative"],
  satisfied: ["Satisfied", "positive"], potential_violation: ["Potential violation", "negative"],
  violated: ["Violated", "negative"], inconclusive: ["Inconclusive", "review"],
  needs_review: ["Unverified", "review"], unverified: ["Unverified", "review"],
  stale_validation: ["Stale validation", "review"],
  no_selection: ["No selection", "review"],
  pending: ["Awaiting checks", "live"], awaiting_detector: ["Waiting for YOLO", "live"],
  fallback_pending: ["Automatic recovery queued", "live"],
  testing: ["Testing", "live"], skipped: ["Skipped", "neutral"],
  not_tested: ["Not tested", "neutral"],
};
const stopStatuses = new Set(["error", "fail", "needs_review", "unverified", "no_selection", "stale_validation"]);

function element(tag, className, label) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (label !== undefined) node.textContent = label;
  return node;
}

function badge(node, status, fallback) {
  const [label, tone] = statuses[status] || [status?.replaceAll("_", " ") || fallback, "neutral"];
  node.dataset.tone = tone;
  node.textContent = label;
}

function animateOnce(node, className) {
  if (reducedMotion.matches) return;
  node.classList.remove(className);
  void node.offsetWidth;
  node.classList.add(className);
  node.addEventListener("animationend", () => node.classList.remove(className), { once: true });
}

function liveLabel(live) {
  const attempt = live?.stage?.match(/\((?:attempt|retry) (\d+)\/(\d+)\)/i);
  return attempt && Number(attempt[1]) > 1 ? `Retry ${attempt[1]} of ${attempt[2]}` : "Running";
}

function stoppingStage(current) {
  const advisory = ["clip-validation", "flux-box-proposals", "reviewed-follow-up"];
  const stopped = (current?.stages || []).filter(({ key, record }) =>
    !advisory.includes(key) && stopStatuses.has(record.status));
  return stopped.findLast(({ key }) => key !== "validation-summary") || stopped.at(-1);
}

function activeFullRun() {
  return selectedRun === jobRun && job?.exitCode === null && job.preset === "full";
}

function detectorStatus(current) {
  if (current?.detector?.status) return current.detector.status;
  if (!current) return "not_tested";
  const stopped = stoppingStage(current);
  if (activeFullRun()) {
    if (progress?.imageId === current.id && /YOLO|horizontal flip fallback/i.test(progress.stage || "")) return "testing";
    if (stopped) return job.detectorFallback ? "fallback_pending" : "skipped";
    return current.quality?.status === "pass" ? "awaiting_detector" : "pending";
  }
  return stopped ? "skipped" : "not_tested";
}

function detectorMark(node, status) {
  if (status === "satisfied") {
    node.dataset.symbol = "✓";
    node.dataset.mark = "pass";
  } else if (status === "potential_violation" || status === "violated") {
    node.dataset.symbol = "×";
    node.dataset.mark = "fail";
  } else {
    node.dataset.symbol = ["pending", "awaiting_detector", "fallback_pending", "testing"].includes(status) ? "…"
      : ["inconclusive", "error", "stale_validation"].includes(status) ? "!" : "–";
    node.dataset.mark = node.dataset.symbol === "!" ? "review" : "neutral";
  }
}

function detectorBadge(node, status) {
  const [label, tone] = statuses[status] || [status, "neutral"];
  node.dataset.tone = status === "error" ? "review" : tone;
  node.classList.add("detector-badge");
  const mark = element("i", "detector-mark");
  mark.setAttribute("aria-hidden", "true");
  detectorMark(mark, status);
  node.replaceChildren(mark, element("span", "", label));
}

function finishedOutcome(current) {
  if (current.detector?.status) return current.detector.status;
  if (activeFullRun() && job.detectorFallback) return;
  const stopped = stoppingStage(current);
  if (stopped) return stopped.record.status;
  const preset = job?.preset;
  const last = current.stages?.at(-1);
  if ((preset === "generate" && last?.key === "candidates")
      || (preset === "select" && last?.key === "selection")
      || (["code", "flux", "instruct"].includes(preset) && last?.key === "scenario-alignment")) {
    return last.record.status;
  }
  if (job?.exitCode !== null) return current.quality?.status;
}

function apiPath(path, params) {
  return path + "?" + new URLSearchParams(params);
}

async function request(path, options) {
  const response = await fetch(path, options);
  if (!response.ok) {
    const details = await response.json().catch(() => ({}));
    throw new Error(details.error || `Request failed (${response.status})`);
  }
  return response.json();
}

function updateUrl() {
  const params = new URLSearchParams();
  if (selectedRun) params.set("run", selectedRun);
  const followingActiveRun = followLive && selectedRun === jobRun && job?.exitCode === null;
  if (selectedCase && !followingActiveRun) params.set("case", selectedCase);
  history.replaceState(null, "", location.pathname + (params.size ? `?${params}` : ""));
  const results = byId("results-tab");
  if (results) results.href = selectedRun ? "/results?" + new URLSearchParams({ run: selectedRun }) : "/results";
}

function renderImage(area, url, label, missing, predictions, color, missed) {
  const key = JSON.stringify([url, label, missing, predictions, missed]);
  if (area.dataset.render === key) return;
  area.dataset.render = key;
  if (!url) {
    area.replaceChildren(element("span", "", missing));
    return;
  }
  const layer = element(area === previewContent ? "div" : "button", "image-layer");
  if (area !== previewContent) {
    layer.type = "button";
    layer.setAttribute("aria-label", `Enlarge ${label}`);
    layer.addEventListener("click", () => {
      byId("image-preview-title").textContent = label;
      renderImage(previewContent, url, label, missing, predictions, color, missed);
      imagePreview.showModal();
    });
  }
  const image = new Image();
  image.alt = label;
  layer.append(image);
  image.addEventListener("error", () => {
    if (area.dataset.render === key) area.replaceChildren(element("span", "", "Image unavailable"));
  });
  if (predictions?.length || missed?.length) {
    image.addEventListener("load", () => {
      const canvas = document.createElement("canvas");
      canvas.width = image.naturalWidth;
      canvas.height = image.naturalHeight;
      canvas.setAttribute("aria-hidden", "true");
      const context = canvas.getContext("2d");
      context.lineWidth = Math.max(2, canvas.width / 350);
      const ordinaryMisses = (missed || []).filter((box) => !box.edit_failure);
      const editFailures = (missed || []).filter((box) => box.edit_failure);
      for (const [items, stroke] of [[predictions, color], [ordinaryMisses, overlayColor("--missed-overlay")],
        [editFailures, overlayColor("--edit-failure-overlay")]]) {
        context.strokeStyle = stroke;
        for (const { box_xyxy_norm: box } of items || []) {
          if (box?.length !== 4 || !box.every(Number.isFinite)) continue;
          const [x1, y1, x2, y2] = box;
          context.strokeRect(x1 * canvas.width, y1 * canvas.height,
            (x2 - x1) * canvas.width, (y2 - y1) * canvas.height);
        }
      }
      layer.append(canvas);
    });
  }
  image.src = url;
  area.replaceChildren(layer);
}

function groupFor(stage) {
  if (!stage) return null;
  if (/yolo|grounding dino/i.test(stage)) return "detect";
  if (/alignment|validation|verification|clip|coherence|difference detection|logical/i.test(stage)) return "validate";
  if (/oneformer|segmentation|flux|instructpix|code transform|horizontal flip fallback|generation and editing reuse/i.test(stage)) return "edit";
  if (/selection|selected mr/i.test(stage)) return "select";
  if (/scene description/i.test(stage)) return "scene";
  if (/mr retrieval|generat/i.test(stage)) return "generate";
  if (/visdrone input/i.test(stage)) return "source";
  return null;
}

function groupForRecord(key) {
  if (key === "candidates") return "generate";
  if (key === "selection") return "select";
  if (editStages.includes(key)) return "edit";
  if (validationStages.includes(key)) return "validate";
  if (detectionStages.includes(key)) return "detect";
  return "";
}

function appliedMrLabel(current) {
  const recovered = current.detector?.test_route === "recovered_mr" ? current.detector.evaluated_mr : null;
  const fallback = current.detector?.test_route === "horizontal_flip_fallback";
  const edit = current.stages?.find(({ key, record }) =>
    ["code", "flux", "instruct"].includes(key) && ["executed", "edited"].includes(record.status));
  if (!edit && !recovered) return fallback && current.followUp
    ? "Horizontal flip fallback · selected edit not tested" : "";
  const stage = recovered ? {code_image: "code", flux_masked_edit: "flux", instruct_edit: "instruct"}[recovered.type] : edit.key;
  const type = { code: "Code edit", flux: "FLUX Fill", instruct: "InstructPix2Pix" }[stage];
  const operation = recovered ? recovered.parameters.operation
    : edit.record.operation || edit.record.parameters?.operation || current.mr?.parameters?.operation;
  const label = operation ? `${type} · ${operation[0].toUpperCase()}${operation.slice(1).replaceAll("_", " ")}` : type;
  return fallback ? `${label} · not tested` : label;
}

function renderPipelineSteps(current, live) {
  const steps = byId("pipeline-steps");
  const active = live?.running ? groupFor(live.stage) : null;
  const items = pipelineSteps.map(([id, label]) => {
    const records = (current?.stages || []).filter(({ key }) => groupForRecord(key) === id);
    const calls = modelCalls.filter(({ name }) => groupFor(name) === id);
    const hasDetails = Boolean(records.length || calls.length);
    let status = current ? "No record" : "—";
    let tone = "neutral";
    if (id === active) {
      status = liveLabel(live);
      tone = "live";
    } else if (id === "source" && current?.original) {
      status = "Loaded";
      tone = "positive";
    } else if (id === "edit" && !current?.selectedEdit
      && current?.detector?.test_route === "horizontal_flip_fallback" && current.followUp) {
      status = "Flip fallback";
      tone = "review";
    } else {
      const record = id === "detect" ? current?.detector
        : id === "validate" && current?.quality ? current.quality : records.at(-1)?.record;
      if (record) {
        [status, tone] = statuses[record.status] || ["Recorded", "neutral"];
      } else if (id === "detect" && current && activeFullRun()) {
        [status, tone] = statuses[detectorStatus(current)];
      } else if (calls.length) {
        [status, tone] = calls.at(-1).error ? statuses.error : ["Recorded", "positive"];
      } else if (live?.running) {
        status = "Waiting";
      }
    }
    return { id, label, status, tone, hasDetails };
  });
  const key = JSON.stringify(items);
  if (steps.dataset.render === key) return;
  steps.dataset.render = key;
  steps.replaceChildren(...items.map(({ id, label, status, tone, hasDetails }) => {
    const item = element("li");
    const step = element(hasDetails ? "button" : "span", "pipeline-step");
    step.dataset.tone = tone;
    step.dataset.group = id;
    if (id === active) step.setAttribute("aria-current", "step");
    step.append(element("strong", "", label), element("small", "", status));
    if (hasDetails) {
      step.type = "button";
      step.addEventListener("click", () => {
        const card = [...byId("stages").querySelectorAll("details[data-group]")]
          .filter((entry) => entry.dataset.group === id).at(-1);
        if (!card) return;
        card.open = true;
        card.focus({ preventScroll: true });
        card.scrollIntoView({ block: "nearest" });
      });
    }
    item.append(step);
    return item;
  }));
}

function drawActiveLink() {
  const link = byId("active-link");
  link.hidden = !activeModelNode;
  if (!activeModelNode) return;
  const orbit = byId("orbit").getBoundingClientRect();
  const hub = byId("hub").getBoundingClientRect();
  const node = activeModelNode.getBoundingClientRect();
  const centerX = hub.left + hub.width / 2;
  const centerY = hub.top + hub.height / 2;
  const x = node.left + node.width / 2 - centerX;
  const y = node.top + node.height / 2 - centerY;
  const length = Math.hypot(x, y);
  const dx = x / length;
  const dy = y / length;
  const edge = (rect) => Math.min(rect.width / (2 * Math.abs(dx)), rect.height / (2 * Math.abs(dy)));
  const start = edge(hub) + 1;
  const visibleLength = length - start - edge(node) - 1;
  link.hidden = visibleLength <= 0;
  if (link.hidden) return;
  link.style.left = `${centerX - orbit.left + dx * start}px`;
  link.style.top = `${centerY - orbit.top + dy * start}px`;
  link.style.width = `${visibleLength}px`;
  link.style.transform = `rotate(${Math.atan2(y, x)}rad)`;
}

function modelKey(model) {
  const name = model.replaceAll("\\", "/");
  const modelsFolder = name.lastIndexOf("/models/");
  return modelsFolder === -1 ? name : name.slice(modelsFolder + 1);
}

function modelLabel(model) {
  const name = model.split(/[\\/]/).at(-1);
  const parameters = name.match(/(?:^|[:-])(\d+(?:\.\d+)?b)(?:[-:]|$)/i)?.[1]?.toUpperCase();
  const size = parameters ? " " + parameters : "";
  if (/^qwen3-vl/i.test(name)) return "Qwen3-VL" + size;
  if (/^qwen3:/i.test(name)) return "Qwen3" + size;
  if (/kimi-linear/i.test(name)) return "Kimi Linear";
  if (/gemma-3/i.test(name)) return "Gemma 3" + size;
  if (/oneformer/i.test(name)) return "OneFormer";
  if (/flux\.1-fill/i.test(name)) return "FLUX.1 Fill";
  if (/instruct-pix2pix/i.test(name)) return "InstructPix2Pix";
  if (/^clip-/i.test(name)) return "CLIP";
  if (/grounding-dino/i.test(name)) return "Grounding DINO";
  if (/^yolo/i.test(name)) return "YOLO" + name.slice(4).replace(/\.pt$/i, "");
  return name;
}

function orbitSlots(count) {
  const sides = count >= 9 ? 2 : count >= 6 ? 1 : 0;
  const top = Math.ceil((count - 2 * sides) / 2);
  const bottom = count - top - 2 * sides;
  const row = (length, y) => Array.from({ length }, (_, index) => ({
    x: 100 * (index + .5) / length, y, width: Math.min(26, 94 / length),
  }));
  const column = (x) => Array.from({ length: sides }, (_, index) => ({
    x, y: sides === 1 ? 50 : 38 + 24 * index, width: 26,
  }));
  return [...row(top, 13), ...column(86), ...row(bottom, 87).reverse(), ...column(14).reverse()];
}

function renderModelNodes(live) {
  const entries = new Map(configuredModels.map(({ id, roles }) => [modelKey(id), { id, roles }]));
  const calls = new Map();
  for (const call of modelCalls) {
    if (!call.model) continue;
    const key = modelKey(call.model);
    if (!entries.has(key)) entries.set(key, { id: call.model, roles: [] });
    calls.set(key, call);
  }
  const activeKey = live?.running && live.model ? modelKey(live.model) : null;
  if (activeKey && !entries.has(activeKey)) entries.set(activeKey, { id: live.model, roles: [] });
  for (const [key, node] of modelNodes) {
    if (!entries.has(key)) {
      node.remove();
      modelNodes.delete(key);
    }
  }
  activeModelNode = undefined;
  const slots = orbitSlots(entries.size);
  for (const [index, [key, { id, roles }]] of [...entries].entries()) {
    const call = calls.get(key);
    const active = activeKey === key;
    let node = modelNodes.get(key);
    if (!node) {
      node = element("button", "orbit-node");
      node.type = "button";
      const face = element("span", "orbit-node-face");
      face.append(element("strong", "", modelLabel(id)), element("small"));
      node.append(face);
      node.addEventListener("click", () => {
        const cards = [...byId("stages").querySelectorAll("details[data-model]")];
        const card = cards.findLast((item) => item.dataset.model === key);
        if (!card) return;
        card.open = true;
        card.focus();
        card.scrollIntoView({ block: "nearest" });
      });
      modelNodes.set(key, node);
      byId("nodes").append(node);
    }
    const { x, y, width } = slots[index];
    node.style.left = x + "%";
    node.style.top = y + "%";
    node.style.setProperty("--card-width", width + "%");
    node.style.setProperty("--node-tilt", x < 50 ? "12deg" : "-12deg");
    node.dataset.state = active ? "live" : call?.error || call?.rejection ? "error" : call ? "recorded" : "idle";
    node.title = [id, ...roles].join(" · ");
    node.disabled = !call;
    node.querySelector("small").textContent = active ? liveLabel(live) : call?.error ? "Call error"
      : call?.rejection ? "Proposal rejected" : call ? "Called" : roles[0] || "Idle";
    if (active) activeModelNode = node;
  }
}
new ResizeObserver(drawActiveLink).observe(byId("orbit"));

function renderHubImage(current, followUp, followUpLabel) {
  const hub = byId("hub-image");
  const caseKey = JSON.stringify([selectedRun, current?.id]);
  if (hubCase !== caseKey) {
    hubCase = caseKey;
    showHubSource = false;
  }
  const paired = Boolean(current?.original && followUp);
  const showingFollowUp = Boolean(followUp && (!showHubSource || !paired));
  const currentImage = showingFollowUp ? followUp : current?.original;
  const swap = byId("swap-hub-image");
  swap.hidden = !paired;
  swap.textContent = showingFollowUp ? "Show source" : "Show follow-up";
  byId("hub").dataset.paired = String(paired);
  byId("hub-title").textContent = showingFollowUp ? followUpLabel : "Source image";
  const key = JSON.stringify([caseKey, currentImage, showingFollowUp]);
  if (hub.dataset.render === key) return;
  hub.dataset.render = key;
  if (!currentImage) {
    hub.replaceChildren(element("i"));
    return;
  }
  const image = new Image();
  image.alt = showingFollowUp ? "Follow-up image at the current pipeline step" : "Original image at the current pipeline step";
  image.addEventListener("load", () => {
    if (hub.dataset.render !== key) return;
    const previous = hub.querySelector("img:not(.image-outgoing)");
    const wipe = previous && hub.dataset.case === current.id && hub.dataset.run === selectedRun
      && previous.getAttribute("src") === current.original && showingFollowUp;
    hub.dataset.case = current.id;
    hub.dataset.run = selectedRun;
    hub.replaceChildren(image);
    if (previous && !reducedMotion.matches) {
      previous.className = wipe ? "image-outgoing image-wipe" : "image-outgoing image-crossfade";
      previous.alt = "";
      previous.setAttribute("aria-hidden", "true");
      hub.append(previous);
      previous.addEventListener("animationend", () => previous.remove(), { once: true });
    }
    drawActiveLink();
  }, { once: true });
  image.addEventListener("error", () => {
    if (hub.dataset.render === key) hub.replaceChildren(element("i"));
  }, { once: true });
  image.src = currentImage;
}

function renderOrbit(current, live, followUp, followUpLabel) {
  renderModelNodes(live);
  renderHubImage(current, followUp, followUpLabel);
  renderPipelineSteps(current, live);
  byId("pipeline-id").textContent = current?.id || "No image selected";
  const liveCaption = byId("hub-stage");
  liveCaption.textContent = live?.model ? modelLabel(live.model)
    : live?.stage || current?.stages.at(-1)?.name || "Select a case to inspect";
  liveCaption.title = live?.model || "";
  const status = byId("pipeline-status");
  status.textContent = live ? "Live" : current ? "Review" : "Waiting";
  status.dataset.tone = live ? "live" : "neutral";
  drawActiveLink();
  if (activeModelNode && activeModelNode !== connectedModel) {
    animateOnce(byId("active-link"), "connection-enter");
  }
  connectedModel = activeModelNode;
}

function renderOutputs(current, live) {
  const stages = current?.stages || [];
  const active = live?.running ? live : null;
  const caseKey = JSON.stringify([selectedRun, current?.id]);
  const key = JSON.stringify([caseKey, stages, modelCalls, current?.mask, current?.followUp,
    current?.missedBoxes, current?.oneFormerMissed, active?.stage, active?.model]);
  if (lastStageRender === key) return;
  const container = byId("stages");
  const sameCase = container.dataset.case === caseKey;
  const previous = new Map(sameCase ? [...container.querySelectorAll("[data-key]")]
    .map((card) => [card.dataset.key, card]) : []);
  lastStageRender = key;
  container.dataset.case = caseKey;
  const stop = stoppingStage(current);
  const cards = stages.map(({ key, name, record, image }) => {
    const card = element("details", "surface stage-card");
    card.dataset.key = key;
    card.dataset.group = groupForRecord(key);
    const isStop = stop?.key === key;
    const primaryEdit = ["code", "flux", "instruct"].includes(key);
    const fallback = current.detector?.test_route === "horizontal_flip_fallback";
    const recovered = current.detector?.test_route === "recovered_mr";
    const url = image || (!recovered && key === "segmentation" ? current.mask
      : primaryEdit && !fallback && !recovered ? current.followUp : null);
    const visuals = url ? [{ url, label: key === "segmentation" ? "Edit mask" : "Edited image" }] : [];
    if (key === "segmentation" && current.original && current.oneFormerMissed?.length) {
      visuals.push({ url: current.original, label: "Target OneFormer could not match", missed: current.oneFormerMissed });
    }
    if (key === "detector-tests") {
      if (current.original && Array.isArray(record.source_predictions)) {
        visuals.push({ url: current.original, label: "Source detections", boxes: record.source_predictions,
          missed: current.missedBoxes?.source });
      }
      if (current.followUp && Array.isArray(record.follow_up_predictions)) {
        const label = record.test_route === "horizontal_flip_fallback" ? "Follow-up detections · horizontal flip"
          : "Follow-up detections";
        visuals.push({ url: current.followUp, label, boxes: record.follow_up_predictions,
          missed: current.missedBoxes?.followUp });
      }
    }
    card.open = previous.get(key)?.open ?? Boolean(visuals.length);
    card.tabIndex = -1;
    const summary = element("summary", "", key === "selection" ? "Chosen MR" : name);
    const status = element("span", "badge");
    badge(status, record.status, "Recorded");
    summary.append(" ", status);
    const note = key === "selection"
      ? record.selected_mr?.gherkin || record.reason
      : record.reason || record.error || record.scene_description || record.selected_mr?.gherkin;
    if (isStop) {
      card.classList.add("stop-step");
      card.dataset.tone = status.dataset.tone;
      if (typeof note === "string") summary.append(element("span", "stop-reason", note));
    }
    card.append(summary);
    appendJourneyVisuals(card, visuals);
    if (!isStop && typeof note === "string") card.append(element("p", "muted", note));
    const payload = element("pre", "", JSON.stringify(record, null, 2));
    if (visuals.length) {
      const recordDetails = element("details", "journey-record");
      recordDetails.append(element("summary", "", "Recorded data"), payload);
      card.append(recordDetails);
    } else {
      card.append(payload);
    }
    cardContent.set(card, JSON.stringify([record, visuals, isStop]));
    return card;
  });
  for (const call of modelCalls) {
    const card = element("details", "surface stage-card model-step");
    card.dataset.key = call.url;
    card.dataset.model = call.model ? modelKey(call.model) : "";
    card.dataset.group = groupFor(call.name);
    const visuals = call.visuals || [];
    card.open = previous.get(card.dataset.key)?.open ?? Boolean(visuals.length);
    card.tabIndex = -1;
    const title = call.name.replace(/ for [\w-]+(?= \(attempt )/, "");
    const summary = element("summary", "", /^MR generation/i.test(title) && call.model
      ? modelLabel(call.model) + " · " + title : title);
    if (call.error || call.rejection) {
      const status = element("span", "badge");
      badge(status, "error");
      if (call.rejection) status.textContent = "Rejected";
      summary.append(" ", status);
    }
    const link = element("a", "", "Open recorded inputs and output ↗");
    link.href = call.url;
    link.target = "_blank";
    link.rel = "noopener";
    const preview = call.rejection || call.summary;
    if (!visuals.length && preview) {
      const excerpt = element("span", call.rejection ? "journey-summary journey-rejection" : "journey-summary", preview);
      summary.append(excerpt);
    }
    card.append(summary);
    appendJourneyVisuals(card, visuals);
    if (call.model) {
      const model = element("p", "muted", modelLabel(call.model));
      model.title = call.model;
      card.append(model);
    }
    card.append(link);
    if (call.error) card.append(element("p", "muted", call.error));
    if (call.rejection) card.append(element("p", "journey-rejection", call.rejection));
    cardContent.set(card, JSON.stringify(call));
    const firstStage = cards.findIndex((item) => item.dataset.group === card.dataset.group
      && !item.classList.contains("model-step"));
    if (firstStage === -1) cards.push(card);
    else cards.splice(firstStage, 0, card);
  }
  if (active) {
    const card = element("div", "surface stage-card model-step current-step");
    card.dataset.key = "active";
    const status = element("span", "badge", liveLabel(active));
    status.dataset.tone = "live";
    card.append(element("strong", "", active.stage), status);
    if (active.model) card.append(element("p", "muted", active.model));
    cardContent.set(card, JSON.stringify([active.stage, active.model]));
    cards.push(card);
  }
  if (!cards.length) {
    container.replaceChildren(element("p", "muted", "No stage output recorded yet."));
    return;
  }
  const scroll = sameCase ? container.scrollTop : 0;
  const followOutputs = sameCase && followLive && active && !container.querySelector("details[open]")
    && container.scrollHeight - container.clientHeight - scroll < 20;
  const ordered = cards.map((card) => {
    const prior = previous.get(card.dataset.key);
    if (prior && cardContent.get(prior) === cardContent.get(card)) return prior;
    if (sameCase && card.classList.contains("stop-step") && !prior?.classList.contains("stop-step")) {
      card.classList.add("stop-arrival");
    } else if (sameCase && !prior && card.dataset.key !== "active") {
      card.classList.add("output-arrival");
    }
    return card;
  });
  const keep = new Set(ordered);
  for (const child of [...container.children]) {
    if (!keep.has(child)) child.remove();
  }
  for (const [index, card] of ordered.entries()) {
    if (container.children[index] !== card) container.insertBefore(card, container.children[index] || null);
  }
  container.scrollTop = followOutputs ? container.scrollHeight : scroll;
}

function appendJourneyVisuals(card, visuals) {
  for (const { url, label, boxes, missed } of visuals) {
    const figure = element("figure", "journey-visual");
    const image = element("div", "image");
    const color = overlayColor(label === "Grounding DINO box proposals" ? "--source-overlay" : "--prediction-overlay");
    renderImage(image, url, label, "Image unavailable", boxes, color, missed);
    figure.append(image, element("figcaption", "", label));
    card.append(figure);
  }
}

function renderCase() {
  const live = progress && selectedCase === progress.imageId ? progress : null;
  const saved = cases.find(({ id }) => id === selectedCase);
  const current = live ? { id: live.imageId, original: live.original, stages: [], ...saved } : saved;
  const detector = current?.detector;
  const fallback = detector?.test_route === "horizontal_flip_fallback";
  const caseId = JSON.stringify([selectedRun, current?.id]);
  if (comparisonCase !== caseId) {
    comparisonCase = caseId;
    showFallback = false;
  }
  const canCompare = Boolean(fallback && current?.selectedEdit && current?.followUp);
  const showApplied = canCompare && !showFallback;
  const followUp = showApplied ? current.selectedEdit : current?.followUp;
  const followUpLabel = showApplied ? "Applied edit" : fallback ? "Horizontal-flip fallback"
    : detector?.test_route === "recovered_mr" ? "Recovered edit" : "Follow-up";
  const pairDetector = showApplied ? current?.primaryDetector : detector;
  const missed = showApplied ? null : current?.missedBoxes;
  const outcome = detectorStatus(current);
  const pairStatus = showApplied ? pairDetector?.status : outcome;
  byId("pair-choice").hidden = !canCompare;
  byId("view-selected-edit").setAttribute("aria-pressed", String(showApplied));
  byId("view-fallback").setAttribute("aria-pressed", String(!showApplied));
  byId("follow-caption").textContent = followUpLabel;
  const note = byId("pair-note");
  const selectedFailure = detector?.primary_test?.status === "edit_failed" ? detector.primary_test : null;
  note.textContent = showApplied
    ? (selectedFailure ? `Selected edit failed validation: ${selectedFailure.reason}`
      : pairStatus === "inconclusive" ? `YOLO inconclusive · ${pairDetector.reason}`
      : pairDetector?.reason || "No YOLO verdict was recorded for this edit.")
    : canCompare ? `${selectedFailure ? `Selected edit failed validation: ${selectedFailure.reason}. ` : ""}`
      + `Horizontal-flip fallback · ${statuses[outcome]?.[0] || "Verdict pending"}: ${detector?.reason || ""}` : "";
  note.hidden = !note.textContent;
  mask.parentElement.hidden = !current?.mask;
  boxes.parentElement.hidden = !pairDetector?.source_predictions && !pairDetector?.follow_up_predictions;
  misses.parentElement.hidden = !missed?.source.length && !missed?.followUp.length;
  renderImage(byId("original"), current?.original, "Original source image", "No source image recorded",
    boxes.checked && pairDetector?.source_predictions, overlayColor("--prediction-overlay"),
    misses.checked && missed?.source);
  const showMask = mask.checked && current?.mask;
  byId("follow-up").classList.toggle("mask-preview", Boolean(showMask));
  renderImage(byId("follow-up"), showMask || followUp, showMask ? "Prepared edit mask" : followUpLabel,
    "No follow-up recorded", !showMask && boxes.checked && pairDetector?.follow_up_predictions,
    overlayColor("--prediction-overlay"), !showMask && misses.checked && missed?.followUp);
  badge(byId("quality"), current?.quality?.status, "Not recorded");
  detectorBadge(byId("detector"), outcome);
  const mark = byId("follow-verdict");
  mark.hidden = !(followUp && !showMask && ["satisfied", "potential_violation", "violated"].includes(pairStatus));
  if (!mark.hidden) {
    detectorMark(mark, pairStatus);
    mark.setAttribute("role", "img");
    mark.setAttribute("aria-label", statuses[pairStatus][0]);
    mark.title = statuses[pairStatus][0];
  }
  const stopped = stoppingStage(current);
  const reason = selectedFailure
    ? `Selected edit failed validation: ${selectedFailure.reason}. Horizontal-flip fallback result: ${detector?.reason || "not recorded"}`
    : detector?.reason || current?.quality?.reason
    || stopped?.record.reason || stopped?.record.error;
  const routeLabel = fallback ? "Horizontal-flip fallback"
    : detector?.test_route === "recovered_mr" ? "Recovered edit" : "";
  byId("verdict-reason").textContent = typeof reason === "string"
    ? (routeLabel ? `${routeLabel} · ${reason}` : reason) : "";
  byId("verdict-reason").hidden = !byId("verdict-reason").textContent;
  const verdictCard = byId("verdict-card");
  const result = detector?.status || stopped?.record.status || current?.quality?.status;
  verdictCard.dataset.tone = statuses[result]?.[1] || "neutral";
  if (result && renderedVerdict?.id === caseId && renderedVerdict?.result !== result) {
    animateOnce(verdictCard, "verdict-arrival");
  }
  renderedVerdict = { id: caseId, result };
  byId("iteration").textContent = current?.iteration ? `Iteration ${current.iteration}` : "";
  renderOrbit(current, live, followUp, followUpLabel);
  renderOutputs(current, live);
}

function renderDock() {
  const historyCases = progress?.imageId && !cases.some(({ id }) => id === progress.imageId)
    ? [...cases, { id: progress.imageId }] : cases;
  const outcomes = new Map(historyCases.map((current) => [current.id, finishedOutcome(current)]));
  const key = JSON.stringify([selectedRun, selectedCase, expandedResult, progress?.imageId,
    historyCases.map((current) =>
      [current.id, detectorStatus(current), current.quality?.status, outcomes.get(current.id), appliedMrLabel(current)])]);
  if (lastDockRender === key) return;
  lastDockRender = key;
  const handoff = previousResultsRun === selectedRun && previousDockCase !== selectedCase && followLive;
  const arrivals = previousResultsRun === selectedRun
    ? new Map([...outcomes].filter(([id, outcome]) => outcome && outcome !== previousResults.get(id)))
    : new Map();
  previousResults = outcomes;
  previousResultsRun = selectedRun;
  previousDockCase = selectedCase;
  const rail = byId("result-cases");
  const track = byId("cases");
  const railScroll = rail.scrollTop;
  const evidence = byId("case-evidence");
  const focused = document.activeElement;
  const focusId = focused?.dataset.id;
  const focusInRail = rail.contains(focused);
  const focusInTrack = track.contains(focused);
  const rows = [];
  const steps = [];
  for (const [index, current] of historyCases.entries()) {
    const { id, detector } = current;
    const imageLabel = `Image ${String(index + 1).padStart(2, "0")}`;
    const live = id === progress?.imageId;
    const outcomeStatus = detectorStatus(current);
    const status = statuses[outcomeStatus]?.[0] || outcomeStatus;
    const arrived = arrivals.get(id);
    const row = element("div", "result-row");
    const trigger = element("button", "result-trigger");
    const expanded = id === selectedCase && id === expandedResult;
    trigger.type = "button";
    trigger.dataset.id = id;
    trigger.setAttribute("aria-expanded", String(expanded));
    if (id === selectedCase) trigger.setAttribute("aria-controls", "case-evidence");
    const outcome = element("span", "badge");
    detectorBadge(outcome, outcomeStatus);
    if (detector?.test_route === "horizontal_flip_fallback") {
      const routeNote = `YOLO verdict is for the horizontal-flip fallback. The selected edit was not tested. ${detector.primary_test?.reason || ""}`.trim();
      const label = outcome.querySelector("span");
      if (label) label.textContent += " · flip";
      outcome.title = routeNote;
      outcome.setAttribute("aria-label", routeNote);
    }
    if (arrived) {
      row.dataset.tone = statuses[arrived]?.[1] || "neutral";
      row.classList.add("verdict-arrival");
      if (followLive && id !== selectedCase) showRecentOutcome(imageLabel, arrived, Boolean(detector?.status));
    }
    const chevron = element("span", "result-chevron", expanded ? "▾" : "›");
    chevron.setAttribute("aria-hidden", "true");
    const title = element("span", "result-title");
    title.append(element("strong", "", imageLabel));
    const mrLabel = appliedMrLabel(current);
    if (mrLabel) title.append(element("small", "result-mr", mrLabel));
    if (detector?.primary_test?.status === "edit_failed") {
      title.append(element("small", "result-mr result-edit-status", "Selected edit failed"));
    }
    trigger.append(title, outcome, chevron);
    trigger.addEventListener("click", () => {
      if (id === selectedCase && expandedResult === id) {
        expandedResult = "";
        renderDock();
      } else if (id === selectedCase) {
        expandedResult = id;
        renderDock();
      } else {
        chooseCase(id);
      }
    });
    row.append(trigger);
    if (expanded) {
      const subtitle = element("p", "result-source", id);
      const comparison = element("div", "result-evidence");
      comparison.append(subtitle, evidence);
      row.append(comparison);
    }
    rows.push(row);
    const step = element("button", "case-card", String(index + 1).padStart(2, "0"));
    step.type = "button";
    step.dataset.id = id;
    step.title = `${id} · ${status}`;
    step.setAttribute("aria-label", `${imageLabel}, ${status}`);
    step.setAttribute("aria-pressed", String(id === selectedCase));
    if (id === selectedCase && handoff) step.classList.add("handoff-arrival");
    if (live) step.dataset.live = "true";
    step.addEventListener("click", () => chooseCase(id));
    steps.push(step);
  }
  evidence.hidden = !expandedResult || expandedResult !== selectedCase;
  if (evidence.hidden) byId("log-panel").before(evidence);
  rail.replaceChildren(...(rows.length ? rows : [element("p", "muted", "Recorded cases will appear here.")]));
  track.replaceChildren(...(steps.length ? steps : [element("p", "muted", "Recorded cases will appear here.")]));
  rail.scrollTop = railScroll;
  const selected = steps.find((step) => step.dataset.id === selectedCase);
  if (selected) {
    const trackBounds = track.getBoundingClientRect();
    const selectedBounds = selected.getBoundingClientRect();
    const left = track.scrollLeft + selectedBounds.left + selectedBounds.width / 2 - trackBounds.left - trackBounds.width / 2;
    track.scrollTo({ left, behavior: handoff && !reducedMotion.matches ? "smooth" : "instant" });
    if (handoff) {
      const row = rail.querySelector('[aria-expanded="true"]')?.getBoundingClientRect();
      const bounds = rail.getBoundingClientRect();
      if (row && (row.top < bounds.top || row.bottom > bounds.bottom)) {
        rail.scrollTo({ top: railScroll + row.top - bounds.top, behavior: reducedMotion.matches ? "instant" : "smooth" });
      }
    }
  }
  if (focusId && (focusInRail || focusInTrack)) {
    const buttons = focusInRail ? rail.querySelectorAll("button") : steps;
    [...buttons].find((button) => button.dataset.id === focusId)?.focus({ preventScroll: true });
  }
}

function showRecentOutcome(imageLabel, outcome, detector) {
  const banner = byId("recent-outcome");
  const [label, tone] = statuses[outcome] || [outcome, "neutral"];
  banner.dataset.tone = tone;
  banner.textContent = `${imageLabel} · ${detector ? label : `${label} · YOLO not tested`}`;
  banner.hidden = false;
  animateOnce(banner, "verdict-arrival");
  clearTimeout(recentOutcomeTimer);
  recentOutcomeTimer = setTimeout(() => { banner.hidden = true; }, 2600);
}

function duration(seconds) {
  const minutes = Math.floor(seconds / 60);
  return `${minutes}m ${String(seconds % 60).padStart(2, "0")}s`;
}

function renderMetrics() {
  const currentJob = selectedRun && selectedRun === jobRun ? job : null;
  const failedStatuses = ["potential_violation", "violated"];
  const verdicts = ["satisfied", ...failedStatuses, "inconclusive"];
  const tested = cases.filter(({ detector }) =>
    verdicts.includes(detector?.status) ||
    (Array.isArray(detector?.source_predictions) && Array.isArray(detector?.follow_up_predictions)));
  byId("passed-count").textContent = tested.filter(({ detector }) => detector.status === "satisfied").length;
  byId("failed-count").textContent = tested.filter(({ detector }) => failedStatuses.includes(detector.status)).length;
  byId("tested-count").textContent = tested.length;
  const inconclusive = tested.filter(({ detector }) => detector.status === "inconclusive").length;
  byId("inconclusive-count").hidden = inconclusive === 0;
  byId("inconclusive-count").textContent = `${inconclusive} inconclusive`;
  const waitingForDetector = activeFullRun() && !tested.length
    && !/YOLO|horizontal flip fallback/i.test(currentJob?.progress?.stage || "");
  const jobStatus = currentJob?.stopping ? "Stopping run"
    : currentJob?.stopRequested && currentJob.exitCode !== null ? "Run stopped"
    : waitingForDetector ? "Preparing the current batch for YOLO"
    : currentJob?.exitCode === null ? "Pipeline running"
    : currentJob ? (currentJob.exitCode === 0 ? "Run complete" : `Run exited with code ${currentJob.exitCode}`)
    : selectedRun ? "Saved run" : "";
  byId("job-status").textContent = currentJob ? `${jobStatus} · ${duration(currentJob.elapsed)}` : jobStatus;
  const stopButton = byId("stop-run");
  const activeJob = job && job.exitCode === null;
  stopButton.hidden = !canControlRun || !activeJob;
  stopButton.disabled = stopRequestActive || Boolean(job?.stopping);
  stopButton.textContent = stopRequestActive || job?.stopping ? "Stopping…" : "Stop run";
  byId("log-panel").hidden = !currentJob;
  if (currentJob) byId("log").textContent = currentJob.log || "Waiting for pipeline output…";
  const followButton = byId("follow");
  const liveId = job?.progress?.imageId === "unassigned" ? "" : job?.progress?.imageId;
  const liveIndex = cases.findIndex(({ id }) => id === liveId);
  const liveNumber = selectedRun === jobRun && liveId
    ? String(liveIndex === -1 ? cases.length + 1 : liveIndex + 1).padStart(2, "0") : "";
  followButton.hidden = !job || job.exitCode !== null || (selectedRun === jobRun && followLive);
  followButton.textContent = liveNumber ? `Follow live · Image ${liveNumber}` : "Follow live";
  followButton.title = liveId || "";
}

function chooseCase(id) {
  selectedCase = id;
  expandedResult = id;
  followLive = false;
  byId("recent-outcome").hidden = true;
  modelCalls = [];
  updateUrl();
  renderCase();
  renderDock();
  renderMetrics();
  refresh();
}

function updateRunOptions(runs) {
  const key = JSON.stringify(runs);
  if (run.dataset.options !== key) {
    run.dataset.options = key;
    run.replaceChildren(...runs.map((id) => new Option(id, id)));
    if (!runs.length) run.append(new Option("No saved runs", ""));
  }
  run.disabled = !runs.length;
  run.value = selectedRun;
}

async function refreshWorkspace() {
  try {
    const summary = await request("/api/runs");
    const previousJobRun = jobRun;
    job = summary.job;
    canControlRun = summary.canLaunch !== false && summary.canStop === true;
    jobRun = job && (summary.runs.find((id) => id.startsWith(job.folder + "/"))
      || `${job.folder}/candidates`);
    const runs = [...new Set([...(jobRun ? [jobRun] : []), ...summary.runs])];
    if (!runs.includes(selectedRun) || (followLive && selectedRun === previousJobRun)) {
      selectedRun = jobRun || runs[0] || "";
    }
    updateRunOptions(runs);
    const requestedRun = selectedRun;
    const nextCases = summary.runs.includes(requestedRun) ? await request(apiPath("/api/run", { id: requestedRun })) : [];
    if (requestedRun !== selectedRun) return;
    cases = nextCases;
    const previousCase = selectedCase;
    progress = selectedRun === jobRun && job.exitCode === null && job.progress?.imageId !== "unassigned"
      ? job.progress : null;
    if (followLive && progress?.imageId) selectedCase = progress.imageId;
    else if (!cases.some(({ id }) => id === selectedCase) && selectedCase !== progress?.imageId) {
      selectedCase = followLive && selectedRun === jobRun ? cases.at(-1)?.id : cases[0]?.id;
    }
    if (selectedCase !== previousCase || lastDockRender === "") expandedResult = selectedCase;
    const requestedCase = selectedCase;
    const nextCalls = requestedCase && summary.reports?.[requestedRun]
      ? await request(apiPath("/api/calls", { id: requestedRun, image: requestedCase })) : [];
    if (requestedRun !== selectedRun || requestedCase !== selectedCase) return;
    modelCalls = nextCalls;
    const report = byId("report");
    report.hidden = !summary.reports?.[selectedRun];
    if (!report.hidden) report.href = summary.reports[selectedRun];
    byId("new-run").hidden = summary.canLaunch === false;
    byId("new-tab").hidden = summary.canLaunch === false;
    byId("connection").dataset.state = "online";
    byId("connection").lastElementChild.textContent = summary.canLaunch === false ? "LAN viewer" : "Local workspace";
    renderCase();
    renderDock();
    renderMetrics();
    updateUrl();
  } catch (error) {
    byId("connection").dataset.state = "error";
    byId("connection").lastElementChild.textContent = error.message;
  }
}

function refresh() {
  if (!currentRefresh) currentRefresh = refreshWorkspace().finally(() => { currentRefresh = null; });
  return currentRefresh;
}

run.addEventListener("change", async () => {
  selectedRun = run.value;
  selectedCase = "";
  expandedResult = "";
  followLive = selectedRun === jobRun;
  byId("recent-outcome").hidden = true;
  await currentRefresh;
  refresh();
});
byId("follow").addEventListener("click", async () => {
  selectedRun = jobRun;
  followLive = true;
  await currentRefresh;
  refresh();
});
byId("stop-run").addEventListener("click", async () => {
  if (stopRequestActive || !canControlRun || !job || job.exitCode !== null) return;
  stopRequestActive = true;
  renderMetrics();
  try {
    await request("/api/stop", {method: "POST", headers: {"Content-Type": "application/json"}, body: "{}"});
    await refresh();
  } catch (error) {
    byId("job-status").textContent = error.message;
  } finally {
    stopRequestActive = false;
    renderMetrics();
  }
});
mask.addEventListener("change", renderCase);
boxes.addEventListener("change", renderCase);
misses.addEventListener("change", renderCase);
for (const [id, fallbackView] of [["view-selected-edit", false], ["view-fallback", true]]) {
  byId(id).addEventListener("click", () => {
    showFallback = fallbackView;
    mask.checked = false;
    renderCase();
  });
}
byId("swap-hub-image").addEventListener("click", () => {
  showHubSource = !showHubSource;
  renderCase();
});
refresh();
request("/api/models").then((models) => {
  configuredModels = models;
  renderCase();
}).catch(() => {});
setInterval(refresh, 1800);
