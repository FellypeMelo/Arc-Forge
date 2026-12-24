const HIST_KEY = "arc_forge_prompt_history_v2";
const CIVITAI_KEY_STORAGE = "arc_forge_civitai_api_key";
const GATEWAY_TOKEN_STORAGE = "arc_forge_api_token";
const getGatewayToken = () => localStorage.getItem(GATEWAY_TOKEN_STORAGE) || "";
const withTokenQuery = (url) => {
  const tok = getGatewayToken().trim();
  if (!tok) return url;
  const sep = url.includes("?") ? "&" : "?";
  return `${url}${sep}token=${encodeURIComponent(tok)}`;
};
const VIEW_ORDER = { studio: 0, styles: 1, gallery: 2, civitai: 3 };
const RATIO_LABELS = { "1:1": "Square", "16:9": "Wide", "9:16": "Tall", "4:3": "Classic", "3:2": "Photo" };
const TIER_LABELS = { 512: "Draft", 1024: "1K", 2048: "2K", 4096: "4K" };
const BOX_COLORS = ["#38bdf8", "#22c55e", "#f59e0b", "#ec4899", "#a855f7"];
const STYLE_GRADIENTS = [
  ["#0f172a", "#1e3a5f", "#38bdf8"],
  ["#1e1b4b", "#4c1d95", "#2dd4bf"],
  ["#1c1917", "#78350f", "#f59e0b"],
  ["#09090b", "#3f3f46", "#e4e4e7"],
  ["#064e3b", "#0f766e", "#38bdf8"],
  ["#2e1065", "#9d174d", "#fb7185"],
];

const $ = (id) => document.getElementById(id);
const $$ = (sel) => document.querySelectorAll(sel);
const on = (id, ev, fn) => $(id).addEventListener(ev, fn);
const svgIcon = (name, sm = false) =>
  `<svg class="ic${sm ? " ic-sm" : ""}" aria-hidden="true"><use href="#ic-${name}"/></svg>`;
const prefersReducedMotion = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;

const esc = (s) =>
  String(s ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");

const state = {
  view: "studio",
  models: [],
  loras: [],
  upscalers: [],
  recipes: { recipes: {}, shared_dependencies: {} },
  activeLoras: [],
  lastImageB64: null,
  lastSeed: null,
  lastMeta: null,
  ratio: "1:1",
  sizeTier: 1024,
  quality: "auto",
  hiresScale: 1,
  hiresDenoise: 0.42,
  batchSize: 1,
  batchCount: 1,
  lastBatchImages: [],
  civitaiSource: "civitai.com",
  civitaiType: "All",
  civitaiPage: 1,
  civitaiCursors: [null],
  civitaiNextCursor: null,
  civitaiNsfw: false,
  civitaiItems: [],
  civitaiDownloads: [],
  civitaiDetail: null,
  civitaiPollTimer: null,
  stylesFilter: "all",
  manualSteps: false,
  manualCfg: false,
  manualProfile: false,
  manualSampler: false,
  workerOnline: false,
  workerEnabled: false,
  isPreviewDemo: false,
  demoSeeded: false,
  demoAbort: false,
  isGenerating: false,
  livePreviewActive: false,
  editorActive: false,
  canvasMode: "inpaint",
  hasBgImage: false,
  hasMaskStrokes: false,
  mossBoxes: [],
  galleryItems: [],
  sampleItems: [],
  lightboxIndex: -1,
  deleteArmed: false,
  deleteTimer: null,
  slideTimer: null,
  openPopoverId: null,
  activeAnchorEl: null,
  settingsOpen: false,
  eventSource: null,
  eventReconnectTimer: null,
  jobEventSource: null,
  jobs: [],
  presets: [],
  activePresetName: null,
};

// ---------- Motion & Layer Helpers ----------
const hideTimers = new WeakMap();

function cancelHide(el) {
  const t = hideTimers.get(el);
  if (t) clearTimeout(t);
  hideTimers.delete(el);
}

function showLayer(el, delayMs = 0) {
  cancelHide(el);
  el.classList.remove("hidden");
  requestAnimationFrame(() => el.classList.add("is-open"));
  return delayMs;
}

function hideLayer(el, ms = 360) {
  cancelHide(el);
  el.classList.remove("is-open");
  const t = setTimeout(() => {
    el.classList.add("hidden");
    hideTimers.delete(el);
  }, ms);
  hideTimers.set(el, t);
}

function syncSegThumb(group) {
  if (!group) return;
  const thumb = group.querySelector(".seg-thumb");
  const active = group.querySelector(".seg-btn.active");
  if (!thumb || !active || active.offsetWidth === 0) return;
  thumb.style.width = `${active.offsetWidth}px`;
  thumb.style.transform = `translateX(${active.offsetLeft}px)`;
}

function syncAllThumbs() {
  $$(".seg-group").forEach(syncSegThumb);
}

function bindLiquidSheen() {
  const card = $("composer-card");
  if (!card || !window.matchMedia("(pointer: fine)").matches || prefersReducedMotion()) return;
  let raf = 0;
  let lastE = null;
  card.addEventListener("pointermove", (e) => {
    lastE = e;
    if (raf) return;
    raf = requestAnimationFrame(() => {
      raf = 0;
      if (!lastE) return;
      const r = card.getBoundingClientRect();
      card.style.setProperty("--mx", `${Math.round(lastE.clientX - r.left)}px`);
      card.style.setProperty("--my", `${Math.round(lastE.clientY - r.top)}px`);
    });
  });
}

function toast(msg, isError = false) {
  const el = document.createElement("div");
  el.className = `toast${isError ? " error" : ""}`;
  el.textContent = msg;
  $("toast-container").appendChild(el);
  setTimeout(() => {
    el.classList.add("toast-out");
    setTimeout(() => el.remove(), 260);
  }, 3400);
}

async function apiJson(url, opts = {}) {
  const headers = { "Content-Type": "application/json", ...(opts.headers || {}) };
  const tok = getGatewayToken().trim();
  if (tok && !headers.Authorization) headers.Authorization = `Bearer ${tok}`;
  const res = await fetch(url, {
    ...opts,
    headers,
  });
  if (!res.ok) {
    const txt = await res.text().catch(() => "");
    throw new Error(txt ? `${res.status}: ${txt}` : `Request failed (${res.status})`);
  }
  return res.json();
}

// ---------- E2E View Switcher (Studio <-> Styles <-> Gallery) ----------
function switchView(target) {
  if (!(target in VIEW_ORDER)) return;
  if (state.view === target) return;
  closePopovers();
  closeSettingsDrawer();

  const goingForward = VIEW_ORDER[target] > VIEW_ORDER[state.view];
  const outgoing = $(`view-${state.view}`);
  const incoming = $(`view-${target}`);

  state.view = target;
  document.body.dataset.view = target;

  $$("#nav-tabs .seg-btn").forEach((b) => {
    const active = b.dataset.view === target;
    b.classList.toggle("active", active);
    b.setAttribute("aria-selected", String(active));
  });
  syncSegThumb($("nav-tabs"));

  cancelHide(incoming);
  cancelHide(outgoing);
  incoming.dataset.dir = goingForward ? "right" : "left";
  incoming.classList.remove("hidden", "is-active");
  incoming.getBoundingClientRect();

  outgoing.dataset.dir = goingForward ? "left" : "right";
  outgoing.classList.remove("is-active");
  hideLayer(outgoing, 380);
  requestAnimationFrame(() => incoming.classList.add("is-active"));

  if (target === "gallery") loadGallery();
  if (target === "styles") renderStylesGrid({ animate: true });
  if (target === "civitai") {
    requestAnimationFrame(() => syncSegThumb($("civitai-source-seg")));
    if (!state.civitaiItems.length) loadCivitaiModels({ resetPage: true });
    pollCivitaiDownloads();
  }
}

$$("#nav-tabs .seg-btn").forEach((btn) =>
  btn.addEventListener("click", () => switchView(btn.dataset.view))
);
on("btn-back-studio", "click", () => switchView("studio"));
on("btn-styles-back", "click", () => switchView("studio"));
on("btn-browse-styles", "click", () => {
  closePopovers();
  switchView("styles");
});

// ---------- Lateral Settings Sheet ----------
function openSettingsDrawer() {
  closePopovers();
  state.settingsOpen = true;
  $("btn-open-settings").setAttribute("aria-expanded", "true");
  showLayer($("drawer-backdrop"));
  showLayer($("settings-drawer"));
  requestAnimationFrame(() => $("btn-close-settings").focus({ preventScroll: true }));
}

function closeSettingsDrawer() {
  if (!state.settingsOpen) return;
  state.settingsOpen = false;
  $("btn-open-settings").setAttribute("aria-expanded", "false");
  hideLayer($("drawer-backdrop"), 320);
  hideLayer($("settings-drawer"), 360);
}

on("btn-open-settings", "click", () => (state.settingsOpen ? closeSettingsDrawer() : openSettingsDrawer()));
on("btn-close-settings", "click", closeSettingsDrawer);
on("drawer-backdrop", "click", closeSettingsDrawer);

// ---------- Stage View & Context Strip ----------
function syncStageView() {
  const hasImage = Boolean($("output-img").getAttribute("src"));
  $("stage-editor").classList.toggle("hidden", !state.editorActive);
  $("stage-result").classList.toggle("hidden", state.editorActive || !hasImage);
  $("stage-empty").classList.toggle("hidden", state.editorActive || hasImage);
  if (state.editorActive) requestAnimationFrame(() => syncSegThumb($("editor-mode-seg")));
  syncContextStrip();
}

function syncContextStrip() {
  const wrap = $("composer-context");
  const presetEl = $("active-preset-pill");
  const lorasEl = $("active-loras");
  const hiresEl = $("active-hires-pill");
  const editPill = $("active-edit-pill");
  const hasPreset = Boolean(state.activePresetName);
  const hasLoras = state.activeLoras.length > 0;
  const hasHires = state.hiresScale > 1.01;
  const hasEdit = state.hasBgImage || state.hasMaskStrokes || state.mossBoxes.length > 0;

  if (presetEl) {
    if (hasPreset) {
      presetEl.innerHTML = `<button type="button" class="lora-chip-btn"><span>Preset: ${esc(state.activePresetName)}</span></button><button type="button" class="chip-remove" aria-label="Clear preset">${svgIcon("x", true)}</button>`;
      presetEl.querySelector(".lora-chip-btn").onclick = (e) => {
        e.stopPropagation();
        togglePopover("popover-presets", $("btn-open-presets"));
      };
      presetEl.querySelector(".chip-remove").onclick = () => clearActivePreset();
      presetEl.classList.remove("hidden");
    } else {
      presetEl.classList.add("hidden");
      presetEl.innerHTML = "";
    }
  }
  if ($("preset-btn-label")) {
    $("preset-btn-label").textContent = hasPreset ? state.activePresetName : "Presets";
    $("btn-open-presets")?.classList.toggle("is-accent", hasPreset);
  }

  lorasEl.classList.toggle("hidden", !hasLoras);
  if (hasHires) {
    const { hiW, hiH } = getHiresTargetSize();
    hiresEl.innerHTML = `<button type="button" class="lora-chip-btn"><span>Hires ${state.hiresScale}× · ${hiW}×${hiH}</span></button><button type="button" class="chip-remove" aria-label="Turn off Hires">${svgIcon("x", true)}</button>`;
    hiresEl.querySelector(".lora-chip-btn").onclick = (e) => {
      e.stopPropagation();
      togglePopover("popover-hires", $("btn-open-hires"));
    };
    hiresEl.querySelector(".chip-remove").onclick = () => {
      state.hiresScale = 1;
      syncHiresUI();
    };
    hiresEl.classList.remove("hidden");
  } else {
    hiresEl.classList.add("hidden");
    hiresEl.innerHTML = "";
  }

  if (hasEdit) {
    let label = "Canvas image active";
    if (state.mossBoxes.length > 0) {
      label = `${state.mossBoxes.length} layout ${state.mossBoxes.length === 1 ? "box" : "boxes"}`;
    } else if (state.hasMaskStrokes) {
      label = "Erase & Redraw active";
    }
    editPill.innerHTML = `<span>${esc(label)}</span>`;
    const rm = document.createElement("button");
    rm.type = "button";
    rm.className = "chip-remove";
    rm.setAttribute("aria-label", "Clear canvas edit");
    rm.innerHTML = svgIcon("x", true);
    rm.onclick = () => {
      clearCanvasAll();
      state.editorActive = false;
      syncStageView();
    };
    editPill.appendChild(rm);
    editPill.classList.remove("hidden");
  } else {
    editPill.classList.add("hidden");
    editPill.innerHTML = "";
  }
  wrap.classList.toggle("hidden", !hasPreset && !hasLoras && !hasHires && !hasEdit);
}

// ---------- Popovers & Modals ----------
function closePopovers() {
  if (!state.openPopoverId) return;
  const pop = $(state.openPopoverId);
  if (pop) hideLayer(pop, 260);
  if (state.activeAnchorEl) state.activeAnchorEl.setAttribute("aria-expanded", "false");
  state.openPopoverId = null;
  state.activeAnchorEl = null;
}

function positionPopover(pop, anchor) {
  const r = anchor.getBoundingClientRect();
  const pr = pop.getBoundingClientRect();
  const pad = 12;
  let left = Math.min(r.left, window.innerWidth - pr.width - pad);
  if (left < pad) left = pad;

  const openAbove = r.top > window.innerHeight * 0.45 && r.top - pr.height - 8 >= pad;
  let top = openAbove ? r.top - pr.height - 8 : r.bottom + 8;
  if (top + pr.height > window.innerHeight - pad) top = Math.max(pad, window.innerHeight - pr.height - pad);

  pop.dataset.placement = openAbove ? "top" : "bottom";
  pop.style.left = `${Math.round(left)}px`;
  pop.style.top = `${Math.round(top)}px`;
}

function togglePopover(id, anchor) {
  if (state.openPopoverId === id) return closePopovers();
  closePopovers();
  closeSettingsDrawer();
  const pop = $(id);
  if (!pop) return;
  cancelHide(pop);
  pop.classList.remove("hidden");
  positionPopover(pop, anchor);
  requestAnimationFrame(() => pop.classList.add("is-open"));
  anchor.setAttribute("aria-expanded", "true");
  state.openPopoverId = id;
  state.activeAnchorEl = anchor;
  const first = pop.querySelector("input, textarea, select, button");
  if (first) first.focus({ preventScroll: true });
}

function openModal(id, focusEl) {
  closePopovers();
  closeSettingsDrawer();
  showLayer($(id));
  if (id === "library-modal") requestAnimationFrame(() => syncSegThumb($("library-tabs")));
  if (focusEl) requestAnimationFrame(() => focusEl.focus({ preventScroll: true }));
}

function closeModal(id) {
  if (id === "lightbox") resetDeleteArmed();
  hideLayer($(id), 320);
}

$$(".popover").forEach((p) => p.addEventListener("click", (e) => e.stopPropagation()));

document.addEventListener("click", (e) => {
  if (!state.openPopoverId) return;
  const pop = $(state.openPopoverId);
  const path = typeof e.composedPath === "function" ? e.composedPath() : [];
  if (
    (pop && (pop.contains(e.target) || path.includes(pop))) ||
    (state.activeAnchorEl && (state.activeAnchorEl.contains(e.target) || path.includes(state.activeAnchorEl)))
  ) {
    return;
  }
  closePopovers();
});

window.addEventListener("resize", () => {
  syncAllThumbs();
  if (state.openPopoverId && state.activeAnchorEl) {
    const pop = $(state.openPopoverId);
    if (pop && !pop.classList.contains("hidden")) positionPopover(pop, state.activeAnchorEl);
  }
});

// ---------- Auto-Intent Engine & Planner ----------
const selectedModelObj = () => state.models.find((m) => m.name === $("model-select").value) || null;

function syncStepsUI() {
  const m = selectedModelObj();
  const steps = Math.max(1, parseInt($("steps-input").value, 10) || 20);
  const baseSteps = m?.recipe?.default_steps ? Number(m.recipe.default_steps) : 20;
  const isTurbo = m?.recipe?.speed_class === "turbo" || baseSteps <= 10;

  $("steps-label").textContent = `${steps} ${steps === 1 ? "step" : "steps"}`;
  $("steps-slider").value = String(Math.min(60, steps));
  $("steps-slider-val").textContent = String(steps);
  $("steps-mode-badge").textContent = state.manualSteps ? "Custom" : "Auto";
  $("steps-model-hint").textContent = m
    ? `Auto for ${m.name} (${isTurbo ? "Turbo" : "Standard"} · ${baseSteps} steps)`
    : "Auto adjusts steps per model (4–8 Turbo, 20–28 Standard).";

  $$("#steps-presets .choice-btn").forEach((b) => {
    const val = b.dataset.steps;
    const isActive = val === "auto" ? !state.manualSteps : state.manualSteps && parseInt(val, 10) === steps;
    b.classList.toggle("active", isActive);
  });
}

function applyAutoIntent({ preserveManual = true } = {}) {
  const m = selectedModelObj();
  const baseSteps = m?.recipe?.default_steps ? Number(m.recipe.default_steps) : 20;
  const baseCfg = m?.recipe?.default_cfg ? Number(m.recipe.default_cfg) : 6.5;
  const isTurbo = m?.recipe?.speed_class === "turbo" || baseSteps <= 10;

  if (!preserveManual || !state.manualSteps) {
    let steps = baseSteps;
    if (isTurbo) {
      if (state.quality === "fast") steps = Math.max(2, baseSteps - 2);
      else if (state.quality === "best") steps = Math.min(16, baseSteps + 4);
    } else {
      if (state.quality === "fast") steps = Math.max(10, Math.round(baseSteps * 0.65));
      else if (state.quality === "best") steps = Math.min(50, Math.round(baseSteps * 1.4));
    }
    $("steps-input").value = steps;
  }
  if (!preserveManual || !state.manualCfg) $("cfg-input").value = baseCfg;
  if ((!preserveManual || !state.manualSampler) && $("sampler-select")) {
    $("sampler-select").value = m?.recipe?.default_sampler || "auto";
  }
  if (!preserveManual || !state.manualProfile) {
    $("vram-profile").value = state.sizeTier >= 2048 ? "big_image" : state.quality === "fast" ? "speed" : "auto";
  }
  syncStepsUI();
  refreshPlan();
}

function getHiresTargetSize() {
  const w = parseInt($("width-input").value, 10) || 1024;
  const h = parseInt($("height-input").value, 10) || 1024;
  const hiW = Math.max(64, Math.round((w * state.hiresScale) / 64) * 64);
  const hiH = Math.max(64, Math.round((h * state.hiresScale) / 64) * 64);
  return { w, h, hiW, hiH };
}

function syncHiresUI() {
  const onHires = state.hiresScale > 1.01;
  const { w, h, hiW, hiH } = getHiresTargetSize();
  $("hires-label").textContent = onHires ? `Hires · ${state.hiresScale}×` : "Hires · Off";
  $("btn-open-hires").classList.toggle("is-accent", onHires);
  $("hires-target-readout").textContent = onHires ? `${w}×${h} → ${hiW}×${hiH}` : "Off";

  $$("#hires-scale-presets .choice-btn").forEach((b) =>
    b.classList.toggle("active", Math.abs(parseFloat(b.dataset.hiresScale) - state.hiresScale) < 0.01)
  );
  $$("#hires-denoise-presets .choice-btn").forEach((b) =>
    b.classList.toggle("active", Math.abs(parseFloat(b.dataset.hiresDenoise) - state.hiresDenoise) < 0.01)
  );
  syncContextStrip();
}

function updateShapeLabel() {
  $("shape-label").textContent = `${RATIO_LABELS[state.ratio] || state.ratio} · ${TIER_LABELS[state.sizeTier] || `${state.sizeTier}px`}`;
  syncHiresUI();
}

function applyRatioAndTier() {
  const [rw, rh] = state.ratio.split(":").map(Number);
  const base = state.sizeTier;
  const align = (v) => Math.max(256, Math.round(v / 64) * 64);
  const w = rw >= rh ? base : align((base * rw) / rh);
  const h = rh >= rw ? base : align((base * rh) / rw);
  $("width-input").value = w;
  $("height-input").value = h;
  updateShapeLabel();
  applyAutoIntent({ preserveManual: true });
}

$$("#hires-scale-presets .choice-btn").forEach((btn) =>
  btn.addEventListener("click", () => {
    state.hiresScale = parseFloat(btn.dataset.hiresScale) || 1;
    syncHiresUI();
  })
);

$$("#hires-denoise-presets .choice-btn").forEach((btn) =>
  btn.addEventListener("click", () => {
    state.hiresDenoise = parseFloat(btn.dataset.hiresDenoise) || 0.42;
    syncHiresUI();
  })
);

on("upscaler-select", "change", () => ($("hires-upscaler-select").value = $("upscaler-select").value));
on("hires-upscaler-select", "change", () => ($("upscaler-select").value = $("hires-upscaler-select").value));

function syncBatchUI() {
  const total = state.batchSize * state.batchCount;
  $("batch-label").textContent = total === 1 ? "1 img" : `${total} imgs`;
  $("btn-open-batch").classList.toggle("is-accent", total > 1);
  $("batch-total-readout").textContent = `Total: ${total} ${total === 1 ? "image" : "images"}`;
  $("batch-count-input").value = String(state.batchCount);

  $$("#batch-size-presets .choice-btn").forEach((b) =>
    b.classList.toggle("active", parseInt(b.dataset.bsize, 10) === state.batchSize)
  );
  $$("#batch-count-presets .choice-btn").forEach((b) =>
    b.classList.toggle("active", parseInt(b.dataset.bcount, 10) === state.batchCount)
  );
}

$$("#batch-size-presets .choice-btn").forEach((btn) =>
  btn.addEventListener("click", () => {
    state.batchSize = Math.max(1, Math.min(8, parseInt(btn.dataset.bsize, 10) || 1));
    syncBatchUI();
  })
);

$$("#batch-count-presets .choice-btn").forEach((btn) =>
  btn.addEventListener("click", () => {
    state.batchCount = Math.max(1, Math.min(32, parseInt(btn.dataset.bcount, 10) || 1));
    syncBatchUI();
  })
);

on("batch-count-input", "input", () => {
  state.batchCount = Math.max(1, Math.min(32, parseInt($("batch-count-input").value, 10) || 1));
  syncBatchUI();
});

$$("#quality-seg .seg-btn").forEach((btn) =>
  btn.addEventListener("click", () => {
    $$("#quality-seg .seg-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    syncSegThumb($("quality-seg"));
    state.quality = btn.dataset.quality;
    state.manualSteps = false;
    state.manualProfile = false;
    applyAutoIntent({ preserveManual: true });
  })
);

$$("#ratio-presets .choice-btn").forEach((btn) =>
  btn.addEventListener("click", () => {
    $$("#ratio-presets .choice-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.ratio = btn.dataset.ratio;
    applyRatioAndTier();
  })
);

$$("#res-presets .choice-btn").forEach((btn) =>
  btn.addEventListener("click", () => {
    $$("#res-presets .choice-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.sizeTier = parseInt(btn.dataset.tier, 10);
    applyRatioAndTier();
  })
);

on("btn-swap-dims", "click", () => {
  const w = $("width-input").value;
  $("width-input").value = $("height-input").value;
  $("height-input").value = w;
  $("shape-label").textContent = `${$("width-input").value} × ${$("height-input").value}`;
  syncHiresUI();
  refreshPlan();
});

["width-input", "height-input"].forEach((id) =>
  on(id, "change", () => {
    $("shape-label").textContent = `${$("width-input").value} × ${$("height-input").value}`;
    syncHiresUI();
    refreshPlan();
  })
);
on("steps-input", "input", () => {
  state.manualSteps = true;
  syncStepsUI();
});
on("steps-slider", "input", () => {
  state.manualSteps = true;
  $("steps-input").value = $("steps-slider").value;
  syncStepsUI();
});
$$("#steps-presets .choice-btn").forEach((btn) =>
  btn.addEventListener("click", () => {
    if (btn.dataset.steps === "auto") {
      state.manualSteps = false;
      applyAutoIntent({ preserveManual: false });
    } else {
      state.manualSteps = true;
      $("steps-input").value = btn.dataset.steps;
      syncStepsUI();
    }
  })
);
on("cfg-input", "input", () => (state.manualCfg = true));
on("sampler-select", "change", () => (state.manualSampler = true));
on("vram-profile", "change", () => {
  state.manualProfile = true;
  refreshPlan();
});
on("btn-random-seed", "click", () => {
  $("seed-input").value = "-1";
  toast("Seed set to random");
});
on("btn-reset-auto", "click", () => {
  state.manualSteps = state.manualCfg = state.manualProfile = state.manualSampler = false;
  clearActivePreset({ silent: true });
  state.hiresScale = 1;
  state.hiresDenoise = 0.42;
  $("hires-steps-input").value = "0";
  $("sampler-select").value = "auto";
  $("compile-unet").checked = false;
  $("seed-input").value = "-1";
  syncHiresUI();
  applyAutoIntent({ preserveManual: false });
  toast("Restored Auto defaults");
});

function renderPlanNote(plan) {
  const names = { auto: "Auto memory", speed: "Fast mode", low_vram: "Low memory", big_image: "Large canvas" };
  const risk =
    plan.risk_level === "safe"
      ? "Comfortable fit for your GPU"
      : plan.risk_level === "tight"
      ? "Tight fit — tiled automatically"
      : "Heavy canvas — low memory protection enabled";
  $("plan-summary").textContent = `${names[$("vram-profile").value] || "Auto memory"} · ${risk}`;
}

async function refreshPlan() {
  const m = selectedModelObj();
  const width = parseInt($("width-input").value, 10) || 1024;
  const height = parseInt($("height-input").value, 10) || 1024;
  const profile = $("vram-profile").value;
  const arch = m ? m.arch : "sdxl";
  try {
    const plan = await apiJson("/api/v1/plan", {
      method: "POST",
      body: JSON.stringify({ model: m ? m.name : null, arch, model_size_mb: m ? m.size_mb : 6500, width, height, profile }),
    });
    renderPlanNote(plan);
  } catch {
    renderPlanNote({ risk_level: Math.max(width, height) >= 1536 ? "tight" : "safe" });
  }
}

// ---------- Telemetry & SSE ----------
function showLivePreview(b64, step = null, totalSteps = null) {
  if (!b64) return;
  state.livePreviewActive = true;
  const img = $("output-img");
  img.src = `data:image/jpeg;base64,${b64}`;
  img.classList.add("is-preview");
  $("stage-actions").classList.add("hidden");
  $("stage-filmstrip").classList.add("hidden");
  const badge = $("live-preview-badge");
  if (badge) {
    badge.textContent = step
      ? totalSteps
        ? `Live preview · Step ${step}/${totalSteps}`
        : `Live preview · Step ${step}`
      : "Live preview";
    badge.classList.remove("hidden");
  }
  state.editorActive = false;
  syncStageView();
}

function clearLivePreview() {
  state.livePreviewActive = false;
  $("output-img")?.classList.remove("is-preview");
  $("live-preview-badge")?.classList.add("hidden");
}

function connectEvents() {
  if (state.eventReconnectTimer) {
    clearTimeout(state.eventReconnectTimer);
    state.eventReconnectTimer = null;
  }
  if (state.eventSource) return;
  try {
    const ev = new EventSource(withTokenQuery("/api/v1/events"));
    state.eventSource = ev;
    ev.onmessage = (e) => {
      try {
        const msg = JSON.parse(e.data);
        if (msg.type === "progress") {
          const pct = Math.round((msg.progress || 0) * 100);
          $("gen-bar").style.width = `${pct}%`;
          if (msg.done) {
            $("gen-status").textContent = "";
            clearLivePreview();
          } else {
            $("gen-status").textContent =
              msg.step && msg.total_steps ? `Step ${msg.step}/${msg.total_steps} · ${pct}%` : `Creating… ${pct}%`;
            const badge = $("live-preview-badge");
            if (state.livePreviewActive && badge && msg.step && msg.total_steps) {
              badge.textContent = `Live preview · Step ${msg.step}/${msg.total_steps}`;
            }
          }
        } else if (msg.type === "preview" && msg.image_b64) {
          showLivePreview(msg.image_b64, msg.step, msg.total_steps);
        } else if (msg.type === "status") {
          $("gen-status").textContent = msg.stage || "Working…";
        } else if (msg.type === "download") {
          if (msg.error) toast(`Download error: ${msg.error}`, true);
          else if (msg.done) {
            toast(`Installed ${msg.dependency_id}`);
            loadModelsAndLoras();
          }
        }
      } catch {}
    };
    ev.onerror = () => {
      disconnectEvents();
      if (state.workerOnline && !state.eventReconnectTimer) {
        state.eventReconnectTimer = setTimeout(() => {
          state.eventReconnectTimer = null;
          connectEvents();
        }, 1500);
      }
    };
  } catch {}
}

function disconnectEvents() {
  if (state.eventReconnectTimer) {
    clearTimeout(state.eventReconnectTimer);
    state.eventReconnectTimer = null;
  }
  if (!state.eventSource) return;
  state.eventSource.close();
  state.eventSource = null;
}

function seedPreviewDemo() {
  if (state.demoSeeded) return;
  state.demoSeeded = true;
  state.isPreviewDemo = true;

  if (!state.models.length) {
    state.models = [
      { name: "FLUX.1-dev (Demo)", arch: "flux_dev", size_mb: 11800, recipe: { default_steps: 24, default_cfg: 3.5, speed_class: "standard" }, missing_dependencies: [] },
      { name: "SDXL-Lightning (Demo)", arch: "sdxl", size_mb: 6500, recipe: { default_steps: 8, default_cfg: 2.0, speed_class: "turbo" }, missing_dependencies: [] },
      { name: "Z-Image-Turbo (Demo)", arch: "z_image_turbo", size_mb: 6100, recipe: { default_steps: 8, default_cfg: 1.0, speed_class: "turbo" }, missing_dependencies: [] },
      {
        name: "MOSS-Image-5B (Demo)",
        arch: "moss_image",
        size_mb: 9800,
        recipe: { default_steps: 28, default_cfg: 4.5, speed_class: "standard" },
        missing_dependencies: [{ id: "qwen3_5_9b", display_name: "Qwen 3.5-9B Text Encoder (Demo)", recommended_variant: "q4" }],
      },
    ];
  }
  if (!state.upscalers.length) {
    state.upscalers = [
      { name: "4x-UltraSharp (Demo)", size_mb: 67 },
      { name: "RealESRGAN_x4plus (Demo)", size_mb: 64 },
    ];
  }
  if (!state.loras.length) {
    state.loras = [
      { name: "Cinematic Film 35mm", base_model: "SDXL", size_mb: 142, trigger_words: ["35mm film grain", "anamorphic lens", "warm highlights"] },
      { name: "Liquid Glass Studio", base_model: "Flux", size_mb: 98, trigger_words: ["translucent glass", "caustic refraction", "studio lighting"] },
      { name: "Editorial Portrait Light", base_model: "SDXL", size_mb: 116, trigger_words: ["soft window key", "natural skin texture"] },
      { name: "Neon Dusk Reflections", base_model: "Flux", size_mb: 84, trigger_words: ["wet asphalt", "cyan magenta glow"] },
      { name: "Minimal Architecture", base_model: "SDXL", size_mb: 76, trigger_words: ["travertine stone", "morning shadow"] },
      { name: "Cel Ink Illustration", base_model: "Flux", size_mb: 108, trigger_words: ["clean linework", "halftone shade"] },
    ];
  }
  syncModelAndUpscalerSelects();
  renderLorasUI();
  renderInventory();
  applyAutoIntent({ preserveManual: true });

  if (!state.sampleItems.length && !state.galleryItems.length) {
    loadPreviewSamples();
  }
}

async function refreshTelemetry() {
  try {
    const w = await apiJson("/api/v1/worker/status");
    const mem = w.healthy ? await apiJson("/api/v1/memory").catch(() => null) : null;
    state.workerOnline = Boolean(w.healthy);
    state.workerEnabled = Boolean(w.enabled);

    if (w.healthy) {
      if (state.isPreviewDemo) {
        state.isPreviewDemo = false;
        state.sampleItems = [];
        loadModelsAndLoras();
        loadGallery();
      }
      $("status-dot").className = "status-dot ok";
      $("status-label").textContent = "Ready";
      $("status-title").textContent = mem?.device || "Engine ready";
      $("status-detail").textContent = "Connected to your local graphics engine.";
      connectEvents();
    } else if (!w.enabled) {
      $("status-dot").className = "status-dot preview";
      $("status-label").textContent = "Preview";
      $("status-title").textContent = "Interactive Preview Mode";
      $("status-detail").textContent = "Running UI sandbox (--no-spawn) with demo models, Styles, Hires.fix & Gallery.";
      disconnectEvents();
      seedPreviewDemo();
    } else {
      $("status-dot").className = "status-dot warn";
      $("status-label").textContent = w.state === "starting" ? "Starting…" : "Starting engine";
      $("status-title").textContent = "Starting engine…";
      $("status-detail").textContent = `Current state: ${w.state || "connecting"}.`;
      disconnectEvents();
    }

    $("btn-restart-worker").classList.toggle("hidden", !w.enabled);
    if (mem?.memory?.total_mb > 0) {
      const used = Math.round(mem.memory.used_mb || 0);
      const total = Math.round(mem.memory.total_mb || 0);
      $("vram-text").textContent = `${used} / ${total} MB`;
      $("vram-fill").style.width = `${Math.min(100, Math.round((used / total) * 100))}%`;
      $("vram-wrap").classList.remove("hidden");
    } else {
      $("vram-wrap").classList.add("hidden");
    }
  } catch {
    state.workerOnline = false;
    $("status-dot").className = "status-dot danger";
    $("status-label").textContent = "Offline";
    $("status-title").textContent = "Server offline";
    $("status-detail").textContent = "Could not reach the local web gateway.";
    $("vram-wrap").classList.add("hidden");
    disconnectEvents();
  }
}

on("btn-restart-worker", "click", async () => {
  try {
    await apiJson("/api/v1/worker/restart", { method: "POST" });
    toast("Restarting engine…");
    closePopovers();
    setTimeout(refreshTelemetry, 800);
  } catch (err) {
    toast(err.message, true);
  }
});

function syncModelAndUpscalerSelects() {
  const prevUp = $("upscaler-select").value;
  const upOpts =
    `<option value="">Lanczos (Built-in)</option>` +
    state.upscalers.map((u) => `<option value="${esc(u.name)}">${esc(u.name)}</option>`).join("");
  $("upscaler-select").innerHTML = upOpts;
  $("hires-upscaler-select").innerHTML = upOpts;
  if (prevUp && state.upscalers.some((u) => u.name === prevUp)) {
    $("upscaler-select").value = prevUp;
    $("hires-upscaler-select").value = prevUp;
  }

  const sel = $("model-select");
  const prev = sel.value;
  sel.innerHTML =
    state.models.length === 0
      ? `<option value="">${state.workerOnline ? "No models found" : "Auto (Default model)"}</option>`
      : state.models.map((m) => `<option value="${esc(m.name)}">${esc(m.name)}</option>`).join("");
  if (prev && state.models.some((m) => m.name === prev)) sel.value = prev;
  renderSetupModelButton();
}

// ---------- Models, LoRAs & Library ----------
async function loadModelsAndLoras() {
  const [mData, lData, rData, uData] = await Promise.all([
    apiJson("/api/v1/models").catch(() => ({ models: [] })),
    apiJson("/api/v1/loras").catch(() => ({ loras: [] })),
    apiJson("/api/v1/recipes").catch(() => ({ recipes: {}, shared_dependencies: {} })),
    apiJson("/api/v1/upscalers").catch(() => ({ upscalers: [] })),
  ]);
  const realModels = mData.models || [];
  const realLoras = lData.loras || [];
  const realUp = uData.upscalers || [];

  if (state.isPreviewDemo && !state.workerOnline) {
    if (realModels.length) state.models = realModels;
    if (realLoras.length) state.loras = realLoras;
    if (realUp.length) state.upscalers = realUp;
  } else {
    state.models = realModels;
    state.loras = realLoras;
    state.upscalers = realUp;
  }
  state.recipes = rData;

  syncModelAndUpscalerSelects();
  renderLorasUI();
  renderInventory();
  applyAutoIntent({ preserveManual: true });
}

function renderSetupModelButton() {
  const missing = selectedModelObj()?.missing_dependencies || [];
  $("btn-setup-model").classList.toggle("hidden", missing.length === 0);
}

on("btn-setup-model", "click", async () => {
  const model = selectedModelObj();
  const missing = model?.missing_dependencies || [];
  if (!missing.length) return;
  if (state.isPreviewDemo && !state.workerOnline) {
    model.missing_dependencies = [];
    renderSetupModelButton();
    return toast("Preview mode: simulated model dependencies installed.");
  }
  $("btn-setup-model").disabled = true;
  try {
    for (const dep of missing) {
      await apiJson("/api/v1/models/download", {
        method: "POST",
        body: JSON.stringify({ dependency_id: dep.id, variant: dep.recommended_variant || "q4" }),
      });
      toast(`Downloading ${dep.display_name || dep.id}…`);
    }
  } catch (err) {
    toast(err.message, true);
  } finally {
    $("btn-setup-model").disabled = false;
  }
});

on("model-select", "change", () => {
  state.manualSteps = false;
  state.manualCfg = false;
  state.manualSampler = false;
  renderSetupModelButton();
  applyAutoIntent({ preserveManual: false });
});

function toggleLora(l) {
  const idx = state.activeLoras.findIndex((a) => a.name === l.name);
  if (idx >= 0) state.activeLoras.splice(idx, 1);
  else state.activeLoras.push({ name: l.name, weight: 1.0, trigger_words: l.trigger_words || [] });
  renderLorasUI();
}

function insertTriggerWord(word) {
  if (!word) return;
  const input = $("prompt-input");
  const cur = input.value.trim();
  if (cur.toLowerCase().includes(word.toLowerCase())) return toast(`"${word}" is already in your prompt`);
  input.value = cur ? `${cur}, ${word}` : word;
  autoGrowPrompt();
  input.focus();
}

function renderStylesGrid({ animate = false } = {}) {
  const grid = $("styles-grid");
  if (!grid) return;
  const q = $("styles-search").value.trim().toLowerCase();
  const filt = state.stylesFilter;

  const items = state.loras.filter((l) => {
    const active = state.activeLoras.some((a) => a.name === l.name);
    if (filt === "active" && !active) return false;
    if (["anima", "sdxl", "flux"].includes(filt) && !(l.base_model || "").toLowerCase().includes(filt)) return false;
    if (!q) return true;
    return `${l.name} ${l.base_model || ""} ${(l.trigger_words || []).join(" ")}`.toLowerCase().includes(q);
  });

  $("styles-sub").textContent = `${items.length} ${items.length === 1 ? "style" : "styles"}${state.isPreviewDemo && !state.workerOnline ? " · Demo preview" : ""}`;
  grid.innerHTML = "";
  if (!items.length) {
    grid.innerHTML = `<div class="gallery-empty-state"><div class="empty-icon" aria-hidden="true">${svgIcon("layers")}</div><p class="muted-copy">${
      state.loras.length === 0 ? "No LoRA files found in models/Lora/." : "No styles match your filter."
    }</p></div>`;
    return;
  }

  items.forEach((l, idx) => {
    const activeObj = state.activeLoras.find((a) => a.name === l.name);
    const cols = STYLE_GRADIENTS[idx % STYLE_GRADIENTS.length];
    const card = document.createElement("div");
    card.className = `style-card${activeObj ? " active" : ""}${animate ? " is-entering" : ""}`;
    card.style.setProperty("--i", String(idx));

    const trigs = (l.trigger_words || []).slice(0, 3);
    const presets = activeObj
      ? [0.5, 1.0, 1.4]
          .map(
            (v, vi) =>
              `<button type="button" class="preset-mini${Math.abs(activeObj.weight - v) < 0.08 ? " active" : ""}" data-sw="${v}">${["Subtle", "Balanced", "Strong"][vi]}</button>`
          )
          .join("")
      : "";

    card.innerHTML = `
      <button type="button" class="style-cover" style="background:linear-gradient(135deg, ${cols[0]}, ${cols[1]}, ${cols[2]})" aria-pressed="${Boolean(activeObj)}">
        <span class="style-badge">${esc(l.base_model || "LoRA")} · ${esc(l.size_mb ?? "?")} MB</span>
        <span class="style-badge style-badge-state">${activeObj ? `${svgIcon("check", true)} Active` : "Use style"}</span>
      </button>
      <div class="style-body">
        <button type="button" class="style-title-btn">
          <span class="truncate">${esc(l.name)}</span>
          ${activeObj ? `<span class="lora-chip-weight">${activeObj.weight.toFixed(1)}</span>` : ""}
        </button>
        ${
          activeObj
            ? `<div class="weight-presets">${presets}</div>
               <div class="slider-row"><input type="range" min="0" max="2" step="0.05" value="${activeObj.weight}" aria-label="${esc(l.name)} strength" /><span class="tabular-text" style="font-size:12px;min-width:34px;text-align:right">${activeObj.weight.toFixed(2)}</span></div>`
            : ""
        }
        ${
          trigs.length
            ? `<div class="style-triggers">${trigs.map((t) => `<button type="button" class="preset-mini" data-trig="${esc(t)}" title="Add trigger word to prompt">+ ${esc(t)}</button>`).join("")}</div>`
            : `<span class="row-sub">Ready to toggle with 1 click</span>`
        }
      </div>`;

    card.querySelector(".style-cover").onclick = () => toggleLora(l);
    card.querySelector(".style-title-btn").onclick = () => toggleLora(l);

    if (activeObj) {
      card.querySelectorAll("[data-sw]").forEach(
        (b) =>
          (b.onclick = () => {
            activeObj.weight = parseFloat(b.dataset.sw);
            renderLorasUI();
          })
      );
      const r = card.querySelector("input[type='range']");
      const val = card.querySelector(".slider-row .tabular-text");
      const cw = card.querySelector(".lora-chip-weight");
      r.oninput = () => {
        activeObj.weight = parseFloat(r.value);
        val.textContent = activeObj.weight.toFixed(2);
        if (cw) cw.textContent = activeObj.weight.toFixed(1);
        syncContextStrip();
        renderLorasPopoverOnlyWeights();
      };
    }
    card.querySelectorAll("[data-trig]").forEach((b) => (b.onclick = () => insertTriggerWord(b.dataset.trig)));
    grid.appendChild(card);
  });
}

function renderLorasPopoverOnlyWeights() {
  const chips = $("active-loras").querySelectorAll(".lora-chip-weight");
  state.activeLoras.forEach((l, i) => {
    if (chips[i]) chips[i].textContent = l.weight.toFixed(1);
  });
}

function renderLorasUI() {
  const count = state.activeLoras.length;
  $("lora-count").textContent = String(count);
  $("lora-count").classList.toggle("hidden", count === 0);
  $("nav-lora-count").textContent = String(count);
  $("nav-lora-count").classList.toggle("hidden", count === 0);

  const chipsWrap = $("active-loras");
  chipsWrap.innerHTML = "";
  const activePanel = $("active-loras-panel");
  activePanel.innerHTML = "";
  activePanel.classList.toggle("hidden", count === 0);

  state.activeLoras.forEach((l, idx) => {
    const chip = document.createElement("span");
    chip.className = "lora-chip";
    chip.innerHTML = `<button type="button" class="lora-chip-btn"><span class="truncate" style="max-width:140px">${esc(
      l.name
    )}</span><span class="lora-chip-weight">${l.weight.toFixed(1)}</span></button><button type="button" class="chip-remove" aria-label="Remove ${esc(
      l.name
    )}">${svgIcon("x", true)}</button>`;
    chip.querySelector(".lora-chip-btn").onclick = (e) => {
      e.stopPropagation();
      togglePopover("popover-loras", $("btn-open-loras"));
    };
    chip.querySelector(".chip-remove").onclick = () => {
      state.activeLoras.splice(idx, 1);
      renderLorasUI();
    };
    chipsWrap.appendChild(chip);

    const card = document.createElement("div");
    card.className = "active-lora-card";
    const presetsHtml = [
      ["Subtle", 0.5],
      ["Balanced", 1.0],
      ["Strong", 1.4],
    ]
      .map(
        ([label, v]) =>
          `<button type="button" class="preset-mini${Math.abs(l.weight - v) < 0.08 ? " active" : ""}" data-w="${v}">${label}</button>`
      )
      .join("");
    const trig = (l.trigger_words || [])[0];
    card.innerHTML = `<div class="row-between"><span class="row-title">${esc(l.name)}</span><div class="weight-presets">${presetsHtml}</div></div>
      <div class="slider-row"><input type="range" min="0" max="2" step="0.05" value="${l.weight}" aria-label="${esc(
      l.name
    )} strength" /><span class="tabular-text" style="font-size:12px;min-width:32px;text-align:right">${l.weight.toFixed(
      2
    )}</span>${trig ? `<button type="button" class="preset-mini" title="Insert style trigger">+ ${esc(trig)}</button>` : ""}</div>`;

    card.querySelectorAll("[data-w]").forEach(
      (b) =>
        (b.onclick = () => {
          l.weight = parseFloat(b.dataset.w);
          renderLorasUI();
        })
    );
    const range = card.querySelector("input");
    const valSpan = card.querySelector(".tabular-text");
    range.oninput = () => {
      l.weight = parseFloat(range.value);
      valSpan.textContent = l.weight.toFixed(2);
      const cw = chipsWrap.querySelectorAll(".lora-chip-weight")[idx];
      if (cw) cw.textContent = l.weight.toFixed(1);
    };
    const trigBtn = card.querySelector(".slider-row .preset-mini");
    if (trigBtn) trigBtn.onclick = () => insertTriggerWord(trig);
    activePanel.appendChild(card);
  });

  const q = $("lora-search").value.trim().toLowerCase();
  const listEl = $("lora-list");
  listEl.innerHTML = "";
  const filtered = state.loras.filter((l) =>
    !q || `${l.name} ${l.base_model || ""} ${(l.trigger_words || []).join(" ")}`.toLowerCase().includes(q)
  );
  if (filtered.length === 0) {
    listEl.innerHTML = `<p class="muted-copy" style="padding:8px 4px">${
      state.loras.length === 0
        ? "No styles yet. Drop .safetensors LoRA files into models/Lora/ and click refresh."
        : "No matching styles."
    }</p>`;
  } else {
    for (const l of filtered) {
      const active = state.activeLoras.some((a) => a.name === l.name);
      const sub = [l.base_model, (l.trigger_words || []).slice(0, 2).join(", ")].filter(Boolean).join(" · ");
      const row = document.createElement("button");
      row.type = "button";
      row.className = `popover-row${active ? " active" : ""}`;
      row.innerHTML = `<span class="row-main"><span class="row-title">${esc(l.name)}</span>${
        sub ? `<span class="row-sub">${esc(sub)}</span>` : ""
      }</span>${active ? svgIcon("check", true) : ""}`;
      row.onclick = () => toggleLora(l);
      listEl.appendChild(row);
    }
  }
  syncContextStrip();
  renderStylesGrid({ animate: false });
}

on("lora-search", "input", renderLorasUI);
on("btn-refresh-loras", "click", loadModelsAndLoras);
on("styles-search", "input", () => renderStylesGrid({ animate: false }));
on("btn-refresh-styles", "click", loadModelsAndLoras);
$$("#styles-filter-bar .choice-btn").forEach((btn) =>
  btn.addEventListener("click", () => {
    $$("#styles-filter-bar .choice-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.stylesFilter = btn.dataset.styleFilter || "all";
    renderStylesGrid({ animate: true });
  })
);

// ---------- Prompt & History ----------
function autoGrowPrompt() {
  const el = $("prompt-input");
  el.style.height = "auto";
  el.style.height = `${Math.min(132, el.scrollHeight)}px`;
}

on("prompt-input", "input", autoGrowPrompt);
on("prompt-input", "keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    if (!state.isGenerating) runGenerate();
  }
});

$$(".starter-pill").forEach((btn) =>
  btn.addEventListener("click", () => {
    $("prompt-input").value = btn.dataset.prompt || "";
    autoGrowPrompt();
    $("prompt-input").focus();
  })
);

const getPromptHistory = () => {
  try {
    return JSON.parse(localStorage.getItem(HIST_KEY) || "[]");
  } catch {
    return [];
  }
};

function pushPromptHistory(prompt) {
  const clean = (prompt || "").trim();
  if (!clean) return;
  localStorage.setItem(HIST_KEY, JSON.stringify([clean, ...getPromptHistory().filter((p) => p !== clean)].slice(0, 20)));
  renderHistoryList();
}

function renderHistoryList() {
  const listEl = $("history-list");
  listEl.innerHTML = "";
  const items = getPromptHistory();
  if (!items.length) {
    listEl.innerHTML = `<p class="muted-copy" style="padding:8px 4px">Your recent prompts will appear here.</p>`;
    return;
  }
  for (const item of items) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "popover-row";
    btn.innerHTML = `<span class="row-main"><span class="row-title">${esc(item)}</span></span>`;
    btn.onclick = () => {
      $("prompt-input").value = item;
      autoGrowPrompt();
      closePopovers();
      $("prompt-input").focus();
    };
    listEl.appendChild(btn);
  }
}

on("btn-clear-history", "click", () => {
  localStorage.removeItem(HIST_KEY);
  renderHistoryList();
});

// ---------- Generate / Stop & Upscale ----------
function setGeneratingUI(active) {
  state.isGenerating = active;
  const btn = $("btn-generate");
  btn.classList.toggle("btn-primary", !active);
  btn.classList.toggle("btn-stop", active);
  btn.querySelector("span").textContent = active ? "Stop" : "Create";
  $("composer-card").classList.toggle("is-busy", active);
}

function buildAutoEditPayload() {
  const extra = {};
  if (state.mossBoxes.length > 0) {
    extra.moss_layout = state.mossBoxes.map((b) => ({ label: b.label || "object", text: b.text || null, bbox: b.bbox }));
  }
  if (state.hasBgImage || state.hasMaskStrokes) {
    redrawCanvas();
    extra.init_image_b64 = state.hasBgImage ? baseCanvas.toDataURL("image/png") : canvas.toDataURL("image/png");
    extra.mask_image_b64 = state.hasMaskStrokes ? maskCanvas.toDataURL("image/png") : null;
    extra.denoising_strength = parseFloat($("denoise-preset").value || "0.65");
  }
  return extra;
}

function makePromptArtwork(prompt, seed, loras = [], width = 1024, height = 1024) {
  let h = seed >>> 0;
  for (let i = 0; i < prompt.length; i++) h = (h * 31 + prompt.charCodeAt(i)) >>> 0;
  for (const l of loras) h = (h * 17 + l.name.length * 13) >>> 0;
  const pal = STYLE_GRADIENTS[h % STYLE_GRADIENTS.length];
  const cv = document.createElement("canvas");
  const scale = Math.min(1, 768 / Math.max(width, height));
  cv.width = Math.max(256, Math.round(width * scale));
  cv.height = Math.max(256, Math.round(height * scale));
  const g = cv.getContext("2d");
  const bg = g.createLinearGradient(0, 0, cv.width, cv.height);
  bg.addColorStop(0, pal[0]);
  bg.addColorStop(0.5, pal[1]);
  bg.addColorStop(1, pal[2]);
  g.fillStyle = bg;
  g.fillRect(0, 0, cv.width, cv.height);
  for (let i = 0; i < 5; i++) {
    const x = (((h >> (i * 3)) + i * 137) % Math.max(64, cv.width - 64)) + 32;
    const y = (((h >> (i * 5)) + i * 193) % Math.max(64, cv.height - 64)) + 32;
    const rad = Math.min(cv.width, cv.height) * (0.22 + (i % 3) * 0.11);
    const rg = g.createRadialGradient(x, y, 4, x, y, rad);
    rg.addColorStop(0, "rgba(255,255,255,0.44)");
    rg.addColorStop(0.5, "rgba(255,255,255,0.12)");
    rg.addColorStop(1, "rgba(255,255,255,0)");
    g.fillStyle = rg;
    g.beginPath();
    g.arc(x, y, rad, 0, Math.PI * 2);
    g.fill();
  }
  return cv.toDataURL("image/png");
}

function selectBatchImage(idx) {
  const item = state.lastBatchImages[idx];
  if (!item) return;
  state.lastImageB64 = item.dataUrl;
  state.lastSeed = item.seed;
  state.lastMeta = item.meta || null;
  $("output-img").src = item.dataUrl;
  $("btn-download-out").href = item.dataUrl;
  $("output-meta-summary").textContent = item.summary || "";
  $$("#stage-filmstrip .film-thumb").forEach((b, i) => b.classList.toggle("active", i === idx));
}

function renderStageFilmstrip(selectedIdx = 0) {
  const strip = $("stage-filmstrip");
  if (!strip) return;
  if (state.lastBatchImages.length <= 1) {
    strip.classList.add("hidden");
    strip.innerHTML = "";
    return;
  }
  strip.innerHTML = "";
  state.lastBatchImages.forEach((item, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `film-thumb${idx === selectedIdx ? " active" : ""}`;
    btn.setAttribute("aria-label", `View batch image ${idx + 1}`);
    btn.innerHTML = `<img src="${item.dataUrl}" width="52" height="52" alt="Batch ${idx + 1}" />`;
    btn.onclick = () => selectBatchImage(idx);
    strip.appendChild(btn);
  });
  strip.classList.remove("hidden");
}

async function runSimulatedGenerate(prompt) {
  closePopovers();
  pushPromptHistory(prompt);
  setGeneratingUI(true);
  state.demoAbort = false;
  const { w, h, hiW, hiH } = getHiresTargetSize();
  const hasHires = state.hiresScale > 1.01;
  const finalW = hasHires ? hiW : w;
  const finalH = hasHires ? hiH : h;
  const seedInput = parseInt($("seed-input").value, 10);
  const baseSeed = Number.isNaN(seedInput) || seedInput < 0 ? Math.floor(100000 + Math.random() * 900000) : seedInput;
  const bSize = state.batchSize;
  const bCount = state.batchCount;
  const totalImgs = bSize * bCount;
  state.lastBatchImages = [];

  try {
    let produced = 0;
    for (let bi = 0; bi < bCount; bi++) {
      if (state.demoAbort) break;
      const stages = hasHires
        ? [
            [0.35, `Batch ${bi + 1}/${bCount} · Base pass…`],
            [0.65, `Batch ${bi + 1}/${bCount} · Upscaling ${state.hiresScale}×…`],
            [0.95, `Batch ${bi + 1}/${bCount} · Refining high-res…`],
          ]
        : [
            [0.4, bCount > 1 ? `Batch ${bi + 1}/${bCount} · Creating…` : "Creating… 40%"],
            [0.9, bCount > 1 ? `Batch ${bi + 1}/${bCount} · Finishing…` : "Finishing…"],
          ];

      for (const [subPct, label] of stages) {
        if (state.demoAbort) break;
        const pct = Math.min(99, Math.round(((bi + subPct) / bCount) * 100));
        $("gen-bar").style.width = `${pct}%`;
        $("gen-status").textContent = label;
        await new Promise((r) => setTimeout(r, 260));
      }
      if (state.demoAbort) break;

      for (let si = 0; si < bSize; si++) {
        const imgSeed = baseSeed + bi * bSize + si;
        const dataUrl = makePromptArtwork(prompt || "Canvas edit", imgSeed, state.activeLoras, finalW, finalH);
        const meta = {
          prompt,
          model: $("model-select").value || "Preview",
          width: finalW,
          height: finalH,
          seed: imgSeed,
          steps: parseInt($("steps-input").value, 10) || 20,
          cfg_scale: parseFloat($("cfg-input").value) || 6.5,
          loras: state.activeLoras.map((l) => ({ name: l.name, weight: l.weight })),
          upscale_factor: state.hiresScale,
          batch_size: bSize,
          batch_count: bCount,
        };
        const summary = `${finalW} × ${finalH}${hasHires ? ` · Hires ${state.hiresScale}×` : ""}${totalImgs > 1 ? ` · Seed ${imgSeed}` : ""} (Demo)`;
        state.lastBatchImages.push({ dataUrl, seed: imgSeed, width: finalW, height: finalH, meta, summary });
        state.sampleItems.unshift({
          isSample: true,
          filename: `preview_${imgSeed}.png`,
          rel_path: `preview_${imgSeed}.png`,
          prompt: prompt || "Canvas edit preview",
          dataUrl,
          meta,
        });
        produced += 1;
      }

      if (state.lastBatchImages.length) {
        selectBatchImage(state.lastBatchImages.length - 1);
        renderStageFilmstrip(state.lastBatchImages.length - 1);
        $("stage-actions").classList.remove("hidden");
        state.editorActive = false;
        syncStageView();
        loadGallery();
      }
    }

    if (state.demoAbort) {
      toast(produced ? `Stopped after ${produced} preview images` : "Stopped preview generation");
    }
    $("gen-bar").style.width = "100%";
    $("gen-status").textContent = "";
    setTimeout(() => {
      if (!state.isGenerating) $("gen-bar").style.width = "0%";
    }, 500);
  } finally {
    setGeneratingUI(false);
    state.demoAbort = false;
  }
}

async function runGenerate() {
  if (state.isGenerating) {
    if (state.isPreviewDemo && !state.workerOnline) {
      state.demoAbort = true;
      $("gen-status").textContent = "Stopping…";
      return;
    }
    await apiJson("/api/v1/interrupt", { method: "POST" }).catch(() => {});
    $("gen-status").textContent = "Stopping…";
    return;
  }
  const prompt = $("prompt-input").value.trim();
  if (!prompt && !state.hasBgImage && state.mossBoxes.length === 0) {
    $("prompt-input").focus();
    return toast("Describe what you want to create first.");
  }
  if (!state.workerOnline) return runSimulatedGenerate(prompt);

  connectEvents();
  closePopovers();
  pushPromptHistory(prompt);
  setGeneratingUI(true);
  $("gen-bar").style.width = "4%";
  $("gen-status").textContent = "Starting…";

  const finalPrompt = [$("prompt-prefix-input")?.value, prompt, $("prompt-suffix-input")?.value]
    .map((s) => String(s || "").trim())
    .filter(Boolean)
    .join(", ");

  try {
    const res = await apiJson("/api/v1/generate", {
      method: "POST",
      body: JSON.stringify({
        prompt: finalPrompt,
        negative_prompt: $("neg-prompt-input").value,
        model: $("model-select").value || null,
        loras: state.activeLoras.map((l) => ({ name: l.name, weight: l.weight })),
        width: parseInt($("width-input").value, 10) || 1024,
        height: parseInt($("height-input").value, 10) || 1024,
        steps: parseInt($("steps-input").value, 10) || 20,
        cfg_scale: parseFloat($("cfg-input").value) || 6.5,
        seed: parseInt($("seed-input").value, 10),
        sampler: $("sampler-select").value,
        batch_size: state.batchSize,
        batch_count: state.batchCount,
        vram_profile: $("vram-profile").value,
        compile_unet: $("compile-unet").checked,
        upscale_factor: state.hiresScale,
        hires_upscaler: $("hires-upscaler-select").value || null,
        hires_steps: parseInt($("hires-steps-input").value, 10) || 0,
        hires_denoise: state.hiresDenoise,
        moss_layout: [],
        ...buildAutoEditPayload(),
      }),
    });
    if (res.images?.length) {
      clearLivePreview();
      const metaW = res.metadata?.width;
      const metaH = res.metadata?.height;
      const seeds = Array.isArray(res.seeds) ? res.seeds : [res.seed];
      state.lastBatchImages = res.images.map((b64, idx) => {
        const s = seeds[idx] ?? res.seed;
        const m = res.metadata ? { ...res.metadata, seed: s } : null;
        const summary = `${metaW && metaH ? `${metaW} × ${metaH} · ` : ""}${res.elapsed_s}s${res.images.length > 1 ? ` · Seed ${s}` : ""}`;
        return { dataUrl: `data:image/png;base64,${b64}`, seed: s, meta: m, summary };
      });
      selectBatchImage(0);
      renderStageFilmstrip(0);
      $("stage-actions").classList.remove("hidden");
      state.editorActive = false;
      syncStageView();
      loadGallery();
    }
    $("gen-bar").style.width = "100%";
    $("gen-status").textContent = "";
    setTimeout(() => {
      if (!state.isGenerating) $("gen-bar").style.width = "0%";
    }, 600);
  } catch (err) {
    $("gen-bar").style.width = "0%";
    $("gen-status").textContent = "";
    toast(err.message, true);
  } finally {
    clearLivePreview();
    setGeneratingUI(false);
  }
}

on("btn-generate", "click", runGenerate);

on("btn-copy-prompt", "click", async () => {
  try {
    await navigator.clipboard.writeText($("prompt-input").value);
    toast("Prompt copied");
  } catch {
    toast("Could not copy prompt", true);
  }
});

on("btn-lock-seed", "click", () => {
  if (state.lastSeed == null) return;
  $("seed-input").value = String(state.lastSeed);
  toast(`Look locked (seed ${state.lastSeed})`);
});

async function runUpscale(scale) {
  if (!state.lastImageB64) return;
  $("btn-upscale-2x").disabled = true;
  $("btn-upscale-4x").disabled = true;
  $("gen-status").textContent = `Upscaling ${scale}×…`;
  if (!state.workerOnline) {
    await new Promise((r) => setTimeout(r, 450));
    const curW = state.lastMeta?.width || parseInt($("width-input").value, 10) || 1024;
    const curH = state.lastMeta?.height || parseInt($("height-input").value, 10) || 1024;
    const nw = Math.round(curW * scale);
    const nh = Math.round(curH * scale);
    if (state.lastMeta) {
      state.lastMeta.width = nw;
      state.lastMeta.height = nh;
    }
    $("output-meta-summary").textContent = `${nw} × ${nh} (Demo)`;
    $("gen-status").textContent = "";
    $("btn-upscale-2x").disabled = false;
    $("btn-upscale-4x").disabled = false;
    return toast(`Preview upscaled to ${nw} × ${nh}`);
  }
  try {
    const res = await apiJson("/api/v1/upscale", {
      method: "POST",
      body: JSON.stringify({ image_b64: state.lastImageB64, model: $("upscaler-select").value || null, scale }),
    });
    state.lastImageB64 = `data:image/png;base64,${res.image}`;
    $("output-img").src = state.lastImageB64;
    $("btn-download-out").href = state.lastImageB64;
    $("output-meta-summary").textContent = `${res.width} × ${res.height}`;
    $("gen-status").textContent = "";
    toast(`Upscaled to ${res.width} × ${res.height}`);
  } catch (err) {
    $("gen-status").textContent = "";
    toast(err.message, true);
  } finally {
    $("btn-upscale-2x").disabled = false;
    $("btn-upscale-4x").disabled = false;
  }
}

on("btn-upscale-2x", "click", () => runUpscale(2));
on("btn-upscale-4x", "click", () => runUpscale(4));

// ---------- In-Place Stage Editor ----------
const canvas = $("edit-canvas");
const ctx = canvas.getContext("2d");
const baseCanvas = document.createElement("canvas");
const maskCanvas = document.createElement("canvas");
baseCanvas.width = maskCanvas.width = canvas.width;
baseCanvas.height = maskCanvas.height = canvas.height;
const baseCtx = baseCanvas.getContext("2d");
const maskCtx = maskCanvas.getContext("2d");
maskCtx.fillStyle = "#000";
maskCtx.fillRect(0, 0, maskCanvas.width, maskCanvas.height);

const maskUndoStack = [];
let bgImage = null;
let drawing = false;
let boxStart = null;
let boxPreview = null;

function setEditorMode(mode) {
  state.canvasMode = mode;
  $("mode-inpaint").classList.toggle("active", mode === "inpaint");
  $("mode-moss").classList.toggle("active", mode === "moss");
  $("inpaint-controls").classList.toggle("hidden", mode !== "inpaint");
  $("moss-controls").classList.toggle("hidden", mode !== "moss");
  requestAnimationFrame(() => syncSegThumb($("editor-mode-seg")));
  renderMossBoxesPanel();
  redrawCanvas();
}

function openStageEditor(mode, src = null) {
  setEditorMode(mode);
  state.editorActive = true;
  if (src) {
    const img = new Image();
    img.onload = () => {
      bgImage = img;
      state.hasBgImage = true;
      redrawCanvas();
      syncStageView();
    };
    img.src = src;
  } else {
    redrawCanvas();
    syncStageView();
  }
}

function clearCanvasAll() {
  bgImage = null;
  state.hasBgImage = false;
  state.hasMaskStrokes = false;
  maskUndoStack.length = 0;
  maskCtx.fillStyle = "#000";
  maskCtx.fillRect(0, 0, maskCanvas.width, maskCanvas.height);
  state.mossBoxes = [];
  renderMossBoxesPanel();
  redrawCanvas();
  syncContextStrip();
}

function undoMaskStroke() {
  if (!maskUndoStack.length) return;
  maskCtx.putImageData(maskUndoStack.pop(), 0, 0);
  state.hasMaskStrokes = maskUndoStack.length > 0;
  redrawCanvas();
  syncContextStrip();
}

function redrawCanvas() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  baseCtx.clearRect(0, 0, baseCanvas.width, baseCanvas.height);
  if (bgImage) {
    baseCtx.drawImage(bgImage, 0, 0, baseCanvas.width, baseCanvas.height);
    ctx.drawImage(baseCanvas, 0, 0);
  }
  if (state.canvasMode === "inpaint" && state.hasMaskStrokes) {
    ctx.save();
    ctx.globalAlpha = 0.45;
    ctx.drawImage(maskCanvas, 0, 0);
    ctx.restore();
  }
  if (state.canvasMode === "moss") {
    ctx.lineWidth = 2;
    ctx.font = "13px sans-serif";
    state.mossBoxes.forEach((b, i) => {
      const [x1, y1, x2, y2] = b.bbox;
      const rx = x1 * canvas.width;
      const ry = y1 * canvas.height;
      const rw = (x2 - x1) * canvas.width;
      const rh = (y2 - y1) * canvas.height;
      ctx.strokeStyle = BOX_COLORS[i % BOX_COLORS.length];
      ctx.strokeRect(rx, ry, rw, rh);
      ctx.fillStyle = "rgba(56, 189, 248, 0.14)";
      ctx.fillRect(rx, ry, rw, rh);
      ctx.fillStyle = "#fafafa";
      ctx.fillText(`#${i + 1} ${b.label}${b.text ? `: ${b.text}` : ""}`, rx + 6, ry + 18);
    });
    if (boxPreview) {
      ctx.strokeStyle = "#38bdf8";
      ctx.setLineDash([5, 4]);
      ctx.strokeRect(boxPreview.x, boxPreview.y, boxPreview.w, boxPreview.h);
      ctx.setLineDash([]);
    }
  }
}

function renderMossBoxesPanel() {
  const panel = $("moss-boxes-panel");
  const show = state.canvasMode === "moss" && state.mossBoxes.length > 0;
  panel.classList.toggle("hidden", !show);
  panel.innerHTML = "";
  if (!show) return;
  state.mossBoxes.forEach((b, i) => {
    const row = document.createElement("div");
    row.className = "box-row";
    row.innerHTML = `<div class="box-row-head"><span>Box #${i + 1}</span><button type="button" class="chip-remove" aria-label="Remove box ${i + 1}">${svgIcon("x", true)}</button></div>
      <input type="text" placeholder="Subject (e.g. bottle, portrait)" aria-label="Box ${i + 1} subject" value="${esc(b.label)}" />
      <input type="text" placeholder="Text inside box (optional)" aria-label="Box ${i + 1} text" value="${esc(b.text || "")}" />`;
    row.querySelector(".chip-remove").onclick = () => {
      state.mossBoxes.splice(i, 1);
      renderMossBoxesPanel();
      redrawCanvas();
      syncContextStrip();
    };
    const [subIn, txtIn] = row.querySelectorAll("input");
    subIn.oninput = () => {
      b.label = subIn.value;
      redrawCanvas();
    };
    txtIn.oninput = () => {
      b.text = txtIn.value;
      redrawCanvas();
    };
    panel.appendChild(row);
  });
}

function canvasCoords(e) {
  const r = canvas.getBoundingClientRect();
  return [(e.clientX - r.left) * (canvas.width / r.width), (e.clientY - r.top) * (canvas.height / r.height)];
}

function paintMaskDot(x, y) {
  state.hasMaskStrokes = true;
  maskCtx.fillStyle = "#fff";
  maskCtx.beginPath();
  maskCtx.arc(x, y, parseInt($("brush-size").value, 10) / 2, 0, Math.PI * 2);
  maskCtx.fill();
  redrawCanvas();
  syncContextStrip();
}

canvas.addEventListener("pointerdown", (e) => {
  canvas.setPointerCapture(e.pointerId);
  const [x, y] = canvasCoords(e);
  drawing = true;
  if (state.canvasMode === "moss") {
    boxStart = [x, y];
    boxPreview = null;
  } else {
    if (maskUndoStack.length >= 20) maskUndoStack.shift();
    maskUndoStack.push(maskCtx.getImageData(0, 0, maskCanvas.width, maskCanvas.height));
    paintMaskDot(x, y);
  }
});

canvas.addEventListener("pointermove", (e) => {
  if (!drawing) return;
  const [x, y] = canvasCoords(e);
  if (state.canvasMode === "inpaint") paintMaskDot(x, y);
  else if (state.canvasMode === "moss" && boxStart) {
    const [x1, y1] = boxStart;
    boxPreview = { x: Math.min(x1, x), y: Math.min(y1, y), w: Math.abs(x - x1), h: Math.abs(y - y1) };
    redrawCanvas();
  }
});

canvas.addEventListener("pointerup", (e) => {
  if (!drawing) return;
  drawing = false;
  if (state.canvasMode === "moss" && boxStart) {
    const [x2, y2] = canvasCoords(e);
    const [x1, y1] = boxStart;
    boxStart = null;
    boxPreview = null;
    if (Math.abs(x2 - x1) > 12 && Math.abs(y2 - y1) > 12) {
      state.mossBoxes.push({
        label: `Item ${state.mossBoxes.length + 1}`,
        text: "",
        bbox: [
          +(Math.min(x1, x2) / canvas.width).toFixed(4),
          +(Math.min(y1, y2) / canvas.height).toFixed(4),
          +(Math.max(x1, x2) / canvas.width).toFixed(4),
          +(Math.max(y1, y2) / canvas.height).toFixed(4),
        ],
      });
      renderMossBoxesPanel();
      syncContextStrip();
    }
    redrawCanvas();
  }
});

function loadCanvasFile(file) {
  if (!file || !file.type.startsWith("image/")) return;
  openStageEditor("inpaint", URL.createObjectURL(file));
  toast("Image ready to edit");
}

on("canvas-file", "change", (e) => {
  loadCanvasFile(e.target.files?.[0]);
  e.target.value = "";
});
on("btn-upload-image", "click", () => $("canvas-file").click());
on("btn-editor-upload", "click", () => $("canvas-file").click());
on("btn-stage-edit", "click", () => openStageEditor("inpaint", state.lastImageB64));
on("btn-stage-layout", "click", () => openStageEditor("moss", state.lastImageB64));
on("mode-inpaint", "click", () => setEditorMode("inpaint"));
on("mode-moss", "click", () => setEditorMode("moss"));
on("btn-undo-canvas", "click", undoMaskStroke);
on("btn-clear-canvas", "click", () => {
  state.hasMaskStrokes = false;
  maskUndoStack.length = 0;
  maskCtx.fillStyle = "#000";
  maskCtx.fillRect(0, 0, maskCanvas.width, maskCanvas.height);
  redrawCanvas();
  syncContextStrip();
});
on("btn-clear-boxes", "click", () => {
  state.mossBoxes = [];
  renderMossBoxesPanel();
  redrawCanvas();
  syncContextStrip();
});
on("btn-done-editor", "click", () => {
  state.editorActive = false;
  syncStageView();
});

const stageDrop = $("stage-dropzone");
stageDrop.addEventListener("dragover", (e) => {
  e.preventDefault();
  stageDrop.classList.add("dragover");
});
stageDrop.addEventListener("dragleave", () => stageDrop.classList.remove("dragover"));
stageDrop.addEventListener("drop", (e) => {
  e.preventDefault();
  stageDrop.classList.remove("dragover");
  if (e.dataTransfer?.files?.[0]) loadCanvasFile(e.dataTransfer.files[0]);
});

// ---------- In-Memory Preview Samples + Dedicated Gallery & FLIP Lightbox ----------
function makeSampleArt(c1, c2, c3, seed) {
  const cv = document.createElement("canvas");
  cv.width = 512;
  cv.height = 512;
  const g = cv.getContext("2d");
  const bg = g.createLinearGradient(0, 0, 512, 512);
  bg.addColorStop(0, c1);
  bg.addColorStop(0.55, c2);
  bg.addColorStop(1, c3);
  g.fillStyle = bg;
  g.fillRect(0, 0, 512, 512);
  for (let i = 0; i < 4; i++) {
    const x = ((seed * 73 + i * 117) % 360) + 76;
    const y = ((seed * 41 + i * 139) % 340) + 86;
    const rad = 90 + (i % 3) * 45;
    const rg = g.createRadialGradient(x, y, 8, x, y, rad);
    rg.addColorStop(0, "rgba(255,255,255,0.42)");
    rg.addColorStop(0.5, "rgba(255,255,255,0.12)");
    rg.addColorStop(1, "rgba(255,255,255,0)");
    g.fillStyle = rg;
    g.beginPath();
    g.arc(x, y, rad, 0, Math.PI * 2);
    g.fill();
  }
  return cv.toDataURL("image/png");
}

function loadPreviewSamples() {
  const defs = [
    ["sample_portrait.png", "Editorial portrait in soft window light, natural skin texture, 50mm lens", ["#0f172a", "#1e3a5f", "#38bdf8"], 1042],
    ["sample_prism.png", "Refractive liquid glass prism floating in obsidian studio lighting", ["#09090b", "#312e81", "#2dd4bf"], 2089],
    ["sample_ceramics.png", "Minimalist matte ceramic vase on warm oak table, morning sunlight", ["#1c1917", "#78350f", "#f59e0b"], 3177],
    ["sample_neon.png", "Rainy neon alley at dusk, wet cobblestone reflections, 35mm film grain", ["#020617", "#4c1d95", "#06b6d4"], 4096],
    ["sample_botanical.png", "Macro glass conservatory leaves, morning mist, soft diffused backlight", ["#052e16", "#0f766e", "#5eead4"], 5120],
    ["sample_editorial.png", "Brutalist travertine gallery staircase under golden hour skylight", ["#18181b", "#52525b", "#e4e4e7"], 6204],
  ];
  state.sampleItems = defs.map(([filename, prompt, cols, seed]) => {
    const dataUrl = makeSampleArt(cols[0], cols[1], cols[2], seed);
    return {
      isSample: true,
      filename,
      rel_path: filename,
      prompt,
      dataUrl,
      meta: { prompt, width: 1024, height: 1024, seed, steps: 20, cfg_scale: 6.5, model: "Preview sample" },
    };
  });
  loadGallery();
}

on("btn-refresh-gallery", "click", loadGallery);
on("gallery-search", "input", loadGallery);

async function loadGallery() {
  const rawQ = $("gallery-search").value.trim();
  const qLower = rawQ.toLowerCase();
  const data = await apiJson(`/gallery/api/images?q=${encodeURIComponent(rawQ)}&limit=60`).catch(() => ({
    items: [],
    total: 0,
  }));
  const realItems = data.items || [];
  const filteredSamples = state.sampleItems.filter(
    (s) => !qLower || s.prompt.toLowerCase().includes(qLower) || s.filename.toLowerCase().includes(qLower)
  );
  state.galleryItems = realItems.length > 0 ? realItems : filteredSamples;

  const total = realItems.length > 0 ? data.total ?? realItems.length : state.sampleItems.length;
  $("gallery-count").textContent = String(total);
  $("gallery-sub").textContent = `${state.galleryItems.length} ${state.galleryItems.length === 1 ? "image" : "images"}`;

  const grid = $("gallery-grid");
  grid.innerHTML = "";
  if (!state.galleryItems.length) {
    const empty = document.createElement("div");
    empty.className = "gallery-empty-state";
    empty.innerHTML = `<div class="empty-icon" aria-hidden="true">${svgIcon("gallery")}</div>
      <p class="muted-copy">${rawQ ? "No matching images in your gallery." : "No saved images in outputs/ yet."}</p>`;
    if (!rawQ) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.id = "btn-load-samples";
      btn.className = "btn btn-secondary btn-sm";
      btn.textContent = "Preview sample photos";
      btn.onclick = loadPreviewSamples;
      empty.appendChild(btn);
    }
    grid.appendChild(empty);
    return;
  }

  state.galleryItems.forEach((item, idx) => {
    const card = document.createElement("button");
    card.type = "button";
    card.className = "gal-card";
    card.style.setProperty("--i", String(idx));
    const src = item.isSample ? item.dataUrl : `/gallery/thumbs/${encodeURI(item.rel_path)}`;
    const cap = item.prompt || item.filename;
    card.innerHTML = `<img src="${src}" width="210" height="210" loading="lazy" alt="${esc(cap)}" /><div class="gal-cap">${esc(cap)}</div>`;
    card.onclick = () => openLightboxAt(idx, { sourceEl: card.querySelector("img") });
    grid.appendChild(card);
  });
}

function resetDeleteArmed() {
  state.deleteArmed = false;
  if (state.deleteTimer) clearTimeout(state.deleteTimer);
  state.deleteTimer = null;
  if ($("lb-delete")) $("lb-delete").textContent = "Delete";
}

function populateLightboxContent(item, idx) {
  const imgUrl = item.isSample ? item.dataUrl : `/gallery/files/${encodeURI(item.rel_path)}`;
  const meta = item.meta || {};
  $("lb-title").textContent = item.filename;
  $("lb-counter").textContent = `${idx + 1} / ${state.galleryItems.length}`;
  $("lb-prev").disabled = idx <= 0;
  $("lb-next").disabled = idx >= state.galleryItems.length - 1;
  $("lb-img").src = imgUrl;
  $("lb-download").href = imgUrl;
  $("lb-download").download = item.filename;
  $("lb-prompt").textContent = meta.prompt || item.prompt || "No prompt saved";
  const specs = [
    meta.width && meta.height ? `${meta.width} × ${meta.height}` : "",
    meta.seed !== undefined ? `Seed ${meta.seed}` : "",
    meta.model || "",
  ].filter(Boolean);
  $("lb-specs").innerHTML = specs.map((s) => `<span class="context-pill">${esc(s)}</span>`).join("");
  $("lb-meta").textContent = JSON.stringify(item.meta || { parameters: item.parameters }, null, 2);
}

function animateLightboxFlip(sourceEl) {
  if (!sourceEl || prefersReducedMotion()) return;
  const imgEl = $("lb-img");
  const from = sourceEl.getBoundingClientRect();
  const to = imgEl.getBoundingClientRect();
  if (!from.width || !to.width) return;

  const dx = from.left + from.width / 2 - (to.left + to.width / 2);
  const dy = from.top + from.height / 2 - (to.top + to.height / 2);
  const scale = Math.max(0.15, Math.min(1.5, from.width / to.width));

  imgEl.classList.remove("lb-flip");
  imgEl.style.transition = "none";
  imgEl.style.opacity = "0.65";
  imgEl.style.transform = `translate3d(${Math.round(dx)}px, ${Math.round(dy)}px, 0) scale(${scale.toFixed(3)})`;
  imgEl.getBoundingClientRect();

  requestAnimationFrame(() => {
    imgEl.style.transition = "";
    imgEl.classList.add("lb-flip");
    imgEl.style.opacity = "1";
    imgEl.style.transform = "translate3d(0, 0, 0) scale(1)";
  });
}

function openLightboxAt(idx, { sourceEl = null, dir = 0 } = {}) {
  if (idx < 0 || idx >= state.galleryItems.length) return;
  resetDeleteArmed();
  if (state.slideTimer) clearTimeout(state.slideTimer);
  state.lightboxIndex = idx;
  const item = state.galleryItems[idx];
  const imgEl = $("lb-img");
  imgEl.classList.remove("lb-slide-out-left", "lb-slide-out-right", "lb-in-left", "lb-in-right", "lb-flip");
  imgEl.style.transform = "";
  imgEl.style.opacity = "";

  if (dir !== 0 && !prefersReducedMotion()) {
    imgEl.classList.add(dir > 0 ? "lb-slide-out-left" : "lb-slide-out-right");
    state.slideTimer = setTimeout(() => {
      populateLightboxContent(item, idx);
      imgEl.classList.remove("lb-slide-out-left", "lb-slide-out-right");
      imgEl.classList.add(dir > 0 ? "lb-in-right" : "lb-in-left");
    }, 140);
    return;
  }

  populateLightboxContent(item, idx);
  const wasClosed = $("lightbox").classList.contains("hidden");
  if (wasClosed) openModal("lightbox", $("lb-close"));
  if (sourceEl) requestAnimationFrame(() => animateLightboxFlip(sourceEl));
}

on("lb-close", "click", () => closeModal("lightbox"));
on("lb-prev", "click", () => openLightboxAt(Math.max(0, state.lightboxIndex - 1), { dir: -1 }));
on("lb-next", "click", () => openLightboxAt(Math.min(state.galleryItems.length - 1, state.lightboxIndex + 1), { dir: 1 }));

on("lb-delete", "click", async () => {
  const item = state.galleryItems[state.lightboxIndex];
  if (!item) return;
  if (!state.deleteArmed) {
    state.deleteArmed = true;
    $("lb-delete").textContent = "Confirm delete";
    state.deleteTimer = setTimeout(resetDeleteArmed, 4000);
    return;
  }
  if (item.isSample) {
    state.sampleItems = state.sampleItems.filter((s) => s !== item);
    closeModal("lightbox");
    toast(`Removed preview ${item.filename}`);
    return loadGallery();
  }
  try {
    await apiJson(`/gallery/api/images/${encodeURI(item.rel_path)}`, { method: "DELETE" });
    closeModal("lightbox");
    toast(`Deleted ${item.filename}`);
    loadGallery();
  } catch (err) {
    toast(err.message, true);
  }
});

on("lb-reuse", "click", () => {
  const m = state.galleryItems[state.lightboxIndex]?.meta;
  if (m) {
    if (m.prompt) $("prompt-input").value = m.prompt;
    if (m.negative_prompt) $("neg-prompt-input").value = m.negative_prompt;
    if (m.width) $("width-input").value = m.width;
    if (m.height) $("height-input").value = m.height;
    if (m.steps) {
      $("steps-input").value = m.steps;
      state.manualSteps = true;
    }
    if (m.cfg_scale) {
      $("cfg-input").value = m.cfg_scale;
      state.manualCfg = true;
    }
    if (m.seed !== undefined) $("seed-input").value = m.seed;
    if (m.sampler) $("sampler-select").value = m.sampler;
    if (Array.isArray(m.loras)) {
      state.activeLoras = m.loras.map((x) => ({ name: x.name, weight: Number(x.weight ?? 1.0), trigger_words: [] }));
      renderLorasUI();
    }
    state.hiresScale = m.upscale_factor ? Number(m.upscale_factor) : 1;
    if (m.hires_denoise) state.hiresDenoise = Number(m.hires_denoise);
    if (m.hires_steps !== undefined) $("hires-steps-input").value = m.hires_steps;
    syncHiresUI();
    syncStepsUI();
    if (m.width && m.height) $("shape-label").textContent = `${m.width} × ${m.height}`;
    autoGrowPrompt();
  }
  closeModal("lightbox");
  switchView("studio");
  refreshPlan();
  toast("Loaded image settings");
});

on("lb-canvas", "click", () => {
  const item = state.galleryItems[state.lightboxIndex];
  if (!item) return;
  const src = item.isSample ? item.dataUrl : `/gallery/files/${encodeURI(item.rel_path)}`;
  closeModal("lightbox");
  switchView("studio");
  openStageEditor("inpaint", src);
});

// ---------- Model Guide & Library Modal ----------
const MODEL_GUIDE_CATALOG = [
  {
    id: "anima_turbo",
    match: ["anima-turbo", "anima_turbo", "anima turbo"],
    label: "Anima-Turbo 2B",
    sampler: "FlowMatch Euler",
    steps: 10,
    stepsRange: "8–12",
    cfg: 1.0,
    cfgRange: "1.0–1.5",
    width: 1024,
    height: 1024,
    clipSkip: 1,
    turbo: true,
    tip: "Fast 2B Cosmos-DiT + Qwen3-0.6B anime model. Keep steps 8–12 and CFG around 1.0–1.5.",
  },
  {
    id: "anima",
    match: ["anima"],
    label: "Anima 2B",
    sampler: "FlowMatch Euler",
    steps: 30,
    stepsRange: "25–35",
    cfg: 4.5,
    cfgRange: "4.0–5.0",
    width: 1024,
    height: 1024,
    clipSkip: 1,
    tip: "Compact 2B Cosmos-DiT + Qwen3-0.6B anime/illustration model. Works well with Danbooru tags or prose.",
  },
  {
    id: "sdxl",
    match: ["sdxl 1.0", "sdxl", "sdxl_base"],
    label: "SDXL 1.0",
    sampler: "DPM++ 2M",
    steps: 25,
    stepsRange: "20–30",
    cfg: 6.5,
    cfgRange: "5.0–7.5",
    width: 1024,
    height: 1024,
    clipSkip: 1,
    tip: "Native 1024×1024. DPM++ 2M gives clean detail; Euler a gives softer painterly motion.",
  },
  {
    id: "sdxl_lightning",
    match: ["sdxl lightning", "lightning", "hyper"],
    label: "SDXL Lightning / Hyper",
    sampler: "Euler a",
    steps: 6,
    stepsRange: "4–8",
    cfg: 1.5,
    cfgRange: "1.0–2.0",
    width: 1024,
    height: 1024,
    clipSkip: 1,
    turbo: true,
    tip: "Distilled fast SDXL. Keep steps 4–8 and low CFG (1.0–2.0) to avoid over-saturation.",
  },
  {
    id: "sdxl_turbo",
    match: ["sdxl turbo", "turbo"],
    label: "SDXL Turbo",
    sampler: "Euler a",
    steps: 4,
    stepsRange: "4–6",
    cfg: 1.5,
    cfgRange: "1.0–2.0",
    width: 512,
    height: 512,
    clipSkip: 1,
    turbo: true,
    tip: "4-step distilled Turbo checkpoint. Use low CFG (1.0–2.0).",
  },
  {
    id: "pony",
    match: ["pony"],
    label: "Pony Diffusion V6 XL",
    sampler: "Euler a",
    steps: 25,
    stepsRange: "20–30",
    cfg: 6.5,
    cfgRange: "5.5–7.5",
    width: 1024,
    height: 1024,
    clipSkip: 2,
    tip: "Use score_9, score_8_up, score_7_up quality tags and Clip Skip 2 with Euler a.",
  },
  {
    id: "illustrious",
    match: ["illustrious", "noobai"],
    label: "Illustrious / NoobAI XL",
    sampler: "Euler a",
    steps: 24,
    stepsRange: "20–28",
    cfg: 5.5,
    cfgRange: "4.5–7.0",
    width: 1024,
    height: 1024,
    clipSkip: 2,
    tip: "Danbooru tag prompts work best; Euler a at 20–28 steps with Clip Skip 2.",
  },
  {
    id: "flux_dev",
    match: ["flux.1 d", "flux_dev", "flux"],
    label: "FLUX.1-dev",
    sampler: "FlowMatch Euler",
    steps: 24,
    stepsRange: "20–28",
    cfg: 3.5,
    cfgRange: "3.0–4.0",
    width: 1024,
    height: 1024,
    clipSkip: 1,
    tip: "FlowMatch Euler with natural-language prompts. Negative prompts are usually unnecessary.",
  },
  {
    id: "flux_schnell",
    match: ["flux.1 s", "flux_schnell", "schnell"],
    label: "FLUX.1-schnell",
    sampler: "FlowMatch Euler",
    steps: 4,
    stepsRange: "4–6",
    cfg: 1.0,
    cfgRange: "1.0–1.5",
    width: 1024,
    height: 1024,
    clipSkip: 1,
    turbo: true,
    tip: "4-step distilled Flow Matching model. Keep CFG at 1.0.",
  },
  {
    id: "sd35",
    match: ["sd 3.5", "sd35", "sd3"],
    label: "SD 3.5",
    sampler: "FlowMatch Euler",
    steps: 28,
    stepsRange: "24–32",
    cfg: 4.5,
    cfgRange: "4.0–5.5",
    width: 1024,
    height: 1024,
    clipSkip: 1,
    tip: "FlowMatch Euler at 1024×1024 with descriptive prose prompts.",
  },
  {
    id: "chroma",
    match: ["chroma"],
    label: "Chroma",
    sampler: "FlowMatch Euler",
    steps: 24,
    stepsRange: "20–28",
    cfg: 4.0,
    cfgRange: "3.5–4.5",
    width: 1024,
    height: 1024,
    clipSkip: 1,
    tip: "Distilled Flux family; FlowMatch Euler 20–28 steps.",
  },
  {
    id: "z_image_turbo",
    match: ["z_image_turbo", "z-image-turbo"],
    label: "Z-Image-Turbo",
    sampler: "FlowMatch Euler",
    steps: 8,
    stepsRange: "6–10",
    cfg: 1.0,
    cfgRange: "1.0–1.5",
    width: 1024,
    height: 1024,
    clipSkip: 1,
    turbo: true,
    tip: "Distilled Z-Image (Qwen3-4B encoder). 8 steps, CFG 1.0.",
  },
  {
    id: "z_image",
    match: ["z_image", "z-image"],
    label: "Z-Image",
    sampler: "FlowMatch Euler",
    steps: 20,
    stepsRange: "18–24",
    cfg: 4.0,
    cfgRange: "3.5–4.5",
    width: 1024,
    height: 1024,
    clipSkip: 1,
    tip: "FlowMatch Euler with Qwen3-4B text encoder at 1024×1024.",
  },
  {
    id: "moss_image",
    match: ["moss_image", "moss"],
    label: "MOSS-Image-5B",
    sampler: "FlowMatch Euler",
    steps: 28,
    stepsRange: "24–32",
    cfg: 4.5,
    cfgRange: "4.0–5.0",
    width: 1024,
    height: 1024,
    clipSkip: 1,
    tip: "5B DiT (Qwen3.5-9B Q4 + FLUX.2 VAE). Keep Auto/Low-VRAM stage isolation on 12GB Arc.",
  },
  {
    id: "sd15_turbo",
    match: ["sd 1.5 hyper", "sd 1.5 lcm"],
    label: "SD 1.5 Hyper / LCM",
    sampler: "Euler a",
    steps: 8,
    stepsRange: "6–10",
    cfg: 2.0,
    cfgRange: "1.5–2.5",
    width: 512,
    height: 512,
    clipSkip: 1,
    turbo: true,
    tip: "Fast distilled SD 1.5 at 512×512; use low CFG (1.5–2.5) and Hires 1.5×–2× for sharp faces.",
  },
  {
    id: "sd15",
    match: ["sd 1.5", "sd15"],
    label: "SD 1.5",
    sampler: "Euler a",
    steps: 20,
    stepsRange: "20–30",
    cfg: 7.0,
    cfgRange: "6.5–8.0",
    width: 512,
    height: 512,
    clipSkip: 1,
    tip: "Classic 512×512 (or 512×768 portrait). Euler a or DPM++ 2M; add Hires 1.5×–2× for detail.",
  },
];

function stripHtmlText(html) {
  if (!html) return "";
  const doc = new DOMParser().parseFromString(String(html), "text/html");
  return (doc.body.textContent || "").replace(/\s+/g, " ").trim();
}

function mapSamplerName(raw) {
  const s = String(raw || "").toLowerCase();
  if (!s) return null;
  if (s.includes("flow")) return "FlowMatch Euler";
  if (s.includes("dpm")) return "DPM++ 2M";
  if (s.includes("euler a")) return "Euler a";
  if (s.includes("euler")) return "Euler";
  return null;
}

function parseCreatorHints(text) {
  const clean = stripHtmlText(text);
  if (!clean) return {};
  const hints = {};
  const sampMatch = clean.match(/\b(?:sampler|sampling)\s*[:=-]?\s*(dpm\+\+[^,.;\n]{0,24}|euler\s*a|euler|flowmatch\s*euler)/i);
  if (sampMatch) hints.sampler = mapSamplerName(sampMatch[1]);
  const stepsMatch = clean.match(/\bsteps?\s*[:=-]?\s*(\d{1,2})(?:\s*[-–~to]+\s*(\d{1,2}))?/i);
  if (stepsMatch) {
    const a = parseInt(stepsMatch[1], 10);
    const b = stepsMatch[2] ? parseInt(stepsMatch[2], 10) : a;
    if (a >= 1 && a <= 80) {
      hints.steps = Math.round((a + b) / 2);
      hints.stepsRange = b !== a ? `${a}–${b}` : `${a}`;
    }
  }
  const cfgMatch = clean.match(/\bcfg(?:\s*scale)?\s*[:=-]?\s*(\d+(?:\.\d+)?)(?:\s*[-–~to]+\s*(\d+(?:\.\d+)?))?/i);
  if (cfgMatch) {
    const a = parseFloat(cfgMatch[1]);
    const b = cfgMatch[2] ? parseFloat(cfgMatch[2]) : a;
    if (a >= 0.5 && a <= 20) {
      hints.cfg = Math.round(((a + b) / 2) * 10) / 10;
      hints.cfgRange = b !== a ? `${a}–${b}` : `${a}`;
    }
  }
  const clipMatch = clean.match(/\bclip\s*skip\s*[:=-]?\s*(\d)/i);
  if (clipMatch) hints.clipSkip = parseInt(clipMatch[1], 10);
  const weightMatch = clean.match(/\b(?:weight|strength)\s*[:=-]?\s*(0?\.\d+|1(?:\.0+)?)(?:\s*[-–~to]+\s*(0?\.\d+|1(?:\.\d+)?))?/i);
  if (weightMatch) hints.loraWeight = weightMatch[2] ? `${weightMatch[1]}–${weightMatch[2]}` : weightMatch[1];
  return hints;
}

function resolveCatalogGuide(baseName, titleHint = "") {
  const hay = `${baseName || ""} ${titleHint || ""}`.toLowerCase();
  for (const g of MODEL_GUIDE_CATALOG) {
    if (g.match.some((tok) => hay.includes(tok))) return g;
  }
  return MODEL_GUIDE_CATALOG[0];
}

function buildModelGuide({ name = "", baseModel = "", type = "Checkpoint", description = "", verDescription = "", trainedWords = [], recipe = null } = {}) {
  const cat = resolveCatalogGuide(baseModel, name);
  const hints = parseCreatorHints(`${verDescription || ""} ${description || ""}`);
  const sampler = hints.sampler || recipe?.default_sampler || cat.sampler;
  const steps = hints.steps || Number(recipe?.default_steps) || cat.steps;
  const stepsRange = hints.stepsRange || recipe?.steps_range || cat.stepsRange;
  const cfg = hints.cfg ?? (recipe?.default_cfg !== undefined ? Number(recipe.default_cfg) : cat.cfg);
  const cfgRange = hints.cfgRange || recipe?.cfg_range || cat.cfgRange;
  const width = Number(recipe?.default_width) || cat.width;
  const height = Number(recipe?.default_height) || cat.height;
  const clipSkip = hints.clipSkip || Number(recipe?.clip_skip) || cat.clipSkip;
  const triggers = (trainedWords || []).map((w) => String(w || "").trim()).filter(Boolean);
  const isLora = String(type || "").toLowerCase().includes("lora") || String(type || "").toLowerCase().includes("locon") || String(type || "").toLowerCase().includes("dora");
  return {
    label: cat.label,
    sampler,
    steps,
    stepsRange,
    cfg,
    cfgRange,
    width,
    height,
    clipSkip,
    loraWeight: isLora ? hints.loraWeight || "0.7–1.0" : null,
    turbo: Boolean(cat.turbo || steps <= 10),
    tip: recipe?.guide_tip || cat.tip,
    triggers,
    fromCreator: Boolean(hints.sampler || hints.steps || hints.cfg || hints.clipSkip || hints.loraWeight),
  };
}

function applyModelGuideToStudio(guide, { insertTriggers = false, switchToStudio = false } = {}) {
  if (!guide) return;
  if ($("sampler-select")) $("sampler-select").value = guide.sampler;
  $("steps-input").value = guide.steps;
  state.manualSteps = true;
  $("cfg-input").value = guide.cfg;
  state.manualCfg = true;

  if (guide.width && guide.height) {
    $("width-input").value = guide.width;
    $("height-input").value = guide.height;
    state.sizeTier = Math.max(guide.width, guide.height) <= 640 ? 512 : 1024;
    $$("#res-presets .choice-btn").forEach((b) =>
      b.classList.toggle("active", parseInt(b.dataset.tier, 10) === state.sizeTier)
    );
  }
  syncStepsUI();
  updateShapeLabel();
  refreshPlan();

  if (insertTriggers && guide.triggers?.length) {
    const input = $("prompt-input");
    const added = [];
    for (const kw of guide.triggers.slice(0, 6)) {
      if (!input.value.toLowerCase().includes(kw.toLowerCase())) {
        input.value = input.value.trim() ? `${input.value.trim()}, ${kw}` : kw;
        added.push(kw);
      }
    }
    if (added.length) autoGrowPrompt();
  }

  if (switchToStudio) {
    closeModal("civitai-detail-modal");
    closeModal("library-modal");
    switchView("studio");
  }
  toast(`Applied ${guide.label} guide: ${guide.sampler} · ${guide.steps} steps · CFG ${guide.cfg}`);
}

function renderModelGuidePane() {
  const wrap = $("model-guide-list");
  if (!wrap) return;
  wrap.innerHTML = "";
  for (const g of MODEL_GUIDE_CATALOG) {
    const card = document.createElement("div");
    card.className = "guide-card";
    card.innerHTML = `
      <div class="guide-card-head">
        <span class="guide-card-title">${esc(g.label)}</span>
        <span class="style-badge">${esc(g.sampler)}</span>
      </div>
      <div class="inv-sub tabular-text">${esc(g.stepsRange)} steps · CFG ${esc(g.cfgRange)} · ${g.width}×${g.height} · Clip Skip ${g.clipSkip}</div>
      <p class="civ-guide-tip">${esc(g.tip)}</p>
      <button type="button" class="btn btn-secondary btn-sm">Apply to Studio</button>`;
    card.querySelector("button").onclick = () => applyModelGuideToStudio(buildModelGuide({ baseModel: g.match[0] }), { switchToStudio: true });
    wrap.appendChild(card);
  }
}

function renderInventory() {
  const mInv = $("models-inventory");
  mInv.innerHTML = state.models.length
    ? ""
    : `<p class="muted-copy">No models scanned yet. Place .safetensors or .gguf files in models/.</p>`;
  for (const m of state.models) {
    const g = buildModelGuide({ name: m.name, baseModel: m.arch, recipe: m.recipe });
    const row = document.createElement("div");
    row.className = "inv-row";
    row.innerHTML = `<div class="inv-meta"><span class="inv-name">${esc(m.name)}</span><span class="inv-sub">${esc(
      m.arch
    )} · ${esc(m.size_mb)} MB · ${esc(g.sampler)} · ${g.steps} steps · CFG ${g.cfg}</span></div>
      <div class="modal-head-actions">
        <button type="button" class="btn btn-ghost btn-sm inv-guide-btn">Guide</button>
        <button type="button" class="btn btn-secondary btn-sm inv-use-btn">Use</button>
      </div>`;
    row.querySelector(".inv-guide-btn").onclick = () => {
      $("model-select").value = m.name;
      renderSetupModelButton();
      applyModelGuideToStudio(g, { switchToStudio: true });
    };
    row.querySelector(".inv-use-btn").onclick = () => {
      $("model-select").value = m.name;
      renderSetupModelButton();
      applyAutoIntent({ preserveManual: false });
      closeModal("library-modal");
      toast(`Selected ${m.name}`);
    };
    mInv.appendChild(row);
  }

  const lInv = $("loras-inventory");
  lInv.innerHTML = state.loras.length ? "" : `<p class="muted-copy">No styles found in models/Lora/.</p>`;
  for (const l of state.loras) {
    const active = state.activeLoras.some((a) => a.name === l.name);
    const triggers = l.trigger_words || [];
    const row = document.createElement("div");
    row.className = "inv-row";
    row.innerHTML = `<div class="inv-meta"><span class="inv-name">${esc(l.name)}</span><span class="inv-sub">${esc(
      l.base_model
    )} · ${esc(l.size_mb)} MB${triggers.length ? " · " + esc(triggers.slice(0, 3).join(", ")) : ""}</span></div>
      <div class="modal-head-actions">
        ${triggers.length ? `<button type="button" class="btn btn-ghost btn-sm inv-kw-btn" title="Insert trigger words into prompt">+ Keywords</button>` : ""}
        <button type="button" class="btn btn-secondary btn-sm inv-lora-btn">${active ? "Remove" : "Add"}</button>
      </div>`;
    const kwBtn = row.querySelector(".inv-kw-btn");
    if (kwBtn) kwBtn.onclick = () => triggers.slice(0, 4).forEach((w) => insertTriggerWord(w));
    row.querySelector(".inv-lora-btn").onclick = () => {
      toggleLora(l);
      renderInventory();
    };
    lInv.appendChild(row);
  }

  renderModelGuidePane();

  const depsWrap = $("shared-deps-list");
  const entries = Object.entries(state.recipes.shared_dependencies || {});
  depsWrap.innerHTML = entries.length
    ? ""
    : `<p class="muted-copy">Download options appear when connected to the local engine.</p>`;
  for (const [id, dep] of entries) {
    const row = document.createElement("div");
    row.className = "inv-row";
    row.innerHTML = `<div class="inv-meta"><span class="inv-name">${esc(dep.display_name || id)}</span><span class="inv-sub">Used by: ${esc(
      (dep.required_for || []).join(", ")
    )} · ~${esc(dep.approx_size_mb_q4 || "?")} MB</span></div><button type="button" class="btn btn-primary btn-sm">Download</button>`;
    row.querySelector("button").onclick = async () => {
      try {
        await apiJson("/api/v1/models/download", {
          method: "POST",
          body: JSON.stringify({ dependency_id: id, variant: "q4" }),
        });
        toast(`Downloading ${dep.display_name || id}…`);
      } catch (err) {
        toast(err.message, true);
      }
    };
    depsWrap.appendChild(row);
  }
}

$$("#library-tabs .seg-btn").forEach((btn) =>
  btn.addEventListener("click", () => {
    const target = btn.dataset.libTab;
    $$("#library-tabs .seg-btn").forEach((b) => {
      b.classList.toggle("active", b === btn);
      b.setAttribute("aria-selected", String(b === btn));
    });
    syncSegThumb($("library-tabs"));
    ["models", "loras", "guide", "downloads"].forEach((p) => $(`lib-pane-${p}`).classList.toggle("hidden", p !== target));
  })
);

on("btn-open-library", "click", () => openModal("library-modal", $("btn-close-library")));
on("btn-close-library", "click", () => closeModal("library-modal"));
on("btn-rescan-all", "click", async () => {
  await loadModelsAndLoras();
  toast("Rescanned library");
});

["library-modal", "lightbox", "civitai-detail-modal"].forEach((id) =>
  on(id, "click", (e) => {
    if (e.target === $(id)) closeModal(id);
  })
);

// ---------- Civitai Addon Browser (civitai.com & civitai.red) ----------
const getCivitaiKey = () => localStorage.getItem(CIVITAI_KEY_STORAGE) || "";

function renderCivitaiDownloads(downloads = []) {
  const bar = $("civitai-downloads-bar");
  if (!downloads.length) {
    bar.classList.add("hidden");
    bar.innerHTML = "";
    return false;
  }
  bar.innerHTML = downloads
    .slice(0, 4)
    .map((d) => {
      const pct = d.status === "done" ? 100 : Math.round((d.progress || 0) * 100);
      const mb = (d.downloaded_bytes / (1024 * 1024)).toFixed(1);
      const totMb = d.total_bytes ? ` / ${(d.total_bytes / (1024 * 1024)).toFixed(1)} MB` : " MB";
      const right =
        d.status === "done"
          ? `Saved to ${esc(d.subdir)}/`
          : d.status === "cancelled"
            ? "Cancelled"
            : d.status === "error"
              ? esc(d.error || "Error")
              : `${mb}${totMb} (${pct}%)`;
      const cancelBtn =
        d.status === "downloading"
          ? `<button type="button" class="btn btn-ghost btn-sm civ-dl-cancel" data-dl-id="${esc(d.id)}">Cancel</button>`
          : "";
      return `<div class="civ-dl-row"><span class="truncate" style="max-width:220px">${esc(d.filename)}</span><div class="civ-dl-track"><div class="civ-dl-fill" style="width:${pct}%"></div></div><span class="tabular-text muted-copy">${right}</span>${cancelBtn}</div>`;
    })
    .join("");
  bar.querySelectorAll(".civ-dl-cancel").forEach((btn) => {
    btn.onclick = async () => {
      try {
        await apiJson(`/api/v1/civitai/downloads/${encodeURIComponent(btn.dataset.dlId)}/cancel`, {
          method: "POST",
        });
        pollCivitaiDownloads();
      } catch (err) {
        toast(err.message, true);
      }
    };
  });
  bar.classList.remove("hidden");
  return downloads.some((d) => d.status === "downloading");
}

async function pollCivitaiDownloads() {
  try {
    const data = await apiJson("/api/v1/civitai/downloads");
    const list = data.downloads || [];
    state.civitaiDownloads = list;
    const active = renderCivitaiDownloads(list);
    syncCivitaiDownloadButtons(list);
    if (active) {
      if (!state.civitaiPollTimer) {
        state.civitaiPollTimer = setInterval(pollCivitaiDownloads, 1000);
      }
    } else if (state.civitaiPollTimer) {
      clearInterval(state.civitaiPollTimer);
      state.civitaiPollTimer = null;
      if (list.some((d) => d.status === "done")) {
        await loadModelsAndLoras();
        renderCivitaiGrid();
        if (state.civitaiDetail) renderCivitaiDetailModal();
      }
    }
  } catch {}
}

function parseCivitaiSearchTarget(raw) {
  const s = String(raw || "").trim();
  if (!s) return null;
  if (/^\d+$/.test(s)) return { id: parseInt(s, 10), source: state.civitaiSource };
  const m = s.match(/civitai\.(com|red)\/models\/(\d+)/i);
  if (m) return { id: parseInt(m[2], 10), source: `civitai.${m[1].toLowerCase()}` };
  return null;
}

async function loadCivitaiModels({ resetPage = false } = {}) {
  const direct = parseCivitaiSearchTarget($("civitai-search").value);
  if (direct && resetPage) {
    return openCivitaiModelById(direct.id, direct.source);
  }
  if (resetPage) {
    state.civitaiPage = 1;
    state.civitaiCursors = [null];
    state.civitaiNextCursor = null;
  }
  const grid = $("civitai-grid");
  const openUrl = `https://${state.civitaiSource}/models`;
  $("btn-civitai-open").href = openUrl;
  grid.innerHTML = `<div class="gallery-empty-state"><p class="muted-copy">Searching ${esc(state.civitaiSource)}…</p></div>`;

  const params = new URLSearchParams({
    source: state.civitaiSource,
    sort: $("civitai-sort").value || "Most Downloaded",
    limit: "20",
  });
  const cursor = state.civitaiCursors[state.civitaiPage - 1];
  if (cursor) params.set("cursor", cursor);
  const q = $("civitai-search").value.trim();
  if (q) params.set("query", q);
  if (state.civitaiType && state.civitaiType !== "All") params.set("types", state.civitaiType);
  const baseModel = $("civitai-base-model")?.value || "";
  if (baseModel) params.set("base_models", baseModel);
  if (state.civitaiSource === "civitai.red" || state.civitaiNsfw) params.set("nsfw", "true");
  else params.set("nsfw", "false");

  const headers = {};
  const key = getCivitaiKey();
  if (key) headers["X-Civitai-Api-Key"] = key;
  const tok = getGatewayToken().trim();
  if (tok) headers["Authorization"] = `Bearer ${tok}`;

  try {
    const res = await fetch(`/api/v1/civitai/models?${params.toString()}`, { headers });
    const data = await res.json();
    if (!res.ok) throw { message: data.error || `HTTP ${res.status}`, open_url: data.open_url || openUrl };

    state.civitaiItems = data.items || [];
    const rawNext = data.next_cursor ?? data.metadata?.nextCursor ?? null;
    state.civitaiNextCursor = rawNext !== null && rawNext !== undefined && String(rawNext).trim() !== "" ? String(rawNext) : null;
    if (data.open_url) $("btn-civitai-open").href = data.open_url;
    renderCivitaiGrid();
  } catch (err) {
    const siteLink = err?.open_url || openUrl;
    grid.innerHTML = `<div class="gallery-empty-state">
      <div class="empty-icon" aria-hidden="true">${svgIcon("globe")}</div>
      <p class="muted-copy">${esc(err?.message || `Could not reach ${state.civitaiSource}.`)}</p>
      <div class="row-between">
        <button id="btn-civitai-retry" type="button" class="btn btn-secondary btn-sm">Retry</button>
        <a target="_blank" rel="noopener noreferrer" href="${esc(siteLink)}" class="btn btn-primary btn-sm">Open ${esc(state.civitaiSource)}</a>
      </div>
    </div>`;
    const retry = $("btn-civitai-retry");
    if (retry) retry.onclick = () => loadCivitaiModels();
  }
}

const CIVITAI_MODEL_EXTS = [".safetensors", ".gguf", ".ckpt", ".pth", ".pt", ".bin"];

function pickCivitaiFile(files = []) {
  const isSupported = (f) => {
    const name = String(f?.name || "").toLowerCase();
    return CIVITAI_MODEL_EXTS.some((ext) => name.endsWith(ext));
  };
  return (
    files.find((f) => f?.primary && isSupported(f)) ||
    files.find((f) => isSupported(f)) ||
    files.find((f) => f?.primary) ||
    files[0]
  );
}

function civitaiImageUrl(rawUrl, width = 600) {
  if (!rawUrl) return "";
  const url = String(rawUrl);
  if (!url.includes("image.civitai.com/")) return url;
  if (/\.(mp4|webm)(\?|$)/i.test(url)) {
    return url
      .replace(/\/(original=true|width=\d+[^/]*)\//i, `/anim=false,transcode=true,width=${width}/`);
  }
  if (/\/(original=true|width=\d+[^/]*)\//i.test(url)) {
    return url.replace(/\/(original=true|width=\d+[^/]*)\//i, `/width=${width},optimized=true/`);
  }
  return url;
}

function getCivitaiImages(ver) {
  const raw = Array.isArray(ver?.images) ? ver.images : [];
  const stills = raw.filter((im) => im?.url && im.type !== "video" && !/\.(mp4|webm)(\?|$)/i.test(im.url));
  const list = (stills.length ? stills : raw.filter((im) => im?.url)).slice(0, 8);
  return list.map((im) => ({
    cardUrl: civitaiImageUrl(im.url, 600),
    thumbUrl: civitaiImageUrl(im.url, 180),
    fullUrl: civitaiImageUrl(im.url, 1200),
    width: im.width || null,
    height: im.height || null,
  }));
}

function formatCompactCount(n) {
  const v = Number(n || 0);
  if (v >= 1_000_000) return `${(v / 1_000_000).toFixed(1)}M`;
  if (v >= 1_000) return `${(v / 1_000).toFixed(1)}k`;
  return String(v);
}

function formatFileBadges(f) {
  if (!f) return "";
  const meta = f.metadata || {};
  const parts = [];
  if (meta.fp) parts.push(String(meta.fp).toUpperCase());
  else if (/\bfp8\b/i.test(f.name || "")) parts.push("FP8");
  else if (/\bq[34568]_k/i.test(f.name || "")) parts.push("GGUF");
  if (meta.size) parts.push(String(meta.size));
  if (f.sizeKB) parts.push(`${(f.sizeKB / 1024).toFixed(0)} MB`);
  return parts.join(" · ");
}

function findInstalledItem(filename) {
  if (!filename) return null;
  const base = String(filename).toLowerCase();
  const stem = base.replace(/\.(safetensors|ckpt|pt|pth|gguf|bin)$/i, "");
  const m = state.models.find((x) => {
    const xn = String(x.name || "").toLowerCase();
    return xn === base || xn.endsWith(`/${base}`) || xn.endsWith(`\\${base}`);
  });
  if (m) return { kind: "model", item: m };
  const l = state.loras.find((x) => {
    const ln = String(x.filename || x.name || "").toLowerCase();
    return ln === base || String(x.name || "").toLowerCase() === stem;
  });
  if (l) return { kind: "lora", item: l };
  return null;
}

async function copyTextToClipboard(text, label = "Copied") {
  if (!text) return;
  try {
    await navigator.clipboard.writeText(text);
    toast(label);
  } catch {
    toast("Could not copy to clipboard", true);
  }
}

async function startCivitaiDownload(model, ver, file) {
  if (!ver || !file) return toast("No downloadable file on this version", true);
  const dlHeaders = {};
  const civKey = getCivitaiKey();
  if (civKey) dlHeaders["X-Civitai-Api-Key"] = civKey;
  await apiJson("/api/v1/civitai/download", {
    method: "POST",
    headers: dlHeaders,
    body: JSON.stringify({
      source: state.civitaiSource,
      version_id: ver.id,
      filename: file.name,
      model_type: model.type || "Checkpoint",
      download_url: file.downloadUrl || null,
      api_key: civKey || null,
    }),
  });
  toast(`Downloading ${file.name}…`);
  pollCivitaiDownloads();
}

function useInstalledInStudio(installed, guide) {
  if (!installed) return;
  if (installed.kind === "model") {
    $("model-select").value = installed.item.name;
    renderSetupModelButton();
    if (guide) applyModelGuideToStudio(guide, { switchToStudio: true });
    else {
      applyAutoIntent({ preserveManual: false });
      closeModal("civitai-detail-modal");
      switchView("studio");
    }
    toast(`Selected ${installed.item.name}`);
  } else if (installed.kind === "lora") {
    if (!state.activeLoras.some((a) => a.name === installed.item.name)) {
      toggleLora(installed.item);
    }
    closeModal("civitai-detail-modal");
    switchView("studio");
    toast(`Added LoRA ${installed.item.name}`);
  }
}

function syncCivitaiDownloadButtons(downloads = state.civitaiDownloads) {
  const byKey = new Map();
  for (const d of downloads) {
    byKey.set(`${d.version_id}:${d.filename}`, d);
  }
  document.querySelectorAll("[data-civ-dl-key]").forEach((btn) => {
    const key = btn.dataset.civDlKey;
    const job = byKey.get(key);
    if (!job) return;
    const labelEl = btn.querySelector("span") || btn;
    if (job.status === "downloading") {
      const pct = Math.round((job.progress || 0) * 100);
      btn.classList.add("is-downloading");
      btn.disabled = true;
      labelEl.textContent = `${pct}%`;
    } else if (job.status === "done") {
      btn.classList.remove("is-downloading");
      btn.classList.add("is-installed");
      btn.disabled = false;
      labelEl.textContent = "Use in Studio";
    } else if (job.status === "error" || job.status === "cancelled") {
      btn.classList.remove("is-downloading");
      btn.disabled = false;
      labelEl.textContent = "Retry";
    }
  });
}

async function openCivitaiModelById(modelId, source = state.civitaiSource) {
  const headers = {};
  const key = getCivitaiKey();
  if (key) headers["X-Civitai-Api-Key"] = key;
  const tok = getGatewayToken().trim();
  if (tok) headers["Authorization"] = `Bearer ${tok}`;
  try {
    const res = await fetch(`/api/v1/civitai/models/${modelId}?source=${encodeURIComponent(source)}&compact=false`, { headers });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    if (data.model) openCivitaiDetail(data.model, 0, source);
  } catch (err) {
    toast(err.message || "Could not load Civitai model", true);
  }
}

function openCivitaiDetail(model, verIdx = 0, source = state.civitaiSource) {
  state.civitaiDetail = { model, verIdx, imgIdx: 0, source };
  renderCivitaiDetailModal();
  openModal("civitai-detail-modal", $("civ-detail-close"));
}

function renderCivitaiDetailStage() {
  const ctx = state.civitaiDetail;
  if (!ctx) return;
  const versions = ctx.model.modelVersions || [];
  const ver = versions[ctx.verIdx] || versions[0];
  const images = getCivitaiImages(ver);
  if (ctx.imgIdx >= images.length) ctx.imgIdx = 0;
  const cur = images[ctx.imgIdx];

  const imgEl = $("civ-detail-img");
  imgEl.src = cur ? cur.fullUrl : "";
  imgEl.alt = `${ctx.model.name || "Model"} sample ${ctx.imgIdx + 1}`;
  const dims = cur?.width && cur?.height ? ` · ${cur.width}×${cur.height}` : "";
  $("civ-detail-img-meta").textContent = images.length ? `${ctx.imgIdx + 1} / ${images.length}${dims}` : "No image";
  $("civ-detail-prev").classList.toggle("hidden", images.length <= 1);
  $("civ-detail-next").classList.toggle("hidden", images.length <= 1);

  const thumbs = $("civ-detail-thumbs");
  thumbs.innerHTML = "";
  if (images.length > 1) {
    images.forEach((im, idx) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = `civ-detail-thumb${idx === ctx.imgIdx ? " active" : ""}`;
      b.innerHTML = `<img src="${esc(im.thumbUrl)}" loading="lazy" alt="Sample ${idx + 1}" />`;
      b.onclick = () => {
        ctx.imgIdx = idx;
        renderCivitaiDetailStage();
      };
      thumbs.appendChild(b);
    });
  }
}

function renderCivitaiDetailModal() {
  const ctx = state.civitaiDetail;
  if (!ctx) return;
  const m = ctx.model;
  const versions = m.modelVersions || [];
  const ver = versions[ctx.verIdx] || versions[0] || {};
  const creator = m.creator?.username ? `@${m.creator.username}` : "";
  const dlCount = m.stats?.downloadCount ? `${formatCompactCount(m.stats.downloadCount)} downloads` : "";

  $("civ-detail-title").textContent = m.name || "Model details";
  $("civ-detail-sub").textContent = [creator, m.type, ver.baseModel, dlCount].filter(Boolean).join(" · ");
  $("civ-detail-open").href = `https://${ctx.source}/models/${encodeURIComponent(m.id)}`;

  const verSel = $("civ-detail-ver-select");
  verSel.innerHTML = versions
    .map((v, i) => `<option value="${i}"${i === ctx.verIdx ? " selected" : ""}>${esc(v.name || "Version")}${v.baseModel ? ` (${esc(v.baseModel)})` : ""}</option>`)
    .join("");
  verSel.onchange = () => {
    ctx.verIdx = parseInt(verSel.value, 10) || 0;
    ctx.imgIdx = 0;
    renderCivitaiDetailModal();
  };

  renderCivitaiDetailStage();

  const guide = buildModelGuide({
    name: `${m.name || ""} ${ver.name || ""}`,
    baseModel: ver.baseModel || "",
    type: m.type || "Checkpoint",
    description: m.description || "",
    verDescription: ver.description || "",
    trainedWords: ver.trainedWords || [],
  });

  const guideBox = $("civ-detail-guide");
  guideBox.innerHTML = `
    <div class="row-between">
      <span class="field-label">Recommended Model Guide · ${esc(guide.label)}${guide.fromCreator ? " (Creator hints)" : ""}</span>
      <button id="civ-detail-apply-guide" type="button" class="btn btn-primary btn-sm">Apply Guide to Studio</button>
    </div>
    <div class="civ-guide-grid">
      <div class="civ-guide-stat"><span class="civ-guide-stat-label">Sampler</span><span class="civ-guide-stat-val">${esc(guide.sampler)}</span></div>
      <div class="civ-guide-stat"><span class="civ-guide-stat-label">Steps</span><span class="civ-guide-stat-val">${esc(guide.stepsRange)} (${guide.steps})</span></div>
      <div class="civ-guide-stat"><span class="civ-guide-stat-label">CFG Scale</span><span class="civ-guide-stat-val">${esc(guide.cfgRange)} (${guide.cfg})</span></div>
      <div class="civ-guide-stat"><span class="civ-guide-stat-label">Size</span><span class="civ-guide-stat-val">${guide.width}×${guide.height}</span></div>
      <div class="civ-guide-stat"><span class="civ-guide-stat-label">${guide.loraWeight ? "LoRA Weight" : "Clip Skip"}</span><span class="civ-guide-stat-val">${esc(guide.loraWeight || String(guide.clipSkip))}</span></div>
    </div>
    <p class="civ-guide-tip">${esc(guide.tip)}</p>`;
  $("civ-detail-apply-guide").onclick = () => applyModelGuideToStudio(guide, { insertTriggers: guide.triggers.length > 0, switchToStudio: true });

  const trigWrap = $("civ-detail-triggers-wrap");
  const trigList = $("civ-detail-triggers");
  trigList.innerHTML = "";
  if (guide.triggers.length) {
    trigWrap.classList.remove("hidden");
    for (const kw of guide.triggers) {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "civ-trigger-chip";
      chip.title = "Click to copy keyword";
      chip.textContent = kw;
      chip.onclick = () => copyTextToClipboard(kw, `Copied "${kw}"`);
      trigList.appendChild(chip);
    }
    $("civ-detail-copy-triggers").onclick = () => copyTextToClipboard(guide.triggers.join(", "), "Copied all keywords");
    $("civ-detail-insert-triggers").onclick = () => {
      guide.triggers.slice(0, 8).forEach((w) => insertTriggerWord(w));
      toast("Inserted keywords into Studio prompt");
    };
  } else {
    trigWrap.classList.add("hidden");
  }

  const filesWrap = $("civ-detail-files");
  filesWrap.innerHTML = "";
  const files = ver.files || [];
  if (!files.length) {
    filesWrap.innerHTML = `<p class="muted-copy">No downloadable files on this version.</p>`;
  } else {
    for (const f of files) {
      const installed = findInstalledItem(f.name);
      const row = document.createElement("div");
      row.className = "civ-file-row";
      const dlKey = `${ver.id}:${f.name}`;
      row.innerHTML = `
        <div class="civ-file-meta">
          <span class="civ-file-name" title="${esc(f.name)}">${esc(f.name)}</span>
          <span class="civ-file-sub">${esc(formatFileBadges(f) || "Model file")}${f.primary ? " · Primary" : ""}</span>
        </div>
        <button type="button" class="btn ${installed ? "btn-secondary is-installed" : "btn-primary"} btn-sm" data-civ-dl-key="${esc(dlKey)}">
          <span>${installed ? "Use in Studio" : "Download"}</span>
        </button>`;
      const btn = row.querySelector("button");
      btn.onclick = async () => {
        if (installed) return useInstalledInStudio(installed, guide);
        btn.disabled = true;
        try {
          await startCivitaiDownload(m, ver, f);
        } catch (err) {
          toast(err.message, true);
          btn.disabled = false;
        }
      };
      filesWrap.appendChild(row);
    }
  }

  const descText = stripHtmlText(`${ver.description || ""} ${m.description || ""}`);
  $("civ-detail-desc").textContent = descText || "No creator notes provided.";
  $("civ-detail-desc-wrap").open = Boolean(descText && descText.length < 320);
  syncCivitaiDownloadButtons();
}

function renderCivitaiGrid() {
  const grid = $("civitai-grid");
  $("civitai-page").textContent = `Page ${state.civitaiPage}`;
  $("civitai-prev").disabled = state.civitaiPage <= 1;
  $("civitai-next").disabled = !state.civitaiNextCursor;

  grid.innerHTML = "";
  if (!state.civitaiItems.length) {
    grid.innerHTML = `<div class="gallery-empty-state"><p class="muted-copy">No models found on ${esc(state.civitaiSource)}.</p></div>`;
    return;
  }

  state.civitaiItems.forEach((m, idx) => {
    const versions = m.modelVersions || [];
    let activeVerIdx = 0;
    let activeImgIdx = 0;
    const firstVer = versions[0] || {};
    const images0 = getCivitaiImages(firstVer);
    const firstImg = images0[0];
    const firstFile = pickCivitaiFile(firstVer.files || []);
    const installed0 = firstFile ? findInstalledItem(firstFile.name) : null;
    const guide0 = buildModelGuide({
      name: `${m.name || ""} ${firstVer.name || ""}`,
      baseModel: firstVer.baseModel || "",
      type: m.type || "Checkpoint",
      description: m.description || "",
      verDescription: firstVer.description || "",
      trainedWords: firstVer.trainedWords || [],
    });

    const card = document.createElement("div");
    card.className = "civ-card";
    card.style.setProperty("--i", String(idx));

    const verOpts = versions
      .map((v, vi) => {
        const f = pickCivitaiFile(v.files || []);
        const badge = formatFileBadges(f);
        return `<option value="${vi}">${esc(v.name || "Version")}${v.baseModel ? ` (${esc(v.baseModel)})` : ""}${badge ? ` · ${esc(badge)}` : ""}</option>`;
      })
      .join("");

    const triggersHtml = guide0.triggers.length
      ? `<div class="civ-trigger-strip">${guide0.triggers
          .slice(0, 3)
          .map((kw) => `<button type="button" class="civ-trigger-chip" data-civ-kw="${esc(kw)}" title="Click to copy trigger word">${esc(kw)}</button>`)
          .join("")}${guide0.triggers.length > 3 ? `<span class="muted-copy">+${guide0.triggers.length - 3}</span>` : ""}</div>`
      : "";

    card.innerHTML = `
      <div class="civ-cover" tabindex="0" role="button" aria-label="Inspect ${esc(m.name)}">
        ${
          firstImg
            ? `<img class="civ-cover-blur" src="${esc(firstImg.thumbUrl)}" loading="lazy" alt="" aria-hidden="true" />
               <img class="civ-cover-img" src="${esc(firstImg.cardUrl)}" loading="lazy" alt="${esc(m.name)}" />`
            : `<span class="civ-cover-empty">No preview</span>`
        }
        ${
          images0.length > 1
            ? `<button type="button" class="civ-cover-nav civ-cover-prev" aria-label="Previous image">‹</button>
               <button type="button" class="civ-cover-nav civ-cover-next" aria-label="Next image">›</button>`
            : ""
        }
        <div class="civ-cover-top">
          <div class="civ-cover-top-left">
            ${installed0 ? `<span class="style-badge civ-badge-installed">Installed</span>` : ""}
            ${guide0.turbo ? `<span class="style-badge civ-badge-turbo">Fast</span>` : ""}
          </div>
          ${images0.length > 1 ? `<span class="civ-cover-counter">1 / ${images0.length}</span>` : ""}
        </div>
        <div class="civ-cover-badges">
          <span class="style-badge">${esc(m.type || "Model")}</span>
          ${firstVer.baseModel ? `<span class="style-badge">${esc(firstVer.baseModel)}</span>` : ""}
        </div>
      </div>
      <div class="civ-body">
        <h3 class="civ-title" title="${esc(m.name)}">${esc(m.name)}</h3>
        <div class="civ-meta-row">
          <span class="truncate">${esc(m.creator?.username ? `@${m.creator.username}` : "Civitai")}</span>
          <span>${m.stats?.downloadCount ? `${formatCompactCount(m.stats.downloadCount)} dl` : ""}</span>
        </div>
        <div class="civ-guide-pill" title="Recommended settings">${esc(guide0.sampler)} · ${guide0.steps} steps · CFG ${guide0.cfg}</div>
        ${triggersHtml}
        ${versions.length ? `<select class="civ-ver-select" aria-label="Select version">${verOpts}</select>` : ""}
        <div class="civ-actions">
          <button type="button" class="btn ${installed0 ? "btn-secondary is-installed" : "btn-primary"} btn-sm civ-dl-btn" data-civ-dl-key="${esc(
            `${firstVer.id || 0}:${firstFile?.name || ""}`
          )}">${svgIcon("download", true)}<span>${installed0 ? "Use in Studio" : "Download"}</span></button>
          <button type="button" class="btn btn-secondary btn-sm civ-guide-btn">Guide</button>
        </div>
      </div>`;

    const coverEl = card.querySelector(".civ-cover");
    const fgImg = card.querySelector(".civ-cover-img");
    const blurImg = card.querySelector(".civ-cover-blur");
    if (fgImg) {
      if (fgImg.complete && fgImg.naturalWidth > 0) fgImg.classList.add("is-loaded");
      fgImg.addEventListener("load", () => fgImg.classList.add("is-loaded"));
    }

    const updateCardImage = () => {
      const ver = versions[activeVerIdx] || {};
      const imgs = getCivitaiImages(ver);
      if (!imgs.length || !fgImg) return;
      activeImgIdx = (activeImgIdx + imgs.length) % imgs.length;
      fgImg.classList.remove("is-loaded");
      fgImg.src = imgs[activeImgIdx].cardUrl;
      if (blurImg) blurImg.src = imgs[activeImgIdx].thumbUrl;
      const counter = card.querySelector(".civ-cover-counter");
      if (counter) counter.textContent = `${activeImgIdx + 1} / ${imgs.length}`;
    };

    const prevImgBtn = card.querySelector(".civ-cover-prev");
    const nextImgBtn = card.querySelector(".civ-cover-next");
    if (prevImgBtn) {
      prevImgBtn.onclick = (e) => {
        e.stopPropagation();
        activeImgIdx -= 1;
        updateCardImage();
      };
    }
    if (nextImgBtn) {
      nextImgBtn.onclick = (e) => {
        e.stopPropagation();
        activeImgIdx += 1;
        updateCardImage();
      };
    }

    coverEl.onclick = () => openCivitaiDetail(m, activeVerIdx);
    coverEl.onkeydown = (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        openCivitaiDetail(m, activeVerIdx);
      }
    };
    card.querySelector(".civ-title").onclick = () => openCivitaiDetail(m, activeVerIdx);
    card.querySelector(".civ-guide-btn").onclick = () => openCivitaiDetail(m, activeVerIdx);

    card.querySelectorAll("[data-civ-kw]").forEach((kwBtn) => {
      kwBtn.onclick = () => copyTextToClipboard(kwBtn.dataset.civKw, `Copied "${kwBtn.dataset.civKw}"`);
    });

    const verSel = card.querySelector(".civ-ver-select");
    const dlBtn = card.querySelector(".civ-dl-btn");
    if (verSel) {
      verSel.onchange = () => {
        activeVerIdx = parseInt(verSel.value, 10) || 0;
        activeImgIdx = 0;
        updateCardImage();
        const ver = versions[activeVerIdx] || {};
        const file = pickCivitaiFile(ver.files || []);
        const inst = file ? findInstalledItem(file.name) : null;
        dlBtn.dataset.civDlKey = `${ver.id || 0}:${file?.name || ""}`;
        dlBtn.classList.toggle("is-installed", Boolean(inst));
        dlBtn.classList.toggle("btn-primary", !inst);
        dlBtn.classList.toggle("btn-secondary", Boolean(inst));
        dlBtn.querySelector("span").textContent = inst ? "Use in Studio" : "Download";
        syncCivitaiDownloadButtons();
      };
    }

    dlBtn.onclick = async () => {
      const ver = versions[activeVerIdx] || {};
      const file = pickCivitaiFile(ver.files || []);
      const inst = file ? findInstalledItem(file.name) : null;
      if (inst) {
        const g = buildModelGuide({
          name: `${m.name || ""} ${ver.name || ""}`,
          baseModel: ver.baseModel || "",
          type: m.type || "Checkpoint",
          description: m.description || "",
          verDescription: ver.description || "",
          trainedWords: ver.trainedWords || [],
        });
        return useInstalledInStudio(inst, g);
      }
      dlBtn.disabled = true;
      try {
        await startCivitaiDownload(m, ver, file);
      } catch (err) {
        toast(err.message, true);
        dlBtn.disabled = false;
      }
    };
    grid.appendChild(card);
  });
  syncCivitaiDownloadButtons();
}

on("civ-detail-close", "click", () => closeModal("civitai-detail-modal"));
on("civ-detail-prev", "click", () => {
  if (!state.civitaiDetail) return;
  const ver = (state.civitaiDetail.model.modelVersions || [])[state.civitaiDetail.verIdx];
  const len = getCivitaiImages(ver).length;
  if (len <= 1) return;
  state.civitaiDetail.imgIdx = (state.civitaiDetail.imgIdx - 1 + len) % len;
  renderCivitaiDetailStage();
});
on("civ-detail-next", "click", () => {
  if (!state.civitaiDetail) return;
  const ver = (state.civitaiDetail.model.modelVersions || [])[state.civitaiDetail.verIdx];
  const len = getCivitaiImages(ver).length;
  if (len <= 1) return;
  state.civitaiDetail.imgIdx = (state.civitaiDetail.imgIdx + 1) % len;
  renderCivitaiDetailStage();
});

on("btn-civitai-nsfw", "click", () => {
  state.civitaiNsfw = !state.civitaiNsfw;
  const btn = $("btn-civitai-nsfw");
  btn.textContent = state.civitaiNsfw ? "NSFW: On" : "NSFW: Off";
  btn.setAttribute("aria-pressed", String(state.civitaiNsfw));
  btn.classList.toggle("is-accent", state.civitaiNsfw);
  loadCivitaiModels({ resetPage: true });
});

$$("#civitai-quick-chips .choice-btn").forEach((btn) =>
  btn.addEventListener("click", () => {
    const wasActive = btn.classList.contains("active");
    $$("#civitai-quick-chips .choice-btn").forEach((b) => b.classList.remove("active"));
    if (wasActive) {
      $("civitai-search").value = "";
      $("civitai-base-model").value = "";
      state.civitaiType = "All";
      $$("#civitai-type-bar .choice-btn").forEach((b) => b.classList.toggle("active", b.dataset.civType === "All"));
      return loadCivitaiModels({ resetPage: true });
    }
    btn.classList.add("active");
    $("civitai-search").value = btn.dataset.civQuickQuery || "";
    $("civitai-base-model").value = btn.dataset.civQuickBase || "";
    const qType = btn.dataset.civQuickType || "All";
    state.civitaiType = qType;
    $$("#civitai-type-bar .choice-btn").forEach((b) => b.classList.toggle("active", b.dataset.civType === qType));
    loadCivitaiModels({ resetPage: true });
  })
);

$$("#civitai-source-seg .seg-btn").forEach((btn) =>
  btn.addEventListener("click", () => {
    $$("#civitai-source-seg .seg-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    syncSegThumb($("civitai-source-seg"));
    state.civitaiSource = btn.dataset.civSource || "civitai.com";
    loadCivitaiModels({ resetPage: true });
  })
);

$$("#civitai-type-bar .choice-btn").forEach((btn) =>
  btn.addEventListener("click", () => {
    $$("#civitai-type-bar .choice-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.civitaiType = btn.dataset.civType || "All";
    loadCivitaiModels({ resetPage: true });
  })
);

on("civitai-sort", "change", () => loadCivitaiModels({ resetPage: true }));
on("civitai-base-model", "change", () => loadCivitaiModels({ resetPage: true }));
on("btn-civitai-search", "click", () => loadCivitaiModels({ resetPage: true }));
on("civitai-search", "keydown", (e) => {
  if (e.key === "Enter") loadCivitaiModels({ resetPage: true });
});
on("civitai-prev", "click", () => {
  if (state.civitaiPage > 1) {
    state.civitaiPage -= 1;
    loadCivitaiModels();
  }
});
on("civitai-next", "click", () => {
  if (!state.civitaiNextCursor) return;
  state.civitaiCursors[state.civitaiPage] = state.civitaiNextCursor;
  state.civitaiPage += 1;
  loadCivitaiModels();
});
async function refreshSecretsStatus() {
  const statusEl = $("civitai-key-status");
  if (!statusEl) return;
  try {
    const st = await apiJson("/api/v1/settings/secrets");
    if (st.civitai_api_key_set) {
      statusEl.textContent = `Saved in .env (${st.civitai_api_key_preview || "set"}) · MCP ready`;
    } else {
      statusEl.textContent = "Not saved in .env yet.";
    }
  } catch {
    statusEl.textContent = "";
  }
}

on("btn-civitai-key", "click", () => {
  $("civitai-key-input").value = getCivitaiKey();
  togglePopover("popover-civitai-key", $("btn-civitai-key"));
  refreshSecretsStatus();
});
on("btn-civitai-key-save", "click", async () => {
  const val = $("civitai-key-input").value.trim();
  if (val) localStorage.setItem(CIVITAI_KEY_STORAGE, val);
  else localStorage.removeItem(CIVITAI_KEY_STORAGE);
  try {
    await apiJson("/api/v1/settings/secrets", {
      method: "POST",
      body: JSON.stringify({ civitai_api_key: val }),
    });
  } catch (err) {
    toast(err.message || "Could not save .env", true);
  }
  closePopovers();
  toast(val ? "Civitai API key saved to .env (UI + MCP)" : "Civitai API key cleared");
  if (!$("view-civitai").classList.contains("hidden")) loadCivitaiModels({ resetPage: true });
});
on("btn-civitai-key-clear", "click", async () => {
  $("civitai-key-input").value = "";
  localStorage.removeItem(CIVITAI_KEY_STORAGE);
  try {
    await apiJson("/api/v1/settings/secrets", {
      method: "POST",
      body: JSON.stringify({ civitai_api_key: "" }),
    });
  } catch {}
  closePopovers();
  toast("Civitai API key cleared from .env");
});

// ---------- Popover Triggers & Shortcuts ----------
on("btn-open-presets", "click", () => togglePopover("popover-presets", $("btn-open-presets")));
on("btn-open-loras", "click", () => togglePopover("popover-loras", $("btn-open-loras")));
on("btn-open-shape", "click", () => togglePopover("popover-shape", $("btn-open-shape")));
on("btn-open-hires", "click", () => togglePopover("popover-hires", $("btn-open-hires")));
on("btn-open-steps", "click", () => togglePopover("popover-steps", $("btn-open-steps")));
on("btn-open-batch", "click", () => togglePopover("popover-batch", $("btn-open-batch")));
on("btn-open-history", "click", () => {
  renderHistoryList();
  togglePopover("popover-history", $("btn-open-history"));
});
on("btn-status", "click", () => togglePopover("popover-status", $("btn-status")));

document.addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
    e.preventDefault();
    return runGenerate();
  }
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z" && state.editorActive) {
    e.preventDefault();
    return undoMaskStroke();
  }
  if (!$("civitai-detail-modal").classList.contains("hidden")) {
    if (e.key === "Escape") closeModal("civitai-detail-modal");
    if (e.key === "ArrowLeft") $("civ-detail-prev").click();
    if (e.key === "ArrowRight") $("civ-detail-next").click();
    return;
  }
  if (!$("lightbox").classList.contains("hidden")) {
    if (e.key === "Escape") closeModal("lightbox");
    if (e.key === "ArrowLeft") $("lb-prev").click();
    if (e.key === "ArrowRight") $("lb-next").click();
    return;
  }
  if (!$("library-modal").classList.contains("hidden")) {
    if (e.key === "Escape") closeModal("library-modal");
    return;
  }
  if (e.key === "Escape" && state.settingsOpen) return closeSettingsDrawer();
  if (e.key === "Escape" && state.openPopoverId) closePopovers();
});

// ---------- Live Jobs Queue & Agent Sync ----------
function renderJobsUI() {
  const pill = $("agent-activity-pill");
  const wrap = $("status-queue-wrap");
  const listEl = $("status-queue-list");
  if (!pill || !wrap || !listEl) return;

  const active = state.jobs.filter((j) => j.status === "running" || j.status === "queued");
  const mcpActive = active.find((j) => j.source === "mcp");
  if (mcpActive) {
    pill.textContent = mcpActive.status === "running" ? "Agent generating…" : `Agent queued (${active.length})`;
    pill.classList.remove("hidden");
  } else if (active.length > 0) {
    pill.textContent = `Queue: ${active.length}`;
    pill.classList.remove("hidden");
  } else {
    pill.classList.add("hidden");
  }

  if (!state.jobs.length) {
    wrap.classList.add("hidden");
    listEl.innerHTML = "";
    return;
  }

  wrap.classList.remove("hidden");
  listEl.innerHTML = state.jobs
    .slice(0, 8)
    .map((j) => {
      const canCancel = j.status === "queued" || j.status === "running";
      const badge = `${j.source.toUpperCase()} · ${j.status}`;
      return `<div class="queue-row">
        <div class="queue-meta">
          <span class="queue-title">${esc(j.prompt_preview || j.kind)}</span>
          <span class="queue-sub">${esc(badge)}</span>
        </div>
        ${canCancel ? `<button type="button" class="btn btn-ghost btn-sm job-cancel-btn" data-job-id="${esc(j.id)}">Cancel</button>` : ""}
      </div>`;
    })
    .join("");
  listEl.querySelectorAll(".job-cancel-btn").forEach((btn) => {
    btn.onclick = async () => {
      try {
        await apiJson(`/api/v1/jobs/${encodeURIComponent(btn.dataset.jobId)}/cancel`, { method: "POST" });
      } catch (err) {
        toast(err.message, true);
      }
    };
  });
}

function upsertJob(job) {
  if (!job || !job.id) return;
  const idx = state.jobs.findIndex((j) => j.id === job.id);
  if (idx >= 0) state.jobs[idx] = job;
  else state.jobs.unshift(job);
  state.jobs = state.jobs.slice(0, 30);
  renderJobsUI();
}

function connectJobEvents() {
  if (state.jobEventSource) return;
  try {
    const es = new EventSource(withTokenQuery("/api/v1/jobs/events"));
    state.jobEventSource = es;
    es.addEventListener("snapshot", (e) => {
      try {
        const data = JSON.parse(e.data);
        if (Array.isArray(data.jobs)) {
          state.jobs = data.jobs.slice(0, 30);
          renderJobsUI();
        }
      } catch {}
    });
    ["job_queued", "job_started", "job_cancelled", "job_error"].forEach((evName) => {
      es.addEventListener(evName, (e) => {
        try {
          const data = JSON.parse(e.data);
          upsertJob(data.job);
        } catch {}
      });
    });
    es.addEventListener("job_done", (e) => {
      try {
        const data = JSON.parse(e.data);
        const job = data.job;
        upsertJob(job);
        loadGallery();
        if (job?.source === "mcp") {
          toast("Agent generated image");
          const rel = job.result?.rel_paths?.[0] || job.result?.rel_path;
          if (rel && !state.editorActive) {
            clearLivePreview();
            const url = `/gallery/files/${encodeURI(rel)}`;
            $("output-img").src = url;
            $("btn-download-out").href = url;
            $("stage-actions").classList.remove("hidden");
            const m = job.result?.metadata;
            if (m?.width && m?.height) {
              $("output-meta-summary").textContent = `${m.width} × ${m.height}${job.result?.elapsed_s ? ` · ${job.result.elapsed_s}s` : ""}`;
            }
            syncStageView();
          }
        }
      } catch {}
    });
    es.onerror = () => {
      es.close();
      state.jobEventSource = null;
      setTimeout(connectJobEvents, 4000);
    };
  } catch {}
}

on("btn-clear-completed-jobs", "click", async () => {
  try {
    await apiJson("/api/v1/jobs/completed", { method: "DELETE" });
    state.jobs = state.jobs.filter((j) => j.status === "queued" || j.status === "running");
    renderJobsUI();
  } catch (err) {
    toast(err.message, true);
  }
});

// ---------- Presets & Gateway Token ----------
function clearActivePreset({ silent = false } = {}) {
  state.activePresetName = null;
  if ($("prompt-prefix-input")) $("prompt-prefix-input").value = "";
  if ($("prompt-suffix-input")) $("prompt-suffix-input").value = "";
  renderPresetsUI();
  syncContextStrip();
  if (!silent) toast("Cleared active preset");
}

function renderPresetsUI() {
  const sel = $("preset-select");
  if (sel) {
    sel.innerHTML = state.presets
      .map((p) => `<option value="${esc(p.name)}">${esc(p.name)}${p.builtin ? " (Built-in)" : ""}</option>`)
      .join("");
    if (state.activePresetName && state.presets.some((p) => p.name === state.activePresetName)) {
      sel.value = state.activePresetName;
    }
  }
  const quick = $("preset-quick-list");
  if (quick) {
    quick.innerHTML = "";
    if (!state.presets.length) {
      quick.innerHTML = `<p class="muted-copy" style="padding:8px 4px">No presets available yet.</p>`;
    } else {
      for (const p of state.presets) {
        const active = state.activePresetName === p.name;
        const lCount = Array.isArray(p.loras) ? p.loras.length : 0;
        const spec = [p.model || "Active model", lCount ? `${lCount} LoRA${lCount > 1 ? "s" : ""}` : "", `${p.steps} steps`, `CFG ${p.cfg_scale}`]
          .filter(Boolean)
          .join(" · ");
        const sub = p.description ? `${p.description} — ${spec}` : spec;
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = `popover-row${active ? " active" : ""}`;
        btn.innerHTML = `<span class="row-main"><span class="row-title">${esc(p.name)}${p.builtin ? " (Built-in)" : ""}</span><span class="row-sub">${esc(sub)}</span></span>${active ? svgIcon("check", true) : ""}`;
        btn.onclick = () => {
          applyPresetByName(p.name);
          closePopovers();
        };
        quick.appendChild(btn);
      }
    }
  }
}

async function loadPresets() {
  try {
    const data = await apiJson("/api/v1/presets");
    state.presets = data.presets || [];
    renderPresetsUI();
  } catch {}
}

function applyPresetByName(name) {
  const p = state.presets.find((x) => x.name === name);
  if (!p) return;
  if (p.model && state.models.some((m) => m.name === p.model)) {
    $("model-select").value = p.model;
    renderSetupModelButton();
  }
  if (Array.isArray(p.loras)) {
    state.activeLoras = p.loras
      .filter((x) => x && x.name)
      .map((x) => {
        const installed = state.loras.find((l) => l.name === x.name || l.name.toLowerCase().includes(String(x.name).toLowerCase()));
        return {
          name: installed ? installed.name : x.name,
          weight: Number(x.weight ?? 1.0),
          trigger_words: installed?.trigger_words || [],
        };
      });
    renderLorasUI();
  }
  $("width-input").value = String(p.width || 1024);
  $("height-input").value = String(p.height || 1024);
  $("steps-input").value = String(p.steps || 20);
  $("cfg-input").value = String(p.cfg_scale ?? 6.5);
  $("sampler-select").value = p.sampler || "auto";
  $("vram-profile").value = p.vram_profile || "auto";
  $("neg-prompt-input").value = p.negative_prompt || "";
  if ($("prompt-prefix-input")) $("prompt-prefix-input").value = p.prompt_prefix || "";
  if ($("prompt-suffix-input")) $("prompt-suffix-input").value = p.prompt_suffix || "";
  if (p.upscale_factor && p.upscale_factor > 1.01) {
    state.hiresScale = p.upscale_factor;
    state.hiresDenoise = p.hires_denoise ?? 0.42;
    $("hires-steps-input").value = String(p.hires_steps || 0);
  } else {
    state.hiresScale = 1;
  }
  state.manualSteps = true;
  state.manualCfg = true;
  state.manualProfile = true;
  state.manualSampler = true;
  state.activePresetName = p.name;
  updateShapeLabel();
  syncStepsUI();
  renderPresetsUI();
  syncContextStrip();
  refreshPlan();
  toast(`Applied preset "${p.name}"`);
}

function applySelectedPreset() {
  applyPresetByName($("preset-select")?.value);
}

async function saveCurrentAsPreset() {
  const raw = window.prompt("Preset name (letters, digits, _ or -):", state.activePresetName || "");
  if (!raw || !raw.trim()) return;
  try {
    await apiJson("/api/v1/presets", {
      method: "POST",
      body: JSON.stringify({
        name: raw.trim(),
        description: "Saved from Arc-Forge Studio",
        model: $("model-select").value || null,
        loras: state.activeLoras.map((l) => ({ name: l.name, weight: l.weight })),
        width: parseInt($("width-input").value, 10) || 1024,
        height: parseInt($("height-input").value, 10) || 1024,
        steps: parseInt($("steps-input").value, 10) || 20,
        cfg_scale: parseFloat($("cfg-input").value) || 6.5,
        sampler: $("sampler-select").value,
        vram_profile: $("vram-profile").value,
        negative_prompt: $("neg-prompt-input").value || "",
        prompt_prefix: $("prompt-prefix-input")?.value || "",
        prompt_suffix: $("prompt-suffix-input")?.value || "",
        upscale_factor: state.hiresScale,
        hires_upscaler: $("hires-upscaler-select").value || null,
        hires_steps: parseInt($("hires-steps-input").value, 10) || 0,
        hires_denoise: state.hiresDenoise,
      }),
    });
    state.activePresetName = raw.trim();
    await loadPresets();
    syncContextStrip();
    toast(`Saved preset "${raw.trim()}"`);
  } catch (err) {
    toast(err.message, true);
  }
}

on("btn-apply-preset", "click", applySelectedPreset);
on("btn-save-preset", "click", saveCurrentAsPreset);
if ($("btn-quick-save-preset")) on("btn-quick-save-preset", "click", saveCurrentAsPreset);

on("btn-delete-preset", "click", async () => {
  const name = $("preset-select")?.value;
  if (!name) return;
  try {
    await apiJson(`/api/v1/presets/${encodeURIComponent(name)}`, { method: "DELETE" });
    if (state.activePresetName === name) clearActivePreset({ silent: true });
    await loadPresets();
    toast(`Deleted preset "${name}"`);
  } catch (err) {
    toast(err.message, true);
  }
});

if ($("gateway-token-input")) {
  $("gateway-token-input").value = getGatewayToken();
}
on("btn-save-gateway-token", "click", () => {
  const val = $("gateway-token-input").value.trim();
  if (val) localStorage.setItem(GATEWAY_TOKEN_STORAGE, val);
  else localStorage.removeItem(GATEWAY_TOKEN_STORAGE);
  if (state.jobEventSource) {
    state.jobEventSource.close();
    state.jobEventSource = null;
  }
  disconnectEvents();
  connectJobEvents();
  refreshTelemetry();
  loadPresets();
  loadGallery();
  toast(val ? "Gateway API token saved" : "Gateway API token cleared");
});

// ---------- Boot ----------
updateShapeLabel();
syncStepsUI();
syncBatchUI();
renderHistoryList();
syncStageView();
syncAllThumbs();
bindLiquidSheen();
refreshTelemetry();
setInterval(refreshTelemetry, 4000);
connectJobEvents();
loadPresets();
loadModelsAndLoras();
loadGallery();
