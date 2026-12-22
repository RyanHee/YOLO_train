const palette = ["#f4762f", "#53a7c3", "#d4a73d", "#7bb36a", "#c86ba4", "#5f88ff"];
const DEFAULT_MODEL_PATH = ".\\Models\\yoloe-26x-seg.pt";
const AUTO_SAVE_DELAY_MS = 900;

const state = {
  session: emptySession(),
  classes: [{ id: 0, name: "class_0" }],
  selectedClassId: 0,
  mode: "draw",
  referenceDirty: false,
  imageDirty: false,
  busyCount: 0,
  busyMessage: "",
  errorMessage: "",
  autoSave: {
    referenceTimer: null,
    imageTimer: null,
    referenceInFlight: false,
    imageInFlight: false,
  },
};

const elements = {
  sourceTypeInput: document.getElementById("sourceTypeInput"),
  inputPathInput: document.getElementById("inputPathInput"),
  pickInputPathButton: document.getElementById("pickInputPathButton"),
  framesDirGroup: document.getElementById("framesDirGroup"),
  framesDirInput: document.getElementById("framesDirInput"),
  pickFramesDirButton: document.getElementById("pickFramesDirButton"),
  clearFramesDirButton: document.getElementById("clearFramesDirButton"),
  outputDirInput: document.getElementById("outputDirInput"),
  pickOutputDirButton: document.getElementById("pickOutputDirButton"),
  clearOutputDirButton: document.getElementById("clearOutputDirButton"),
  modelPathInput: document.getElementById("modelPathInput"),
  pickModelPathButton: document.getElementById("pickModelPathButton"),
  defaultModelPathButton: document.getElementById("defaultModelPathButton"),
  fpsInput: document.getElementById("fpsInput"),
  recursiveInput: document.getElementById("recursiveInput"),
  sourceSummary: document.getElementById("sourceSummary"),
  imageList: document.getElementById("imageList"),
  appStatus: document.getElementById("appStatus"),
  busyOverlay: document.getElementById("busyOverlay"),
  busyTitle: document.getElementById("busyTitle"),
  openSourceButton: document.getElementById("openSourceButton"),
  rerunButton: document.getElementById("rerunButton"),
  saveReferenceButton: document.getElementById("saveReferenceButton"),
  classSelect: document.getElementById("classSelect"),
  modeSelect: document.getElementById("modeSelect"),
  undoRef: document.getElementById("undoRef"),
  redoRef: document.getElementById("redoRef"),
  deleteRef: document.getElementById("deleteRef"),
  addClassButton: document.getElementById("addClassButton"),
  classTable: document.getElementById("classTable"),
  selectionSpecInput: document.getElementById("selectionSpecInput"),
  confInput: document.getElementById("confInput"),
  imgszInput: document.getElementById("imgszInput"),
  deviceInput: document.getElementById("deviceInput"),
  autoLabelButton: document.getElementById("autoLabelButton"),
  saveImageButton: document.getElementById("saveImageButton"),
  referenceList: document.getElementById("referenceList"),
  undoReview: document.getElementById("undoReview"),
  redoReview: document.getElementById("redoReview"),
  deleteReview: document.getElementById("deleteReview"),
  setAsReferenceButton: document.getElementById("setAsReferenceButton"),
  thumbList: document.getElementById("thumbList"),
};

const referenceScene = createScene("referenceCanvas", "referenceStatus", "reference");
const reviewScene = createScene("reviewCanvas", "reviewStatus", "review");

wireControls();
void loadSession();

function emptySession() {
  return {
    source: null,
    settings: { model_path: DEFAULT_MODEL_PATH, conf: 0.25, imgsz: 640, device: "", recursive: false },
    classes: [{ id: 0, name: "class_0" }],
    references: [],
    images: [],
    batches: [],
    current_reference_id: null,
    current_image_id: null,
    current_reference: null,
    current_image: null,
    status_message: "No image directory or video is open.",
  };
}

function createScene(canvasId, statusId, kind) {
  const canvas = document.getElementById(canvasId);
  const ctx = canvas.getContext("2d");
  const scene = {
    kind,
    canvas,
    ctx,
    boxes: [],
    selectedBoxId: null,
    drag: null,
    history: { past: [], future: [] },
    statusNode: document.getElementById(statusId),
    image: null,
    imageUrl: "",
  };

  canvas.addEventListener("mousedown", (event) => onPointerDown(scene, event));
  canvas.addEventListener("mousemove", (event) => onPointerMove(scene, event));
  window.addEventListener("mouseup", () => onPointerUp(scene));
  canvas.addEventListener("mouseleave", () => onPointerUp(scene));
  canvas.addEventListener("dblclick", (event) => onDoubleClick(scene, event));
  drawScene(scene);
  return scene;
}

function wireControls() {
  elements.sourceTypeInput.addEventListener("change", () => {
    resetSuggestedPathModes();
    updateSourceTypeUi();
    syncSuggestedPaths();
  });
  elements.pickInputPathButton.addEventListener("click", () => {
    void runAction("Select input path", async () => {
      const selectedPath = await pickPath({
        dialog_type: "input_path",
        source_type: elements.sourceTypeInput.value,
        current_path: elements.inputPathInput.value.trim() || null,
      });
      if (selectedPath) {
        elements.inputPathInput.value = selectedPath;
        resetSuggestedPathModes();
        syncSuggestedPaths();
      }
    });
  });
  elements.pickFramesDirButton.addEventListener("click", () => {
    void runAction("Select frame output directory", async () => {
      const selectedPath = await pickPath({
        dialog_type: "directory",
        current_path: elements.framesDirInput.value.trim() || elements.outputDirInput.value.trim() || null,
      });
      if (selectedPath) {
        elements.framesDirInput.value = selectedPath;
        elements.framesDirInput.dataset.mode = "manual";
      }
    });
  });
  elements.clearFramesDirButton.addEventListener("click", () => {
    const defaults = deriveSuggestedPaths();
    elements.framesDirInput.value = defaults.frames_dir;
    elements.framesDirInput.dataset.mode = "auto";
  });
  elements.pickOutputDirButton.addEventListener("click", () => {
    void runAction("Select annotation output directory", async () => {
      const selectedPath = await pickPath({
        dialog_type: "directory",
        current_path: elements.outputDirInput.value.trim() || null,
      });
      if (selectedPath) {
        elements.outputDirInput.value = selectedPath;
        elements.outputDirInput.dataset.mode = "manual";
      }
    });
  });
  elements.clearOutputDirButton.addEventListener("click", () => {
    const defaults = deriveSuggestedPaths();
    elements.outputDirInput.value = defaults.output_dir;
    elements.outputDirInput.dataset.mode = "auto";
  });
  elements.pickModelPathButton.addEventListener("click", () => {
    void runAction("Select model file", async () => {
      const selectedPath = await pickPath({
        dialog_type: "model_path",
        current_path: elements.modelPathInput.value.trim() || DEFAULT_MODEL_PATH,
      });
      if (selectedPath) {
        elements.modelPathInput.value = selectedPath;
      }
    });
  });
  elements.defaultModelPathButton.addEventListener("click", () => {
    elements.modelPathInput.value = DEFAULT_MODEL_PATH;
  });
  elements.classSelect.addEventListener("change", (event) => {
    state.selectedClassId = Number(event.target.value);
    drawScene(referenceScene);
    drawScene(reviewScene);
  });
  elements.modeSelect.addEventListener("change", (event) => {
    state.mode = event.target.value;
  });

  bindHistoryButtons(referenceScene, elements.undoRef, elements.redoRef, elements.deleteRef);
  bindHistoryButtons(reviewScene, elements.undoReview, elements.redoReview, elements.deleteReview);

  elements.addClassButton.addEventListener("click", () => {
    const nextId = state.classes.length;
    state.classes.push({ id: nextId, name: `class_${nextId}` });
    state.selectedClassId = nextId;
    state.referenceDirty = true;
    renderClassManager();
    syncClassSelect();
    drawScene(referenceScene);
    drawScene(reviewScene);
    scheduleAutoSave("reference");
    renderStatus();
  });

  elements.openSourceButton.addEventListener("click", () => {
    void runAction("OpenInput source", async () => {
      const session = await apiJson("/api/open-source", {
        method: "POST",
        body: JSON.stringify(collectOpenSourcePayload()),
      });
      applySession(session);
    });
  });

  elements.saveReferenceButton.addEventListener("click", () => {
    void runAction("Save reference image", async () => {
      await saveCurrentReference({ force: true });
    });
  });

  elements.saveImageButton.addEventListener("click", () => {
    void runAction("Save current annotations", async () => {
      await saveCurrentImage({ force: true });
    });
  });

  elements.autoLabelButton.addEventListener("click", () => {
    void runAction("Run automatic annotation", async () => {
      await runAutoLabel();
    });
  });

  elements.rerunButton.addEventListener("click", () => {
    void runAction("Rerun automatic annotation", async () => {
      await runAutoLabel();
    });
  });

  elements.setAsReferenceButton.addEventListener("click", () => {
    void runAction("Use current image as the new reference", async () => {
      const image = state.session.current_image;
      if (!image) {
        throw new Error("No image is currently available.");
      }
      await saveCurrentImage({ force: true, silent: true });
      const response = await apiJson("/api/reference/from-image", {
        method: "POST",
        body: JSON.stringify({ image_id: image.id }),
      });
      applySession(response.session);
    });
  });

  window.addEventListener("keydown", (event) => {
    if (isEditableTarget(event.target)) {
      return;
    }
    if (event.key === "Delete") {
      if (reviewScene.selectedBoxId) {
        deleteSelectedBox(reviewScene);
        return;
      }
      if (referenceScene.selectedBoxId) {
        deleteSelectedBox(referenceScene);
      }
      return;
    }
    if (event.key === "ArrowUp" || event.key === "ArrowDown") {
      event.preventDefault();
      void navigateSelectedImage(event.key === "ArrowUp" ? -1 : 1);
    }
  });

  updateSourceTypeUi();
  syncClassSelect();
  renderClassManager();
  renderLists();
  renderStatus();
}

function bindHistoryButtons(scene, undoButton, redoButton, deleteButton) {
  undoButton.addEventListener("click", () => undoScene(scene));
  redoButton.addEventListener("click", () => redoScene(scene));
  deleteButton.addEventListener("click", () => deleteSelectedBox(scene));
}

async function loadSession() {
  await runAction("Load session", async () => {
    const session = await apiJson("/api/session");
    applySession(session);
  }, { silentError: false });
}

async function runAction(label, handler, options = {}) {
  state.busyCount += 1;
  state.busyMessage = label;
  renderStatus();
  try {
    return await handler();
  } catch (error) {
    state.errorMessage = error instanceof Error ? error.message : String(error);
    renderStatus();
    if (!options.silentError) {
      console.error(error);
    }
    return null;
  } finally {
    state.busyCount = Math.max(0, state.busyCount - 1);
    if (state.busyCount === 0) {
      state.busyMessage = "";
    }
    renderStatus();
  }
}

function clearAutoSaveTimer(kind) {
  const timerKey = kind === "image" ? "imageTimer" : "referenceTimer";
  if (state.autoSave[timerKey]) {
    clearTimeout(state.autoSave[timerKey]);
    state.autoSave[timerKey] = null;
  }
}

function clearAutoSaveTimers() {
  clearAutoSaveTimer("reference");
  clearAutoSaveTimer("image");
}

function scheduleAutoSave(kind) {
  clearAutoSaveTimer(kind);
  const timerKey = kind === "image" ? "imageTimer" : "referenceTimer";
  state.autoSave[timerKey] = setTimeout(() => {
    state.autoSave[timerKey] = null;
    void performAutoSave(kind);
  }, AUTO_SAVE_DELAY_MS);
  renderStatus();
}

async function performAutoSave(kind) {
  if (state.busyCount > 0) {
    scheduleAutoSave(kind);
    return;
  }

  if (kind === "image") {
    if (!state.imageDirty || state.autoSave.imageInFlight) {
      return;
    }
    state.autoSave.imageInFlight = true;
    renderStatus();
    try {
      await saveCurrentImage({ silent: true });
    } finally {
      state.autoSave.imageInFlight = false;
      if (state.imageDirty) {
        scheduleAutoSave("image");
      } else {
        renderStatus();
      }
    }
    return;
  }

  if (!state.referenceDirty || state.autoSave.referenceInFlight) {
    return;
  }
  state.autoSave.referenceInFlight = true;
  renderStatus();
  try {
    await saveCurrentReference({ silent: true });
  } finally {
    state.autoSave.referenceInFlight = false;
    if (state.referenceDirty) {
      scheduleAutoSave("reference");
    } else {
      renderStatus();
    }
  }
}

async function apiJson(url, options = {}) {
  const response = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`;
    try {
      const payload = await response.json();
      if (payload && typeof payload.detail === "string") {
        detail = payload.detail;
      }
    } catch (error) {
      void error;
    }
    throw new Error(detail);
  }
  return response.json();
}

async function pickPath(payload) {
  const response = await apiJson("/api/dialog/path", {
    method: "POST",
    body: JSON.stringify(payload),
  });
  return response.path || null;
}

function collectOpenSourcePayload() {
  const payload = {
    source_type: elements.sourceTypeInput.value,
    input_path: elements.inputPathInput.value.trim(),
    fps: parseRequiredNumber(elements.fpsInput.value, "fps"),
    recursive: elements.recursiveInput.value === "true",
    conf: parseOptionalNumber(elements.confInput.value, "conf"),
    imgsz: parseOptionalInteger(elements.imgszInput.value, "imgsz"),
  };
  if (!payload.input_path) {
    throw new Error("Enter an input path.");
  }
  if (payload.source_type === "video" && elements.framesDirInput.value.trim()) {
    payload.frames_dir = elements.framesDirInput.value.trim();
  }
  if (elements.outputDirInput.value.trim()) {
    payload.output_dir = elements.outputDirInput.value.trim();
  }
  if (elements.modelPathInput.value.trim()) {
    payload.model_path = elements.modelPathInput.value.trim();
  }
  if (elements.deviceInput.value.trim()) {
    payload.device = elements.deviceInput.value.trim();
  }
  return payload;
}

function deriveSuggestedPaths() {
  const inputPath = elements.inputPathInput.value.trim();
  const sourceType = elements.sourceTypeInput.value;
  if (!inputPath) {
    return { frames_dir: "", output_dir: "" };
  }

  const normalized = inputPath.replaceAll("/", "\\");
  const segments = normalized.split("\\").filter(Boolean);
  if (!segments.length) {
    return { frames_dir: "", output_dir: "" };
  }

  const isAbsolute = /^[A-Za-z]:$/.test(segments[0]) || normalized.startsWith("\\\\");
  const joinPath = (...parts) => {
    const filtered = parts.filter(Boolean);
    return filtered.join("\\");
  };

  if (sourceType === "directory") {
    return {
      frames_dir: "",
      output_dir: joinPath(normalized, "annotator_output"),
    };
  }

  const fileName = segments[segments.length - 1];
  const stem = fileName.includes(".") ? fileName.slice(0, fileName.lastIndexOf(".")) : fileName;
  const parent = segments.slice(0, -1).join("\\");
  const parentPath = parent ? (isAbsolute ? `${parent}` : parent) : "";
  return {
    frames_dir: joinPath(parentPath, `${stem}_frames`),
    output_dir: joinPath(parentPath, `${stem}_output`),
  };
}

function syncSuggestedPaths() {
  const defaults = deriveSuggestedPaths();
  if (!elements.framesDirInput.value.trim() || elements.framesDirInput.dataset.mode !== "manual") {
    elements.framesDirInput.value = defaults.frames_dir;
    elements.framesDirInput.dataset.mode = "auto";
  }
  if (!elements.outputDirInput.value.trim() || elements.outputDirInput.dataset.mode !== "manual") {
    elements.outputDirInput.value = defaults.output_dir;
    elements.outputDirInput.dataset.mode = "auto";
  }
}

function resetSuggestedPathModes() {
  elements.framesDirInput.dataset.mode = "auto";
  elements.outputDirInput.dataset.mode = "auto";
}

function collectAutoLabelPayload() {
  const reference = state.session.current_reference;
  if (!reference) {
    throw new Error("No reference image is selected.");
  }
  return {
    reference_id: reference.id,
    selection_spec: elements.selectionSpecInput.value.trim() || null,
    conf: parseOptionalNumber(elements.confInput.value, "conf"),
    imgsz: parseOptionalInteger(elements.imgszInput.value, "imgsz"),
    device: elements.deviceInput.value.trim() || null,
    model_path: elements.modelPathInput.value.trim() || null,
  };
}

async function runAutoLabel() {
  await saveCurrentReference({ silent: true });
  await saveCurrentImage({ silent: true });
  const response = await apiJson("/api/auto-label/run", {
    method: "POST",
    body: JSON.stringify(collectAutoLabelPayload()),
  });
  applySession(response.session);
}

async function saveCurrentReference(options = {}) {
  const reference = state.session.current_reference;
  if (!reference) {
    if (options.force) {
      throw new Error("No reference image is available to save.");
    }
    return;
  }
  if (!options.force && !state.referenceDirty) {
    return;
  }
  const selectedReferenceBoxId = referenceScene.selectedBoxId;
  const selectedImageBoxId = reviewScene.selectedBoxId;
  const pendingImageBoxes = state.imageDirty ? cloneBoxes(reviewScene.boxes) : null;
  const response = await apiJson("/api/reference/save", {
    method: "POST",
    body: JSON.stringify({
      reference_id: reference.id,
      image_id: reference.image_id,
      classes: normalizedClasses(),
      boxes: serializeBoxes(referenceScene.boxes),
    }),
  });
  applySession(response.session);
  if (pendingImageBoxes) {
    reviewScene.boxes = pendingImageBoxes;
    reviewScene.selectedBoxId = pendingImageBoxes.some((box) => box.id === selectedImageBoxId)
      ? selectedImageBoxId
      : null;
    reviewScene.drag = null;
    reviewScene.history = { past: [], future: [] };
    state.imageDirty = true;
    drawScene(reviewScene);
    renderStatus();
  }
  referenceScene.selectedBoxId = referenceScene.boxes.some((box) => box.id === selectedReferenceBoxId)
    ? selectedReferenceBoxId
    : null;
  if (!pendingImageBoxes) {
    reviewScene.selectedBoxId = reviewScene.boxes.some((box) => box.id === selectedImageBoxId)
      ? selectedImageBoxId
      : null;
  }
  drawScene(referenceScene);
  drawScene(reviewScene);
}

async function saveCurrentImage(options = {}) {
  const image = state.session.current_image;
  if (!image) {
    if (options.force) {
      throw new Error("No image is available to save.");
    }
    return;
  }
  if (state.referenceDirty) {
    await saveCurrentReference({ silent: true });
  }
  if (!options.force && !state.imageDirty) {
    return;
  }
  const response = await apiJson("/api/image/save", {
    method: "POST",
    body: JSON.stringify({
      image_id: image.id,
      boxes: serializeBoxes(reviewScene.boxes),
    }),
  });
  applySession(response.session);
}

function normalizedClasses() {
  return state.classes.map((item, index) => ({
    id: index,
    name: (item.name || "").trim() || `class_${index}`,
  }));
}

function applySession(session) {
  clearAutoSaveTimers();
  state.session = session || emptySession();
  state.classes = cloneClasses(state.session.classes || []);
  if (!state.classes.length) {
    state.classes = [{ id: 0, name: "class_0" }];
  }
  if (!state.classes.some((item) => item.id === state.selectedClassId)) {
    state.selectedClassId = state.classes[0].id;
  }

  state.referenceDirty = false;
  state.imageDirty = false;
  state.errorMessage = "";

  const settings = state.session.settings || {};
  elements.modelPathInput.value = settings.model_path || "";
  elements.confInput.value = String(settings.conf ?? 0.25);
  elements.imgszInput.value = String(settings.imgsz ?? 640);
  elements.deviceInput.value = settings.device || "";

  const source = state.session.source;
  if (source) {
    elements.sourceTypeInput.value = source.source_type || "directory";
    elements.inputPathInput.value = source.input_path || "";
    elements.framesDirInput.value = source.frames_dir || "";
    elements.outputDirInput.value = source.output_dir || "";
    elements.fpsInput.value = String(source.fps ?? 0.1);
    elements.recursiveInput.value = String(Boolean(source.recursive));
    elements.framesDirInput.dataset.mode = "manual";
    elements.outputDirInput.dataset.mode = "manual";
  } else {
    if (!elements.inputPathInput.value.trim()) {
      elements.framesDirInput.dataset.mode = "auto";
      elements.outputDirInput.dataset.mode = "auto";
    }
  }

  updateSourceTypeUi();
  syncClassSelect();
  renderClassManager();
  renderLists();
  updateSceneFromSession(referenceScene, state.session.current_reference);
  updateSceneFromSession(reviewScene, state.session.current_image);
  renderStatus();
}

function updateSceneFromSession(scene, entity) {
  const selectedBoxId = scene.selectedBoxId;
  scene.drag = null;
  scene.history = { past: [], future: [] };
  scene.boxes = cloneBoxes(entity?.boxes || []);
  scene.selectedBoxId = scene.boxes.some((box) => box.id === selectedBoxId) ? selectedBoxId : null;

  const imageUrl = entity ? entity.source_url : "";
  if (!imageUrl) {
    scene.imageUrl = "";
    scene.image = null;
    scene.canvas.width = 960;
    scene.canvas.height = scene.kind === "reference" ? 540 : 420;
    drawScene(scene);
    return;
  }

  if (imageUrl !== scene.imageUrl) {
    void setSceneImage(scene, imageUrl);
    return;
  }

  drawScene(scene);
}

async function setSceneImage(scene, imageUrl) {
  scene.imageUrl = imageUrl;
  try {
    const image = await loadImage(imageUrl);
    if (scene.imageUrl !== imageUrl) {
      return;
    }
    scene.image = image;
    scene.canvas.width = image.naturalWidth;
    scene.canvas.height = image.naturalHeight;
    drawScene(scene);
  } catch (error) {
    scene.image = null;
    drawScene(scene);
    console.error(error);
  }
}

function loadImage(url) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error(`Unable to load image: ${url}`));
    image.src = url;
  });
}

function renderLists() {
  renderSourceSummary();
  renderImageList();
  renderThumbs();
  renderReferences();
}

function renderSourceSummary() {
  const source = state.session.source;
  if (!source) {
    elements.sourceSummary.textContent = "No image directory or video is open";
    return;
  }
  const kind = source.source_type === "video" ? "Video" : "Directory";
  elements.sourceSummary.textContent = `${kind}: ${source.input_path} | ${state.session.images.length} images`;
}

function renderStatus() {
  const sessionMessage = state.session.status_message || "Ready";
  const dirty = [];
  if (state.referenceDirty) {
    dirty.push("Reference image has unsaved changes");
  }
  if (state.imageDirty) {
    dirty.push("Review has unsaved changes");
  }

  let message = sessionMessage;
  if (state.busyCount > 0) {
    message = `${state.busyMessage}...`;
  } else if (state.autoSave.referenceInFlight || state.autoSave.imageInFlight) {
    message = "Autosaving...";
  } else if (state.errorMessage) {
    message = `Error: ${state.errorMessage}`;
  } else if (dirty.length) {
    message = `${sessionMessage} | ${dirty.join(" / ")}`;
  }

  elements.appStatus.textContent = message;
  elements.busyTitle.textContent = state.busyMessage ? `${state.busyMessage}...` : "Processing";
  elements.busyOverlay.hidden = state.busyCount === 0;
  const disabled = state.busyCount > 0;
  [
    elements.openSourceButton,
    elements.pickInputPathButton,
    elements.pickFramesDirButton,
    elements.clearFramesDirButton,
    elements.pickOutputDirButton,
    elements.clearOutputDirButton,
    elements.pickModelPathButton,
    elements.defaultModelPathButton,
    elements.rerunButton,
    elements.saveReferenceButton,
    elements.addClassButton,
    elements.autoLabelButton,
    elements.saveImageButton,
    elements.setAsReferenceButton,
    elements.undoRef,
    elements.redoRef,
    elements.deleteRef,
    elements.undoReview,
    elements.redoReview,
    elements.deleteReview,
  ].forEach((button) => {
    button.disabled = disabled;
  });
}

async function selectImageById(imageId) {
  const response = await apiJson("/api/image/select", {
    method: "POST",
    body: JSON.stringify({ image_id: imageId }),
  });
  applySession(response.session);
}

async function navigateSelectedImage(direction) {
  const images = state.session.images || [];
  const currentIndex = images.findIndex((item) => item.id === state.session.current_image_id);
  if (currentIndex < 0) {
    return;
  }
  const nextIndex = Math.max(0, Math.min(images.length - 1, currentIndex + direction));
  if (nextIndex === currentIndex) {
    return;
  }
  await runAction("Switch image", async () => {
    await saveCurrentReference({ silent: true });
    await saveCurrentImage({ silent: true });
    await selectImageById(images[nextIndex].id);
  }, { silentError: true });
}

function renderImageList() {
  elements.imageList.innerHTML = "";
  state.session.images.forEach((file) => {
    const row = document.createElement("button");
    row.className = `image-row ${file.id === state.session.current_image_id ? "is-selected" : ""}`;
    row.innerHTML = `
      <p class="image-name">${escapeHtml(file.file_name)}</p>
      <p class="image-meta">${formatFileNumber(file.file_number)} / ${formatImageMeta(file)}</p>
    `;
    row.addEventListener("click", () => {
      void runAction("Switch image", async () => {
        await saveCurrentReference({ silent: true });
        await saveCurrentImage({ silent: true });
        await selectImageById(file.id);
      });
    });
    elements.imageList.appendChild(row);
  });
  const selectedRow = elements.imageList.querySelector(".is-selected");
  selectedRow?.scrollIntoView({ block: "nearest" });
}

function renderThumbs() {
  elements.thumbList.innerHTML = "";
  state.session.images.forEach((file) => {
    const card = document.createElement("button");
    card.className = `thumb-card ${file.id === state.session.current_image_id ? "is-selected" : ""}`;
    card.innerHTML = `
      <div class="thumb-preview" style="${thumbStyle(file)}"></div>
      <p class="thumb-name">${escapeHtml(file.file_name)}</p>
      <p class="thumb-meta">${formatImageMeta(file)}</p>
    `;
    card.addEventListener("click", () => {
      void runAction("Switch image", async () => {
        await saveCurrentReference({ silent: true });
        await saveCurrentImage({ silent: true });
        await selectImageById(file.id);
      });
    });
    elements.thumbList.appendChild(card);
  });
  const selectedCard = elements.thumbList.querySelector(".is-selected");
  selectedCard?.scrollIntoView({ block: "nearest" });
}

function renderReferences() {
  elements.referenceList.innerHTML = "";
  state.session.references.forEach((reference) => {
    const card = document.createElement("button");
    card.className = `thumb-card reference-card ${reference.id === state.session.current_reference_id ? "is-selected" : ""}`;
    card.innerHTML = `
      <div class="reference-header">
        <p class="reference-name">${escapeHtml(reference.name)}</p>
        <span class="pill">${reference.box_count} boxes</span>
      </div>
      <p class="reference-meta">${escapeHtml(reference.created_from)}</p>
      <p class="reference-note">${escapeHtml(reference.created_at)}</p>
    `;
    card.addEventListener("click", () => {
      void runAction("Switch reference image", async () => {
        await saveCurrentReference({ silent: true });
        await saveCurrentImage({ silent: true });
        const response = await apiJson("/api/reference/select", {
          method: "POST",
          body: JSON.stringify({ reference_id: reference.id }),
        });
        applySession(response.session);
      });
    });
    elements.referenceList.appendChild(card);
  });
}

function renderClassManager() {
  elements.classTable.innerHTML = "";
  normalizedClasses().forEach((item) => {
    const row = document.createElement("div");
    row.className = "class-row";
    row.innerHTML = `
      <div class="class-id">ID ${item.id}</div>
      <input class="class-name-input" type="text" value="${escapeHtml(item.name)}">
      <div class="class-swatch" style="background:${palette[item.id % palette.length]}"></div>
    `;
    const input = row.querySelector("input");
    input.addEventListener("input", (event) => {
      state.classes[item.id].name = event.target.value;
      state.referenceDirty = true;
      syncClassSelect();
      drawScene(referenceScene);
      drawScene(reviewScene);
      scheduleAutoSave("reference");
      renderStatus();
    });
    elements.classTable.appendChild(row);
  });
}

function syncClassSelect() {
  const normalized = normalizedClasses();
  state.classes = cloneClasses(normalized);
  if (!state.classes.some((item) => item.id === state.selectedClassId)) {
    state.selectedClassId = state.classes[0]?.id ?? 0;
  }

  elements.classSelect.innerHTML = "";
  state.classes.forEach((item) => {
    const option = document.createElement("option");
    option.value = item.id;
    option.textContent = `${item.id} - ${item.name}`;
    option.selected = item.id === state.selectedClassId;
    elements.classSelect.appendChild(option);
  });
}

function serializeBoxes(boxes) {
  return boxes.map((box) => ({
    id: box.id,
    class_id: box.class_id,
    x1: roundCoord(box.x1),
    y1: roundCoord(box.y1),
    x2: roundCoord(box.x2),
    y2: roundCoord(box.y2),
    confidence: box.confidence ?? null,
  }));
}

function roundCoord(value) {
  return Math.round(value * 100) / 100;
}

function cloneBoxes(boxes) {
  return (boxes || []).map((box) => ({ ...box }));
}

function cloneClasses(classes) {
  return (classes || []).map((item) => ({ id: Number(item.id), name: String(item.name) }));
}

function pushHistory(scene) {
  scene.history.past.push(cloneBoxes(scene.boxes));
  if (scene.history.past.length > 50) {
    scene.history.past.shift();
  }
  scene.history.future = [];
}

function undoScene(scene) {
  if (!scene.history.past.length) {
    return;
  }
  scene.history.future.push(cloneBoxes(scene.boxes));
  scene.boxes = scene.history.past.pop();
  scene.selectedBoxId = null;
  markSceneDirty(scene);
  drawScene(scene);
}

function redoScene(scene) {
  if (!scene.history.future.length) {
    return;
  }
  scene.history.past.push(cloneBoxes(scene.boxes));
  scene.boxes = scene.history.future.pop();
  scene.selectedBoxId = null;
  markSceneDirty(scene);
  drawScene(scene);
}

function deleteSelectedBox(scene) {
  if (!scene.selectedBoxId) {
    return;
  }
  pushHistory(scene);
  scene.boxes = scene.boxes.filter((box) => box.id !== scene.selectedBoxId);
  scene.selectedBoxId = null;
  markSceneDirty(scene);
  drawScene(scene);
}

function onDoubleClick(scene, event) {
  if (!state.classes.length) {
    return;
  }
  const point = getMousePoint(scene.canvas, event);
  const hit = hitTest(scene, point.x, point.y);
  if (!hit) {
    return;
  }
  scene.selectedBoxId = hit.box.id;
  pushHistory(scene);
  hit.box.class_id = (hit.box.class_id + 1) % state.classes.length;
  markSceneDirty(scene);
  drawScene(scene);
}

function onPointerDown(scene, event) {
  const point = getMousePoint(scene.canvas, event);
  const hit = hitTest(scene, point.x, point.y);

  if (hit) {
    scene.selectedBoxId = hit.box.id;
    scene.drag = {
      kind: hit.edge ? "resize" : "move",
      edge: hit.edge,
      boxId: hit.box.id,
      startX: point.x,
      startY: point.y,
      startBox: { ...hit.box },
    };
    pushHistory(scene);
    drawScene(scene);
    return;
  }

  if (state.mode !== "draw") {
    scene.selectedBoxId = null;
    drawScene(scene);
    return;
  }

  scene.selectedBoxId = null;
  pushHistory(scene);
  scene.drag = {
    kind: "draw",
    startX: point.x,
    startY: point.y,
    currentX: point.x,
    currentY: point.y,
  };
  drawScene(scene);
}

function onPointerMove(scene, event) {
  const point = getMousePoint(scene.canvas, event);
  if (!scene.drag) {
    const hit = hitTest(scene, point.x, point.y);
    scene.canvas.style.cursor = hit?.edge ? edgeToCursor(hit.edge) : hit ? "move" : "crosshair";
    return;
  }

  if (scene.drag.kind === "draw") {
    scene.drag.currentX = point.x;
    scene.drag.currentY = point.y;
    drawScene(scene);
    return;
  }

  const box = scene.boxes.find((item) => item.id === scene.drag.boxId);
  if (!box) {
    return;
  }

  const dx = point.x - scene.drag.startX;
  const dy = point.y - scene.drag.startY;

  if (scene.drag.kind === "move") {
    box.x1 = scene.drag.startBox.x1 + dx;
    box.y1 = scene.drag.startBox.y1 + dy;
    box.x2 = scene.drag.startBox.x2 + dx;
    box.y2 = scene.drag.startBox.y2 + dy;
  }

  if (scene.drag.kind === "resize") {
    applyResize(box, scene.drag.startBox, scene.drag.edge, dx, dy);
  }

  clampBox(box, scene.canvas);
  drawScene(scene);
}

function onPointerUp(scene) {
  if (!scene.drag) {
    return;
  }

  if (scene.drag.kind === "draw") {
    const { startX, startY, currentX, currentY } = scene.drag;
    if (Math.abs(currentX - startX) > 10 && Math.abs(currentY - startY) > 10) {
      const newBox = normalizeBox({
        id: crypto.randomUUID(),
        class_id: state.selectedClassId,
        x1: startX,
        y1: startY,
        x2: currentX,
        y2: currentY,
        confidence: null,
      });
      scene.boxes.push(newBox);
      scene.selectedBoxId = newBox.id;
      markSceneDirty(scene);
    } else {
      scene.history.past.pop();
    }
  } else {
    scene.boxes = scene.boxes.map((box) => normalizeBox(box));
    markSceneDirty(scene);
  }

  scene.drag = null;
  drawScene(scene);
}

function applyResize(box, startBox, edge, dx, dy) {
  box.x1 = startBox.x1;
  box.y1 = startBox.y1;
  box.x2 = startBox.x2;
  box.y2 = startBox.y2;
  if (edge.includes("left")) {
    box.x1 = startBox.x1 + dx;
  }
  if (edge.includes("right")) {
    box.x2 = startBox.x2 + dx;
  }
  if (edge.includes("top")) {
    box.y1 = startBox.y1 + dy;
  }
  if (edge.includes("bottom")) {
    box.y2 = startBox.y2 + dy;
  }
}

function normalizeBox(box) {
  return {
    ...box,
    class_id: clampClassId(box.class_id),
    x1: Math.min(box.x1, box.x2),
    y1: Math.min(box.y1, box.y2),
    x2: Math.max(box.x1, box.x2),
    y2: Math.max(box.y1, box.y2),
  };
}

function clampClassId(classId) {
  if (!state.classes.length) {
    return 0;
  }
  return clamp(Number(classId), 0, state.classes.length - 1);
}

function clampBox(box, canvas) {
  const minSize = 12;
  box.x1 = clamp(box.x1, 0, canvas.width - minSize);
  box.x2 = clamp(box.x2, minSize, canvas.width);
  box.y1 = clamp(box.y1, 0, canvas.height - minSize);
  box.y2 = clamp(box.y2, minSize, canvas.height);
}

function hitTest(scene, x, y) {
  const threshold = 8;
  for (let index = scene.boxes.length - 1; index >= 0; index -= 1) {
    const box = scene.boxes[index];
    const nearLeft = Math.abs(x - box.x1) <= threshold && y >= box.y1 - threshold && y <= box.y2 + threshold;
    const nearRight = Math.abs(x - box.x2) <= threshold && y >= box.y1 - threshold && y <= box.y2 + threshold;
    const nearTop = Math.abs(y - box.y1) <= threshold && x >= box.x1 - threshold && x <= box.x2 + threshold;
    const nearBottom = Math.abs(y - box.y2) <= threshold && x >= box.x1 - threshold && x <= box.x2 + threshold;
    const inside = x >= box.x1 && x <= box.x2 && y >= box.y1 && y <= box.y2;
    if (nearLeft && nearTop) return { box, edge: "top-left" };
    if (nearRight && nearTop) return { box, edge: "top-right" };
    if (nearLeft && nearBottom) return { box, edge: "bottom-left" };
    if (nearRight && nearBottom) return { box, edge: "bottom-right" };
    if (nearLeft) return { box, edge: "left" };
    if (nearRight) return { box, edge: "right" };
    if (nearTop) return { box, edge: "top" };
    if (nearBottom) return { box, edge: "bottom" };
    if (inside) return { box, edge: null };
  }
  return null;
}

function edgeToCursor(edge) {
  const map = {
    left: "ew-resize",
    right: "ew-resize",
    top: "ns-resize",
    bottom: "ns-resize",
    "top-left": "nwse-resize",
    "bottom-right": "nwse-resize",
    "top-right": "nesw-resize",
    "bottom-left": "nesw-resize",
  };
  return map[edge] || "crosshair";
}

function getMousePoint(canvas, event) {
  const rect = canvas.getBoundingClientRect();
  return {
    x: ((event.clientX - rect.left) / rect.width) * canvas.width,
    y: ((event.clientY - rect.top) / rect.height) * canvas.height,
  };
}

function drawScene(scene) {
  const { ctx, canvas } = scene;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (scene.image) {
    ctx.drawImage(scene.image, 0, 0, canvas.width, canvas.height);
  } else {
    drawPlaceholder(ctx, canvas, scene.kind);
  }

  scene.boxes.forEach((box) => drawBox(ctx, box, scene.selectedBoxId === box.id));

  if (scene.drag?.kind === "draw") {
    drawBox(
      ctx,
      normalizeBox({
        id: "draft",
        class_id: state.selectedClassId,
        x1: scene.drag.startX,
        y1: scene.drag.startY,
        x2: scene.drag.currentX,
        y2: scene.drag.currentY,
        confidence: null,
      }),
      true,
      true,
    );
  }

  if (scene.kind === "reference") {
    scene.statusNode.textContent = `Reference image ${scene.boxes.length} boxes${state.referenceDirty ? " / Unsaved" : ""}`;
  } else {
    const imageName = state.session.current_image?.file_name || "No image selected";
    scene.statusNode.textContent = `${imageName} / ${scene.boxes.length} boxes${state.imageDirty ? " / Unsaved" : ""}`;
  }
}

function drawPlaceholder(ctx, canvas, kind) {
  const gradient = ctx.createLinearGradient(0, 0, 0, canvas.height);
  gradient.addColorStop(0, kind === "reference" ? "#4a4035" : "#413b34");
  gradient.addColorStop(1, kind === "reference" ? "#766753" : "#6b5c4e");
  ctx.fillStyle = gradient;
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = "rgba(255,255,255,0.12)";
  ctx.font = `600 ${Math.max(16, canvas.width / 32)}px IBM Plex Sans`;
  ctx.textAlign = "center";
  ctx.fillText(kind === "reference" ? "Open a source to edit the reference image here" : "Automatic annotation results will appear here", canvas.width / 2, canvas.height / 2);
  ctx.textAlign = "left";
}

function drawBox(ctx, box, isSelected, isDraft = false) {
  const color = palette[box.class_id % palette.length];
  ctx.save();
  ctx.lineWidth = isSelected ? 3 : 2;
  ctx.strokeStyle = color;
  ctx.setLineDash(isDraft ? [8, 6] : []);
  ctx.strokeRect(box.x1, box.y1, box.x2 - box.x1, box.y2 - box.y1);

  ctx.font = "12px IBM Plex Sans";
  const labelParts = [`${box.class_id} ${className(box.class_id)}`];
  if (typeof box.confidence === "number") {
    labelParts.push(box.confidence.toFixed(2));
  }
  const label = labelParts.join(" | ");
  const textWidth = ctx.measureText(label).width + 20;
  ctx.fillStyle = color;
  ctx.fillRect(box.x1, Math.max(0, box.y1 - 28), textWidth, 24);
  ctx.fillStyle = "#fffaf3";
  ctx.fillText(label, box.x1 + 8, Math.max(16, box.y1 - 12));

  if (isSelected) {
    drawHandles(ctx, box, color);
  }
  ctx.restore();
}

function drawHandles(ctx, box, color) {
  const handles = [
    [box.x1, box.y1],
    [box.x2, box.y1],
    [box.x1, box.y2],
    [box.x2, box.y2],
    [box.x1, (box.y1 + box.y2) / 2],
    [box.x2, (box.y1 + box.y2) / 2],
    [(box.x1 + box.x2) / 2, box.y1],
    [(box.x1 + box.x2) / 2, box.y2],
  ];
  ctx.fillStyle = "#fffaf3";
  ctx.strokeStyle = color;
  handles.forEach(([x, y]) => {
    ctx.beginPath();
    ctx.rect(x - 4, y - 4, 8, 8);
    ctx.fill();
    ctx.stroke();
  });
}

function className(classId) {
  return state.classes.find((item) => item.id === classId)?.name || `class_${classId}`;
}

function markSceneDirty(scene) {
  if (scene.kind === "reference") {
    state.referenceDirty = true;
    scheduleAutoSave("reference");
  } else {
    state.imageDirty = true;
    scheduleAutoSave("image");
  }
  renderStatus();
}

function thumbStyle(file) {
  const imageUrl = `/api/images/${file.id}/vis?ts=${encodeURIComponent(file.last_batch_id || file.annotation_source || "manual")}`;
  return [
    `background-image: linear-gradient(135deg, rgba(198, 93, 45, 0.12), rgba(42, 39, 33, 0.18)), url('${imageUrl}')`,
    "background-size: cover",
    "background-position: center",
  ].join("; ");
}

function formatFileNumber(value) {
  return value === null || value === undefined ? "Unnumbered" : `ID ${value}`;
}

function formatImageMeta(file) {
  const sourceMap = {
    empty: "Unannotated",
    auto: "Automatic annotation",
    manual: "Manual correction",
  };
  const label = sourceMap[file.annotation_source] || file.annotation_source || "Unknown";
  return `${label} / ${file.annotation_count} boxes`;
}

function parseRequiredNumber(value, label) {
  const parsed = Number(value);
  if (!Number.isFinite(parsed)) {
    throw new Error(`${label} is not a valid number.`);
  }
  return parsed;
}

function parseOptionalNumber(value, label) {
  const trimmed = value.trim();
  if (!trimmed) {
    return null;
  }
  const parsed = Number(trimmed);
  if (!Number.isFinite(parsed)) {
    throw new Error(`${label} is not a valid number.`);
  }
  return parsed;
}

function parseOptionalInteger(value, label) {
  const parsed = parseOptionalNumber(value, label);
  return parsed === null ? null : Math.round(parsed);
}

function isEditableTarget(target) {
  if (!(target instanceof HTMLElement)) {
    return false;
  }
  const tagName = target.tagName;
  return target.isContentEditable || tagName === "INPUT" || tagName === "TEXTAREA" || tagName === "SELECT";
}

function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function updateSourceTypeUi() {
  const isVideo = elements.sourceTypeInput.value === "video";
  elements.framesDirGroup.style.display = isVideo ? "grid" : "none";
}
