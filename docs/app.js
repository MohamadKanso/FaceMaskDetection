const CLASS_NAMES = ["No mask", "Mask", "Improper mask"];
const MODEL_WEIGHTS = { cnn: 92.79, knn: 87.77, mlp: 86.24, svm: 84.72 };

const canvas = document.querySelector("#input-canvas");
const canvasContext = canvas.getContext("2d", { willReadFrequently: true });
const hogCanvas = document.querySelector("#hog-canvas");
const hogContext = hogCanvas.getContext("2d");
const stage = document.querySelector("#drop-zone");
const fileInput = document.querySelector("#file-input");
const uploadButton = document.querySelector("#upload-button");
const runButton = document.querySelector("#run-button");
const viewToggle = document.querySelector("#view-toggle");
const imageMeta = document.querySelector("#image-meta");
const engineStatus = document.querySelector("#engine-status");
const labError = document.querySelector("#lab-error");
const consensusDial = document.querySelector("#consensus-dial");
const consensusScore = document.querySelector("#consensus-score");
const consensusLabel = document.querySelector("#consensus-label");
const consensusNote = document.querySelector("#consensus-note");

let imageReady = false;
let isRunning = false;
let cnnModelPromise;
let tfRuntimePromise;
let requestId = 0;
let latestHogMap;
const pendingWorkerCalls = new Map();
const worker = new Worker("worker.js");

worker.addEventListener("message", ({ data }) => {
  const pending = pendingWorkerCalls.get(data.id);
  if (!pending) return;
  pendingWorkerCalls.delete(data.id);
  if (data.error) pending.reject(new Error(data.error));
  else pending.resolve(data);
});

worker.addEventListener("error", (error) => {
  for (const pending of pendingWorkerCalls.values()) pending.reject(error);
  pendingWorkerCalls.clear();
});

function analyseHog(imageData) {
  const id = ++requestId;
  const pixels = new Uint8ClampedArray(imageData.data);
  return new Promise((resolve, reject) => {
    pendingWorkerCalls.set(id, { resolve, reject });
    worker.postMessage({ type: "analyse", id, pixels: pixels.buffer, width: 224, height: 224 }, [pixels.buffer]);
  });
}

function setEngineStatus(label, active = false) {
  engineStatus.innerHTML = `<i></i> ${label}`;
  engineStatus.classList.toggle("active", active);
}

function setModelState(model, state, result) {
  const row = document.querySelector(`[data-model="${model}"]`);
  row.classList.remove("running", "complete", "warning");
  if (state) row.classList.add(state);
  const label = row.querySelector(".result-label");
  const score = row.querySelector(".result-score");
  const time = row.querySelector(".result-time");
  if (state === "running") {
    label.textContent = "Analysing";
    score.textContent = "···";
    time.textContent = "— ms";
    return;
  }
  if (state === "warning") {
    label.textContent = "Unavailable";
    score.textContent = "—";
    time.textContent = "— ms";
    return;
  }
  if (result) {
    label.textContent = CLASS_NAMES[result.label];
    score.textContent = `${Math.round(result.confidence * 100)}%`;
    time.textContent = `${Math.round(result.latency)} ms`;
  } else {
    label.textContent = "Not run";
    score.textContent = "—";
    time.textContent = "— ms";
  }
}

function resetResults() {
  ["cnn", "knn", "mlp", "svm"].forEach((model) => setModelState(model));
  consensusDial.style.setProperty("--score", 0);
  consensusScore.textContent = "—";
  consensusLabel.textContent = "Awaiting analysis";
  consensusNote.textContent = "Run all four models to compare learned features with handcrafted gradients.";
  latestHogMap = undefined;
  viewToggle.disabled = true;
  viewToggle.classList.remove("active");
  viewToggle.innerHTML = "<span></span> Show HOG";
  stage.classList.remove("show-hog");
}

function drawSelectedImage(image) {
  canvasContext.clearRect(0, 0, 224, 224);
  canvasContext.drawImage(image, 0, 0, 224, 224);
  stage.classList.add("has-image");
  imageReady = true;
  runButton.disabled = false;
  resetResults();
  labError.textContent = "";
}

function loadImageUrl(url, name = "Sample") {
  const image = new Image();
  image.decoding = "async";
  image.onload = () => {
    drawSelectedImage(image);
    imageMeta.textContent = `${name.toUpperCase()} · 224²`;
  };
  image.onerror = () => { labError.textContent = "That image could not be loaded."; };
  image.src = url;
}

function loadImageFile(file) {
  if (!file || !file.type.startsWith("image/")) {
    labError.textContent = "Choose a JPG, PNG or WEBP image.";
    return;
  }
  if (file.size > 10 * 1024 * 1024) {
    labError.textContent = "Please choose an image smaller than 10 MB.";
    return;
  }
  const url = URL.createObjectURL(file);
  const image = new Image();
  image.onload = () => {
    drawSelectedImage(image);
    imageMeta.textContent = `${file.name.slice(0, 24).toUpperCase()} · 224²`;
    URL.revokeObjectURL(url);
  };
  image.onerror = () => {
    labError.textContent = "That image could not be decoded.";
    URL.revokeObjectURL(url);
  };
  image.src = url;
}

function renderHogMap(map) {
  latestHogMap = new Uint8ClampedArray(map);
  const output = hogContext.createImageData(224, 224);
  for (let index = 0; index < latestHogMap.length; index += 1) {
    const value = latestHogMap[index];
    const out = index * 4;
    output.data[out] = Math.round(value * 0.72);
    output.data[out + 1] = value;
    output.data[out + 2] = Math.round(value * 0.68);
    output.data[out + 3] = Math.min(238, value + 25);
  }
  hogContext.putImageData(output, 0, 0);
  viewToggle.disabled = false;
}

function loadTensorFlowRuntime() {
  if (window.tf) return Promise.resolve(window.tf);
  if (!tfRuntimePromise) {
    tfRuntimePromise = new Promise((resolve, reject) => {
      const script = document.createElement("script");
      script.src = "https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js";
      script.onload = () => resolve(window.tf);
      script.onerror = () => reject(new Error("The CNN runtime did not load. Check your connection and try again."));
      document.head.appendChild(script);
    });
  }
  return tfRuntimePromise;
}

async function getCnnModel() {
  await loadTensorFlowRuntime();
  if (!cnnModelPromise) {
    cnnModelPromise = (async () => {
      try {
        await tf.setBackend("webgl");
      } catch {
        await tf.setBackend("cpu");
      }
      await tf.ready();
      return tf.loadLayersModel("models/cnn/model.json");
    })();
  }
  return cnnModelPromise;
}

async function runCnn() {
  const start = performance.now();
  const model = await getCnnModel();
  const input = tf.browser.fromPixels(canvas).toFloat().div(255).expandDims(0);
  const output = model.predict(input);
  const values = Array.from(await output.data());
  input.dispose();
  output.dispose();
  const label = values.indexOf(Math.max(...values));
  return { label, confidence: values[label], probabilities: values, latency: performance.now() - start };
}

function updateConsensus(results) {
  const votes = [0, 0, 0];
  let totalWeight = 0;
  for (const [model, result] of Object.entries(results)) {
    if (!result) continue;
    const weight = MODEL_WEIGHTS[model];
    votes[result.label] += weight;
    totalWeight += weight;
  }
  if (!totalWeight) return;
  const winner = votes.indexOf(Math.max(...votes));
  const score = Math.round((votes[winner] / totalWeight) * 100);
  const agreement = Object.values(results).filter(Boolean).filter((result) => result.label === winner).length;
  consensusDial.style.setProperty("--score", score);
  consensusScore.textContent = `${score}%`;
  consensusLabel.textContent = CLASS_NAMES[winner];
  consensusNote.textContent = `${agreement} of 4 models agree. The ensemble score weights each vote by its reported holdout accuracy.`;
}

async function runAllModels() {
  if (!imageReady || isRunning) return;
  isRunning = true;
  labError.textContent = "";
  stage.classList.add("is-scanning");
  runButton.disabled = true;
  setEngineStatus("PROCESSING", true);
  ["cnn", "knn", "mlp", "svm"].forEach((model) => setModelState(model, "running"));

  const imageData = canvasContext.getImageData(0, 0, 224, 224);
  const [cnnOutcome, hogOutcome] = await Promise.allSettled([runCnn(), analyseHog(imageData)]);
  const results = {};

  if (cnnOutcome.status === "fulfilled") {
    results.cnn = cnnOutcome.value;
    setModelState("cnn", "complete", results.cnn);
  } else {
    setModelState("cnn", "warning");
    labError.textContent = cnnOutcome.reason?.message || "The CNN could not be loaded.";
  }

  if (hogOutcome.status === "fulfilled") {
    const payload = hogOutcome.value;
    renderHogMap(payload.hogMap);
    for (const model of ["knn", "mlp", "svm"]) {
      results[model] = payload[model];
      setModelState(model, "complete", payload[model]);
    }
  } else {
    ["knn", "mlp", "svm"].forEach((model) => setModelState(model, "warning"));
    labError.textContent = hogOutcome.reason?.message || "The HOG models could not be executed.";
  }

  updateConsensus(results);
  stage.classList.remove("is-scanning");
  setEngineStatus("COMPLETE");
  runButton.disabled = false;
  isRunning = false;
}

uploadButton.addEventListener("click", () => fileInput.click());
stage.addEventListener("click", (event) => {
  if (event.target.closest("button")) return;
  fileInput.click();
});
fileInput.addEventListener("change", () => loadImageFile(fileInput.files[0]));

for (const eventName of ["dragenter", "dragover"]) {
  stage.addEventListener(eventName, (event) => {
    event.preventDefault();
    stage.classList.add("is-dragging");
  });
}
for (const eventName of ["dragleave", "drop"]) {
  stage.addEventListener(eventName, (event) => {
    event.preventDefault();
    stage.classList.remove("is-dragging");
  });
}
stage.addEventListener("drop", (event) => loadImageFile(event.dataTransfer.files[0]));

document.querySelectorAll("[data-sample]").forEach((button) => {
  button.addEventListener("click", (event) => {
    event.stopPropagation();
    document.querySelectorAll("[data-sample]").forEach((item) => item.classList.remove("active"));
    button.classList.add("active");
    loadImageUrl(button.dataset.sample, button.dataset.name);
  });
});

viewToggle.addEventListener("click", () => {
  const active = stage.classList.toggle("show-hog");
  viewToggle.classList.toggle("active", active);
  viewToggle.innerHTML = `<span></span> ${active ? "Show RGB" : "Show HOG"}`;
});
runButton.addEventListener("click", runAllModels);
window.addEventListener("keydown", (event) => {
  if ((event.metaKey || event.ctrlKey) && event.key === "Enter") runAllModels();
});

const revealObserver = new IntersectionObserver((entries) => {
  for (const entry of entries) if (entry.isIntersecting) entry.target.classList.add("is-visible");
}, { threshold: 0.12 });
document.querySelectorAll(".reveal").forEach((element) => revealObserver.observe(element));

loadImageUrl("assets/samples/mask.jpeg", "Correct mask");
document.querySelector('[data-name="Correct mask"]').classList.add("active");
