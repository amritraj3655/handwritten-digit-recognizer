const $ = (id) => document.getElementById(id);
const MAX_BYTES = 5 * 1024 * 1024;

// ---------- Prediction ----------
let latest = 0; // ignore replies to anything but the newest request

function showMessage(text) {
  $("status").textContent = text;
  $("result").hidden = true;
}

function reset() {
  latest++;
  showMessage("Your result will appear here.");
}

async function predict(blob) {
  const id = ++latest;
  $("status").textContent = "Reading your digit…";
  try {
    const response = await fetch("/predict", { method: "POST", body: blob });
    const body = await response.json().catch(() => ({}));
    if (id !== latest) return;
    if (!response.ok) {
      showMessage(body.detail || "Something went wrong. Please try again.");
      return;
    }
    showResult(body);
  } catch {
    if (id === latest) showMessage("Could not reach the server. Please try again.");
  }
}

function percent(p) {
  if (p > 0 && p < 0.01) return "<1%";
  if (p < 1 && p > 0.99) return ">99%";
  return `${Math.round(p * 100)}%`;
}

function showResult({ digit, confidence, sure, probabilities, model_input }) {
  $("status").textContent = sure
    ? `This looks like a ${digit} (${percent(confidence)} confident).`
    : `Not sure. Best guess is ${digit} (${percent(confidence)}). Try a clearer image.`;
  $("digit").textContent = digit;
  $("digit").classList.toggle("unsure", !sure);
  $("seen").src = model_input;
  $("bars").replaceChildren(
    ...probabilities.map((p, i) => {
      const row = document.createElement("li");
      row.classList.toggle("top", i === digit);
      row.title = `Digit ${i}: ${(p * 100).toFixed(2)}%`;
      const label = document.createElement("span");
      label.textContent = i;
      const track = document.createElement("div");
      track.className = "track";
      const fill = document.createElement("div");
      fill.className = "fill";
      fill.style.width = `${p * 100}%`;
      track.append(fill);
      const value = document.createElement("span");
      value.className = "value";
      value.textContent = percent(p);
      row.append(label, track, value);
      return row;
    })
  );
  $("result").hidden = false;
}

// ---------- Tabs ----------
const tabs = [$("tab-upload"), $("tab-draw")];

function selectTab(tab) {
  for (const t of tabs) {
    const active = t === tab;
    t.setAttribute("aria-selected", active);
    t.tabIndex = active ? 0 : -1;
    $(t.getAttribute("aria-controls")).hidden = !active;
  }
}

for (const tab of tabs) {
  tab.addEventListener("click", () => selectTab(tab));
  tab.addEventListener("keydown", (event) => {
    if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
    const other = tabs[1 - tabs.indexOf(tab)];
    selectTab(other);
    other.focus();
  });
}

// ---------- Upload ----------
let previewUrl;

function clearPreview() {
  URL.revokeObjectURL(previewUrl);
  $("preview").hidden = true;
  $("drop-text").hidden = false;
}

function useFile(file) {
  if (!file) return;
  clearPreview();
  reset();
  if (!["image/png", "image/jpeg", "image/webp"].includes(file.type)) {
    showMessage("Please use a PNG, JPEG or WebP image.");
    return;
  }
  if (file.size > MAX_BYTES) {
    showMessage("That image is over 5 MB. Try a smaller one.");
    return;
  }
  previewUrl = URL.createObjectURL(file);
  $("preview").src = previewUrl;
  $("preview").hidden = false;
  $("drop-text").hidden = true;
  predict(file);
}

$("file").addEventListener("change", (event) => {
  useFile(event.target.files[0]);
  event.target.value = ""; // so the same file can be chosen again
});

const drop = $("drop");
drop.addEventListener("dragover", (event) => {
  event.preventDefault();
  drop.classList.add("over");
});
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", (event) => {
  event.preventDefault();
  drop.classList.remove("over");
  useFile(event.dataTransfer.files[0]);
});

// ---------- Draw ----------
const canvas = $("canvas");
const pen = canvas.getContext("2d");
let drawing = false;
let timer;

function clearCanvas() {
  clearTimeout(timer);
  pen.fillStyle = "#fff";
  pen.fillRect(0, 0, canvas.width, canvas.height);
  pen.strokeStyle = "#000";
  pen.lineWidth = 36;
  pen.lineCap = pen.lineJoin = "round";
}

function position(event) {
  const box = canvas.getBoundingClientRect();
  return [
    ((event.clientX - box.left) / box.width) * canvas.width,
    ((event.clientY - box.top) / box.height) * canvas.height,
  ];
}

canvas.addEventListener("pointerdown", (event) => {
  if (!event.isPrimary || event.button !== 0) return;
  event.preventDefault();
  clearTimeout(timer);
  canvas.setPointerCapture(event.pointerId);
  drawing = true;
  const [x, y] = position(event);
  pen.beginPath();
  pen.moveTo(x, y);
  pen.lineTo(x, y); // a tap leaves a dot
  pen.stroke();
});

canvas.addEventListener("pointermove", (event) => {
  if (!drawing || !event.isPrimary) return;
  pen.lineTo(...position(event));
  pen.stroke();
});

function finishStroke(event) {
  if (!drawing || !event.isPrimary) return;
  drawing = false;
  // Wait briefly, since digits such as 4 and 5 often take two strokes.
  timer = setTimeout(() => canvas.toBlob(predict, "image/png"), 500);
}
canvas.addEventListener("pointerup", finishStroke);
canvas.addEventListener("pointercancel", finishStroke);

$("clear").addEventListener("click", () => {
  clearCanvas();
  reset();
});

clearCanvas();
