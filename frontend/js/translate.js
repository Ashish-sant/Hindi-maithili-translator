// ============================================================
// translate.js
// Wires up the translate page to the FastAPI backend (see config.js
// for the API URL).
// ============================================================

let currentDirection = "hin2mai"; // "hin2mai" | "mai2hin"

const sourceText = document.getElementById("source-text");
const outputText = document.getElementById("output-text");
const charCount = document.getElementById("char-count");
const translateBtn = document.getElementById("translate-btn");
const clearBtn = document.getElementById("clear-btn");
const copyBtn = document.getElementById("copy-btn");
const swapBtn = document.getElementById("swap-btn");
const statusLine = document.getElementById("status-line");
const langSource = document.getElementById("lang-source");
const langTarget = document.getElementById("lang-target");
const sourceLabel = document.getElementById("source-label");
const targetLabel = document.getElementById("target-label");
const exampleChips = document.getElementById("example-chips");

const LABELS = {
  hin2mai: { source: "Hindi", target: "Maithili", placeholder: "Type or paste Hindi text here…" },
  mai2hin: { source: "Maithili", target: "Hindi", placeholder: "Type or paste Maithili text here…" },
};

function updateDirectionUI() {
  const l = LABELS[currentDirection];
  langSource.textContent = l.source;
  langTarget.textContent = l.target;
  sourceLabel.textContent = l.source;
  targetLabel.textContent = l.target;
  sourceText.placeholder = l.placeholder;
}

function setStatus(message, isError = false) {
  statusLine.textContent = message;
  statusLine.classList.toggle("error", isError);
}

function setLoading(isLoading) {
  translateBtn.disabled = isLoading;
  translateBtn.textContent = isLoading ? "Translating…" : "Translate";
}

async function runTranslate() {
  const text = sourceText.value.trim();
  if (!text) {
    setStatus("Type something to translate first.");
    return;
  }

  setLoading(true);
  setStatus("");
  setStatus("Contacting the model — this can take a few seconds on a cold server.");

  try {
    const res = await fetch(`${API_BASE_URL}/translate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, direction: currentDirection }),
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `Server returned ${res.status}`);
    }

    const data = await res.json();
    outputText.innerHTML = "";
    outputText.textContent = data.translation || "(empty output)";
    setStatus("");
  } catch (err) {
    console.error(err);
    if (err instanceof TypeError) {
      // fetch itself failed — almost always the backend is unreachable
      setStatus(
        "Couldn't reach the translation server. If it's been idle, it may be waking up — try again in about a minute.",
        true
      );
    } else {
      setStatus(`Translation failed: ${err.message}`, true);
    }
  } finally {
    setLoading(false);
  }
}

function swapDirection() {
  currentDirection = currentDirection === "hin2mai" ? "mai2hin" : "hin2mai";
  updateDirectionUI();
  sourceText.value = "";
  charCount.textContent = "0";
  outputText.innerHTML = '<span class="output-placeholder">Translation will appear here</span>';
  setStatus("");
}

sourceText.addEventListener("input", () => {
  charCount.textContent = sourceText.value.length;
});

translateBtn.addEventListener("click", runTranslate);

sourceText.addEventListener("keydown", (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
    runTranslate();
  }
});

clearBtn.addEventListener("click", () => {
  sourceText.value = "";
  charCount.textContent = "0";
  outputText.innerHTML = '<span class="output-placeholder">Translation will appear here</span>';
  setStatus("");
  sourceText.focus();
});

copyBtn.addEventListener("click", async () => {
  const text = outputText.textContent;
  if (!text || text === "Translation will appear here") return;
  try {
    await navigator.clipboard.writeText(text);
    const original = copyBtn.textContent;
    copyBtn.textContent = "Copied!";
    setTimeout(() => (copyBtn.textContent = original), 1200);
  } catch {
    setStatus("Couldn't copy — your browser may be blocking clipboard access.", true);
  }
});

swapBtn.addEventListener("click", swapDirection);

exampleChips.addEventListener("click", (e) => {
  const chip = e.target.closest(".example-chip");
  if (!chip) return;
  sourceText.value = chip.dataset.text;
  charCount.textContent = sourceText.value.length;
  runTranslate();
});

updateDirectionUI();
