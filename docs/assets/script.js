"use strict";

// Table 1 of the supplied NeurIPS manuscript. Each row contains the six
// benchmark accuracies followed by the paper's reported (rounded) average.
// Comparisons stay within a backbone; the reference settings differ by group.
const RESULTS = {
  "qwen3-2b": {
    label: "Qwen3-VL-2B-Instruct",
    note: "Qwen3-VL baselines are retrained under controlled settings.",
    rows: [
      ["Base", [27.30,36.75,26.87,47.13,24.44,60.47,37.16]],
      ["GRPO", [28.29,44.35,28.50,48.71,30.61,64.28,40.79]],
      ["PAPO_G", [28.29,45.18,27.25,46.43,31.45,64.05,40.44]],
      ["VPPO_G", [30.59,45.43,28.75,45.76,31.73,63.14,40.90]],
      ["RAPO_G", [33.55,46.13,31.25,49.55,32.20,65.36,43.01]]
    ]
  },
  "qwen3-8b": {
    label: "Qwen3-VL-8B-Instruct",
    note: "Qwen3-VL baselines are retrained under controlled settings.",
    rows: [
      ["Base", [41.74,50.21,38.34,62.28,37.59,67.20,49.56]],
      ["GRPO", [48.03,55.23,41.34,59.51,48.50,67.66,53.38]],
      ["PAPO_G", [43.75,54.57,39.00,64.29,50.00,69.41,53.50]],
      ["VPPO_G", [48.03,56.35,36.00,66.07,49.16,67.48,53.85]],
      ["RAPO_G", [48.27,56.72,42.50,62.50,51.10,69.54,55.11]]
    ]
  },
  "qwen25-7b": {
    label: "Qwen2.5-VL-7B-Instruct",
    note: "Reference methods use their official released checkpoints. This group is a same-backbone reference comparison, rather than a controlled retraining comparison.",
    rows: [
      ["Base", [21.05,29.44,23.25,42.19,21.22,54.51,31.94]],
      ["MM-Eureka", [32.57,45.18,28.75,44.64,26.82,61.96,39.99]],
      ["VL-Rethinker", [34.21,45.30,28.75,44.20,34.10,59.22,40.96]],
      ["R1-ShareVL", [25.99,46.22,30.50,46.88,34.45,56.47,40.09]],
      ["RAPO_G", [27.96,47.34,29.00,45.31,36.01,60.26,40.98]],
      ["RAPO_D", [30.26,47.59,30.50,47.13,36.04,58.40,41.65]]
    ]
  },
  "qwen2-7b": {
    label: "Qwen2-VL-7B-Instruct",
    note: "TVC and MINT-CoT use supervised fine-tuning followed by reinforcement learning. This group is a same-backbone reference comparison with different training recipes.",
    rows: [
      ["Base", [15.79,10.25,11.75,13.17,11.73,31.83,15.75]],
      ["TVC", [18.75,21.98,20.75,41.96,23.34,52.88,29.94]],
      ["MINT-CoT", [22.04,24.62,19.00,31.47,17.63,49.15,27.32]],
      ["RAPO_G", [22.37,32.99,25.25,37.72,28.22,64.67,35.21]],
      ["RAPO_D", [23.36,36.31,28.75,39.73,29.39,65.01,37.09]]
    ]
  }
};

const methodLabel = name => name.replace(/_([GD])$/, "<sub>$1</sub>");
const isRapo = name => name.startsWith("RAPO");
const backboneSelect = document.getElementById("backbone");

function renderResults() {
  const group = RESULTS[backboneSelect.value];
  const maxima = Array.from({length:7}, (_, i) => Math.max(...group.rows.map(([, scores]) => scores[i])));
  const bestRapo = Math.max(...group.rows.filter(([name]) => isRapo(name)).map(([, scores]) => scores[6]));
  // Report the best RAPO variant's average gain over the untuned base model.
  const baseScore = group.rows.find(([name]) => name === "Base")[1][6];
  document.getElementById("result-backbone").textContent = group.label;
  document.getElementById("result-gain").textContent = `+${(bestRapo - baseScore).toFixed(2)}`;
  document.getElementById("gain-comparison").textContent = "percentage points vs. Base";
  document.getElementById("table-caption").textContent = `Table 1 · ${group.label} · mean@8 accuracy (%)`;
  document.getElementById("comparison-note").textContent = `${group.note} Scores report mean@8 accuracy, not pass@8. G and D denote GRPO- and DAPO-based variants.`;

  // Mark column-wise maxima, including ties. A method's average can be best
  // without winning every benchmark, so the emphasis follows the actual data.
  document.getElementById("results-body").innerHTML = group.rows.map(([name, scores]) =>
    `<tr${isRapo(name) ? ' class="ours"' : ""}><th scope="row">${methodLabel(name)}</th>${scores.map((score, i) => `<td${score === maxima[i] ? ' class="best"' : ""}>${score.toFixed(2)}</td>`).join("")}</tr>`
  ).join("");

  const chart = document.getElementById("average-chart");
  chart.setAttribute("aria-label", `${group.label}, average mean@8 accuracy: ${group.rows.map(([name, scores]) => `${name.replace("_", " ")} ${scores[6].toFixed(2)}`).join(", ")}.`);
  chart.innerHTML = group.rows.map(([name, scores]) =>
    `<div class="chart-row${isRapo(name) ? " ours" : ""}"><span>${methodLabel(name)}</span><div class="bar-track"><div class="bar" style="width:${scores[6] / 80 * 100}%"></div></div><strong>${scores[6].toFixed(2)}</strong></div>`
  ).join("") + '<div class="chart-axis"><span>0</span><span>20</span><span>40</span><span>60</span><span>80</span></div>';
  document.getElementById("results-status").textContent = `Showing ${group.label} results.`;
}

backboneSelect.addEventListener("change", renderResults);
renderResults();

const dialog = document.getElementById("figure-dialog");
const dialogImage = document.getElementById("dialog-image");
const zoom = document.getElementById("figure-zoom");
let figureTrigger;

document.querySelectorAll("[data-figure]").forEach(button => {
  button.addEventListener("click", () => {
    figureTrigger = button;
    document.getElementById("dialog-title").textContent = button.dataset.title;
    dialogImage.src = button.dataset.figure;
    dialogImage.alt = button.querySelector("img")?.alt || button.dataset.title;
    document.getElementById("figure-original").href = button.dataset.figure;
    zoom.value = "100";
    dialogImage.style.width = "100%";
    dialog.showModal();
    document.querySelector(".dialog-image-scroll").scrollTo(0, 0);
  });
});

zoom.addEventListener("change", () => { dialogImage.style.width = `${zoom.value}%`; });
document.getElementById("close-figure").addEventListener("click", () => dialog.close());
dialog.addEventListener("click", event => { if (event.target === dialog) dialog.close(); });
dialog.addEventListener("close", () => figureTrigger?.focus({preventScroll:true}));

document.getElementById("copy-citation").addEventListener("click", async () => {
  const status = document.getElementById("copy-status");
  try {
    await navigator.clipboard.writeText(document.getElementById("bibtex").textContent);
    status.textContent = "BibTeX copied to clipboard.";
  } catch {
    // Keep the citation selectable when browser clipboard permission is denied.
    const range = document.createRange();
    range.selectNodeContents(document.getElementById("bibtex"));
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    status.textContent = "Citation selected. Press Ctrl+C or ⌘C to copy.";
  }
});

// The observer updates navigation without rewriting the URL as the user reads.
const navLinks = Array.from(document.querySelectorAll(".nav-links a"));
if ("IntersectionObserver" in window) {
  const observer = new IntersectionObserver(entries => {
    for (const entry of entries) {
      if (!entry.isIntersecting) continue;
      navLinks.forEach(link => {
        if (link.hash === `#${entry.target.id}`) link.setAttribute("aria-current", "location");
        else link.removeAttribute("aria-current");
      });
    }
  }, {rootMargin:"-15% 0px -65% 0px"});
  navLinks.forEach(link => observer.observe(document.querySelector(link.hash)));
  observer.observe(document.getElementById("top"));
  observer.observe(document.getElementById("overview"));
}
