// ArSLVision front end: talks to the Flask API (/api/info, /api/analyze)
const $ = (s) => document.querySelector(s);
const el = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html !== undefined) e.innerHTML = html; return e; };
const icon = (id) => `<svg><use href="#i-${id}"/></svg>`;
const pct = (v, d = 1) => `${(100 * v).toFixed(d)}%`;
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
let INFO = null, FILE = null, MEMBERS = {};

function toast(msg) {
  $("#toast-msg").textContent = msg; $("#toast").hidden = false;
  clearTimeout(toast.t); toast.t = setTimeout(() => ($("#toast").hidden = true), 6000);
}
function bar(v) { return `<div class="bar"><i style="width:0" data-w="${(100 * v).toFixed(1)}%"></i></div>`; }
function animateBars(root) { requestAnimationFrame(() => root.querySelectorAll(".bar i[data-w]").forEach((b) => (b.style.width = b.dataset.w))); }

// ------------------------------------------------------------------ init
async function init() {
  try {
    const r = await fetch("/api/info"); INFO = await r.json();
  } catch (e) { toast("Cannot reach the server."); return; }
  $("#device span").textContent = INFO.device === "cuda" ? "GPU" : "CPU";
  $("#st-models").textContent = INFO.n_models;
  if (INFO.framework_accuracy) $("#st-acc").textContent = pct(INFO.framework_accuracy);
  $("#drop-hint").textContent = `${INFO.extensions.map((x) => x.slice(1).toUpperCase()).join(", ")} · up to ${INFO.max_mb} MB`;

  // members (selection, Grad-CAM, team cards)
  const pick = $("#members-pick"), cam = $("#gradcam"), team = $("#team-cards");
  INFO.members.forEach((m) => {
    MEMBERS[m.key] = m;
    const c = el("label", "mchip on"); c.style.setProperty("--mc", m.color);
    c.innerHTML = `<input type="checkbox" value="${m.key}" checked><span class="avatar">${m.key[0]}</span><span>${m.key}<small>${m.backbone}</small></span>`;
    c.onclick = (e) => { e.preventDefault(); const i = c.querySelector("input"); i.checked = !i.checked; c.classList.toggle("on", i.checked); };
    pick.appendChild(c);
    cam.appendChild(new Option(`${m.key} · ${m.backbone}`, m.key));
    const t = el("div", "tm"); t.style.setProperty("--mc", m.color);
    t.innerHTML = `<span class="avatar">${m.key[0]}</span><h4>${esc(m.name)}</h4><div class="id">ID ${m.id}</div>
      <ul><li>${icon("layers")}A1: classical features + 2 CNNs</li><li>${icon("brain")}A2: ${m.backbone}</li>
      <li>${icon("scan")}Detector: ${m.detector}</li><li>${icon("shape")}Segmentation: ${m.segmenter}</li></ul>`;
    team.appendChild(t);
  });
  cam.value = INFO.members.find((m) => m.key === "Nawal") ? "Nawal" : "none";

  // examples
  const ex = $("#examples");
  INFO.examples.forEach((x) => {
    const d = el("div", "ex", `<img src="/examples/${x.file}" alt=""><span>${x.arabic}</span>`);
    d.title = `test image: ${x.letter}`;
    d.onclick = async () => { const b = await (await fetch(`/examples/${x.file}`)).blob(); setFile(new File([b], x.file, { type: "image/jpeg" })); };
    ex.appendChild(d);
  });
  if (!INFO.examples.length) $(".examples-wrap").hidden = true;

  // tasks
  document.querySelectorAll(".task").forEach((t) => (t.onclick = (e) => {
    e.preventDefault(); const i = t.querySelector("input"); i.checked = !i.checked; t.classList.toggle("on", i.checked);
  }));
  renderResultsSection();
}

// ------------------------------------------------------------------ upload
function setFile(f) {
  if (!f) return;
  if (!f.type.startsWith("image/")) { toast("Please choose an image file (JPG or PNG)."); return; }
  if (f.size > INFO.max_mb * 1024 * 1024) { toast(`The file is larger than ${INFO.max_mb} MB.`); return; }
  FILE = f;
  $("#preview").src = URL.createObjectURL(f); $("#preview").hidden = false;
  $("#drop-empty").hidden = true; $("#clear").hidden = false;
}
const drop = $("#drop");
$("#file").onchange = (e) => setFile(e.target.files[0]);
["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("drag"); }));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("drag"); }));
drop.addEventListener("drop", (e) => setFile(e.dataTransfer.files[0]));
$("#clear").onclick = (e) => {
  e.preventDefault(); e.stopPropagation(); FILE = null; $("#file").value = "";
  $("#preview").hidden = true; $("#drop-empty").hidden = false; $("#clear").hidden = true;
};

// ------------------------------------------------------------------ analyze
let stepTimer = null;
function loading(on) {
  $("#run").disabled = on; $("#run span").textContent = on ? "Analyzing…" : "Analyze";
  $("#loading").hidden = !on; if (on) { $("#placeholder").hidden = true; $("#result-main").hidden = true; }
  const steps = document.querySelectorAll(".ld-steps li"); clearInterval(stepTimer);
  if (on) { let k = 0; steps.forEach((s) => s.classList.remove("on")); steps[0].classList.add("on");
    stepTimer = setInterval(() => { k = Math.min(k + 1, steps.length - 1); steps[k].classList.add("on"); }, 1400); }
}
$("#run").onclick = async () => {
  if (!FILE) { toast("Please upload an image or pick a test image first."); return; }
  const tasks = [...document.querySelectorAll(".task input:checked")].map((i) => i.value);
  const members = [...document.querySelectorAll("#members-pick input:checked")].map((i) => i.value);
  if (!tasks.length) { toast("Choose at least one task."); return; }
  const fd = new FormData(); fd.append("image", FILE); fd.append("tasks", tasks.join(",")); fd.append("members", members.join(","));
  fd.append("gradcam", $("#gradcam").value);
  loading(true);
  try {
    const r = await fetch("/api/analyze", { method: "POST", body: fd });
    const data = await r.json().catch(() => ({ error: `Server error (${r.status}).` }));
    if (!r.ok || data.error) throw new Error(data.error || `Server error (${r.status}).`);
    render(data);
  } catch (e) {
    toast(e.message); $("#placeholder").hidden = false;
  } finally { loading(false); }
};

// ------------------------------------------------------------------ render results
function render(d) {
  const main = $("#result-main"); main.hidden = false; main.innerHTML = "";
  const fw = d.framework;
  if (fw) {
    const C = 2 * Math.PI * 92, off = C * (1 - fw.confidence);
    main.innerHTML = `
      <div class="res-top">
        <div class="big-letter">
          <svg class="ring" viewBox="0 0 210 210"><defs><linearGradient id="ringgrad" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#F2A43A"/><stop offset="1" stop-color="#0F8B8D"/></linearGradient></defs>
            <circle class="bgc" cx="105" cy="105" r="92"/><circle class="fgc" cx="105" cy="105" r="92" stroke-dasharray="${C}" stroke-dashoffset="${C}"/></svg>
          <div class="inner"><span class="ar">${fw.arabic}</span><span class="nm">${esc(fw.letter).toUpperCase()}</span></div>
        </div>
        <div class="res-info">
          <h3>ArSLVision framework prediction</h3>
          <div class="conf">${pct(fw.confidence)} <small>confidence</small></div>
          <div class="chips"><span class="chip">${icon("layers")}${fw.branches.length} branches</span><span class="chip">${icon("spark")}fusion: ${esc(fw.method)}</span>
            <span class="chip">${icon("clock")}${(fw.ms / 1000).toFixed(2)} s</span></div>
          <div class="top5">${fw.top5.map((t) => `<div class="bar-row"><span class="lt"><span class="ar">${t.arabic}</span>${esc(t.letter)}</span>${bar(t.confidence)}<span class="v">${pct(t.confidence)}</span></div>`).join("")}</div>
          <div class="input-thumb"><img src="${d.input}" alt="">your image · total time for all selected tasks ${(d.total_ms / 1000).toFixed(2)} s</div>
        </div>
      </div>`;
    requestAnimationFrame(() => (main.querySelector(".fgc").style.strokeDashoffset = off));
  } else {
    main.innerHTML = `<div class="placeholder"><div class="ph-art">${icon("info")}</div><h3>Framework not selected</h3><p>The other results are shown below.</p></div>`;
  }
  animateBars(main);

  const more = $("#result-more"); more.hidden = false;
  // pipeline
  $("#blk-pipeline").hidden = !fw; $("#blk-branches").hidden = !fw;
  if (fw) {
    $("#pipeline").innerHTML = fw.steps.map((s) => `<div class="pstep ${s.stage === "Grad-CAM" ? "cam" : ""}"><span class="badge">${s.stage}</span><img src="${s.img}" alt=""><div class="cap"><b>${esc(s.title)}</b><small>${esc(s.text)}</small></div></div>`).join("");
    $("#branches").innerHTML = fw.branches.map((b) => {
      const col = b.member in MEMBERS ? MEMBERS[b.member].color : "#1F3864";
      const ic = b.kind === "Detector" ? "scan" : b.kind === "Classifier" ? "brain" : "layers";
      return `<div class="br ${b.letter === fw.letter ? "agree" : ""}" style="--mc:${col}"><span class="ar">${b.arabic}</span><div style="flex:1"><b>${esc(b.branch)}</b><small>${icon(ic)} ${b.kind} · ${b.member} · ${pct(b.confidence)}</small>${bar(b.confidence)}</div></div>`;
    }).join("");
  }
  // members
  $("#blk-members").hidden = !d.members;
  if (d.members) {
    const order = INFO.members.map((m) => m.key).filter((k) => k in d.members);
    $("#members-cmp").innerHTML = order.map((m) => [m, d.members[m]]).map(([m, rows]) => {
      const info = MEMBERS[m] || { color: "#1F3864", backbone: "" };
      const agree = fw ? rows.filter((r) => r.letter === fw.letter).length : null;
      return `<div class="mcard" style="--mc:${info.color}"><div class="mh"><span class="avatar">${m[0]}</span><div><b>${m}</b><small>${rows.length} models · ${info.backbone}${agree !== null ? ` · ${agree} agree with the framework` : ""}</small></div></div>
        ${rows.map((r) => `<div class="mrow ${fw && r.letter === fw.letter ? "match" : ""}"><span class="mn"><em class="${r.assignment === "A2" ? "a2" : ""}">${r.assignment}</em>${esc(r.model.replace(info.backbone + " ", ""))}</span><span class="ar" title="${esc(r.letter)}">${r.arabic}</span><span>${bar(r.confidence)}<small>${pct(r.confidence, 0)} · ${r.ms} ms</small></span></div>`).join("")}</div>`;
    }).join("");
  }
  // detection & segmentation
  $("#blk-det").hidden = !d.detection;
  if (d.detection) $("#det").innerHTML = d.detection.map((x) => `<div class="gi"><img src="${x.img}" alt=""><div class="cap"><b><span class="dot" style="background:${x.color}"></span>${x.name}</b><small>${x.member} · ${x.boxes[0] ? `top box: <bdi class="ar">${x.boxes[0].arabic}</bdi> ${esc(x.boxes[0].letter)} (${pct(x.boxes[0].confidence, 0)})` : "no box above 0.30"} · ${x.ms} ms</small></div></div>`).join("");
  $("#blk-seg").hidden = !d.segmentation;
  if (d.segmentation) $("#seg").innerHTML = d.segmentation.map((x) => `<div class="gi"><img src="${x.img}" alt=""><div class="cap"><b>${x.name}</b><small>${x.member} · hand ${pct(x.hand_ratio)}${x.ms ? ` · ${x.ms} ms` : ""}</small></div></div>`).join("");
  // timing
  const mx = Math.max(...d.timing.map((t) => t.ms), 1);
  $("#timing").innerHTML = d.timing.map((t) => `<div class="trow"><span>${esc(t.step)}</span>${bar(t.ms / mx)}<span>${t.ms.toFixed(0)} ms</span></div>`).join("")
    + `<div class="trow total"><span>Total</span><span></span><span>${d.total_ms.toFixed(0)} ms</span></div>`;
  animateBars(more);
  $("#output").scrollIntoView({ behavior: "smooth", block: "start" });
}

// ------------------------------------------------------------------ results tables (About data)
const COLS = {
  comparison: [["model", "Model"], ["test_accuracy", "Test accuracy", "bar"], ["test_f1", "Test F1"], ["val_cv", "Validation CV"]],
  ablation: [["configuration", "Configuration"], ["test_accuracy", "Test accuracy", "bar"], ["val_cv", "Validation CV"], ["params_M", "Params (M)"], ["ms_per_image", "ms / image"]],
  detection: null, segmentation: null, a1: null,
};
function renderTable(key) {
  const rows = (INFO.about || {})[key] || [];
  if (!rows.length) { $("#res-table").innerHTML = `<p style="padding:20px;color:#64748b">No results file found.</p>`; return; }
  const cols = COLS[key] || Object.keys(rows[0]).map((k) => [k, k.replace(/_/g, " ")]);
  const fmt = (v, kind) => (typeof v === "number" ? (kind === "bar" ? `${pct(v)} ${bar(v)}` : (Math.abs(v) <= 1 && !Number.isInteger(v) ? v.toFixed(4) : v)) : esc(v ?? ""));
  const hi = (r) => String(r.model || r.configuration || "").startsWith("Framework: Average") || String(r.configuration || "").startsWith("Full framework");
  $("#res-table").innerHTML = `<table><thead><tr>${cols.map((c) => `<th>${c[1]}</th>`).join("")}</tr></thead>
    <tbody>${rows.map((r) => `<tr class="${hi(r) ? "hi" : ""}">${cols.map((c) => `<td>${fmt(r[c[0]], c[2])}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
  animateBars($("#res-table"));
}
function renderResultsSection() {
  const comp = (INFO.about || {}).comparison || [];
  const singles = comp.filter((r) => r.kind === "single").sort((a, b) => b.test_accuracy - a.test_accuracy);
  const fus = comp.filter((r) => r.kind === "fusion").sort((a, b) => b.test_accuracy - a.test_accuracy);
  const a1 = ((INFO.about || {}).a1 || []).map((r) => r.test_accuracy).filter((v) => typeof v === "number");
  const hl = [
    ["main", fus[0] ? pct(fus[0].test_accuracy) : "–", "ArSLVision framework (test accuracy)"],
    ["", singles[0] ? pct(singles[0].test_accuracy) : "–", `best single model (${singles[0] ? singles[0].model.split(": ")[1] : ""})`],
    ["", a1.length ? pct(Math.max(...a1)) : "–", "best Assignment 1 model (full image)"],
    ["", "p < 0.001", "McNemar test: framework vs best single model"],
  ];
  $("#highlights").innerHTML = hl.map(([c, b, s]) => `<div class="hl ${c}"><b>${b}</b><span>${s}</span></div>`).join("");
  document.querySelectorAll("#res-tabs button").forEach((b) => (b.onclick = () => {
    document.querySelectorAll("#res-tabs button").forEach((x) => x.classList.remove("on")); b.classList.add("on"); renderTable(b.dataset.t);
  }));
  renderTable("comparison");
}
init();
