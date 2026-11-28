"use strict";
const $ = (id) => document.getElementById(id);
let files = [];
let pdfUrl = null;
let example = null;   // pre-encoded open example, used instead of chosen files

function choose(list) {
  files = Array.from(list);
  example = null;
  $("chosen").textContent = files.map((f) => f.name).join(", ");
  $("go").disabled = files.length === 0;
  $("status").textContent = "";
}

$("file").addEventListener("change", (e) => choose(e.target.files));
const drop = $("drop");
["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => choose(e.dataTransfer.files));
// A file dropped outside the drop zone must not make the browser open it.
["dragover", "drop"].forEach((t) => window.addEventListener(t, (e) => e.preventDefault()));

function b64(buf) {
  const bytes = new Uint8Array(buf);
  let s = "";
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
  return btoa(s);
}

const pct = (p) => `${Math.round(100 * p)}%`;
const NAME = { "12lead": "12-lead model", lead1: "Lead I model" };

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

function show(summary, pdfB64) {
  const box = $("results");
  box.replaceChildren();
  const withheld = summary.flags.some((f) => f.level === "repeat");
  for (const w of Object.keys(summary.results)) {
    const r = summary.results[w];
    const d = el("div", "result" + (withheld ? " withheld" : r.positive ? " above" : ""));
    d.append(el("span", "p", pct(r.probability)));
    d.append(el("span", "name", NAME[w] + (w === summary.primary ? " (main result)" : "")));
    if (withheld) d.append(el("div", "hold", "Not to be used until the recording is repeated."));
    d.append(el("div", "sub", `${r.positive ? "Above" : "Below"} the threshold of ${pct(r.threshold)}. The five fold ` +
      `models gave ${pct(r.fold_range[0])} to ${pct(r.fold_range[1])}.`));
    if (r.age_sex_probability !== null && r.age_sex_probability !== undefined) {
      d.append(el("div", "sub", `Age and sex alone give ${pct(r.age_sex_probability)}, and age, sex and the ECG ` +
        `${pct(r.combined_probability)}.`));
    }
    box.append(d);
  }
  const fl = $("flags");
  fl.replaceChildren();
  for (const f of summary.flags) {
    const li = el("li");
    li.append(el("span", "tag " + f.level, f.level.toUpperCase()));
    li.append(el("strong", null, f.title + ". "));
    li.append(document.createTextNode(f.text));
    fl.append(li);
  }
  if (pdfUrl) URL.revokeObjectURL(pdfUrl);
  const bin = atob(pdfB64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  pdfUrl = URL.createObjectURL(new Blob([bytes], { type: "application/pdf" }));
  $("pdf").data = pdfUrl;
  $("download").href = pdfUrl;
  $("download").download = `CAIRED_report_${summary.id}.pdf`;
  $("rid").textContent = `Report ${summary.id}`;
  $("out").hidden = false;
  $("out").scrollIntoView({ behavior: "smooth" });
}

function choosePrepared(label, list) {
  example = list;
  files = [];
  $("chosen").textContent = `Example: ${label}`;
  $("go").disabled = false;
  $("status").textContent = "";
}

fetch("/api/examples").then((r) => r.json()).then((list) => {
  if (!list.length) return;
  const box = $("examples");
  box.append(document.createTextNode("Or try an open example: "));
  list.forEach((x, i) => {
    const b = el("button", "link", x.label);
    b.type = "button";
    b.addEventListener("click", async () => {
      $("status").className = "status";
      $("status").textContent = "Loading the example...";
      try {
        const r = await fetch(`/api/example/${x.id}`);
        if (!r.ok) throw new Error();
        choosePrepared(x.label, await r.json());
      } catch {
        $("status").className = "status error";
        $("status").textContent = "The example could not be loaded.";
      }
    });
    box.append(b);
    if (i < list.length - 1) box.append(document.createTextNode(" · "));
  });
}).catch(() => {});

$("go").addEventListener("click", async () => {
  const st = $("status");
  st.className = "status";
  st.textContent = "Analysing (about 10 to 20 seconds)...";
  $("go").disabled = true;
  $("out").hidden = true;
  try {
    const payload = {
      files: files.length ? await Promise.all(files.map(async (f) => ({ name: f.name, data: b64(await f.arrayBuffer()) })))
                          : example,
      age: $("age").value, sex: $("sex").value, fs: $("fs").value, units: $("units").value,
    };
    const res = await fetch("/api/analyse", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload) });
    const isJson = (res.headers.get("content-type") || "").includes("application/json");
    const out = isJson ? await res.json() : {};
    if (!res.ok) throw new Error(out.error || `The server answered ${res.status} ${res.statusText}.`.trim());
    st.textContent = "";
    show(out.summary, out.pdf);
  } catch (e) {
    st.className = "status error";
    st.textContent = e.message;
  } finally {
    $("file").value = "";
    $("go").disabled = files.length === 0 && !example;
  }
});
