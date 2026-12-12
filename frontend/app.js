"use strict";
const D = window.DASHBOARD;
const M = D.metrics;
const $ = (s) => document.querySelector(s);
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const nf = (v, d = 0) => v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
const nice = (iso) => `${+iso.slice(8)} ${MONTHS[+iso.slice(5, 7) - 1]}`;

function el(tag, attrs = {}, ...children) {
  const svg = ["svg", "g", "path", "line", "rect", "text", "circle"].includes(tag);
  const node = svg ? document.createElementNS("http://www.w3.org/2000/svg", tag) : document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  node.append(...children);
  return node;
}

function tip(event, text) {
  const t = $("#tip");
  t.hidden = !text;
  if (!text) return;
  t.textContent = text;
  t.style.left = Math.min(event.clientX + 12, innerWidth - t.offsetWidth - 8) + "px";
  t.style.top = event.clientY + 12 + "px";
}

function table(head, rows) {
  const tr = (cells, tag) => el("tr", {}, ...cells.map((c) => el(tag, {}, String(c))));
  return el("div", { class: "scroll" }, el("table", {}, el("thead", {}, tr(head, "th")),
    el("tbody", {}, ...rows.map((r) => tr(r, "td")))));
}

const asTable = (head, rows) => el("details", {}, el("summary", {}, "Show as table"), table(head, rows));

const W = 940, H = 240, L = 52, R = 12, T = 14, B = 26;

function axes(svg, lo, hi, fmt, ticks = 4) {
  const y = (v) => T + (H - T - B) * (1 - (v - lo) / (hi - lo));
  for (let i = 0; i <= ticks; i++) {
    const v = lo + ((hi - lo) * i) / ticks;
    svg.append(el("line", { class: "grid", x1: L, x2: W - R, y1: y(v), y2: y(v) }),
      el("text", { x: L - 6, y: y(v) + 4, "text-anchor": "end" }, fmt(v)));
  }
  return y;
}

/* Line chart with a crosshair and tooltip. series: [{name, values, color}] */
function lineChart(target, dates, series, fmt) {
  const all = series.flatMap((s) => s.values);
  const pad = (Math.max(...all) - Math.min(...all)) * 0.08;
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": series.map((s) => s.name).join(" and ") + " over time" });
  const y = axes(svg, Math.min(...all) - pad, Math.max(...all) + pad, fmt);
  const x = (i) => L + ((W - L - R) * i) / (dates.length - 1);
  const step = Math.ceil(dates.length / 8);
  dates.forEach((d, i) => { if (i % step === 0) svg.append(el("text", { x: x(i), y: H - 8, "text-anchor": "middle" }, nice(d))); });
  for (const s of series) {
    const path = s.values.map((v, i) => `${i ? "L" : "M"}${x(i)},${y(v)}`).join("");
    svg.append(el("path", { d: path, fill: "none", stroke: s.color, "stroke-width": 2, "stroke-linejoin": "round" }));
  }
  const cross = el("line", { class: "grid", y1: T, y2: H - B, style: "stroke: var(--muted)", visibility: "hidden" });
  svg.append(cross);
  svg.addEventListener("pointermove", (e) => {
    const box = svg.getBoundingClientRect();
    const px = ((e.clientX - box.left) / box.width) * W;
    const i = Math.max(0, Math.min(dates.length - 1, Math.round(((px - L) / (W - L - R)) * (dates.length - 1))));
    cross.setAttribute("x1", x(i)); cross.setAttribute("x2", x(i)); cross.setAttribute("visibility", "visible");
    tip(e, [nice(dates[i]), ...series.map((s) => `${s.name}: ${fmt(s.values[i])}`)].join("\n"));
  });
  svg.addEventListener("pointerleave", () => { cross.setAttribute("visibility", "hidden"); tip(); });
  if (series.length > 1) {
    target.append(el("div", { class: "legend" }, ...series.map((s) => el("span", {}, el("i", { style: `background:${s.color}` }), s.name))));
  }
  target.append(svg, asTable(["Date", ...series.map((s) => s.name)],
    dates.map((d, i) => [d, ...series.map((s) => fmt(s.values[i]))])));
}

/* Column chart. Negative values hang below the zero line in the second colour. */
function columns(target, labels, values, { lo, hi, fmt, axisFmt = fmt, labelEvery = 1, showValues = false, ticks = 4, describe }) {
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": describe });
  const y = axes(svg, lo, hi, axisFmt, ticks);
  const slot = (W - L - R) / values.length;
  values.forEach((v, i) => {
    const width = Math.max(2, Math.min(40, slot - 2));
    const left = L + slot * i + (slot - width) / 2;
    const zero = y(Math.max(0, lo)), end = y(v);
    const h = Math.abs(zero - end), r = Math.min(4, h, width / 2), dir = v >= 0 ? -1 : 1;
    svg.append(el("path", {
      d: `M${left},${zero}v${dir * (h - r)}q0,${dir * r} ${r},${dir * r}h${width - 2 * r}q${r},0 ${r},${-dir * r}v${-dir * (h - r)}z`,
      fill: v >= 0 ? "var(--s1)" : "var(--neg)",
    }));
    const hit = el("rect", { x: L + slot * i, y: T, width: slot, height: H - T - B, fill: "transparent" });
    hit.addEventListener("pointermove", (e) => tip(e, `${labels[i]}: ${fmt(v)}`));
    hit.addEventListener("pointerleave", () => tip());
    svg.append(hit);
    if (i % labelEvery === 0) svg.append(el("text", { x: left + width / 2, y: H - 8, "text-anchor": "middle" }, String(labels[i])));
    if (showValues) svg.append(el("text", { class: "v", x: left + width / 2, y: end + (v >= 0 ? -4 : 12), "text-anchor": "middle" }, fmt(v)));
  });
  target.append(svg, asTable(["Item", "Value"], labels.map((l, i) => [l, fmt(values[i])])));
}

/* Horizontal bars as HTML. diverging = bars grow both ways from the middle. */
function bars(target, items, fmt, diverging = false) {
  const max = Math.max(...items.map((i) => Math.abs(i.value)), 1e-9);
  const grid = el("div", { class: "bars" });
  for (const { label, value, strong } of items) {
    const share = (Math.abs(value) / max) * (diverging ? 50 : 100);
    const style = !diverging ? `left:0;width:${share}%` : value >= 0 ? `left:50%;width:${share}%` : `right:50%;width:${share}%`;
    grid.append(el(strong ? "strong" : "div", {}, label),
      el("div", { class: diverging ? "track mid" : "track" }, el("span", { style, class: value < 0 ? "left" : "" })),
      el("div", { class: "num" }, fmt(value)));
  }
  target.replaceChildren(grid);
}

/* ---------- Pipeline ---------- */
const audit = M.audit, c = D.counts;
const STEPS = [
  ["Load files", `${nf(c.labelled)} labelled loads (Jan–Oct 2025) and ${nf(c.to_score)} loads to price (Nov–Dec 2025).`, "data.py"],
  ["Clean inputs", `Negative weights made positive (${audit.train.weight_negative} labelled, ${audit.validation.weight_negative} to price). Missing weights and market values filled.`, "data.py"],
  ["Drop bad labels", `A robust fit flags ${audit.label_outliers} labelled rates that are far too high or low. They are not used for training, leaving ${nf(c.used_to_train)} loads.`, "models.py"],
  ["Build features", "Distance and weight curves, equipment, market index, price trend, quarter-end ramp, weekday and location. quote_signal is deliberately left out.", "features.py"],
  ["Ridge model", "A linear model on log rate per mile sets the price level and carries calendar patterns into future months.", "models.py"],
  ["LightGBM correction", "Boosted trees learn what the linear model leaves over.", "models.py"],
  ["Write predictions", `${nf(c.predicted)} rates saved to outputs/validation_predictions.csv, plus 31 December rows for the chart.`, "predict.py"],
];
STEPS.forEach(([name, text, file], i) => {
  const button = el("button", { "aria-pressed": "false" }, name);
  button.onclick = () => {
    document.querySelectorAll("#steps button").forEach((b) => b.setAttribute("aria-pressed", b === button));
    $("#step-detail").replaceChildren(el("h3", {}, `${i + 1}. ${name}`), el("p", {}, text), el("p", { class: "hint" }, `Code: src/${file}`));
  };
  $("#steps").append(el("li", {}, button));
});
$("#steps button").click();

const chosen = "Ridge + LightGBM, trend held flat";
for (const [value, label] of [
  [`${nf(M.selection[chosen].mape_clean, 1)}%`, "average error, selection folds (sound prices)"],
  [`${nf(M.holdout[chosen].mape_clean, 1)}%`, "average error, Sep–Oct holdout (sound prices)"],
  [`$${nf(M.holdout[chosen].mae_all)}`, "average dollar error on holdout, bad rates included"],
  [nf(c.predicted), "loads priced for November and December"],
]) $("#tiles").append(el("div", { class: "tile" }, el("b", {}, value), el("span", {}, label)));

/* ---------- Data checks ---------- */
$("#issues").append(table(["Issue", "Labelled / to price", "What the code does"], [
  ["Negative weight", `${audit.train.weight_negative} / ${audit.validation.weight_negative}`, "Uses the absolute value"],
  ["Missing weight", `${audit.train.weight_missing} / ${audit.validation.weight_missing}`, "Median for the equipment type"],
  ["Missing market index", `${audit.train.market_index_missing} / ${audit.validation.market_index_missing}`, "Median of the same day"],
  ["Corrupted rate", `${audit.label_outliers} / –`, "Removed from training"],
  ["Cities not seen in training", `– / ${nf(audit.rows_with_new_city)} loads`, "Priced from map position"],
]));
const maxLog = Math.log10(Math.max(...D.histogram.counts));
columns($("#histogram"), D.histogram.centres.map((v) => v.toFixed(1)), D.histogram.counts.map((n) => (n ? Math.log10(n + 1) : 0)), {
  lo: 0, hi: Math.ceil(maxLog), ticks: Math.ceil(maxLog), labelEvery: 6, describe: "Histogram of actual over expected rate",
  fmt: (v) => nf(Math.round(10 ** v - 1)) + " loads", axisFmt: (v) => nf(Math.round(10 ** v)),
});
const corr = M.leakage.monthly_corr;
columns($("#quote"), MONTHS, MONTHS.map((_, i) => corr[i + 1]), {
  lo: -1.2, hi: 1.2, showValues: true, describe: "Monthly correlation of quote_signal with rate per mile",
  fmt: (v) => (v >= 0 ? "+" : "") + v.toFixed(2),
});
lineChart($("#drift"), D.drift.dates, [{ name: "Unexplained level", values: D.drift.values, color: "var(--s1)" }], (v) => v.toFixed(1) + "%");
lineChart($("#market"), D.market.dates, [{ name: "Market index", values: D.market.values, color: "var(--s1)" }], (v) => v.toFixed(2));

/* ---------- Validation ---------- */
const splits = [["Selection fold 1", 0, 4, 2], ["Selection fold 2", 0, 6, 2], ["Holdout", 0, 8, 2], ["Final model", 0, 10, 2]];
const timeline = el("svg", { viewBox: `0 0 ${W} 150`, role: "img", "aria-label": "Training and test months for each split" });
const mx = (m) => 120 + ((W - 130) * m) / 12;
MONTHS.forEach((m, i) => timeline.append(el("text", { x: mx(i + 0.5), y: 12, "text-anchor": "middle" }, m)));
splits.forEach(([name, start, train, test], i) => {
  const y = 22 + i * 30;
  timeline.append(el("text", { class: "v", x: 0, y: y + 14 }, name),
    el("rect", { x: mx(start), y, width: mx(train) - mx(start) - 2, height: 20, rx: 4, fill: "var(--s1)" }),
    el("rect", { x: mx(train), y, width: mx(train + test) - mx(train) - 2, height: 20, rx: 4, fill: "var(--s2)" }));
});
$("#timeline").append(el("div", { class: "legend" },
  el("span", {}, el("i", { style: "background:var(--s1)" }), "Learns from"),
  el("span", {}, el("i", { style: "background:var(--s2)" }), "Tested on (final model: priced)")), timeline);

function showModels(set) {
  bars($("#models"), Object.entries(M[set]).map(([name, m]) => ({ label: name + (name === chosen ? " (chosen)" : ""), value: m.mae_clean, strong: name === chosen })), (v) => "$" + nf(v, 1));
  document.querySelectorAll("[data-set]").forEach((b) => b.setAttribute("aria-pressed", b.dataset.set === set));
}
document.querySelectorAll("[data-set]").forEach((b) => (b.onclick = () => showModels(b.dataset.set)));
showModels("selection");
lineChart($("#holdout"), D.holdout.dates, [
  { name: "Actual", values: D.holdout.actual, color: "var(--s2)" },
  { name: "Predicted", values: D.holdout.predicted, color: "var(--s1)" },
], (v) => "$" + v.toFixed(2));

/* ---------- December ---------- */
lineChart($("#dec"), D.december.dates, [{ name: "Predicted rate", values: D.december.rates, color: "var(--s1)" }], (v) => "$" + nf(v));

/* ---------- Live predictor ---------- */
const form = $("#form");
const submit = form.querySelector("button");
async function setup() {
  try {
    const response = await fetch("/api/options");
    if (!response.ok) throw new Error();
    const options = await response.json();
    for (const name of ["pickup", "delivery"]) {
      form[name].append(...options.cities.map((city) => el("option", { value: city }, city + (options.new_cities.includes(city) ? " (new)" : ""))));
    }
    form.equipment.append(...options.equipment.map((e) => el("option", {}, e)));
    form.pickup.value = "Lexington";
    form.delivery.value = "Fort Wayne";
    if (options.trained_at) {
      $("#trained").textContent = `Model trained ${options.trained_at}.`;
      $("#trained").hidden = false;
    }
    if (options.files?.length) {
      $("#file-links").replaceChildren(...options.files.flatMap((f, i) => [
        i ? document.createTextNode(" · ") : "", el("a", { href: f.href, download: "" }, f.name)]));
      $("#downloads").hidden = false;
    }
  } catch {
    $("#offline").hidden = false;
    submit.disabled = true;
  }
}
form.addEventListener("submit", async (event) => {
  event.preventDefault();
  $("#error").textContent = "";
  submit.disabled = true;
  try {
    const response = await fetch("/api/predict", { method: "POST", body: JSON.stringify(Object.fromEntries(new FormData(form))) });
    const r = await response.json();
    if (!response.ok) throw new Error(r.error);
    const effects = el("div");
    bars(effects, r.effects.map((e) => ({ label: e.name, value: e.percent })), (v) => (v >= 0 ? "+" : "") + v.toFixed(1) + "%", true);
    $("#result").replaceChildren(
      el("div", { class: "hint" }, "Predicted rate"),
      el("div", { class: "big" }, "$" + nf(r.rate, 2)),
      el("p", { class: "hint" }, `$${r.rpm.toFixed(2)} per mile × ${nf(r.distance)} miles`),
      el("h3", {}, "1. Inputs"), el("ul", {}, ...r.steps.map((s) => el("li", {}, s))),
      el("h3", {}, "2. Start from a typical load"), el("p", {}, `$${r.typical_rpm.toFixed(2)} per mile`),
      el("h3", {}, "3. Adjust for this load"),
      el("p", { class: "hint" }, "Each factor multiplies the price, compared with the average training load."), effects,
      el("h3", { style: "margin-top:12px" }, "4. Result"),
      el("p", {}, `Ridge alone: $${nf(r.ridge_rate, 2)}. After the LightGBM correction: $${nf(r.rate, 2)}.`));
  } catch (error) {
    $("#error").textContent = error instanceof TypeError ? "Cannot reach the local server. Is it still running?" : error.message;
  } finally {
    submit.disabled = false;
  }
});
setup();

/* ---------- Tabs ---------- */
function route() {
  const id = document.getElementById(location.hash.slice(1)) ? location.hash.slice(1) : "pipeline";
  document.querySelectorAll("section").forEach((s) => s.classList.toggle("on", s.id === id));
  document.querySelectorAll("#nav a").forEach((a) => a.classList.toggle("on", a.hash === "#" + id));
  tip();
  scrollTo(0, 0);
}
addEventListener("hashchange", route);
route();
