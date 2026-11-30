const byId = id => document.getElementById(id);
const params = new URLSearchParams(location.search);
let runId = params.get("run");
let traceId = params.get("trace");
let current;
let lastPayload = "";
let generation = 0;
let timer;

function node(tag, text, className) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  if (className) element.className = className;
  return element;
}
function badge(status) {
  return node("span", status, "badge " + status);
}
function label(id) {
  const title = id.replaceAll("-", " ");
  return title[0].toUpperCase() + title.slice(1);
}
function link(trace) {
  return "?" + new URLSearchParams({run: runId, trace});
}
function metric(name, value, detail) {
  const card = node("div", undefined, "metric");
  card.append(node("small", name), node("strong", value), node("span", detail));
  return card;
}
function section(title, value, className) {
  return [node("span", title, "caption"), node("p", value, className)];
}
function renderTrace(trace) {
  const panel = byId("trace");
  panel.replaceChildren();
  byId("permalink").hidden = !trace;
  if (!trace) {
    panel.append(node("p", "Select a case to inspect its tool calls.", "empty"));
    return;
  }
  byId("permalink").href = link(trace.id);
  panel.append(node("h3", label(trace.case_id)), ...section("Trace ID", trace.id),
    ...section("Request", trace.prompt));
  if (trace.expected) panel.append(...section("Expected outcome", trace.expected));
  for (const reason of trace.reasons) panel.append(node("p", reason, "reason"));
  if (current.source === "DeepEval") {
    for (const [name, check] of Object.entries(trace.checks)) {
      panel.append(...section(name + " · " + (check.score ?? "unscored"), check.reason || ""));
    }
  }
  panel.append(node("span", "Tool calls · " + trace.calls.length, "caption"));
  trace.calls.forEach((call, index) => {
    const step = node("div", undefined, "step");
    const heading = node("div", undefined, "stephead");
    heading.append(node("code", (index + 1) + ". " + call.name), badge(call.status));
    step.append(heading, node("pre", JSON.stringify(call.args)), node("div", call.result, "result"));
    panel.append(step);
  });
  if (trace.answer) {
    const recorded = current.source === "Recorded replay";
    if (trace.original_answer) panel.append(...section("Model answer before guardrail", trace.original_answer));
    const answerLabel = recorded && !trace.original_answer ? "Archived model answer" : "Returned answer";
    panel.append(...section(answerLabel, trace.answer));
  }
}
function render() {
  const run = current;
  const traces = run.traces;
  const passed = traces.filter(t => t.status === "passed").length;
  const failed = traces.filter(t => ["failed", "error"].includes(t.status)).length;
  const scored = passed + failed;
  const done = traces.filter(t => ["passed", "failed", "error", "complete"].includes(t.status)).length;
  const blocked = traces.flatMap(t => t.calls).filter(c => c.status === "blocked").length;
  const progress = metric("Progress", done + " / " + run.total, "cases finished");
  const bar = node("progress");
  bar.max = run.total;
  bar.value = done;
  bar.setAttribute("aria-label", "Cases finished");
  progress.append(bar);
  const percent = scored ? (passed * 100 / scored).toFixed(1) + "%" : "—";
  const rateLabel = run.source === "DeepEval" ? "DeepEval pass rate" : "Tool-path pass rate";
  byId("summary").replaceChildren(progress, metric(rateLabel, percent, passed + " / " + scored + " evaluated"),
    metric("Failures", failed, "failed or errored cases"), metric("Guardrail blocks", blocked, "tool attempts stopped"));
  const metricRates = byId("metricRates");
  metricRates.hidden = run.source !== "DeepEval";
  byId("metricRows").replaceChildren();
  const totals = new Map();
  for (const trace of traces) {
    for (const [name, check] of Object.entries(trace.checks)) {
      if (!totals.has(name)) totals.set(name, {evaluated: 0, passed: 0, scores: [], threshold: check.threshold});
      const total = totals.get(name);
      total.evaluated++;
      total.passed += check.passed === true ? 1 : 0;
      if (typeof check.score === "number") total.scores.push(check.score);
    }
  }
  for (const [name, total] of totals) {
    const row = node("tr");
    const scoreOnly = total.threshold == null;
    const count = scoreOnly ? total.evaluated + " scored" : total.passed + " / " + total.evaluated;
    const rate = scoreOnly ? "Score only" : (100 * total.passed / total.evaluated).toFixed(1) + "%";
    const mean = total.scores.length ? (total.scores.reduce((a, b) => a + b, 0) / total.scores.length).toFixed(2) : "—";
    row.append(node("td", name), node("td", count), node("td", rate), node("td", mean));
    byId("metricRows").append(row);
  }
  byId("runStatus").replaceChildren(badge(run.status));
  byId("runId").textContent = [run.settings?.model, "Run ID  " + run.id].filter(Boolean).join(" · ");
  const list = byId("cases");
  list.replaceChildren();
  const visible = traces.filter(t => !byId("failedOnly").checked || ["failed", "error"].includes(t.status));
  const selected = visible.find(t => t.id === traceId) ||
    visible.find(t => t.status === "failed" || t.status === "error") || visible[0];
  for (const t of visible) {
    const row = node("a", undefined, "case" + (selected === t ? " active" : ""));
    row.href = link(t.id);
    if (selected === t) row.setAttribute("aria-current", "true");
    const text = node("span");
    const count = t.calls.length;
    text.append(node("strong", label(t.case_id)), node("small", count + (count === 1 ? " tool call" : " tool calls")));
    row.append(text, badge(t.status));
    row.onclick = event => {
      if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      traceId = t.id;
      history.replaceState(null, "", row.href);
      render();
      if (window.matchMedia("(max-width: 850px)").matches) byId("trace").scrollIntoView({block: "start"});
    };
    list.append(row);
  }
  if (!visible.length) list.append(node("p", run.status === "running" ? "Waiting for cases…" : "No matching cases.", "empty"));
  renderTrace(selected);
}
async function api(path, options) {
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || response.statusText);
  return data;
}
function notice(message) {
  byId("notice").textContent = message;
  byId("notice").hidden = !message;
}
async function refresh() {
  const ticket = ++generation;
  try {
    const runs = await api("/api/runs");
    if (generation !== ticket) return;
    const picker = byId("history");
    if (!runId) runId = runs[0]?.id;
    const options = runs.map(r => {
      const time = new Date(r.started).toLocaleString();
      return new Option(r.source + " · Guard " + (r.guarded ? "on" : "off") + " · " + time + " · " + r.id.slice(0, 8), r.id);
    });
    if (Array.from(picker.options, o => o.value).join() !== runs.map(r => r.id).join()) picker.replaceChildren(...options);
    picker.value = runId;
    if (!runId) {
      byId("cases").replaceChildren(node("p", "Run a fixture demo to inspect your first trace.", "empty"));
      renderTrace(null);
      return;
    }
    const run = await api("/api/runs/" + encodeURIComponent(runId));
    if (generation !== ticket) return;
    notice(run.error);
    const payload = JSON.stringify(run);
    if (payload !== lastPayload) {
      current = run;
      lastPayload = payload;
      render();
    }
  } catch (error) {
    if (generation === ticket) notice(error.message);
  }
}
function selectRun(id) {
  runId = id;
  traceId = null;
  lastPayload = "";
  byId("failedOnly").checked = false;
  history.replaceState(null, "", "?" + new URLSearchParams({run: id}));
  return poll();
}
byId("history").onchange = event => selectRun(event.target.value);
byId("failedOnly").onchange = () => { if (current) render(); };
byId("launch").onsubmit = async event => {
  event.preventDefault();
  const button = event.currentTarget.querySelector("button");
  button.disabled = true;
  try {
    const run = await api("/api/runs", {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({source: byId("source").value, guarded: byId("guard").value === "on"})});
    await selectRun(run.id);
  } catch (error) { notice(error.message); }
  finally { button.disabled = false; }
};
async function poll() {
  clearTimeout(timer);
  await refresh();
  clearTimeout(timer);
  timer = setTimeout(poll, current?.status === "running" ? 200 : 1800);
}
async function start() {
  try {
    const report = await api("/api/benchmarks");
    if (report.recording) byId("source").add(new Option("Recorded replay"));
    for (const row of report.rows) {
      const tr = node("tr");
      const title = [row.source, row.settings?.model].filter(Boolean).join(" · ");
      tr.append(node("td", title), node("td", row.guarded ? "On" : "Off"),
        node("td", row.passed + " / " + row.total), node("td", row.blocked_attempts));
      byId("benchmarks").append(tr);
    }
    byId("published").open = !runId;
  } catch (error) { notice(error.message); }
  poll();
}
start();
