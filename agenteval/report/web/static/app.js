"use strict";

// All text is added with textContent, never innerHTML: agent output is untrusted.
function el(tag, props, ...children) {
  const node = Object.assign(document.createElement(tag), props || {});
  node.append(...children.flat().filter((c) => c !== null && c !== undefined && c !== false));
  return node;
}
const card = (...children) => el("div", { className: "card" }, ...children);
const muted = (text) => el("p", { className: "muted" }, text);
const link = (href, text) => el("a", { href, className: "button" }, text);

async function api(path, options) {
  const response = await fetch(path, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = typeof body.detail === "string" ? body.detail : "Check the values you entered.";
    throw new Error(detail);
  }
  return body;
}

function empty(title, text, href, action) {
  return card(el("h2", {}, title), muted(text), href ? link(href, action) : null);
}

async function homePage() {
  const runs = await api("/api/runs");
  return [
    el("h1", {}, "Test how well an AI agent does a job"),
    muted("AgentEval gives an agent small tasks, checks the files it produces and shows what failed."),
    card(
      el("h2", {}, runs.length ? "How it works" : "First time here? Three steps"),
      el("ol", {},
        el("li", {}, "Open Run. The free demo agent is already ticked."),
        el("li", {}, "Press Start. No internet or API key is needed."),
        el("li", {}, "Open Results to see what failed and why.")),
      link("#run", "Start a run")),
    muted("The demo agent is a stand-in that tests the tool. Its score says nothing about real AI."),
  ];
}

async function runPage() {
  const [folders, info] = await Promise.all([api("/api/tasks"), api("/api/info")]);
  const usable = folders.filter((f) => f.tasks.length);
  if (!usable.length) {
    return [empty("No tasks found", "Add task YAML files to the tasks folder, then reload.")];
  }
  const preferred = usable.find((f) => f.name === "practice") || usable[0];
  const folder = el("select", { id: "folder" },
    usable.map((f) => el("option", { value: f.name, selected: f === preferred }, `${f.name} (${f.tasks.length} tasks)`)));
  const taskList = el("div", {});
  const showTasks = () => {
    const chosen = usable.find((f) => f.name === folder.value);
    taskList.replaceChildren(...chosen.tasks.map((t) =>
      el("label", { className: "check" },
        el("input", { type: "checkbox", name: "task", value: t.id, checked: true }),
        ` ${t.id} `, el("span", { className: "muted" }, `${t.category}, ${t.difficulty}`))));
  };
  folder.addEventListener("change", showTasks);
  showTasks();

  const box = (checked) => el("input", { type: "checkbox", checked });
  const text = (placeholder) => el("input", { type: "text", placeholder });
  const demo = box(true);
  const failing = box(false);
  const mine = box(false);
  const ollama = text("Ollama model, for example llama3 (optional)");
  const anthropic = text("Anthropic model name (optional, costs money)");
  const custom = text("Other agent, for example http:http://127.0.0.1:8000");
  const trials = el("input", { type: "number", min: 1, max: 50, value: 1 });
  const maxCost = el("input", { type: "number", min: 0, step: "0.01", placeholder: "no limit" });
  const sandbox = el("select", {}, el("option", {}, "local"), el("option", {}, "docker"));
  const status = el("div", {});
  const button = el("button", { type: "submit" }, "Start");

  async function follow() {
    const job = await api("/api/job");
    if (job.state === "running") {
      status.replaceChildren(card(`Running: ${job.done} of ${job.total} trials finished`,
        el("progress", { max: job.total, value: job.done })));
      if (status.isConnected) setTimeout(() => follow().catch(fail), 700);
      return;
    }
    button.disabled = false;
    if (job.state === "error") fail(new Error(job.error));
    if (job.state === "done") {
      status.replaceChildren(card(el("p", { className: "good" }, `Run ${job.run_id} finished.`),
        link(`#results/${job.run_id}`, "See what happened")));
    }
  }
  function fail(error) {
    button.disabled = false;
    status.replaceChildren(card(el("p", { className: "bad" }, `Could not run: ${error.message}`)));
  }

  const form = el("form", {},
    el("h2", {}, "1. Choose tasks"), card(el("label", {}, "Task folder ", folder), taskList),
    el("h2", {}, "2. Choose agents"), card(
      el("label", { className: "check" }, demo, " Demo agent (free, offline)"),
      el("label", { className: "check" }, failing, " Demo agent that always fails (free)"),
      el("label", { className: "check" }, mine, " My example agent (examples/my_agent)"),
      el("p", {}, ollama), el("p", {}, anthropic),
      info.has_anthropic_key ? null : muted("No ANTHROPIC_API_KEY is set, so Anthropic runs would fail."),
      el("p", {}, custom)),
    el("h2", {}, "3. Settings"), card(el("div", { className: "row" },
      el("label", {}, "Trials per task ", trials),
      el("label", {}, "Sandbox ", sandbox),
      el("label", {}, "Max cost in USD ", maxCost)),
      muted("The local sandbox does not stop shell commands. Only run agents you trust."),
      muted(`Results are saved to ${info.db}`)),
    button, status);

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const agents = [];
    if (demo.checked) agents.push("mock:succeed");
    if (failing.checked) agents.push("mock:fail");
    if (mine.checked) agents.push("cli:python examples/my_agent/agent.py");
    if (ollama.value.trim()) agents.push(`ollama:${ollama.value.trim()}`);
    if (anthropic.value.trim()) agents.push(`anthropic:${anthropic.value.trim()}`);
    if (custom.value.trim()) agents.push(custom.value.trim());
    const taskIds = [...form.querySelectorAll("input[name=task]:checked")].map((i) => i.value);
    if (!agents.length || !taskIds.length) return fail(new Error("Pick at least one task and one agent."));
    button.disabled = true;
    try {
      await api("/api/runs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          folder: folder.value, task_ids: taskIds, agents,
          trials: Number(trials.value), sandbox: sandbox.value,
          max_cost: Number(maxCost.value) || null,
        }),
      });
      await follow();
    } catch (error) {
      fail(error);
    }
  });
  follow().catch(fail);
  return [el("h1", {}, "Run an evaluation"), form];
}

function failureCard(f) {
  const block = (title, text) => text === null ? null : [el("p", {}, title), el("pre", {}, text)];
  return card(el("details", {},
    el("summary", {}, `${f.task} · ${f.agent} · trial ${f.trial}`),
    block("What the check reported", f.reason || f.error_type || "No message was recorded."),
    block("What was expected", f.expected),
    f.written === null
      ? muted("No write_file step for the expected file was recorded.")
      : block("What the agent wrote", f.written),
    el("p", {}, `Steps the agent took: ${f.steps.length}`),
    f.steps.map((s, i) => el("pre", {}, `${i + 1}. ${s.tool} ${JSON.stringify(s.input)}\n→ ${s.observation}`))));
}

async function resultsPage(wanted) {
  const runs = await api("/api/runs");
  if (!runs.length) {
    return [el("h1", {}, "Results"),
      empty("No results yet", "Run an evaluation and its results will appear here.", "#run", "Start a run")];
  }
  const run = runs.find((r) => String(r.id) === wanted) || runs[0];
  const data = await api(`/api/runs/${run.id}/insights`);
  const picker = el("select", {}, runs.map((r) => el("option", { value: r.id, selected: r.id === run.id },
    `Run ${r.id}, ${r.started_at.slice(0, 19).replace("T", " ")} UTC (${r.status})`)));
  picker.addEventListener("change", () => { location.hash = `#results/${picker.value}`; });
  if (!data.agents.length) {
    return [el("h1", {}, "Results"), picker,
      empty("This run has no trials", "It may have stopped before starting. Try another run.", "#run", "Start a run")];
  }
  return [
    el("h1", {}, "Results"), picker,
    el("h2", {}, "In plain words"), card(data.headlines.map((line) => el("p", {}, line))),
    data.problems.length ? el("h2", {}, "Top failure patterns") : null,
    data.problems.slice(0, 3).map((p) => card(
      el("strong", { className: "bad" }, `${p.title}: ${p.count}`),
      el("p", {}, `Tasks: ${p.tasks.join(", ")}`),
      p.common_message ? el("p", {}, `Most common message: ${p.common_message}`) : null,
      muted(`Suggestion: ${p.advice}`))),
    el("h2", {}, "Scores"),
    card(el("div", { className: "scroll" }, el("table", {},
      el("tr", {}, ["Agent", "Trials passed", "Pass rate", "Tasks passed every time"].map((h) => el("th", {}, h))),
      data.agents.map((a) => el("tr", {},
        el("td", {}, a.agent), el("td", {}, `${a.passed} / ${a.trials}`),
        el("td", {}, `${Math.round(a.pass_rate * 100)}%`),
        el("td", {}, `${a.always_passed} / ${a.tasks}`)))))),
    data.failures.length ? el("h2", {}, "Each failed trial") : null,
    data.failures.map(failureCard),
    el("p", {}, link(`/api/runs/${run.id}/report`, "Download full report")),
  ];
}

async function comparePage() {
  const runs = await api("/api/runs");
  const title = el("h1", {}, "Compare two runs");
  if (runs.length < 2) {
    return [title, empty("Two runs are needed",
      "Run once, change your agent, run again, then compare.", "#run", "Start a run")];
  }
  const picker = (chosen) => el("select", {}, runs.map((r) => el("option",
    { value: r.id, selected: r.id === chosen },
    `Run ${r.id}, ${r.started_at.slice(0, 19).replace("T", " ")} UTC`)));
  const before = picker(runs[1].id);
  const after = picker(runs[0].id);
  const points = el("input", { type: "number", min: 0, max: 100, value: 5 });
  const output = el("div", {});
  const names = (title, list) => list.length ? el("p", {}, `${title}: ${list.join(", ")}`) : null;
  async function update() {
    try {
      const data = await api(`/api/compare?before=${before.value}&after=${after.value}`
        + `&threshold=${Number(points.value) / 100}`);
      output.replaceChildren(
        card(el("strong", { className: data.passed ? "good" : "bad" },
          data.passed ? "Gate passed: no drop beyond the limit" : "Gate failed"),
          data.failures.map((f) => el("p", {}, f))),
        ...data.agents.map((a, i) => card(el("p", {}, data.sentences[i]),
          names("Better", a.better), names("Worse", a.worse))));
    } catch (error) {
      output.replaceChildren(card(el("p", { className: "bad" }, error.message)));
    }
  }
  [before, after, points].forEach((control) => control.addEventListener("change", update));
  await update();
  return [title, card(el("div", { className: "row" },
    el("label", {}, "Before ", before), el("label", {}, "After ", after),
    el("label", {}, "Allowed drop (points) ", points))), output,
    muted("Tasks are matched one by one. A wide 95% range means the result is uncertain.")];
}

async function tasksPage() {
  const folders = await api("/api/tasks");
  if (!folders.length) {
    return [el("h1", {}, "Tasks"), empty("No tasks found", "Add task YAML files to the tasks folder, then reload.")];
  }
  return [el("h1", {}, "Tasks"), folders.map((f) => [
    el("h2", {}, f.name),
    f.error ? el("p", { className: "bad" }, `Could not load: ${f.error}`) : null,
    f.tasks.map((t) => card(el("details", {},
      el("summary", {}, `${t.id} · ${t.category}, ${t.difficulty}`),
      el("p", {}, t.description), el("pre", {}, t.prompt)))),
  ])];
}

const PAGES = { home: homePage, run: runPage, results: resultsPage, compare: comparePage, tasks: tasksPage };
let latest = 0;

async function show() {
  const [name, argument] = location.hash.slice(1).split("/");
  const page = PAGES[name] ? name : "home";
  const ticket = ++latest;
  document.querySelectorAll("nav a").forEach((a) => a.classList.toggle("active", a.hash === `#${page}`));
  let content;
  try {
    content = await PAGES[page](argument);
  } catch (error) {
    content = [empty("Something went wrong", `${error.message} Is the server still running?`)];
  }
  if (ticket !== latest) return;
  document.getElementById("page").replaceChildren(...content.flat(3).filter(Boolean));
}

window.addEventListener("hashchange", show);
show();
