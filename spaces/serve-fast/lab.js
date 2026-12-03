const el = id => document.getElementById(id);
const number = value => Number(value.toFixed(2)).toLocaleString("en-US");
const labels = {fifo: "FIFO", priority: "Strict priority", reserved: "Reserved slot", chunked: "Chunked prefill + priority"};

async function read(file) {
  const response = await fetch(file);
  if (!response.ok) throw new Error(`Could not load ${file}.`);
  return response.json();
}
function metric(value, description) {
  const item = document.createElement("article");
  item.className = "card";
  const amount = document.createElement("b");
  amount.className = "metric";
  amount.textContent = value;
  item.append(amount, description);
  return item;
}
function bindBudget(config) {
  const controls = ["card", "reserve", "context", "dtype", "block"];
  function update() {
    const [card, reserve, context, dtype, block] = controls.map(id => Number(el(id).value));
    if (controls.some(id => !el(id).checkValidity() || !el(id).value) || reserve >= card) {
      el("budget-result").textContent = "Enter a positive budget after weights and overhead.";
      return;
    }
    const layers = config.layer_types.slice(0, config.layer_types.length - config.num_kv_shared_layers);
    const bytes = layers.reduce((total, type) => {
      const sliding = type === "sliding_attention";
      const heads = sliding ? config.num_key_value_heads : config.num_global_key_value_heads || config.num_key_value_heads;
      const dim = sliding ? config.head_dim : config.global_head_dim || config.head_dim;
      const retained = Math.min(context, sliding ? config.sliding_window : context);
      return total + 2 * heads * dim * dtype * Math.ceil(retained / block) * block;
    }, 0);
    const concurrency = Math.floor((card - reserve) * 2 ** 30 / bytes);
    el("budget-result").textContent = `${number(bytes / 2 ** 20)} MiB per sequence · ${number(concurrency)} sequences within the KV budget`;
  }
  for (const id of controls) el(id).addEventListener("input", update);
  update();
}
function bindReplay(data) {
  const rows = Object.entries(data.policies).map(([key, value]) => {
    const row = document.createElement("tr");
    const values = [labels[key], value.goodput_per_min, value.p95_ttft_ms, value.bulk_tokens_per_second];
    values.forEach((item, index) => {
      const cell = document.createElement(index === 0 ? "th" : "td");
      if (index === 0) cell.scope = "row";
      cell.textContent = typeof item === "number" ? number(item) : item;
      row.append(cell);
    });
    return row;
  });
  el("policies").replaceChildren(...rows);
  function update() {
    const rows = data.policies[el("policy").value].interactive;
    const span = Math.max(...Object.values(data.policies).flatMap(policy => policy.interactive.map(row => row.complete_ms)));
    el("timeline-caption").textContent = `${rows.filter(row => row.in_slo).length} of ${rows.length} met both targets. Time extends to ${number(span / 1000)} s.`;
    el("timeline").replaceChildren(...rows.map(row => {
      const line = document.createElement("div");
      line.className = "trace";
      const duration = document.createElement("span");
      duration.className = row.in_slo ? "within" : "miss";
      duration.style.left = `${row.arrival_ms / span * 100}%`;
      duration.style.width = `${(row.complete_ms - row.arrival_ms) / span * 100}%`;
      const marker = document.createElement("i");
      marker.style.left = `${row.first_token_ms / span * 100}%`;
      line.append(duration, marker);
      return line;
    }));
  }
  el("policy").addEventListener("change", update);
  update();
  function cache() {
    const trace = data.cache[el("pin").checked ? "reserved" : "lru"];
    el("cache-result").textContent = `${el("mutate").checked ? 0 : trace.hits} of ${trace.probes} preamble lookups hit · ${number(trace.capacity)} blocks in total`;
  }
  el("pin").addEventListener("change", cache);
  el("mutate").addEventListener("change", cache);
  cache();
}
function bindResponses(run) {
  const select = el("response-case");
  const examples = [...run.items].sort((a, b) => Number(a.strict_correct) - Number(b.strict_correct));
  examples.forEach((item, index) => select.add(new Option(
    `${item.strict_correct ? "Pass" : "Fail"} · ${item.domain.replaceAll("_", " ")} · ${item.seed}`, index
  )));
  function show() {
    const item = examples[Number(select.value)];
    el("response-question").textContent = item.question;
    el("response-score").textContent = `Expected ${item.gold} · parsed ${item.parsed_answer ?? "none"} · ${item.format_ok ? "valid format" : item.format_reason} · ${number(item.ttft_seconds * 1000)} ms TTFT`;
    el("response-text").textContent = item.completion;
  }
  select.addEventListener("change", show);
  show();
  el("response-inspector").hidden = false;
}
async function load() {
  const [config, replay] = await Promise.all([read("model-config.json"), read("simulation.json")]);
  bindBudget(config);
  bindReplay(replay);
  try {
    const runs = await read("engine-runs.json");
    const cards = document.createElement("div");
    cards.className = "grid";
    for (const run of runs) {
      const p95Tpot = run.tpot ? `${number(run.tpot.p95_ms)} ms p95 TPOT` : "TPOT unavailable";
      const item = metric(run.label, `${run.n} prompts · ${number(run.ttft.p95_ms)} ms p95 TTFT · ${p95Tpot} · ${run.strict_success}/${run.n} strict score`);
      const detail = document.createElement("p");
      detail.className = "author";
      detail.textContent = `${run.engine.trim()} · ${run.max_new_tokens}-token cap · ${run.bulk_workers} bulk workers · ${number(run.interactive_goodput_per_min)} in-SLO requests/min`;
      if (run.bulk_workers) detail.textContent += ` · ${number(run.bulk_completion_tokens_per_second)} bulk completion tokens/s`;
      item.append(detail);
      const link = document.createElement("a");
      link.href = run.file;
      link.textContent = "Inspect run";
      item.append(document.createElement("br"), link);
      cards.append(item);
    }
    el("engine-runs").append(cards);
    if (!runs.length) el("engine-runs").textContent = "The current measured baseline uses Transformers. Engine replay results are pending.";
    if (runs.length) {
      const comparisons = await read("engine-comparisons.json");
      for (const pair of comparisons) {
        const note = document.createElement("p");
        note.textContent = `${pair.reference} vs ${pair.mixed}: ${pair.same_text}/${pair.n} responses matched exactly as text, with ${pair.score_flips} strict-score changes.`;
        el("engine-runs").append(note);
      }
    }
  } catch {
    el("engine-runs").textContent = "Engine run data could not be loaded.";
  }
  const reserved = replay.policies.reserved;
  el("metrics").append(
    metric(number(reserved.goodput_per_min), "In-SLO requests/min · reserved-slot simulation"),
    metric(number(reserved.bulk_tokens_per_second), "Bulk tokens/s · reserved-slot simulation")
  );
  try {
    const run = await read("gpu-baseline.json");
    el("metrics").append(metric(`${run.strict_success}/${run.n}`, "Strict arithmetic score · GPU baseline"));
    bindResponses(run);
    el("gpu-summary").textContent = `${run.stack.device} · ${run.n} prompts · p95 TTFT ${number(run.ttft.p95_ms)} ms · p95 TPOT ${number(run.tpot.p95_ms)} ms · ${number(run.generated_tokens_per_second)} generated tokens/s · ${number(run.peak_vram_allocated / 2 ** 30)} GiB peak allocated.`;
    const link = document.createElement("a");
    link.href = "gpu-baseline.json";
    link.textContent = "GPU run evidence";
    el("run-link").append(" · ", link);
  } catch {
    el("gpu-summary").textContent = "GPU baseline evidence is pending.";
  }
  try {
    const run = await read("gpu-prefix.json");
    const rows = run.prefix_probes;
    const median = key => {
      const ordered = rows.map(row => row[key]).sort((a, b) => a - b);
      const midpoint = Math.floor(ordered.length / 2);
      return ordered.length % 2 ? ordered[midpoint] : (ordered[midpoint - 1] + ordered[midpoint]) / 2;
    };
    el("prefix-summary").textContent = `Across ${rows.length} prompts capped at ${run.flags.max_new_tokens} output tokens, median first-token latency was ${number(median("cold_ttft_ms"))} ms cold, ${number(median("warm_ttft_ms"))} ms with ${rows[0].shared_tokens} reused prefix tokens, and ${number(median("changed_ttft_ms"))} ms after changing the preamble. Cold and reused token sequences matched on ${rows.filter(row => row.same_output_tokens).length}/${rows.length} prompts.`;
    const link = document.createElement("a");
    link.href = "gpu-prefix.json";
    link.textContent = "Prefix probe evidence";
    el("run-link").append(" · ", link);
  } catch {
    el("prefix-summary").textContent = "GPU prefix evidence is pending.";
  }
}
load().catch(error => { el("status").textContent = error.message; });
