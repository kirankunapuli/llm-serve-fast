(() => {
  const root = document.documentElement;
  const system = window.matchMedia("(prefers-color-scheme: dark)");
  const button = document.getElementById("theme");
  const icon = document.getElementById("theme-icon");
  const label = document.getElementById("theme-label");
  const currentTheme = () => root.dataset.theme || (system.matches ? "dark" : "light");
  function updateToggle() {
    const dark = currentTheme() === "dark";
    icon.textContent = dark ? "\u2600" : "\u263e";
    label.textContent = dark ? "Light mode" : "Dark mode";
  }
  button.addEventListener("click", () => {
    root.dataset.theme = currentTheme() === "dark" ? "light" : "dark";
    try { localStorage.setItem("serve-fast-theme", root.dataset.theme); } catch {}
    updateToggle();
  });
  system.addEventListener("change", updateToggle);
  updateToggle();
  button.hidden = false;

  const top = document.querySelector(".totop");
  if (top) {
    const onScroll = () => { top.dataset.show = window.scrollY > 700 ? "true" : "false"; };
    top.addEventListener("click", (event) => {
      event.preventDefault();
      document.getElementById("main").focus({ preventScroll: true });
      window.scrollTo({ top: 0, behavior: system.matches ? "instant" : "smooth" });
    });
    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();
  }
})();

const bytes = (value) => {
  const units = ["B", "KiB", "MiB", "GiB"];
  let index = 0;
  while (value >= 1024 && index < units.length - 1) { value /= 1024; index += 1; }
  const digits = value >= 100 ? 0 : value >= 10 ? 1 : 2;
  return value.toLocaleString("en-US", { maximumFractionDigits: digits, minimumFractionDigits: digits }) + " " + units[index];
};
const integer = (value) => Math.round(value).toLocaleString("en-US");

/* KV budget, mirroring kv_budget.py including the shared-layer and sliding-window cuts. */
function budget(config, context, dtypeBytes, blockSize, availableBytes) {
  let layers = config.layer_types || Array(config.num_hidden_layers).fill("full_attention");
  const shared = config.num_kv_shared_layers || 0;
  if (shared) layers = layers.slice(0, layers.length - shared);
  const headDim = config.head_dim || Math.floor(config.hidden_size / config.num_attention_heads);
  const defaultHeads = config.num_key_value_heads || config.num_attention_heads;
  const blocks = Math.ceil(context / blockSize);
  let perSequence = 0;
  for (const layer of layers) {
    const sliding = layer === "sliding_attention";
    const heads = sliding ? defaultHeads : config.num_global_key_value_heads || defaultHeads;
    const dim = sliding ? headDim : config.global_head_dim || headDim;
    const retained = sliding ? Math.min(context, config.sliding_window || context) : context;
    const padded = Math.ceil(retained / blockSize) * blockSize;
    perSequence += 2 * heads * dim * dtypeBytes * padded;
  }
  const naive = 2 * (config.layer_types || []).length * config.num_attention_heads * headDim
    * dtypeBytes * context;
  return { blocks, perSequence, naive, concurrent: Math.floor(availableBytes / perSequence) };
}

/* LRU or insertion-order cache with optional pinned keys, mirroring LRUCache in simulate.py. */
function cacheTrace({ capacity, pin, fifo, mutate, bulkPrefixes = 100000 }) {
  const pinned = pin && !mutate ? new Set(["preamble"]) : new Set();
  const probeKey = mutate ? "preamble:mutated" : "preamble";
  let entries = [probeKey];
  let hits = 0;
  let evictions = 0;
  const touch = (key) => {
    const at = entries.indexOf(key);
    if (at === -1) return false;
    if (!fifo) { entries.splice(at, 1); entries.push(key); }
    hits += 1;
    return true;
  };
  const put = (key) => {
    const at = entries.indexOf(key);
    if (at !== -1) { entries.splice(at, 1); entries.push(key); }
    else { entries.push(key); }
    while (entries.length > capacity) {
      const victim = entries.find((candidate) => !pinned.has(candidate));
      if (victim === undefined) return;
      entries = entries.filter((candidate) => candidate !== victim);
      evictions += 1;
    }
  };
  for (let index = 0; index < bulkPrefixes; index += 1) {
    if (index % 256 === 255) { touch(probeKey); put(probeKey); }
    put(index);
  }
  return { hits, probes: Math.floor(bulkPrefixes / 256), evictions };
}

const byId = (id) => document.getElementById(id);
const pad = (value, digits = 1) => Number(value).toFixed(digits);

async function data() {
  const names = ["model-config.json", "simulation.json", "engine-runs.json",
    "engine-comparisons.json", "gpu-baseline.json"];
  const loaded = await Promise.all(names.map(async (name) => {
    const response = await fetch(name);
    if (!response.ok) throw new Error(name + " did not load.");
    return response.json();
  }));
  return Object.fromEntries(names.map((name, index) => [name, loaded[index]]));
}

function wireBudget(config) {
  const read = () => {
    const card = Math.max(1, Number(byId("kb-card").value) || 24);
    const reserve = Math.min(card - 0.1, Math.max(0, Number(byId("kb-reserve").value) || 0));
    const context = Number(byId("kb-context").value);
    const dtype = Number(byId("kb-dtype").value);
    const block = Number(byId("kb-block").value);
    const result = budget(config, context, dtype, block, Math.floor((card - reserve) * 2 ** 30));
    byId("kb-context-out").textContent = integer(context);
    byId("kb-per").textContent = bytes(result.perSequence);
    byId("kb-seqs").textContent = integer(result.concurrent);
    byId("kb-blocks").textContent = integer(result.blocks);
    byId("kb-naive").textContent = bytes(result.naive);
    byId("kb-verdict").textContent =
      `${pad(card - reserve)} GiB of cache buys ${integer(result.concurrent)} sequences at ` +
      `${integer(context)} tokens, ${(result.naive / result.perSequence).toFixed(1)}x fewer than ` +
      `a full-attention budget of the same width.`;
  };
  for (const id of ["kb-card", "kb-reserve", "kb-context", "kb-dtype", "kb-block"]) {
    byId(id).addEventListener("input", read);
  }
  read();
}

function wireQueue(simulation) {
  const labels = { fifo: "FIFO", priority: "Strict priority", reserved: "Reserved slot",
    chunked: "Chunked prefill + priority" };
  const order = ["fifo", "priority", "reserved", "chunked"];
  const body = byId("policies");
  body.replaceChildren(...order.map((name) => {
    const policy = simulation.policies[name];
    const row = document.createElement("tr");
    const head = document.createElement("th");
    head.scope = "row";
    head.textContent = labels[name];
    row.append(head);
    for (const value of [policy.goodput_per_min.toFixed(1), integer(policy.p95_ttft_ms),
      policy.bulk_tokens_per_second.toFixed(1)]) {
      const cell = document.createElement("td");
      cell.textContent = value;
      row.append(cell);
    }
    return row;
  }));
  const bars = byId("timeline");
  const caption = byId("timeline-caption");
  function render() {
    const name = byId("policy").value;
    const policy = simulation.policies[name];
    const arrivals = policy.interactive;
    const ceiling = Math.max(...arrivals.map((item) => item.ttft_ms), 1000);
    bars.replaceChildren(...arrivals.map((item) => {
      const bar = document.createElement("i");
      bar.className = item.in_slo ? "" : "late";
      bar.style.height = Math.max(2, (item.ttft_ms / ceiling) * 100) + "%";
      bar.title = `arrived ${integer(item.arrival_ms)} ms, first token ${integer(item.ttft_ms)} ms`;
      return bar;
    }));
    const inSlo = arrivals.filter((item) => item.in_slo).length;
    caption.textContent = `${labels[name]}: ${inSlo} of ${arrivals.length} interactive requests ` +
      `within the 1 s target, p95 ${integer(policy.p95_ttft_ms)} ms, ` +
      `${policy.bulk_tokens_per_second.toFixed(1)} bulk tokens/s.`;
  }
  byId("policy").addEventListener("change", render);
  render();
}

function wireCache(simulation) {
  const read = () => {
    const result = cacheTrace({
      capacity: Number(byId("cache-cap").value),
      pin: byId("cache-pin").checked,
      fifo: byId("cache-policy").value === "fifo",
      mutate: byId("cache-mutate").checked,
    });
    byId("cache-hits").textContent = `${integer(result.hits)} / ${integer(result.probes)}`;
    byId("cache-evictions").textContent = integer(result.evictions);
    const rate = result.probes ? result.hits / result.probes : 0;
    byId("cache-verdict").textContent = byId("cache-mutate").checked
      ? "One changed early token changes every downstream block hash, so the pinned block no longer matches and every probe misses."
      : rate > 0.99
        ? "Every probe hits, because the preamble block is pinned and the bulk prefixes cannot take its place."
        : `${integer(result.hits)} of ${integer(result.probes)} probes hit. Without a pin the bulk stream evicts the shared block between arrivals.`;
  };
  byId("cache-cap").addEventListener("input", () => {
    byId("cache-cap-out").textContent = integer(Number(byId("cache-cap").value));
    read();
  });
  for (const id of ["cache-pin", "cache-policy", "cache-mutate"]) {
    byId(id).addEventListener("change", read);
  }
  read();
}

function wireEngines(runs, comparisons) {
  const body = byId("engine-rows");
  body.replaceChildren(...runs.map((run) => {
    const row = document.createElement("tr");
    const cells = [
      run.label,
      `${run.strict_success}/${run.n}`,
      `${pad(run.ttft.p50_ms, 0)} ms`,
      `${integer(run.ttft.p95_ms)} ms`,
      `${pad(run.tpot.p50_ms, 0)} ms`,
      run.interactive_goodput_per_min.toFixed(1),
      run.bulk_completion_tokens_per_second.toFixed(1),
    ];
    cells.forEach((value, index) => {
      const cell = document.createElement(index === 0 ? "th" : "td");
      if (index === 0) cell.scope = "row";
      cell.textContent = value;
      if (index === 1 && run.strict_success < run.n) cell.className = "tone-hold";
      row.append(cell);
    });
    return row;
  }));
  byId("engine-comparisons").textContent = comparisons.map((item) =>
    `${item.reference} vs ${item.mixed}: ${item.same_text}/${item.n} identical texts, ` +
    `${item.score_flips} score flips.`).join(" ");
}

function wireCases(baseline) {
  const select = byId("case-select");
  const view = byId("case-view");
  const out = byId("case-output");
  const verdict = byId("case-verdict");
  const question = byId("case-question");
  baseline.items.forEach((item, index) => {
    select.add(new Option(`${item.domain} · seed ${item.seed}`, String(index)));
  });
  const render = () => {
    const item = baseline.items[Number(select.value)];
    question.textContent = item.question;
    out.textContent = view.value === "reasoning" ? (item.reasoning || "(no reasoning captured)")
      : view.value === "answer" ? (item.parsed_answer ?? "(nothing parsed)")
      : item.completion;
    verdict.textContent = `${item.strict_correct ? "Correct" : "Incorrect"} · stored value ` +
      `${item.gold} · parsed ${item.parsed_answer ?? "none"} · format ${item.format_ok ? "ok" : item.format_reason}` +
      ` · ${integer(item.output_tokens)} output tokens in ${pad(item.seconds, 1)} s.`;
    verdict.className = "lab-verdict " + (item.strict_correct ? "tone-commit" : "tone-reject");
  };
  select.addEventListener("change", render);
  view.addEventListener("change", render);
  render();
}

data().then((loaded) => {
  wireBudget(loaded["model-config.json"]);
  wireQueue(loaded["simulation.json"]);
  wireCache(loaded["simulation.json"]);
  wireEngines(loaded["engine-runs.json"], loaded["engine-comparisons.json"]);
  wireCases(loaded["gpu-baseline.json"]);
}).catch((error) => {
  document.querySelectorAll("[role=status]").forEach((node) => {
    if (!node.textContent.trim()) node.textContent = error.message;
  });
});
