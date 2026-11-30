"use strict";

const byId = (id) => document.getElementById(id);
const all = (selector) => [...document.querySelectorAll(selector)];
const state = { data: null, symbol: null, playbook: "dip", window: 60, page: "signals", action: null };
const titles = { signals: "Decision board", journal: "Paper journal", risk: "Portfolio risk" };
const playbooks = { dip: "Quality dip", trend: "Structural trend", observe: "Observation" };
const money = new Intl.NumberFormat("en-US", { style: "currency", currency: "USD" });
const dateLabel = (day) => day ? new Intl.DateTimeFormat("en-US", {
  month: "short", day: "numeric", year: "numeric", timeZone: "UTC"
}).format(new Date(day.slice(0, 10) + "T00:00:00Z")) : "Unavailable";
const value = (num, formatter) => Number.isFinite(num) ? formatter(num) : "—";
const pct = (num) => value(num, (n) => (n > 0 ? "+" : "") + (n * 100).toFixed(1) + "%");
const num = (input) => input === "" ? null : Number(input);

function el(tag, cls, content) {
  const item = document.createElement(tag);
  if (cls) item.className = cls;
  if (content !== undefined && content !== null) item.textContent = content;
  return item;
}

function metric(label, content, css) {
  const wrapper = el("div");
  wrapper.append(el("dt", "", label), el("dd", css, content));
  return wrapper;
}

function button(label, cls, onClick) {
  const item = el("button", cls, label);
  item.type = "button";
  item.addEventListener("click", onClick);
  return item;
}

function status(message, error = false) {
  byId("global-status").textContent = message;
  byId("global-status").classList.toggle("error", error);
}

async function request(url, payload) {
  const opts = payload ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) } : {};
  const response = await fetch(url, opts);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Request failed.");
  return data;
}

async function reload(message) {
  byId("reload").disabled = true;
  status("Reading local prices, features and journal…");
  try {
    state.data = await request("/api/dashboard");
    if (!state.data.cards.some((card) => card.symbol === state.symbol)) state.symbol = state.data.cards[0]?.symbol;
    byId("session-label").textContent = "Session " + dateLabel(state.data.expected_session);
    render();
    status(message || "");
  } catch (error) {
    status(error.message, true);
  } finally {
    byId("reload").disabled = false;
  }
}

let ingestTimer;
let ingestRequest = 0;

function showIngest(job, note = "") {
  const line = byId("ingest-status");
  line.hidden = !job.message;
  const finished = job.finished_at ? new Date(job.finished_at).toLocaleString() : "";
  line.textContent = [job.message, finished, note].filter(Boolean).join(" · ");
  line.classList.toggle("error", job.status === "failed");
  byId("ingest").disabled = job.status === "running";
}

async function watchIngest(job, refreshBoard = false) {
  clearTimeout(ingestTimer);
  const version = ++ingestRequest;
  try {
    const current = job ?? await request("/api/ingest");
    if (version !== ingestRequest) return;
    showIngest(current);
    if (current.status === "running") {
      ingestTimer = setTimeout(() => watchIngest(null, true), 2000);
    } else if (refreshBoard) {
      if (byId("action-dialog").open || document.activeElement?.matches("#risk input, #risk select")) {
        showIngest(current, "Use Reload data when you finish editing.");
      } else {
        await reload();
      }
    }
  } catch (error) {
    if (version === ingestRequest) showIngest({ status: "failed", message: error.message });
  }
}

byId("ingest").addEventListener("click", async () => {
  clearTimeout(ingestTimer);
  ++ingestRequest;
  showIngest({ status: "running", message: "Starting data ingest…" });
  try {
    await watchIngest(await request("/api/ingest", {}), true);
  } catch (error) {
    showIngest({ status: "failed", message: error.message });
  }
});

function currentCard() {
  return state.data?.cards.find((card) => card.symbol === state.symbol);
}

function showPage(page) {
  state.page = page;
  byId("page-title").textContent = titles[page];
  for (const item of all("[data-page]")) {
    item.classList.toggle("active", item.dataset.page === page);
    if (item.dataset.page === page) item.setAttribute("aria-current", "page");
    else item.removeAttribute("aria-current");
    byId(item.dataset.page).hidden = item.dataset.page !== page;
  }
  render();
}

function render() {
  if (!state.data) return;
  if (state.page === "signals") renderWatchlist();
  if (state.page === "journal") renderJournal();
  if (state.page === "risk") renderRisk();
}

function remainingChecks(card) {
  return card.instrument === "equity"
    ? Math.min(...Object.values(card.playbooks).map((setup) => setup.reasons.length))
    : Infinity;
}

function renderWatchlist() {
  if (!state.data) return;
  const term = byId("ticker-search").value.trim().toLowerCase();
  const heldOnly = byId("held-only").checked;
  const cards = state.data.cards.filter((item) => (!heldOnly || item.held_in_config)
    && [item.symbol, item.name].some((text) => text.toLowerCase().includes(term)));
  if (byId("ticker-sort").value === "checks") cards.sort((a, b) => remainingChecks(a) - remainingChecks(b));
  byId("watchlist-count").textContent = cards.length + " of " + state.data.cards.length + " tickers";
  byId("signal-detail").hidden = !cards.length;
  const grid = byId("tickers");
  if (!cards.length) {
    grid.replaceChildren(el("p", "empty-tickers", "No tickers match. Clear the search or change the holdings filter."));
    return;
  }
  if (!cards.some((card) => card.symbol === state.symbol)) state.symbol = cards[0].symbol;
  const tickers = cards.map((item) => {
    const tile = button("", "ticker", () => {
      const previous = grid.querySelector(".selected");
      previous?.classList.remove("selected");
      previous?.setAttribute("aria-pressed", "false");
      tile.classList.add("selected");
      tile.setAttribute("aria-pressed", "true");
      state.symbol = item.symbol;
      renderSignals();
    });
    const selected = item.symbol === state.symbol;
    tile.classList.toggle("selected", selected);
    tile.setAttribute("aria-pressed", String(selected));
    const top = el("span", "ticker-top");
    top.append(el("strong", "", item.symbol), el("span", "ticker-price", value(item.close, (n) => money.format(n))));
    const footer = el("span", "ticker-footer");
    const remaining = remainingChecks(item);
    let label;
    if (item.instrument === "etf") label = "ETF · Observe";
    else if (item.instrument === "unknown") label = "Check symbol";
    else if (remaining === 0) label = "Paper ready";
    else if (remaining === 1 && item.earnings_action) label = "Needs earnings check";
    else label = remaining + (remaining === 1 ? " check left" : " checks left");
    footer.append(el("span", remaining === 0 ? "positive" : "", label));
    if (item.held_in_config) footer.append(el("span", "held-badge", "Held"));
    tile.append(top, el("span", "ticker-name", item.name), footer);
    return tile;
  });
  grid.replaceChildren(...tickers);
  renderSignals();
}

function renderSignals() {
  const card = currentCard();
  if (!card) return;
  if (!card.playbooks[state.playbook]) state.playbook = Object.keys(card.playbooks)[0];
  const setup = card.playbooks[state.playbook];
  const equity = card.instrument === "equity";
  byId("security-name").textContent = [
    card.symbol, card.instrument === "etf" ? "ETF" : card.sector, card.held_in_config ? "Held" : null
  ].filter(Boolean).join(" · ");
  byId("chart-title").textContent = card.name;
  const latest = card.history.at(-1);
  byId("quote").replaceChildren(
    el("span", "", value(latest?.value, (n) => money.format(n))),
    el("small", "", latest ? "Adjusted close · " + dateLabel(latest.date) : "Awaiting price history")
  );
  byId("metrics").replaceChildren(
    metric("1-month return", pct(card.return_1m), card.return_1m < 0 ? "negative" : ""),
    metric("vs. 200-session average", pct(card.above_sma), card.above_sma < 0 ? "negative" : "")
  );
  if (equity) byId("metrics").append(metric("Stock rank",
    card.eligible && card.rank ? card.rank + " / " + card.rank_count : "Unranked"));
  const verdict = byId("decision-status");
  verdict.textContent = setup.status;
  verdict.className = "pill " + (setup.status === "WAIT" ? "wait" : "ready");
  all("[data-playbook]").forEach((item) => {
    const active = item.dataset.playbook === state.playbook;
    item.hidden = !card.playbooks[item.dataset.playbook];
    item.classList.toggle("selected", active);
    item.setAttribute("aria-pressed", String(active));
  });
  const conditions = byId("conditions");
  const scanner = byId("scanner-verdict");
  scanner.hidden = !equity;
  scanner.replaceChildren(el("strong", "", "Tactical scanner"), el("span", "", card.verdict || "Unavailable"));
  conditions.replaceChildren(el("h3", "", equity ? "Entry condition" : "Research plan"), el("p", "", setup.entry_rule));
  if (setup.reasons.length) {
    if (equity) conditions.append(el("h3", "", "Checks remaining"));
    const reasons = el("ul");
    for (const reason of setup.reasons) reasons.append(el("li", "", reason));
    conditions.append(reasons);
  }
  if (equity && setup.passed?.length) {
    const details = el("details", "passed-checks");
    const summary = el("summary", "", "Checks passed");
    const list = el("ul");
    for (const check of setup.passed) list.append(el("li", "", check));
    details.append(summary, list);
    conditions.append(details);
  }
  const floor = state.playbook === "dip" ? card.recent_low : card.sma200;
  if (setup.invalidation) conditions.append(
    el("h3", "", "What invalidates the setup"),
    el("p", "", setup.invalidation + (Number.isFinite(floor) ? " Level " + money.format(floor) + "." : ""))
  );
  conditions.append(
    el("h3", "", equity ? "Holding period" : "Tracking window"),
    el("p", "", setup.horizon + " sessions · "
      + (setup.status === "WAIT" ? "Baseline starts " : "Paper entry ") + dateLabel(state.data.entry_session))
  );
  const verify = byId("verify-earnings");
  verify.hidden = !card.earnings_action;
  verify.textContent = card.earnings_action === "review" ? "Review earnings date" : "Verify earnings date";
  const log = byId("open-log");
  log.textContent = setup.status === "WAIT" ? "Log observation" : "Log paper idea";
  log.classList.toggle("primary", verify.hidden);
  log.classList.toggle("secondary", !verify.hidden);
  byId("open-earnings").hidden = !equity;
  const sources = byId("sources");
  sources.replaceChildren(
    metric("Latest local close", dateLabel(card.close_session)),
    metric("Feature session", dateLabel(card.data_session)),
    metric("Tactical data session", dateLabel(card.tactical_session))
  );
  if (!equity) {
    drawChart();
    return;
  }
  const source = card.earnings_receipt;
  const earnings = metric("Issuer earnings date", source
    ? dateLabel(source.upcoming) + (card.earnings_receipt_expired ? " · Expired" : "") : "Verification needed");
  if (source?.source?.startsWith("https://")) {
    const anchor = el("a", "", " · Source");
    anchor.href = source.source;
    anchor.target = "_blank";
    anchor.rel = "noopener noreferrer";
    earnings.querySelector("dd").append(anchor);
  }
  sources.append(
    metric("SEC filing used", dateLabel(card.fundamentals_date)), metric("Earnings vendor date", dateLabel(card.vendor_earnings)),
    earnings, metric("5-session sector excess", pct(card.sector_relative_5d))
  );
  drawChart();
}

function drawChart() {
  const card = currentCard();
  const chart = byId("chart");
  if (!card || chart.offsetWidth === 0) return;
  const rows = card.history.slice(-state.window);
  const width = chart.clientWidth;
  const height = chart.clientHeight;
  const scale = window.devicePixelRatio || 1;
  chart.width = Math.round(width * scale);
  chart.height = Math.round(height * scale);
  const ctx = chart.getContext("2d");
  ctx.scale(scale, scale);
  ctx.font = "11px system-ui";
  ctx.fillStyle = "#536477";
  byId("chart-range").textContent = rows.length ? dateLabel(rows[0].date) + " – " + dateLabel(rows.at(-1).date) : "";
  if (rows.length < 2) {
    ctx.fillText("Insufficient adjusted closing prices", 6, 26);
    chart.setAttribute("aria-label", "Insufficient adjusted closing prices");
    return;
  }
  const values = rows.map((row) => row.value);
  chart.setAttribute("aria-label", card.symbol + " adjusted closes, " + money.format(values[0]) + " to " + money.format(values.at(-1)));
  const min = Math.min(...values);
  const max = Math.max(...values);
  const spread = Math.max(max - min, max * 0.015);
  const floor = min - spread * 0.08;
  const range = Math.max(max - floor + spread * 0.08, 0.01);
  const left = 4, right = Math.max(left + 4, width - 65), top = 9, bottom = height - 9;
  const x = (i) => left + (right - left) * i / (values.length - 1);
  const y = (n) => bottom - (n - floor) / range * (bottom - top);
  for (let tick = 0; tick < 5; tick++) {
    const n = floor + range * tick / 4;
    ctx.strokeStyle = "#e2e9f1";
    ctx.beginPath();
    ctx.moveTo(left, y(n)); ctx.lineTo(right, y(n)); ctx.stroke();
    ctx.fillText(money.format(n), right + 7, y(n) + 4);
  }
  const gradient = ctx.createLinearGradient(0, top, 0, bottom);
  gradient.addColorStop(0, "#2770d735");
  gradient.addColorStop(1, "#2770d704");
  ctx.beginPath();
  values.forEach((n, i) => i ? ctx.lineTo(x(i), y(n)) : ctx.moveTo(left, y(n)));
  ctx.lineTo(right, bottom); ctx.lineTo(left, bottom); ctx.closePath();
  ctx.fillStyle = gradient; ctx.fill();
  ctx.beginPath();
  values.forEach((n, i) => i ? ctx.lineTo(x(i), y(n)) : ctx.moveTo(left, y(n)));
  ctx.strokeStyle = "#2164c9"; ctx.lineWidth = 2.2; ctx.stroke();
}

function renderJournal() {
  if (!state.data) return;
  const content = byId("journal-content");
  const select = byId("journal-symbol");
  const selected = select.value;
  const symbols = [...new Set(state.data.journal.map((idea) => idea.symbol))].sort();
  select.replaceChildren(new Option("All tickers", ""), ...symbols.map((symbol) => new Option(symbol, symbol)));
  select.value = symbols.includes(selected) ? selected : "";
  select.disabled = !symbols.length;
  if (!state.data.journal.length) {
    content.replaceChildren(el("div", "empty", "The journal is empty. Log an idea from the decision board to start tracking."));
    return;
  }
  const days = byId("horizon").value;
  const table = el("table");
  const heading = el("thead");
  const header = el("tr");
  for (const name of ["Idea", "Decision & entry", "Paper entry", "Paper net", "Ticker baseline", "vs. SPY", "vs. sector", "Outcome"]) {
    const th = el("th", "", name);
    th.scope = "col";
    header.append(th);
  }
  heading.append(header);
  const body = el("tbody");
  for (const idea of state.data.journal) {
    if (select.value && idea.symbol !== select.value) continue;
    const outcome = idea.outcomes[days];
    const tr = el("tr");
    const description = el("td");
    description.append(el("strong", "", idea.symbol + " · " + (playbooks[idea.playbook] || idea.playbook)),
      el("small", "", idea.thesis));
    const ready = idea.status === "READY TO PAPER";
    description.append(el("span", "pill journal-status " + (ready ? "ready" : "wait"), ready ? "READY" : "WAIT"));
    const setup = idea.snapshot?.setup;
    if (setup) {
      const details = el("details", "journal-decision");
      details.append(el("summary", "", "Saved checks"));
      const checks = el("ul");
      for (const reason of setup.reasons || []) checks.append(el("li", "", reason));
      if (checks.childElementCount) details.append(checks);
      if (setup.invalidation) {
        const floor = idea.playbook === "dip" ? idea.snapshot.card?.recent_low : idea.snapshot.card?.sma200;
        details.append(el("p", "", setup.invalidation
          + (Number.isFinite(floor) ? " Level " + money.format(floor) + "." : "")));
      }
      description.append(details);
    }
    const dates = el("td", "", dateLabel(idea.decision_session));
    dates.append(el("small", "", "Entry " + dateLabel(idea.entry_session)));
    const execution = el("td", "", idea.paper_status);
    if (idea.fill) {
      execution.append(el("small", "", money.format(idea.fill.amount)));
      if (idea.fill.ask !== null && idea.fill.bid !== null) {
        execution.append(el("small", "", "Spread " + money.format(idea.fill.ask - idea.fill.bid)));
      }
    }
    if (idea.can_fill) execution.append(button("Record paper fill", "button secondary", () => openDialog("fill", idea)));
    tr.append(description, dates, execution, el("td", "", pct(outcome.paper)), el("td", "", pct(outcome.baseline)),
      el("td", "", pct(outcome.excess_spy)), el("td", "", pct(outcome.excess_sector)), el("td", "", outcome.status));
    body.append(tr);
  }
  table.append(heading, body);
  content.replaceChildren(table);
}

function loadWeights() {
  try { return JSON.parse(localStorage.getItem("pq-dashboard-weights") || "{}"); }
  catch { return {}; }
}
const weights = loadWeights();
let riskHoldings = [];
let riskSector = null;

function renderRisk() {
  const holdings = byId("holdings");
  const configured = state.data.holdings;
  const configuredSymbols = new Set(configured.map((card) => card.symbol));
  const additional = state.data.cards.filter((card) => !configuredSymbols.has(card.symbol) && weights[card.symbol]);
  riskHoldings = [...configured, ...additional];
  holdings.replaceChildren(...riskHoldings.map((card) => {
    const label = el("label", "holding-row");
    label.dataset.symbol = card.symbol;
    const description = el("span");
    const sectorPeer = el("span", "sector-peer", "Counts here");
    sectorPeer.hidden = true;
    description.append(el("strong", "", card.symbol), el("small", "", card.sector || "Sector unavailable"), sectorPeer);
    const input = el("input");
    Object.assign(input, {
      type: "number", min: "0", max: "100", step: "0.1", placeholder: "Weight %", value: weights[card.symbol] ?? ""
    });
    input.setAttribute("aria-label", card.symbol + " portfolio weight (%)");
    input.addEventListener("input", () => {
      weights[card.symbol] = input.value;
      try { localStorage.setItem("pq-dashboard-weights", JSON.stringify(weights)); } catch { /* session only */ }
      calculateRisk();
    });
    label.append(description, input);
    return label;
  }));
  if (!riskHoldings.length) holdings.append(el("p", "status-line", "No current holdings are configured."));
  const select = byId("risk-symbol");
  const previous = select.value || state.symbol;
  const cards = [...state.data.cards].sort((a, b) => a.symbol.localeCompare(b.symbol));
  select.replaceChildren(...cards.map((card) => new Option(
    card.symbol + (card.held_in_config ? " · Held" : ""), card.symbol
  )));
  if (cards.some((card) => card.symbol === previous)) select.value = previous;
  riskSector = cards.find((card) => card.symbol === select.value)?.sector;
  calculateRisk();
}

function calculateRisk() {
  const card = state.data?.cards.find((item) => item.symbol === byId("risk-symbol").value);
  if (!card) return;
  const result = byId("risk-results");
  const peers = riskHoldings.filter((item) => card.benchmark && item.sector === card.sector
    && item.benchmark === card.benchmark);
  const peerSymbols = new Set(peers.map((peer) => peer.symbol));
  for (const row of all(".holding-row")) {
    const peer = peerSymbols.has(row.dataset.symbol);
    row.classList.toggle("active-sector", peer);
    row.querySelector(".sector-peer").hidden = !peer;
  }
  const holdingsTotal = riskHoldings.reduce((total, holding) => total + (num(weights[holding.symbol] ?? "") ?? 0), 0);
  const total = byId("holdings-total");
  total.textContent = "Total entered holdings · " + holdingsTotal.toFixed(1) + "%"
    + (holdingsTotal > 100 ? " · Exceeds 100%" : "");
  total.classList.toggle("error", holdingsTotal > 100);
  byId("risk-inputs").hidden = !card.benchmark;
  if (!card.sector || !card.benchmark) {
    const message = card.instrument === "etf" ? "Enter any fund exposure in the relevant sector’s other exposure field."
      : "Sector classification is unavailable for " + card.symbol + ".";
    result.replaceChildren(el("p", "status-line", message));
    return;
  }
  const ownWeights = peers.map((peer) => num(weights[peer.symbol] ?? ""));
  const additions = ["risk-add", "risk-other", "risk-limit", "risk-gap"].map((id) => num(byId(id).value));
  const amounts = ownWeights.concat(additions);
  const context = el("p", "status-line", card.sector + (peers.length
    ? " · Configured or entered weights for " + peers.map((item) => item.symbol).join(", ")
    : " · No holdings assigned to this sector"));
  if (holdingsTotal > 100) {
    result.replaceChildren(context, el("p", "status-line error", "Check current holdings. Entered weights exceed 100%."));
    return;
  }
  if (ownWeights.some((weight) => weight === null)) {
    result.replaceChildren(context, el("p", "status-line", "Enter the listed holding weights. Use 0 if you have exited a position."));
    return;
  }
  if (amounts.some((n) => !Number.isFinite(n) || n < 0 || n > 100)) {
    result.replaceChildren(context, el("p", "status-line", "Enter the proposed addition and all other sector exposure. Use 0 where applicable."));
    return;
  }
  const [add, other, limit, gap] = additions;
  const current = ownWeights.reduce((sum, n) => sum + n, other);
  const proposed = current + add;
  const values = el("dl", "metrics");
  values.append(metric("Current sector weight", current.toFixed(1) + "%"),
    metric("Proposed sector weight", proposed.toFixed(1) + "%", proposed > limit ? "negative" : ""),
    metric("Portfolio loss in gap", "−" + (proposed * gap / 100).toFixed(2) + "%"));
  result.replaceChildren(context, values, el("p", "status-line", proposed > 100 ? "Check inputs. Sector weight exceeds 100%."
    : proposed > limit ? "Proposal exceeds your sector limit." : "Proposal is within your sector limit."));
}

function inputField(title, attrs, tag = "input") {
  const wrapper = el("label", "", title);
  const input = el(tag);
  Object.assign(input, attrs);
  wrapper.append(input);
  return wrapper;
}

function openDialog(mode, idea) {
  const card = mode === "fill" ? null : currentCard();
  if (mode !== "fill" && !card) return;
  const setup = card?.playbooks[state.playbook];
  const shown = setup && { decision: state.data.expected_session, entry: state.data.entry_session, status: setup.status };
  state.action = { mode, idea, symbol: card?.symbol, playbook: state.playbook, shown };
  const fields = byId("dialog-fields");
  byId("dialog-error").textContent = "";
  if (mode === "log") {
    byId("dialog-title").textContent = "Log " + card.symbol + " idea";
    byId("dialog-detail").textContent = setup.status === "WAIT"
      ? "Save the decision as an observation. The journal will track the ticker baseline after the planned entry date."
      : "The research plan uses the next scheduled close. You can record a paper fill during that regular session.";
    fields.replaceChildren(inputField("Thesis or note (optional)", { name: "thesis", maxLength: 1000, rows: 3 }, "textarea"));
  } else if (mode === "earnings") {
    byId("dialog-title").textContent = "Record " + card.symbol + " earnings source";
    byId("dialog-detail").textContent = "Copy the upcoming date and announcement link from the issuer. The journal records your confirmation.";
    fields.replaceChildren(
      inputField("Upcoming earnings date", { type: "date", name: "date", required: true, value: card.earnings_receipt?.upcoming || "" }),
      inputField("Issuer announcement URL", { type: "url", name: "source", required: true, placeholder: "https://",
        value: card.earnings_receipt?.source || "" })
    );
  } else {
    byId("dialog-title").textContent = "Record " + idea.symbol + " paper fill";
    byId("dialog-detail").textContent = "Enter the observed paper fill. Bid and ask are optional and record the quoted spread.";
    fields.replaceChildren(...[["Fill price", "amount", true], ["Bid", "bid", false], ["Ask", "ask", false]].map(([label, name, required]) =>
      inputField(label, { type: "number", name, required, min: "0.0001", step: "any" })));
  }
  byId("action-dialog").showModal();
}

byId("action-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const { mode, symbol, playbook, idea, shown } = state.action;
  const form = Object.fromEntries(new FormData(event.currentTarget));
  const save = byId("save-action");
  save.disabled = true;
  byId("dialog-error").textContent = "";
  try {
    let message = "Saved.";
    if (mode === "log") {
      const entry = await request("/api/ideas", { symbol, playbook, thesis: form.thesis, shown });
      message = entry.created ? "Journal snapshot saved." : "This session is already logged. The original note was kept.";
    }
    else if (mode === "earnings") await request("/api/earnings", { symbol, ...form });
    else await request("/api/fills", { id: idea.id, amount: num(form.amount), bid: num(form.bid), ask: num(form.ask) });
    byId("action-dialog").close();
    if (mode === "log") {
      byId("journal-symbol").value = "";
      showPage("journal");
    }
    await reload(message);
  } catch (error) {
    byId("dialog-error").textContent = error.message;
  } finally {
    save.disabled = false;
  }
});

all("[data-page]").forEach((item) => item.addEventListener("click", () => showPage(item.dataset.page)));
all("[data-window]").forEach((item) => item.addEventListener("click", () => {
  state.window = Number(item.dataset.window);
  all("[data-window]").forEach((entry) => {
    entry.classList.toggle("selected", entry === item);
    entry.setAttribute("aria-pressed", String(entry === item));
  });
  drawChart();
}));
all("[data-playbook]").forEach((item) => item.addEventListener("click", () => {
  state.playbook = item.dataset.playbook;
  renderSignals();
}));
all(".risk-form input").forEach((item) => item.addEventListener("input", calculateRisk));
byId("risk-symbol").addEventListener("change", () => {
  const card = state.data?.cards.find((item) => item.symbol === byId("risk-symbol").value);
  byId("risk-add").value = "";
  if (card?.sector !== riskSector) byId("risk-other").value = "";
  riskSector = card?.sector;
  calculateRisk();
});
all("dialog .close, dialog .cancel").forEach((item) => item.addEventListener("click", () => byId("action-dialog").close()));
byId("horizon").addEventListener("change", renderJournal);
byId("journal-symbol").addEventListener("change", renderJournal);
byId("ticker-search").addEventListener("input", renderWatchlist);
byId("held-only").addEventListener("change", renderWatchlist);
byId("ticker-sort").addEventListener("change", () => {
  state.symbol = null;
  byId("tickers").scrollTop = 0;
  renderWatchlist();
});
byId("open-log").addEventListener("click", () => openDialog("log"));
byId("open-earnings").addEventListener("click", () => openDialog("earnings"));
byId("verify-earnings").addEventListener("click", () => openDialog("earnings"));
byId("reload").addEventListener("click", () => reload("Local data reloaded."));
new ResizeObserver(drawChart).observe(byId("chart").parentElement);
reload();
watchIngest();
