/* AlphaLens Modified standalone frontend — zero external CDN or platform coupling. */
(function () {
  const $ = (sel) => document.querySelector(sel);

  function resolveConfig() {
    const cfg = (typeof window !== "undefined" && window.ALPHALENS_CONFIG) ? window.ALPHALENS_CONFIG : {};
    const qs = new URLSearchParams(location.search || "");
    const apiBase = (qs.get("apiBase") ?? cfg.apiBase ?? "").replace(/\/+$/, "");
    const authToken = (qs.get("token") ?? cfg.authToken ?? "").trim();
    const mockParam = qs.get("mock");
    const mock = mockParam !== null ? ["1", "true", "yes", "on"].includes(mockParam.toLowerCase()) : !!cfg.mock;
    return { apiBase, authToken, mock };
  }

  const CFG = resolveConfig();

  async function req(path, opts = {}) {
    if (CFG.mock) {
      const fx = await (await fetch("./mock_tearsheet.json")).json();
      if (path.endsWith("/meta")) return fx.meta;
      if (path.endsWith("/presets")) return fx.presets;
      return fx.evaluate;
    }
    const headers = { "Content-Type": "application/json" };
    if (CFG.authToken) headers["Authorization"] = `Bearer ${CFG.authToken}`;
    const res = await fetch(`${CFG.apiBase}${path}`, {
      method: opts.method || "GET",
      headers,
      body: opts.body !== undefined ? JSON.stringify(opts.body) : undefined,
    });
    const data = await res.json();
    if (!res.ok || data.ok === false) throw new Error(data.error || res.statusText);
    return data;
  }

  function fmt(n, d = 3) {
    return (n === null || n === undefined || Number.isNaN(Number(n))) ? "—" : Number(n).toFixed(d);
  }

  function renderBars(container, labels, values) {
    if (!values.length) { container.innerHTML = ""; return; }
    const w = 520, h = 210, pad = 28;
    const maxAbs = Math.max(1e-6, ...values.map((v) => Math.abs(v)));
    const midY = h / 2;
    const barW = Math.max(4, (w - pad * 2) / values.length - 4);
    const rects = values.map((v, i) => {
      const bh = (Math.abs(v) / maxAbs) * (midY - pad);
      const x = pad + i * ((w - pad * 2) / values.length) + 2;
      const y = v >= 0 ? midY - bh : midY;
      const color = v >= 0 ? "#34d399" : "#f87171";
      const lbl = labels[i] ? `<text x="${x + barW / 2}" y="${h - 6}" text-anchor="middle" fill="#94a3b8" font-size="10">${labels[i]}</text>` : "";
      return `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${Math.max(1, bh).toFixed(1)}" fill="${color}" rx="2"></rect>${lbl}`;
    }).join("");
    container.innerHTML = `<svg viewBox="0 0 ${w} ${h}"><line x1="${pad}" y1="${midY}" x2="${w - pad}" y2="${midY}" stroke="#475569" stroke-dasharray="3,3"/>${rects}</svg>`;
  }

  function renderLine(container, points) {
    if (points.length < 2) { container.innerHTML = ""; return; }
    const w = 520, h = 210, pad = 24;
    const ys = points.map((p) => p.cum);
    const minY = Math.min(...ys), maxY = Math.max(...ys);
    const span = Math.max(1e-6, maxY - minY);
    const poly = points.map((p, i) => {
      const x = pad + (i / (points.length - 1)) * (w - pad * 2);
      const y = h - pad - ((p.cum - minY) / span) * (h - pad * 2);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(" ");
    container.innerHTML = `<svg viewBox="0 0 ${w} ${h}"><polyline fill="none" stroke="#38bdf8" stroke-width="2" points="${poly}" /></svg>`;
  }

  function renderTearSheet(ts) {
    const out = ts.outcome || {};
    const primary = ts.ic_summary["5D"] ? "5D" : Object.keys(ts.ic_summary)[0] || "1D";
    const ic5 = ts.ic_summary[primary] || {};

    $("#kpi-cards").innerHTML = [
      ["主周期 RankIC (" + primary + ")", fmt(ic5.mean, 4)],
      ["主周期 ICIR", fmt(ic5.icir, 3)],
      ["IC 胜率", ic5.win_rate !== undefined ? (ic5.win_rate * 100).toFixed(1) + "%" : "—"],
      ["多空 Sharpe", fmt(out.sharpe, 2)],
      ["年化收益", out.returns !== undefined ? (out.returns * 100).toFixed(1) + "%" : "—"],
      ["日均换手率", fmt(out.turnover, 3)],
    ].map(([l, v]) => `<div class="kpi"><div class="kpi-val">${v}</div><div class="kpi-lbl">${l}</div></div>`).join("");

    $("#ic-table-body").innerHTML = Object.entries(ts.ic_summary).map(([h, s]) =>
      `<tr><td>${h}</td><td>${fmt(s.mean, 4)}</td><td>${fmt(s.std, 4)}</td><td>${fmt(s.icir, 3)}</td><td>${(s.win_rate * 100).toFixed(1)}%</td><td>${s.count}</td></tr>`
    ).join("");

    $("#q-horizon").textContent = primary;
    $("#ic-horizon").textContent = primary;
    const qVals = ts.quantile_returns[primary] || [];
    renderBars($("#quantile-chart"), qVals.map((_, i) => `Q${i + 1}`), qVals);

    const icPts = (ts.ic_series[primary] || []).filter((p) => p.ic !== null);
    renderBars($("#ic-chart"), icPts.map(() => ""), icPts.map((p) => p.ic));
    renderLine($("#ls-chart"), ts.long_short_curve || []);
  }

  async function evaluate() {
    const errBox = $("#error-box");
    errBox.classList.add("hidden");
    $("#btn-run").disabled = true;
    try {
      const periods = $("#periods-input").value.split(",").map((s) => parseInt(s.trim(), 10)).filter((n) => n > 0);
      const res = await req("/api/v1/alphalens/evaluate", {
        method: "POST",
        body: {
          expression: $("#expr-input").value,
          periods: periods.length ? periods : [1, 5, 10, 20],
          quantiles: parseInt($("#quantiles-input").value, 10) || 5,
          delay: parseInt($("#delay-input").value, 10) || 1,
        },
      });
      renderTearSheet(res.tearsheet);
    } catch (e) {
      errBox.textContent = e.message;
      errBox.classList.remove("hidden");
    } finally {
      $("#btn-run").disabled = false;
    }
  }

  async function init() {
    $("#btn-run").addEventListener("click", evaluate);
    try {
      const [meta, presets] = await Promise.all([
        req("/api/v1/alphalens/meta"),
        req("/api/v1/alphalens/presets"),
      ]);
      $("#meta-subtitle").textContent = `数据源: ${meta.data_source} · ${meta.date_start} → ${meta.date_end} · 字段: ${(meta.fields || []).join(", ")}`;
      $("#pill-engine").textContent = `engine: ${meta.alphalens_modify_installed ? "alphalens_modify" : "stdlib_rankic"}`;
      $("#pill-shape").textContent = `panel: ${meta.n_dates}d × ${meta.n_assets} assets`;
      $("#preset-bar").innerHTML = (presets.presets || []).map((p) =>
        `<button class="preset-btn" data-expr="${p.expression.replace(/"/g, "&quot;")}">${p.name}</button>`
      ).join("");
      $("#preset-bar").querySelectorAll(".preset-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          $("#expr-input").value = btn.dataset.expr;
          evaluate();
        });
      });
      await evaluate();
    } catch (e) {
      $("#error-box").textContent = "初始化失败: " + e.message;
      $("#error-box").classList.remove("hidden");
    }
  }

  init();
})();
