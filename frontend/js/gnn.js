(() => {
'use strict';
const API = (window.API_BASE || '').replace(/\/$/, '');
const $ = id => document.getElementById(id);
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
const svg = (tag, attrs = {}) => { const e = document.createElementNS('http://www.w3.org/2000/svg', tag); Object.entries(attrs).forEach(([k, v]) => e.setAttribute(k, v)); return e; };
const fmt = (x, d = 2) => (x == null || isNaN(x)) ? '-' : Number(x).toLocaleString(undefined, {minimumFractionDigits: d, maximumFractionDigits: d});
const sgn = (x, d = 2) => (x >= 0 ? '+' : '') + fmt(x, d);
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const rgba = (hex, a) => { const h = hex.replace('#', ''); const n = parseInt(h.length === 3 ? h.split('').map(c => c + c).join('') : h, 16); return `rgba(${n >> 16},${(n >> 8) & 255},${n & 255},${a})`; };
const ax = (title, extra = {}) => ({title: {text: title || ''}, gridcolor: css('--line'), zerolinecolor: css('--line'), ...extra});
const layout = (extra = {}) => ({paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)', font: {color: css('--text'), size: 12}, margin: {l: 54, r: 20, t: 8, b: 40}, hovermode: 'x unified', xaxis: ax(), yaxis: ax(), legend: {orientation: 'h', y: 1.1}, ...extra});
const cfg = {responsive: true, displaylogo: false};
const A = () => window.Anim;
const S = {sector: '', years: '5', thr: 0.6, n: 5000, seed: 42, symbols: []};
let SECT = [], OV = null, GR = null, FC = null, CMP = null, MC_SEL = null, busyCount = 0;

async function api(url, opts) {
  const r = await fetch(API + url, opts); let j = {}; try { j = await r.json(); } catch (e) { /* not JSON */ }
  if (!r.ok) throw new Error(j.error || `Request failed (${r.status})`); return j;
}
function alertMsg(msg, type) {
  const d = el('div', 'alert ' + (type || '')); d.append(el('span', '', msg)); const b = el('button', '', '\u00D7'); b.type = 'button'; b.onclick = () => d.remove(); d.append(b);
  $('alerts').replaceChildren(d); if (type) setTimeout(() => d.remove(), 5000);
}
const load = (mode, text) => A().loading(mode, text), unload = () => A().done();
const flow = (k, state) => { const li = document.querySelector(`#flow li[data-k="${k}"]`); if (li) { li.classList.remove('run', 'done'); if (state) li.classList.add(state); } };
const flowReset = () => document.querySelectorAll('#flow li').forEach(l => l.classList.remove('run', 'done'));
const setSeg = (id, attr, val) => document.querySelectorAll(`#${id} button`).forEach(b => b.classList.toggle('on', b.dataset[attr] == val));
const q = () => `sector=${encodeURIComponent(S.sector)}&symbols=${S.symbols.join(',')}&years=${S.years}&threshold=${S.thr}`;
const body = () => ({sector: S.sector, symbols: S.symbols, years: S.years === 'all' ? 'all' : +S.years, threshold: S.thr, n_sims: S.n, seed: +$('seed').value || 0});

// ---------------- 1 market overview ----------------
function renderMarket() {
  const g = $('coGrid'); g.replaceChildren();
  OV.companies.forEach(c => {
    const card = el('div', 'co-card pop' + (c.status === 'ok' ? '' : ' bad')); const t = el('div', 't'); t.append(el('span', '', c.symbol), el('span', c.change_pct >= 0 ? 'up' : 'down', c.change_pct == null ? '' : sgn(c.change_pct) + '%'));
    card.append(t, el('div', 'n', c.name));
    if (c.status !== 'ok') { card.append(el('div', 'small down mt', c.message || 'No data')); card.append(el('div', 'tiny muted', `Fix: python manage.py sync ${c.symbol}`)); }
    else {
      const p = el('div', 'p'); card.append(p); A().countUp(p, c.close, {dec: 2});
      const m = el('div', 'm'); [['Open', fmt(c.open)], ['High', fmt(c.high)], ['Low', fmt(c.low)], ['Volume', fmt(c.volume, 0)], ['Volatility', fmt(c.volatility, 1) + '%'], ['History', `${fmt(c.years, 1)} y`]].forEach(([k, v]) => { m.append(el('span', '', k + ' ' + v)); });
      card.append(m);
    }
    g.append(card);
  });
  A().stagger([...g.children], 50);
}
function renderHist() {
  const tr = Object.entries(OV.series).map(([s, d]) => ({x: d.dates, y: d.rebased, mode: 'lines', name: s, line: {width: 1.6}}));
  Plotly.react('chHist', tr, layout({yaxis: ax('Rebased price (start = 100)')}), cfg); A().wipe($('chHist'));
  const t = $('covTbl'); t.replaceChildren(); const cols = ['Company', 'Status', 'Rows', 'First date', 'Last date', 'Years', 'Missing (O/H/L/Vol)', 'Rows removed by cleaning'];
  const h = t.insertRow(); cols.forEach(c => { const th = el('th', '', c); h.append(th); });
  OV.companies.forEach(c => { const r = t.insertRow(); const mv = c.missing_values || {};
    [c.symbol, c.status === 'ok' ? 'ok' : (c.message || 'no data'), c.rows, c.first, c.last, c.years == null ? '-' : fmt(c.years, 1), c.status === 'ok' ? `${mv.open || 0}/${mv.high || 0}/${mv.low || 0}/${mv.volume || 0}` : '-', c.rows_removed_by_cleaning ?? '-']
      .forEach(v => { r.insertCell().textContent = v == null ? '-' : v; }); });
}

// ---------------- 3 graph ----------------
function renderGraph() {
  const box = $('graphBox'); box.replaceChildren(); const W = 560, H = 380, cx = W / 2, cy = H / 2, R = 150;
  const nodes = GR.nodes, pos = {}; nodes.forEach((n, i) => { const a = -Math.PI / 2 + 2 * Math.PI * i / nodes.length; pos[n.id] = {x: cx + R * Math.cos(a), y: cy + R * Math.sin(a)}; });
  const s = svg('svg', {viewBox: `0 0 ${W} ${H}`}); const eg = svg('g'), ng = svg('g'), lg = svg('g'); s.append(eg, ng, lg);
  const E = [];
  GR.edges.forEach((e, i) => {
    const a = pos[e.source], b = pos[e.target], len = Math.hypot(a.x - b.x, a.y - b.y);
    const w = 1 + Math.max(0, (e.corr - GR.threshold)) / Math.max(1e-6, 1 - GR.threshold) * 5;
    const ln = svg('line', {x1: a.x, y1: a.y, x2: b.x, y2: b.y, 'stroke-width': w.toFixed(2), opacity: (0.35 + 0.6 * e.corr).toFixed(2)}); ln.setAttribute('class', 'gedge'); ln.style.setProperty('--len', len.toFixed(0));
    ln.style.animationDelay = (A().on ? 500 + i * 40 : 0) + 'ms';
    const lab = svg('text', {x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 - 3}); lab.setAttribute('class', 'glabel'); lab.textContent = fmt(e.corr, 2);
    eg.append(ln); lg.append(lab); E.push({e, ln, lab});
  });
  const N = {};
  nodes.forEach((n, i) => {
    const g = svg('g'); g.setAttribute('class', 'gnode'); g.style.animationDelay = (A().on ? i * 60 : 0) + 'ms';
    const r = 18 + Math.min(10, n.degree * 1.5); g.append(svg('circle', {cx: pos[n.id].x, cy: pos[n.id].y, r}));
    const t = svg('text', {x: pos[n.id].x, y: pos[n.id].y + 4}); t.textContent = n.id; g.append(t); ng.append(g); N[n.id] = g;
    const nb = E.filter(x => x.e.source === n.id || x.e.target === n.id);
    const over = ev => {
      const keep = new Set([n.id]); nb.forEach(x => { keep.add(x.e.source); keep.add(x.e.target); });
      Object.entries(N).forEach(([id, gg]) => { gg.classList.toggle('dim', !keep.has(id)); gg.classList.toggle('hl', keep.has(id)); });
      E.forEach(x => { const on = nb.includes(x); x.ln.classList.toggle('dim', !on); x.ln.classList.toggle('hl', on); x.lab.classList.toggle('on', on); });
      const best = nb.slice().sort((a, b) => b.e.corr - a.e.corr)[0], tip = $('gtip');
      tip.textContent = `${n.id} - ${n.name} | ${nb.length} connection(s)` + (best ? ` | strongest: ${best.e.source === n.id ? best.e.target : best.e.source} (${fmt(best.e.corr, 2)})` : ' | no edge above threshold');
      tip.style.opacity = 1; tip.style.left = (ev.clientX + 12) + 'px'; tip.style.top = (ev.clientY + 12) + 'px';
    };
    const out = () => { Object.values(N).forEach(gg => { gg.classList.remove('dim', 'hl'); }); E.forEach(x => { x.ln.classList.remove('dim', 'hl'); x.lab.classList.remove('on'); }); $('gtip').style.opacity = 0; };
    g.addEventListener('mousemove', over); g.addEventListener('mouseleave', out);
  });
  box.append(s);
  const info = $('graphInfo'); info.replaceChildren();
  [`${nodes.length} companies, ${GR.n_edges} edges at correlation above ${fmt(GR.threshold, 2)} (graph density ${fmt(GR.density * 100, 0)}%).`, `Built from ${GR.days_used} common trading days of the selected period; edge thickness shows correlation strength.`,
   'Hover a company to highlight its connected companies and the correlation on each connection.'].forEach(t => info.append(el('p', 'small', t)));
  (GR.warnings || []).forEach(w => info.append(el('p', 'small down', w)));
  Plotly.react('chCorr', [{type: 'heatmap', z: GR.corr, x: GR.labels, y: GR.labels, zmin: -0.2, zmax: 1, colorscale: [[0, '#1f2a44'], [0.5, '#2f6f8f'], [1, css('--fc')]], hovertemplate: '%{x} / %{y}: %{z:.2f}<extra></extra>'}],
    layout({hovermode: 'closest', margin: {l: 52, r: 10, t: 6, b: 44}, yaxis: ax('', {autorange: 'reversed'})}), cfg);
}

// ---------------- 4-6 forecast ----------------
function rangeBar(c) {
  const lo = c.interval.low * 0.995, hi = c.interval.high * 1.005, pos = v => ((v - lo) / (hi - lo) * 100);
  const b = el('div', 'rbox'), tr = el('div', 'rtrack'), fill = el('div', 'rfill'), mk = el('div', 'rmark'), cur = el('div', 'rcur'); b.append(tr, fill, cur, mk);
  const centre = pos(c.expected_price); mk.style.left = cur.style.left = centre + '%'; fill.style.left = centre + '%'; fill.style.width = '0%'; cur.style.left = pos(c.price) + '%';
  requestAnimationFrame(() => { fill.style.left = pos(c.interval.low) + '%'; fill.style.width = (pos(c.interval.high) - pos(c.interval.low)) + '%'; mk.style.left = centre + '%'; });
  b.title = `${fmt(c.interval.low)} - ${fmt(c.interval.high)}`; return b;
}
function renderForecast() {
  const cs = FC.companies, avg = a => a.reduce((x, y) => x + y, 0) / Math.max(1, a.length);
  const kp = (l, num, o, s, cls = '') => { const d = el('div', 'kpi pop ' + cls), v = el('div', 'v'); d.append(el('div', 'l', l), v, el('div', 's', s)); A().countUp(v, num, o); return d; };
  const best = cs.slice().sort((a, b) => b.expected_return_pct - a.expected_return_pct)[0];
  $('fcKpis').replaceChildren(kp('Average expected return', avg(cs.map(c => c.expected_return_pct)), {dec: 2, suffix: '%', sign: true}, 'GNN, next 21 trading days', 'k-blue'),
    kp('Highest expected return', best.expected_return_pct, {dec: 2, suffix: '%', sign: true}, best.symbol), kp('Average probability of loss', avg(cs.map(c => c.risk.prob_loss)), {dec: 1, suffix: '%'}, 'Monte Carlo with GNN drift', 'k-down'),
    kp('Average volatility', avg(cs.map(c => c.risk.volatility)), {dec: 1, suffix: '%'}, 'annualised, selected period', 'k-blue'));
  const t = $('fcTbl'); t.replaceChildren(); const h = t.insertRow();
  ['Company', 'Current price', 'Expected price', 'Expected return', 'Forecast range (5-95%)', 'Risk', 'Probability of loss'].forEach((c, i) => { const th = el('th', i > 0 && i !== 4 ? 'r' : '', c); h.append(th); });
  cs.forEach(c => {
    const r = t.insertRow(); r.className = 'pop'; r.insertCell().textContent = `${c.symbol}  ${c.name}`; const c1 = r.insertCell(); c1.className = 'r'; c1.textContent = fmt(c.price);
    const c2 = r.insertCell(); c2.className = 'r'; A().countUp(c2, c.expected_price, {dec: 2}); const c3 = r.insertCell(); c3.className = 'r ' + (c.expected_return_pct >= 0 ? 'up' : 'down'); A().countUp(c3, c.expected_return_pct, {dec: 2, suffix: '%', sign: true});
    const c4 = r.insertCell(); c4.append(rangeBar(c), el('div', 'tiny muted', `${fmt(c.interval.low)} - ${fmt(c.interval.high)}`));
    const c5 = r.insertCell(); c5.append(el('span', 'badge ' + c.risk_level, c.risk_level)); const c6 = r.insertCell(); c6.className = 'r'; A().countUp(c6, c.risk.prob_loss, {dec: 1, suffix: '%'});
  });
  const T = FC.training; $('trainInfo').textContent = `${T.architecture}. Trained on ${T.train_rows} days (to ${T.train_end}), validated on ${T.val_rows} days (${T.val_start} to ${T.val_end}); best epoch ${T.best_epoch} of ${T.epochs_run}; validation MSE ${fmt(T.val_mse, 3)} (scaled). Forecast origin ${T.origin_date}. Intervals come from out-of-sample validation errors.` + ((FC.warnings || []).length ? '  Warnings: ' + FC.warnings.join(' | ') : '');
}
function renderMC(sym) {
  MC_SEL = sym || MC_SEL || FC.companies[0].symbol; const c = FC.companies.find(x => x.symbol === MC_SEL);
  const tabs = $('mcTabs'); tabs.replaceChildren(); FC.companies.forEach(x => { const b = el('button', x.symbol === MC_SEL ? 'on' : '', x.symbol); b.type = 'button'; b.onclick = () => renderMC(x.symbol); tabs.append(b); });
  const hd = c.history.dates, hc = c.history.close, fc = c.times, bd = c.bands, fcol = css('--fc');
  const hist = {x: hd, y: hc, mode: 'lines', name: 'Historical', line: {color: css('--accent'), width: 2}};
  const lay = layout({xaxis: ax('', {range: [hd[Math.max(0, hd.length - 90)], fc[fc.length - 1]]}), yaxis: ax('Price (PKR)'),
    shapes: [{type: 'line', x0: c.last_date, x1: c.last_date, y0: 0, y1: 1, yref: 'paper', line: {color: css('--muted'), dash: 'dot', width: 1}}],
    annotations: [{x: c.last_date, y: 1, yref: 'paper', text: 'Historical \u2190 | \u2192 Forecast', showarrow: false, font: {size: 11, color: css('--muted')}, yshift: 8},
      {x: fc[fc.length - 1], y: bd.p95[bd.p95.length - 1], text: 'Scenario range', showarrow: false, xanchor: 'right', yshift: 12, font: {size: 11, color: fcol}}]});
  const hid = y => ({x: fc, y, mode: 'lines', line: {width: 0}, showlegend: false, hoverinfo: 'skip'});
  const fcTr = [hid(bd.p95), {x: fc, y: bd.p5, mode: 'lines', line: {width: 0}, fill: 'tonexty', fillcolor: rgba(fcol, 0.15), name: '5-95% range'}, hid(bd.p75),
    {x: fc, y: bd.p25, mode: 'lines', line: {width: 0}, fill: 'tonexty', fillcolor: rgba(fcol, 0.3), name: '25-75% range'}, {x: fc, y: bd.p50, mode: 'lines', name: 'Median scenario', line: {color: fcol, dash: 'dash', width: 2}},
    {x: [fc[fc.length - 1]], y: [c.expected_price], mode: 'markers', name: 'GNN expected price', marker: {color: css('--text'), size: 9, symbol: 'diamond'}}];
  if (A().on) { Plotly.react('chMC', [hist], lay, cfg); A().wipe($('chMC')); setTimeout(() => Plotly.react('chMC', [hist, ...fcTr], lay, cfg), 650); }   // historical first, then the forecast and its range
  else Plotly.react('chMC', [hist, ...fcTr], lay, cfg);
  const rl = $('mcRange'); rl.replaceChildren(); const mk = (v, o) => { const s = el('span'); A().countUp(s, v, o); return s; };
  const lo = mk(c.mc.p5, {dec: 2}), ex = mk(c.expected_price, {dec: 2}), hi = mk(c.mc.p95, {dec: 2}); rl.append(el('span', 'tiny muted', 'Lower (5th)'), lo, el('div', 'bar'), el('span', 'tiny muted', 'GNN expected'), ex, el('div', 'bar'), el('span', 'tiny muted', 'Upper (95th)'), hi);
  const kp = (l, num, o, cls = '') => { const d = el('div', 'kpi pop ' + cls), v = el('div', 'v'); d.append(el('div', 'l', l), v); A().countUp(v, num, o); return d; };
  $('mcStats').replaceChildren(kp('Probability of loss', c.risk.prob_loss, {dec: 1, suffix: '%'}, 'k-down'), kp('VaR 95%', c.risk.var95, {dec: 1, suffix: '%'}, 'k-down'), kp('Expected Shortfall 95%', c.risk.es95, {dec: 1, suffix: '%'}, 'k-down'),
    kp('Expected return (GNN)', c.expected_return_pct, {dec: 2, suffix: '%', sign: true}, 'k-blue'), kp('Expected return (GBM baseline)', c.gbm.expected_return_pct, {dec: 2, suffix: '%', sign: true}));
}
function renderRisk() {
  const t = $('riskTbl'); t.replaceChildren(); const h = t.insertRow();
  ['Company', 'Volatility (ann.)', 'Max drawdown', 'VaR 95%', 'Exp. Shortfall 95%', 'VaR 99%', 'Exp. Shortfall 99%', 'Probability of loss'].forEach((c, i) => h.append(el('th', i ? 'r' : '', c)));
  const mx = k => Math.max(...FC.companies.map(c => c.risk[k]), 1e-9);
  FC.companies.forEach(c => { const r = t.insertRow(); r.className = 'pop'; r.insertCell().textContent = c.symbol;
    [['volatility', 'b'], ['max_drawdown', ''], ['var95', ''], ['es95', ''], ['var99', ''], ['es99', ''], ['prob_loss', '']].forEach(([k, cls]) => { const td = r.insertCell(); td.className = 'r'; const bar = el('span', 'ibar ' + cls); td.append(bar, el('span', '', fmt(c.risk[k], 1) + '%'));
      requestAnimationFrame(() => { bar.style.width = (c.risk[k] / mx(k) * 40) + 'px'; }); }); });
}
function renderRank() {
  const t = $('rankTbl'); t.replaceChildren(); const h = t.insertRow(); ['Overall', 'Company', 'Expected return', 'Return rank', 'Risk rank (volatility)', 'Risk-adjusted rank', 'Risk level'].forEach((c, i) => h.append(el('th', i > 1 && i < 6 ? 'r' : '', c)));
  FC.companies.slice().sort((a, b) => a.rank.overall - b.rank.overall).forEach((c, i) => { const r = t.insertRow(); r.className = 'pop'; r.insertCell().textContent = '#' + (i + 1);
    r.insertCell().textContent = `${c.symbol}  ${c.name}`; const e = r.insertCell(); e.className = 'r ' + (c.expected_return_pct >= 0 ? 'up' : 'down'); e.textContent = sgn(c.expected_return_pct) + '%';
    [c.rank.return, c.rank.risk, c.rank.risk_adjusted].forEach(v => { const td = r.insertCell(); td.className = 'r'; td.textContent = v; }); r.insertCell().append(el('span', 'badge ' + c.risk_level, c.risk_level)); });
}

// ---------------- 7 model comparison ----------------
function renderCompare() {
  const o = $('cmpOut'); o.replaceChildren(); const m = CMP.models; const best = {}; ['mae', 'rmse', 'mape'].forEach(k => best[k] = Math.min(...m.map(x => x[k]).filter(v => v != null && !isNaN(v)))); best.directional_accuracy = Math.max(...m.map(x => x.directional_accuracy).filter(v => v != null));
  const t = el('table', 'tbl2'), h = t.insertRow(); ['Model', 'MAE (PKR)', 'RMSE (PKR)', 'MAPE (%)', 'Directional accuracy (%)'].forEach((c, i) => h.append(el('th', i ? 'r' : '', c)));
  m.forEach(x => { const r = t.insertRow(); if (x.name.startsWith('GNN (graph)')) r.className = 'best'; r.insertCell().textContent = x.name;
    ['mae', 'rmse', 'mape', 'directional_accuracy'].forEach(k => { const td = r.insertCell(); td.className = 'r'; td.textContent = x[k] == null || isNaN(x[k]) ? 'n/a' : fmt(x[k], k === 'mape' || k === 'directional_accuracy' ? 2 : 2); if (x[k] === best[k]) td.style.fontWeight = 800, td.style.color = css('--up'); }); });
  o.append(t, el('p', 'small mt', `${CMP.n_test_samples} out-of-sample predictions; a random guess of direction would be right about ${fmt(CMP.base_rate_up_pct, 1)}% of the time (share of up-months). Bold green = best value in that column.`));
  const chart = el('div', 'chart'); chart.id = 'chCmp'; chart.style.height = '260px'; o.append(chart);
  const names = m.map(x => x.name), vals = m.map(x => x.rmse_return_pct);
  const tr = {x: names, y: vals.map(() => 0), type: 'bar', marker: {color: names.map(n => n.startsWith('GNN (graph)') ? css('--fc') : css('--accent'))}};
  Plotly.react('chCmp', [tr], layout({yaxis: ax('RMSE of monthly return (%-points)'), hovermode: 'closest'}), cfg);
  if (A().on && Plotly.animate) Plotly.animate('chCmp', {data: [{y: vals}]}, {transition: {duration: 700, easing: 'cubic-in-out'}, frame: {duration: 700}}); else Plotly.react('chCmp', [{...tr, y: vals}], layout({yaxis: ax('RMSE of monthly return (%-points)'), hovermode: 'closest'}), cfg);
  const f = el('table', 'tbl2 mt'), fh = f.insertRow(); ['Fold', 'Training period', 'Test period', 'Train days', 'Validation days', 'Test days'].forEach(c => fh.append(el('th', '', c)));
  CMP.folds.forEach(x => { const r = f.insertRow(); [x.fold, `${x.train_start} to ${x.train_end}`, `${x.test_start} to ${x.test_end}`, x.n_train, x.n_val, x.n_test].forEach(v => { r.insertCell().textContent = v; }); }); o.append(f);
  const lc = CMP.leakage_controls, ul = el('ul', 'small'); (Array.isArray(lc) ? lc : String(lc || '').split(/;\s*/).filter(Boolean)).forEach(s => ul.append(el('li', '', s.charAt(0).toUpperCase() + s.slice(1)))); o.append(el('div', 'small mt', 'Leakage controls (no future data in training):'), ul);
  if (CMP.note) o.append(el('p', 'tiny muted', CMP.note)); (CMP.warnings || []).forEach(w => o.append(el('p', 'small down', w)));
}

// ---------------- control flow ----------------
async function runAll() {
  if (S.symbols.length < 3) return alertMsg('Select at least 3 companies for a graph.', 'warn');
  flowReset(); busyCount++;
  try {
    flow('data', 'run'); load('data', 'Fetching PSX Market Data...'); OV = await api('/api/sector/overview?' + q()); renderMarket(); renderHist(); flow('data', 'done'); flow('feat', 'done');
    flow('graph', 'run'); GR = await api('/api/sector/graph?' + q()); renderGraph(); flow('graph', 'done');
    flow('gnn', 'run'); load('gnn', 'Training GNN Model...');
    const timer = setTimeout(() => { flow('gnn', 'done'); flow('mc', 'run'); load('sim', `Running ${S.n.toLocaleString()} scenarios...`); }, 1200);     // visual hint only; the request is not delayed
    try { FC = await api('/api/sector/forecast', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body())}); } finally { clearTimeout(timer); }
    flow('gnn', 'done'); flow('mc', 'done'); renderForecast(); renderMC(FC.companies[0].symbol); flow('risk', 'done'); renderRisk(); flow('rank', 'done'); renderRank();
    A().reveal(document);
  } catch (e) { alertMsg(e.message); } finally { busyCount--; unload(); }
}
async function loadOverviewOnly() {
  if (S.symbols.length < 1) return; load('data', 'Fetching PSX Market Data...');
  try { OV = await api('/api/sector/overview?' + q()); renderMarket(); renderHist(); if (S.symbols.length >= 3) { GR = await api('/api/sector/graph?' + q()); renderGraph(); } A().reveal(document); }
  catch (e) { alertMsg(e.message); } finally { unload(); }
}
function setSector(name) {
  S.sector = name; const sec = SECT.find(s => s.name === name); const chips = $('chips'); chips.replaceChildren(); S.symbols = sec.companies.slice(0, 10).map(c => c.ticker);
  sec.companies.slice(0, 10).forEach(c => { const l = el('label'), i = el('input'); i.type = 'checkbox'; i.checked = true; i.value = c.ticker; i.onchange = () => { S.symbols = [...chips.querySelectorAll('input')].filter(x => x.checked).map(x => x.value); }; l.append(i, document.createTextNode(c.ticker)); l.title = c.name; chips.append(l); });
  $('secNote').textContent = sec.gnn_ready ? `${sec.count} companies${sec.count > 10 ? ' (the graph uses at most 10)' : ''}.` : `Only ${sec.count} companies: at least 3 are needed for a graph.`;
  $('runBtn').disabled = !sec.gnn_ready;
}

$('perSeg').onclick = e => { const b = e.target.closest('button'); if (!b) return; S.years = b.dataset.y; setSeg('perSeg', 'y', S.years); loadOverviewOnly(); };
$('thrSeg').onclick = e => { const b = e.target.closest('button'); if (!b) return; S.thr = +b.dataset.v; setSeg('thrSeg', 'v', S.thr); loadOverviewOnly(); };
$('simSeg').onclick = e => { const b = e.target.closest('button'); if (!b) return; S.n = +b.dataset.n; setSeg('simSeg', 'n', S.n); };
$('secSel').onchange = e => { setSector(e.target.value); loadOverviewOnly(); };
$('runBtn').onclick = runAll;
$('cmpBtn').onclick = async () => {
  if (S.symbols.length < 3) return alertMsg('Select at least 3 companies.', 'warn'); load('gnn', 'Training GNN Model... (walk-forward backtest)');
  try { CMP = await api('/api/sector/backtest', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({...body(), folds: 5})}); renderCompare(); A().reveal(document); }
  catch (e) { alertMsg(e.message); } finally { unload(); }
};
$('themeBtn').onclick = () => { const t = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark'; document.documentElement.dataset.theme = t; localStorage.setItem('theme', t); if (OV) renderHist(); if (GR) renderGraph(); if (FC) renderMC(MC_SEL); if (CMP) renderCompare(); };

(async function init() {
  try { SECT = (await api('/api/sectors')).sectors; } catch (e) { return alertMsg('Cannot reach the backend API: ' + e.message); }
  const sel = $('secSel'); SECT.forEach(s => { const o = el('option', '', `${s.name} (${s.count})`); o.value = s.name; sel.append(o); });
  const first = SECT.find(s => s.name === 'Banking') || SECT[0]; sel.value = first.name; setSector(first.name); A().reveal(document); await loadOverviewOnly();
})();
})();
