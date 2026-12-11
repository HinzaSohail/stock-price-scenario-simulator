(() => {
'use strict';
const API = (window.API_BASE || '').replace(/\/$/, '');
const $ = id => document.getElementById(id);
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
const fmt = (x, d = 2) => (x == null || isNaN(x)) ? 'n/a' : Number(x).toLocaleString(undefined, {minimumFractionDigits: d, maximumFractionDigits: d});
const sgn = (x, d = 2) => (x >= 0 ? '+' : '') + fmt(x, d);
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const rgba = (hex, a) => { const h = hex.replace('#', ''); const n = parseInt(h.length === 3 ? h.split('').map(c => c + c).join('') : h, 16); return `rgba(${n >> 16},${(n >> 8) & 255},${n & 255},${a})`; };
const ax = (title, extra = {}) => ({title: {text: title || ''}, gridcolor: css('--line'), zerolinecolor: css('--line'), ...extra});
const layout = (extra = {}) => ({paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)', font: {color: css('--text'), size: 12}, margin: {l: 54, r: 20, t: 8, b: 40}, hovermode: 'x unified', xaxis: ax(), yaxis: ax(), legend: {orientation: 'h', y: 1.12}, ...extra});
const cfg = {responsive: true, displaylogo: false};
const A = () => window.Anim;
const S = {symbol: 'MEBL', horizon: 21, n: 1000};
let STOCKS = [], FC = null, MET = null, poll = null;

async function api(url, opts) {
  const r = await fetch(API + url, opts); let j = {}; try { j = await r.json(); } catch (e) { /* not JSON */ }
  if (!r.ok) { const err = new Error(j.error || `Request failed (${r.status})`); err.code = j.code; throw err; } return j;
}
function alertMsg(msg, type) {
  const d = el('div', 'alert ' + (type || '')); d.append(el('span', '', msg)); const b = el('button', '', '\u00D7'); b.type = 'button'; b.onclick = () => d.remove(); d.append(b);
  $('alerts').replaceChildren(d); if (type) setTimeout(() => d.remove(), 6000);
}
const setSeg = (id, attr, val) => document.querySelectorAll(`#${id} button`).forEach(b => b.classList.toggle('on', b.dataset[attr] == val));
const q = () => `symbol=${S.symbol}&horizon=${S.horizon}`;

// ---------------- status ----------------
async function refreshStatus() {
  const box = $('modelStatus'); box.replaceChildren();
  try {
    const s = await api('/api/lstm/status?' + q());
    if (s.job && s.job.state === 'training') { box.append(el('span', 'pill-warn', 'Training in progress...')); return; }
    if (!s.trained) { box.append(el('span', 'pill-no', 'Not trained yet'), el('div', 'tiny muted', 'Press "Train / retrain model" (or run: python manage.py lstm train ' + S.symbol + ').')); return; }
    box.append(el('span', s.stale ? 'pill-warn' : 'pill-ok', s.stale ? 'Trained (old: retrain recommended)' : 'Trained and ready'), el('div', 'tiny muted', `Trained ${String(s.trained_at).slice(0, 10)} (${s.age_days} days ago), data until ${s.data_last}.`));
  } catch (e) { box.append(el('span', 'pill-no', e.message)); }
}

// ---------------- forecast ----------------
function renderForecast() {
  $('fcEmpty').classList.add('hidden'); const f = FC; $('fcSub').textContent = `${f.name} | horizon ${f.horizon_days} trading days | origin ${f.origin_date}`;
  const kp = (l, num, o, s, cls = '') => { const d = el('div', 'kpi pop ' + cls), v = el('div', 'v'); d.append(el('div', 'l', l), v, el('div', 's', s)); if (typeof num === 'string') v.textContent = num; else A().countUp(v, num, o); return d; };
  $('fcKpis').replaceChildren(kp('Current price', f.current_price, {dec: 2}, 'last close'), kp('LSTM predicted price', f.predicted_price, {dec: 2}, `in ${f.horizon_days} trading days`, 'k-blue'),
    kp('Expected change', f.expected_return_pct, {dec: 2, suffix: '%', sign: true}, 'model estimate', f.expected_return_pct >= 0 ? '' : 'k-down'), kp('Risk level', f.risk_level, null, `volatility ${fmt(f.risk.volatility, 1)}% a year`),
    kp('Prediction range (5-95%)', `${fmt(f.interval.low)} - ${fmt(f.interval.high)}`, null, 'from validation errors'), kp('Probability of loss', f.risk.prob_loss, {dec: 1, suffix: '%'}, 'Monte Carlo with the LSTM drift', 'k-down'));
  const rl = $('fcRange'); rl.replaceChildren(); const mk = (v) => { const s = el('span'); A().countUp(s, v, {dec: 2}); return s; };
  rl.append(el('span', 'tiny muted', 'Lower (5th)'), mk(f.mc.p5), el('div', 'bar'), el('span', 'tiny muted', 'LSTM prediction'), mk(f.predicted_price), el('div', 'bar'), el('span', 'tiny muted', 'Upper (95th)'), mk(f.mc.p95));
  const hd = f.history.dates, hc = f.history.close, ft = f.times, b = f.bands, fcol = css('--fc');
  const hist = {x: hd, y: hc, mode: 'lines', name: 'Historical', line: {color: css('--accent'), width: 2}}, hid = y => ({x: ft, y, mode: 'lines', line: {width: 0}, showlegend: false, hoverinfo: 'skip'});
  const fcTr = [hid(b.p95), {x: ft, y: b.p5, mode: 'lines', line: {width: 0}, fill: 'tonexty', fillcolor: rgba(fcol, 0.15), name: '5-95% range'}, hid(b.p75), {x: ft, y: b.p25, mode: 'lines', line: {width: 0}, fill: 'tonexty', fillcolor: rgba(fcol, 0.3), name: '25-75% range'},
    {x: ft, y: b.p50, mode: 'lines', name: 'Median scenario', line: {color: fcol, dash: 'dash', width: 2}}, {x: [ft[ft.length - 1]], y: [f.predicted_price], mode: 'markers', name: 'LSTM predicted price', marker: {color: css('--text'), size: 9, symbol: 'diamond'}}];
  const lay = layout({xaxis: ax('', {range: [hd[Math.max(0, hd.length - 90)], ft[ft.length - 1]]}), yaxis: ax('Price (PKR)'), shapes: [{type: 'line', x0: f.origin_date, x1: f.origin_date, y0: 0, y1: 1, yref: 'paper', line: {color: css('--muted'), dash: 'dot', width: 1}}],
    annotations: [{x: f.origin_date, y: 1, yref: 'paper', text: 'Historical \u2190 | \u2192 Forecast', showarrow: false, yshift: 8, font: {size: 11, color: css('--muted')}}]});
  if (A().on) { Plotly.react('chFc', [hist], lay, cfg); A().wipe($('chFc')); setTimeout(() => Plotly.react('chFc', [hist, ...fcTr], lay, cfg), 650); } else Plotly.react('chFc', [hist, ...fcTr], lay, cfg);
  $('fcWarn').textContent = (f.warnings || []).join(' | ');
  renderMetrics(f.metrics, f.training);
}
function renderMetrics(m, t) {
  const tb = $('metTbl'); tb.replaceChildren(); const h = tb.insertRow(); ['Model', 'MAE (PKR)', 'RMSE (PKR)', 'MAPE (%)', 'Directional accuracy (%)', 'R-squared (returns)'].forEach((c, i) => h.append(el('th', i ? 'r' : '', c)));
  [['LSTM', m.lstm], ['Naive: no change', m.naive_no_change], ['Historical mean return', m.historical_mean]].forEach(([n, x]) => { const r = tb.insertRow(); if (n === 'LSTM') r.className = 'best'; r.insertCell().textContent = n;
    [x.mae, x.rmse, x.mape, x.directional_accuracy, x.r2].forEach((v, i) => { const td = r.insertCell(); td.className = 'r'; td.textContent = v == null ? 'n/a' : fmt(v, i === 4 ? 3 : 2); }); });
  $('metNote').textContent = `Test period ${t.test_start} to ${t.test_end} (${t.n_test} overlapping windows, roughly ${t.test_independent_months} independent months). A model is only useful if it beats "no change" on these numbers; R-squared near 0 is normal for stock returns. Directional accuracy of 50% is a coin flip.`;
  const ts = t.test_series; Plotly.react('chTest', [{x: ts.dates, y: ts.actual_return_pct, mode: 'lines', name: 'Actual return %', line: {color: css('--muted'), width: 1.5}}, {x: ts.dates, y: ts.predicted_return_pct, mode: 'lines', name: 'LSTM predicted %', line: {color: css('--fc'), width: 2}}], layout({yaxis: ax('Return over the horizon (%)')}), cfg);
  Plotly.react('chLoss', [{y: t.loss.train, mode: 'lines', name: 'Training loss', line: {color: css('--accent')}}, {y: t.loss.val, mode: 'lines', name: 'Validation loss', line: {color: css('--fc')}}], layout({xaxis: ax('Epoch'), yaxis: ax('Loss (scaled)')}), cfg);
  $('trainInfo').textContent = `Architecture: LSTM(${t.hyper.hidden1}) - dropout ${t.hyper.dropout} - LSTM(${t.hyper.hidden2}) - Dense, ${t.n_params.toLocaleString()} parameters, NumPy, inputs ${t.seq_len} trading days x ${t.features.length} features (${t.features.join(', ')}). Train until ${t.train_end}, validation ${t.val_start} to ${t.val_end}, test ${t.test_start} to ${t.test_end}; best epoch ${t.best_epoch} of ${t.epochs_run} (${t.seconds} s).`;
}
async function runForecast() {
  A().loading('data', 'Loading the saved LSTM model...');
  try { FC = await api(`/api/lstm/forecast?${q()}&n_sims=${S.n}`); renderForecast(); A().reveal(document); }
  catch (e) { if (e.code === 'not_trained') { $('fcEmpty').classList.remove('hidden'); $('fcEmpty').textContent = e.message; alertMsg('This stock has no trained LSTM yet. Press "Train / retrain model".', 'warn'); } else alertMsg(e.message); }
  finally { A().done(); refreshStatus(); }
}

// ---------------- training (background job, polled) ----------------
async function train() {
  try { await api('/api/lstm/train', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({symbol: S.symbol, horizon: S.horizon, epochs: 30})}); } catch (e) { return alertMsg(e.message); }
  $('trainBox').classList.remove('hidden'); $('trainBtn').disabled = true; $('trainMsg').textContent = 'Starting...'; $('trainBar').style.width = '3%';
  clearInterval(poll); poll = setInterval(checkJob, 1200);
}
async function checkJob() {
  try {
    const s = await api('/api/lstm/status?' + q()), j = s.job; if (!j) return;
    if (j.state === 'training') { $('trainBar').style.width = Math.max(3, j.epoch / Math.max(1, j.epochs) * 100) + '%'; $('trainMsg').textContent = `Training LSTM Model... ${j.message}` + (j.val_loss != null ? ` | train loss ${j.train_loss} | validation loss ${j.val_loss}` : ''); return; }
    clearInterval(poll); $('trainBtn').disabled = false; $('trainBar').style.width = '100%';
    if (j.state === 'done') { $('trainMsg').textContent = `Finished: best epoch ${j.best_epoch}, ${j.seconds} s.`; alertMsg('LSTM model trained and saved.', 'ok'); await loadStocks(); runForecast(); }
    else { $('trainMsg').textContent = j.message; alertMsg(j.message); }
  } catch (e) { clearInterval(poll); $('trainBtn').disabled = false; alertMsg(e.message); }
}

// ---------------- comparison ----------------
function renderCompare(c) {
  const o = $('cmpOut'); o.replaceChildren(); const g = c.gnn || {}, l = c.lstm || {};
  const rows = [['Current price', fmt(c.current_price), fmt(c.current_price)], ['Predicted price', g.available ? fmt(g.predicted_price) : 'n/a', l.available ? fmt(l.predicted_price) : 'n/a'],
    ['Expected return', g.available ? sgn(g.expected_return_pct) + '%' : 'n/a', l.available ? sgn(l.expected_return_pct) + '%' : 'n/a'], ['Risk level', g.available ? g.risk_level : 'n/a', l.available ? l.risk_level : 'n/a'],
    ['Prediction range (5-95%)', g.available ? `${fmt(g.interval.low)} - ${fmt(g.interval.high)}` : 'n/a', l.available ? `${fmt(l.interval.low)} - ${fmt(l.interval.high)}` : 'n/a'],
    ['Validation MAPE (%)', g.metrics ? fmt(g.metrics.mape) : 'press "Compare + compute GNN validation"', l.available ? fmt(l.metrics.mape) : 'n/a'],
    ['Validation directional accuracy (%)', g.metrics ? fmt(g.metrics.directional_accuracy) : 'n/a', l.available ? fmt(l.metrics.directional_accuracy) : 'n/a'],
    ['"No change" MAPE (%) on the same test', g.metrics ? fmt(g.metrics.naive_mape) : 'n/a', l.available ? fmt(l.metrics.naive_mape) : 'n/a']];
  const t = el('table', 'tbl2'), h = t.insertRow(); ['', `GNN (${c.sector} sector graph)`, 'LSTM (this stock only)'].forEach((x, i) => h.append(el('th', i ? 'r' : '', x)));
  rows.forEach(r => { const tr = t.insertRow(); tr.className = 'pop'; r.forEach((v, i) => { const td = tr.insertCell(); td.className = i ? 'r' : ''; td.textContent = v; }); }); o.append(t);
  if (!g.available) o.append(el('p', 'small down mt', 'GNN: ' + g.message)); if (!l.available) o.append(el('p', 'small down mt', 'LSTM: ' + l.message));
  if (c.agreement) o.append(el('p', 'small mt', c.agreement.same_direction ? `Both models point in the same direction (difference ${fmt(c.agreement.difference_pct_points)} percentage points).` : `The models disagree on the direction (difference ${fmt(c.agreement.difference_pct_points)} percentage points). Treat both as uncertain estimates.`));
  if (g.metrics && g.metrics.note) o.append(el('p', 'tiny muted', g.metrics.note)); o.append(el('p', 'tiny muted', 'The two models are independent: they are not combined into an ensemble, and their test periods differ, so compare the numbers as a rough guide.'));
}
async function compare(withMetrics) {
  A().loading('gnn', withMetrics ? 'Computing GNN validation... (slower)' : 'Comparing GNN and LSTM...');
  try { renderCompare(await api(`/api/compare/gnn-lstm?${q()}&gnn_metrics=${withMetrics ? 1 : 0}`)); A().reveal(document); } catch (e) { alertMsg(e.message); } finally { A().done(); }
}

// ---------------- init ----------------
async function loadStocks() {
  STOCKS = (await api('/api/lstm/stocks')).stocks; const sel = $('stockSel'); const keep = sel.value || S.symbol; sel.replaceChildren(); const groups = {};
  STOCKS.forEach(s => { (groups[s.sector || 'Other'] = groups[s.sector || 'Other'] || []).push(s); });
  Object.entries(groups).forEach(([sec, list]) => { const g = el('optgroup'); g.label = sec; list.forEach(s => { const o = el('option', '', `${s.symbol} - ${s.name}${s.models[String(S.horizon)] ? '  (trained)' : ''}${s.eligible ? '' : '  (not enough data)'}`); o.value = s.symbol; g.append(o); }); sel.append(g); });
  sel.value = keep; const cur = STOCKS.find(s => s.symbol === sel.value); if (cur) $('stockNote').textContent = cur.eligible ? `${cur.rows.toLocaleString()} daily rows, ${cur.years} years stored.` : `Only ${cur.rows} rows stored: at least ${400} are needed. Run: python manage.py sync ${cur.symbol}`;
}
$('stockSel').onchange = e => { S.symbol = e.target.value; loadStocks(); refreshStatus(); };
$('horSeg').onclick = e => { const b = e.target.closest('button'); if (!b) return; S.horizon = +b.dataset.h; setSeg('horSeg', 'h', S.horizon); loadStocks(); refreshStatus(); };
$('simSeg').onclick = e => { const b = e.target.closest('button'); if (!b) return; S.n = +b.dataset.n; setSeg('simSeg', 'n', S.n); };
$('runBtn').onclick = runForecast; $('trainBtn').onclick = train; $('cmpBtn').onclick = () => compare(false); $('cmpMetBtn').onclick = () => compare(true);
$('themeBtn').onclick = () => { const t = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark'; document.documentElement.dataset.theme = t; localStorage.setItem('theme', t); if (FC) renderForecast(); };
(async function init() {
  try { await loadStocks(); } catch (e) { return alertMsg('Cannot reach the backend API: ' + e.message); }
  const ex = $('cmpExplain'); [['GNN', 'Captures relationships and interactions between companies of one sector.'], ['LSTM', 'Captures temporal patterns in one stock\'s own historical prices.'], ['Monte Carlo', 'Simulates thousands of scenarios to measure the range and the risk.']].forEach(([n, d]) => { const c = el('div', 'sc cen pop'); c.append(el('div', 't', n), el('div', 'small', d)); ex.append(c); });
  A().reveal(document); await refreshStatus();
})();
})();
