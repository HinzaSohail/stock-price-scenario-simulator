(() => {
'use strict';
const API = (window.API_BASE || '').replace(/\/$/, '');
const $ = id => document.getElementById(id);
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
const fmt = (x, d = 2) => (x == null || isNaN(x)) ? '-' : Number(x).toLocaleString(undefined, {minimumFractionDigits: d, maximumFractionDigits: d});
const pct = (x, d = 2) => fmt(x, d) + '%';
const sgn = (x, d = 2) => (x >= 0 ? '+' : '') + fmt(x, d);
const compact = x => x == null ? '-' : x >= 1e6 ? (x / 1e6).toFixed(2) + 'M' : x >= 1e3 ? (x / 1e3).toFixed(1) + 'K' : String(Math.round(x));
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const rgba = (hex, a) => { const h = hex.replace('#', ''); const n = parseInt(h.length === 3 ? h.split('').map(c => c + c).join('') : h, 16); return `rgba(${n >> 16},${(n >> 8) & 255},${n & 255},${a})`; };
const ax = (title, extra = {}) => ({title: {text: title || ''}, gridcolor: css('--line'), zerolinecolor: css('--line'), ...extra});
const layout = (extra = {}) => ({paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)', font: {color: css('--text'), size: 12},
  margin: {l: 56, r: 22, t: 8, b: 40}, hovermode: 'x unified', xaxis: ax(), yaxis: ax(), legend: {orientation: 'h', y: 1.07}, ...extra});
const cfg = {responsive: true, displaylogo: false};

const INTRA = ['1m', '5m', '15m', '30m', '1h', '4h'];
const isIntra = tf => INTRA.includes(tf);
const CHIPS = {'1m': [15, 30, 60, 120, 240], '5m': [12, 24, 48, 96], '15m': [8, 16, 32, 64], '30m': [6, 13, 26, 52], '1h': [6, 12, 24, 48],
  '4h': [3, 6, 12, 24], '1D': [5, 21, 63, 126, 252, 504], '1W': [4, 13, 26, 52], '1M': [3, 6, 12, 24]};
const UNIT = {'1m': '1-minute bars', '5m': '5-minute bars', '15m': '15-minute bars', '30m': '30-minute bars', '1h': 'hourly bars',
  '4h': '4-hour bars', '1D': 'trading days', '1W': 'weeks', '1M': 'months'};

const S = {id: 'psx:MEBL', tf: '1D', limit: 250, ctype: 'candle', sma: false, vol: true, fc: true, n: 1000, cal: 5, steps: 63};
let CONF = null, DS = null, BARS = null, FC = null, LAST = null, MKT = [], LIVE = null, BT = null, simTimer = null;
const isPSX = () => S.id.startsWith('psx:');
const enc = encodeURIComponent;

async function api(url, opts) {
  const r = await fetch(API + url, opts); let j = {};
  try { j = await r.json(); } catch (e) { /* not JSON */ }
  if (!r.ok) throw new Error(j.error || `Request failed (${r.status})`);
  return j;
}
const busy = (msg) => {
  if (window.Anim) { if (msg) window.Anim.loading(/simulat|scenario/i.test(msg) ? 'sim' : /gnn|train/i.test(msg) ? 'gnn' : 'data', msg); else window.Anim.done(); return; }
  $('loading').classList.toggle('hidden', !msg); if (msg) $('loadTxt').textContent = msg;
};
function alertMsg(msg, type) {
  const d = el('div', 'alert ' + (type || '')); d.append(el('span', '', msg));
  const b = el('button', '', '\u00D7'); b.type = 'button'; b.onclick = () => d.remove(); d.append(b);
  $('alerts').replaceChildren(d); if (type) setTimeout(() => d.remove(), 5000);
}
const setSeg = (id, attr, val) => document.querySelectorAll(`#${id} button`).forEach(b => b.classList.toggle('on', b.dataset[attr] == val));

// ---------------- market watch ----------------
function sparkSvg(vals) {
  if (!vals || vals.length < 2) return '';
  const w = 70, h = 22, mn = Math.min(...vals), mx = Math.max(...vals), rg = (mx - mn) || 1, up = vals[vals.length - 1] >= vals[0];
  const pts = vals.map((v, i) => `${(i / (vals.length - 1) * w).toFixed(1)},${(h - 2 - (v - mn) / rg * (h - 4)).toFixed(1)}`).join(' ');
  return `<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}"><polyline fill="none" stroke="${up ? css('--up') : css('--down')}" stroke-width="1.5" points="${pts}"/></svg>`;
}
function renderMarket(items) {
  const prev = Object.fromEntries(MKT.map(i => [i.ticker, i.price])); MKT = items;
  const tb = $('mw').tBodies[0]; tb.replaceChildren();
  items.forEach(it => {
    const tr = el('tr', (isPSX() && S.id === 'psx:' + it.ticker) ? 'on' : ''); const c1 = el('td'); c1.append(el('span', 'sym', it.ticker), el('span', 'nm', it.name));
    const cs = el('td', 'sp'); cs.innerHTML = sparkSvg(it.spark);
    const c2 = el('td', 'r', it.error ? 'n/a' : fmt(it.price)); const cp = it.change_pct;
    const c3 = el('td', 'r ' + (cp == null ? '' : cp >= 0 ? 'up' : 'down'), cp == null ? '-' : sgn(cp) + '%');
    tr.append(c1, cs, c2, c3);
    if (it.error) tr.title = it.error;
    if (prev[it.ticker] != null && it.price != null && prev[it.ticker] !== it.price) c2.classList.add(it.price > prev[it.ticker] ? 'flash-up' : 'flash-down');
    tr.onclick = () => selectDataset('psx:' + it.ticker); tb.append(tr);
  });
  const nu = items.filter(i => i.change_pct > 0).length, nd = items.filter(i => i.change_pct < 0).length, nf = items.length - nu - nd, tot = Math.max(items.length, 1);
  $('breadth').innerHTML = `<span class="up">\u25B2 ${nu}</span><span class="down">\u25BC ${nd}</span><span class="muted">= ${nf}</span><span class="bar"><i style="width:${nu / tot * 100}%;background:${css('--up')}"></i><i style="width:${nf / tot * 100}%;background:${css('--line')}"></i><i style="width:${nd / tot * 100}%;background:${css('--down')}"></i></span>`;
}
async function refreshMarket() {
  try {
    const r = await api('/api/watchlist'); renderMarket(r.items);
    const st = $('mkt'); st.className = 'status ' + r.market; $('mktTxt').textContent = r.market === 'open' ? 'MARKET OPEN' : 'MARKET CLOSED';
    $('mwStamp').textContent = new Date().toLocaleTimeString();
    renderHeader();
  } catch (e) { $('mwStamp').textContent = 'offline'; }
}

// ---------------- header ----------------
function renderHeader() {
  const row = isPSX() ? MKT.find(r => 'psx:' + r.ticker === S.id) : null; LIVE = row && !row.error ? row : null;
  const chip = $('sChip'); chip.textContent = S.id === 'sample' ? 'SAMPLE' : isPSX() ? S.id.slice(4) : 'CSV';
  chip.className = 'chip ' + (S.id === 'sample' ? 'sample' : isPSX() ? '' : 'upload');
  $('sName').textContent = DS ? DS.info.name : S.id;
  $('sSrc').textContent = LIVE ? `${LIVE.as_of} | ${LIVE.source}` : (DS ? `Last close on ${DS.info.last_date}` : '');
  const price = LIVE ? LIVE.price : (DS ? DS.info.last_close : null);
  $('sPrice').textContent = price == null ? '-' : fmt(price);
  const chg = $('sChg');
  if (LIVE && LIVE.change_pct != null) { chg.textContent = `${sgn(LIVE.change)} (${sgn(LIVE.change_pct)}%)`; chg.className = 'chg ' + (LIVE.change >= 0 ? 'up' : 'down'); } else { chg.textContent = ''; chg.className = 'chg'; }
  const box = $('sStats'); box.replaceChildren();
  const add = (k, v, cls) => { const d = el('div', '', k); d.append(el('b', cls || '', v)); box.append(d); };
  if (LIVE) { add('Open', fmt(LIVE.open)); add('High', fmt(LIVE.day_high)); add('Low', fmt(LIVE.day_low)); add('Volume', compact(LIVE.volume)); add('LDCP', fmt(LIVE.ldcp)); }
  if (DS) add('History', fmt(DS.info.years_covered, 1) + ' yrs', DS.info.years_covered < 5 ? 'down' : '');
  if (DS && DS.info.is_sample) add('Data', 'SAMPLE', 'down');
  renderRange(price);
}
function renderRange(price) {
  const box = $('sRange'); const r = DS && DS.info.range_52w;
  if (!r || price == null || !(r.high > r.low)) { box.innerHTML = ''; return; }
  const pos = Math.min(100, Math.max(0, (price - r.low) / (r.high - r.low) * 100));
  box.innerHTML = `<span>52-week low ${fmt(r.low)}</span><span class="track"><i style="left:calc(${pos.toFixed(1)}% - 1px)"></i></span><span>52-week high ${fmt(r.high)}</span>`;
}

// ---------------- chart ----------------
function sma(a, n) { const out = []; let s = 0; a.forEach((v, i) => { s += v; if (i >= n) s -= a[i - n]; out.push(i >= n - 1 ? s / n : null); }); return out; }
function fcTraces() {
  if (!S.fc || !FC || FC.tf !== S.tf) return [];
  const t = FC.times, b = FC.bands, p = FC.summary.percentiles, up = css('--up'), dn = css('--down'), ac = css('--fc');
  const hid = y => ({x: t, y, mode: 'lines', line: {width: 0}, showlegend: false, hoverinfo: 'skip'});
  return [hid(b.p95), {x: t, y: b.p5, mode: 'lines', line: {width: 0}, fill: 'tonexty', fillcolor: rgba(css('--fc'), 0.14), name: '5-95% range'},
    hid(b.p75), {x: t, y: b.p25, mode: 'lines', line: {width: 0}, fill: 'tonexty', fillcolor: rgba(css('--fc'), 0.30), name: '25-75% range'},
    {x: t, y: b.p50, mode: 'lines', name: 'Median forecast', line: {color: ac, width: 2, dash: 'dash'}},
    {x: [t[t.length - 1], t[t.length - 1], t[t.length - 1]], y: [p.p95, p.p50, p.p5], mode: 'markers+text', textposition: 'middle right', text: [fmt(p.p95), fmt(p.p50), fmt(p.p5)],
      marker: {color: [up, ac, dn], size: 8}, showlegend: false, hoverinfo: 'skip', textfont: {color: css('--text')}, cliponaxis: false}];
}
function showNote(b) {
  const n = $('chNote'); n.replaceChildren();
  if (!b || !b.note) { n.classList.add('hidden'); return; }
  n.append(el('div', '', b.note));
  if (b.empty_state) {
    const row = el('div', 'btn-row'); const a = el('button', 'btn accent sm', 'Preview intraday with SAMPLE DATA'); a.type = 'button'; a.onclick = () => selectDataset('sample');
    const d = el('button', 'btn ghost sm', 'Switch to daily (1D)'); d.type = 'button'; d.onclick = () => { setTf('1D'); loadBars(); runForecast(); }; row.append(a, d); n.append(row);
  }
  n.classList.remove('hidden');
}
function drawMain() {
  if (!BARS || !BARS.times.length) {
    Plotly.react('chMain', [], layout({annotations: [{text: 'No chart data yet', showarrow: false, font: {size: 16, color: css('--muted')}}]}), cfg); return;
  }
  const up = css('--up'), dn = css('--down'), ac = css('--accent'), x = BARS.times, close = BARS.close;
  const candle = S.ctype === 'candle' && BARS.has_ohlc, showVol = S.vol && BARS.volume.some(v => v), traces = [];
  if (candle) traces.push({type: 'candlestick', x, open: BARS.open, high: BARS.high, low: BARS.low, close, name: 'Price', increasing: {line: {color: up}}, decreasing: {line: {color: dn}}});
  else {
    const lo = Math.min(...close) * 0.99;
    traces.push({x, y: x.map(() => lo), mode: 'lines', line: {width: 0}, showlegend: false, hoverinfo: 'skip'});
    traces.push({x, y: close, mode: 'lines', name: 'Close', line: {color: ac, width: 2}, fill: 'tonexty', fillcolor: rgba('#2dd4bf', 0.12)});
  }
  if (S.sma) { traces.push({x, y: sma(close, 20), mode: 'lines', name: 'SMA 20', line: {color: css('--blue'), width: 1.3}}); traces.push({x, y: sma(close, 50), mode: 'lines', name: 'SMA 50', line: {color: '#f59e0b', width: 1.3}}); }
  if (showVol) traces.push({x, y: BARS.volume, type: 'bar', name: 'Volume', yaxis: 'y2', marker: {color: close.map((c, i) => (i === 0 || c >= close[i - 1]) ? rgba('#34d399', .4) : rgba('#f87171', .4))}});
  traces.push(...fcTraces());
  const breaks = isIntra(S.tf) ? [{bounds: ['sat', 'mon']}, {pattern: 'hour', bounds: [15.5, 9.5]}] : (S.tf === '1D' ? [{bounds: ['sat', 'mon']}] : []);
  const shapes = LIVE ? [{type: 'line', xref: 'paper', x0: 0, x1: 1, y0: LIVE.price, y1: LIVE.price, line: {dash: 'dot', color: css('--blue'), width: 1.2}}] : [];
  const lastC = close[close.length - 1], tag = {xref: 'paper', x: 1, y: lastC, xanchor: 'left', yanchor: 'middle', text: ' ' + fmt(lastC) + ' ', showarrow: false, bgcolor: (close.length > 1 && lastC < close[close.length - 2]) ? dn : up, font: {color: '#06121f', size: 11}};
  Plotly.react('chMain', traces, layout({margin: {l: 56, r: 74, t: 8, b: 40}, annotations: [tag], xaxis: ax('', {rangeslider: {visible: false}, rangebreaks: breaks, showspikes: true, spikemode: 'across', spikethickness: 1, spikedash: 'dot'}),
    yaxis: ax('Price (PKR)', {domain: showVol ? [0.26, 1] : [0, 1]}), yaxis2: {domain: [0, 0.2], showgrid: false, showticklabels: false}, shapes}), cfg);
}
async function loadBars() {
  $('chNote').classList.add('hidden');
  try {
    BARS = await api(`/api/bars?id=${enc(S.id)}&tf=${S.tf}&limit=${S.limit}`);
    showNote(BARS);
    $('barSrc').textContent = `${BARS.times.length} bars | ${BARS.source}`; $('candleBtn').disabled = !BARS.has_ohlc;
  } catch (e) { BARS = null; showNote({note: e.message}); $('barSrc').textContent = ''; }
  drawMain();
}

// ---------------- forecast ----------------
const livePrice = () => LIVE ? LIVE.price : (isIntra(S.tf) && BARS && BARS.close.length ? BARS.close[BARS.close.length - 1] : null);
async function runForecast() {
  if (!DS) return; clearTimeout(simTimer); $('runBtn').classList.remove('pulse'); busy(`Running ${fmt(S.n, 0)} simulations...`);
  try {
    const body = {dataset_id: S.id, tf: S.tf, steps: +$('steps').value, n_sims: S.n, seed: $('seed').value, window_years: S.cal};
    const lp = livePrice();
    if ($('useLive').checked) { if (lp) body.s0 = lp; } else if (+$('s0').value > 0) body.s0 = +$('s0').value;
    if (!$('useEst').checked) { body.mu = +$('mu').value / 100; body.sigma = +$('sigma').value / 100; }
    const r = await api('/api/simulate', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
    LAST = r; FC = r.result;
    if ($('useEst').checked) { $('mu').value = (r.params.mu * 100).toFixed(2); $('sigma').value = (r.params.sigma * 100).toFixed(2); }
    if ($('useLive').checked) $('s0').value = r.params.s0.toFixed(2);
    $('sigNote').textContent = FC.note || ''; $('seedUsed').textContent = 'Seed used: ' + r.params.seed + ' (enter it to reproduce)'; $('pdfBtn').disabled = false;
    drawMain(); renderForecast(r);
  } catch (e) { alertMsg(e.message); } finally { busy(false); }
}
const schedule = () => { clearTimeout(simTimer); simTimer = setTimeout(runForecast, 500); };

function renderHero(r) {
  const R = r.result, P = r.params, p = R.summary.percentiles, md = R.summary.median, last = R.times[R.times.length - 1];
  const sym = S.id === 'sample' ? 'the SAMPLE series' : isPSX() ? S.id.slice(4) : 'this series', box = $('fcStmt'); box.replaceChildren();
  box.append(document.createTextNode(`Over the next ${P.steps} ${UNIT[P.tf]} (until ${last}), ${sym} is expected to stay between `), el('b', '', fmt(p.p5)), document.createTextNode(' and '), el('b', '', fmt(p.p95)),
    document.createTextNode(' with 90% probability under the model. The middle path ends near '), el('b', '', fmt(md)), document.createTextNode(` (${sgn((md / P.s0 - 1) * 100, 1)}% from ${fmt(P.s0)}).`));
  $('fcSub').textContent = `Chance of finishing below the starting price: ${pct(R.risk.prob_loss * 100, 1)}. Volatility used: ${pct(P.sigma * 100, 1)} per year. A model range, not a prediction or advice.`;
}
function renderForecast(r) {
  renderHero(r);
  const R = r.result, P = r.params, S0 = P.s0, k = R.risk, sm = R.summary, p = sm.percentiles, up = css('--up'), dn = css('--down'), bl = css('--blue');
  const kp = (l, v, s, cls = '', num) => { const d = el('div', 'kpi pop ' + cls), val = el('div', 'v', v); d.append(el('div', 'l', l), val, el('div', 's', s)); if (num && window.Anim) { val.dataset.v = 0; window.Anim.countUp(val, num.to, num); } return d; };
  $('kpis').replaceChildren(kp('Start price', fmt(S0), LIVE && $('useLive').checked ? 'live PSX price' : 'last price', '', {to: S0, dec: 2}),
    kp('Median at horizon', fmt(sm.median), `${sgn((sm.median / S0 - 1) * 100, 1)}% vs start`, 'k-blue', {to: sm.median, dec: 2}),
    kp('Likely range (5-95%)', `${fmt(p.p5, 1)} - ${fmt(p.p95, 1)}`, `until ${R.times[R.times.length - 1]}`),
    kp('Probability of loss', pct(k.prob_loss * 100, 1), 'paths ending below start', k.prob_loss > .5 ? 'k-down' : '', {to: k.prob_loss * 100, dec: 1, suffix: '%'}),
    kp('VaR 95%', pct(k.levels['95'].var_pct, 1), 'of the start price', 'k-down', {to: k.levels['95'].var_pct, dec: 1, suffix: '%'}), kp('Volatility used', pct(P.sigma * 100), `${P.tf} bars, ${P.n_sims.toLocaleString()} sims`, 'k-blue', {to: P.sigma * 100, dec: 2, suffix: '%'}));
  const defs = [['optimistic', 'opt', 'Optimistic \u00B7 95th percentile', 'Only about 5% of simulated paths finish higher.'], ['central', 'cen', 'Central \u00B7 median', 'Half of simulated paths finish above, half below.'], ['pessimistic', 'pes', 'Pessimistic \u00B7 5th percentile', 'About 5% of simulated paths finish lower.']];
  $('scen').replaceChildren(...defs.map(d => { const s = R.scenarios[d[0]]; const c = el('div', 'sc ' + d[1]);
    c.append(el('div', 't', d[2]), el('div', 'p', fmt(s.price)), el('div', 'd', `${s.change_pct >= 0 ? '\u25B2' : '\u25BC'} ${sgn(s.change_pct, 1)}% (${sgn(s.change)})`), el('div', 'tiny muted', d[3] + ' A hypothetical outcome, not a forecast.')); return c; }));
  const e = R.histogram.edges, c = R.histogram.counts, mid = c.map((_, i) => (e[i] + e[i + 1]) / 2), w = e[1] - e[0];
  const vl = (v, col, dash) => ({type: 'line', x0: v, x1: v, y0: 0, y1: 1, yref: 'paper', line: {color: col, width: 1.5, dash}});
  Plotly.react('chDist', [{x: mid, y: c, type: 'bar', width: w, marker: {color: mid.map(m => m < S0 ? rgba('#f87171', .85) : rgba('#2dd4bf', .85))}}],
    layout({xaxis: ax('Final price (red = below start)'), yaxis: ax('Paths'), hovermode: 'closest', shapes: [vl(S0, css('--text'), 'dot'), vl(p.p5, dn, 'dash'), vl(p.p50, bl, 'dash'), vl(p.p95, up, 'dash')]}), cfg);
  const rows = [['Mean', sm.mean], ['Median', sm.median], ['Minimum', sm.min], ['Maximum', sm.max], ['5th percentile', p.p5], ['25th percentile', p.p25], ['50th percentile', p.p50], ['75th percentile', p.p75], ['95th percentile', p.p95]];
  const t = el('table', 'tbl'); rows.forEach(rw => { const tr = t.insertRow(); tr.insertCell().textContent = rw[0]; const td = tr.insertCell(); td.className = 'r'; td.textContent = fmt(rw[1]); }); $('sumTbl').replaceChildren(t);
  Plotly.react('chGauge', [{type: 'indicator', mode: 'gauge+number', value: k.prob_loss * 100, number: {suffix: '%', valueformat: '.1f', font: {color: css('--text')}},
    gauge: {axis: {range: [0, 100]}, bar: {color: css('--text'), thickness: .22}, bgcolor: 'rgba(0,0,0,0)', borderwidth: 0,
      steps: [{range: [0, 30], color: rgba('#34d399', .45)}, {range: [30, 50], color: rgba('#fbbf24', .45)}, {range: [50, 100], color: rgba('#f87171', .45)}]}}],
    {paper_bgcolor: 'rgba(0,0,0,0)', font: {color: css('--text')}, margin: {l: 24, r: 24, t: 20, b: 10}}, cfg);
  const g = el('div', 'risk-grid');
  Object.entries(k.levels).forEach(([l, v]) => {
    g.append(kp(`VaR ${l}%`, `${pct(v.var_pct)} (${fmt(v.var_amount)})`, `In ${100 - l}% of simulations the loss was at least this large.`, 'k-down'));
    g.append(kp(`Expected Shortfall ${l}%`, `${pct(v.es_pct)} (${fmt(v.es_amount)})`, 'Average loss across those worst-case simulations.', 'k-down')); });
  $('risk').replaceChildren(g);
}

// ---------------- backtest ----------------
async function runBacktest() {
  busy('Running walk-forward backtest...');
  try {
    BT = await api(`/api/backtest?id=${enc(S.id)}&horizon=${$('btH').querySelector('.on').dataset.v}&window_years=${$('btW').querySelector('.on').dataset.v}&step=5`); drawBacktest();
  } catch (e) { alertMsg(e.message); } finally { busy(false); }
}
function drawBacktest() {
  if (!BT) return; const o = $('btOut'); o.replaceChildren();
  const kp = (l, v, s, cls) => { const d = el('div', 'kpi ' + (cls || '')); d.append(el('div', 'l', l), el('div', 'v', v), el('div', 's', s)); return d; };
  const good = BT.coverage_90 >= 0.85, kk = el('div', 'kpis');
  kk.append(kp('90% range coverage', pct(BT.coverage_90 * 100, 1), 'target 90%', good ? '' : 'k-down'), kp('50% range coverage', pct(BT.coverage_50 * 100, 1), 'target 50%', 'k-blue'),
    kp('Forecasts tested', BT.n_tests.toLocaleString(), `${BT.horizon}-day horizon`), kp('Average 5-95% width', pct(BT.avg_width_pct, 1), 'of price'));
  const note = el('p', 'small', good ? 'The predicted ranges captured the real price about as often as promised on this history.' : 'The real price left the predicted 5-95% range clearly more than 10% of the time, so on this history the ranges were too narrow (for example because volatility changed or returns have fat tails). One run is noisy by about 2 points; try other horizons and windows before drawing conclusions.');
  const grid = el('div', 'two'); const a = el('div', 'chart sm'); a.id = 'chCal'; const b = el('div', 'chart sm'); b.id = 'chBt'; grid.append(a, b); o.append(kk, note, grid);
  Plotly.react('chCal', [{x: [0, 100], y: [0, 100], mode: 'lines', name: 'Perfect', line: {dash: 'dot', color: css('--muted')}},
    {x: BT.calibration.map(c => c.nominal * 100), y: BT.calibration.map(c => c.empirical * 100), mode: 'lines+markers', name: 'Model', line: {color: css('--accent')}}],
    layout({xaxis: ax('Predicted probability price is below quantile (%)'), yaxis: ax('Actual (%)'), hovermode: 'closest'}), cfg);
  const d = BT.series;
  Plotly.react('chBt', [{x: d.map(s => s.date), y: d.map(s => s.p95), mode: 'lines', line: {width: 0}, showlegend: false, hoverinfo: 'skip'},
    {x: d.map(s => s.date), y: d.map(s => s.p5), mode: 'lines', line: {width: 0}, fill: 'tonexty', fillcolor: rgba('#2dd4bf', 0.2), name: 'Predicted 5-95%'},
    {x: d.map(s => s.date), y: d.map(s => s.real), mode: 'markers', marker: {size: 4, color: d.map(s => (s.real < s.p5 || s.real > s.p95) ? css('--down') : css('--text'))}, name: 'Real price (red = outside)'}],
    layout({yaxis: ax('Price')}), cfg);
}

// ---------------- dataset / stats / data tab ----------------
function renderStats() {
  const st = DS.stats, rows = [['Average daily return', pct(st.avg_daily_return * 100, 4)], ['Annualized return', pct(st.annualized_return * 100)], ['Daily volatility', pct(st.daily_volatility * 100, 3)],
    ['Annualized volatility', pct(st.annualized_volatility * 100)], ['Minimum close', fmt(st.min_close)], ['Maximum close', fmt(st.max_close)], ['Mean close', fmt(st.mean_close)],
    ['Estimated GBM drift \u03BC', pct(st.gbm_mu * 100)], ['Estimated from', st.window_years ? `last ${st.window_years}Y (${st.window_rows} days)` : `all ${st.window_rows} days`]];
  const t = el('table', 'tbl'); rows.forEach(r => { const tr = t.insertRow(); tr.insertCell().textContent = r[0]; const td = tr.insertCell(); td.className = 'r'; td.textContent = r[1]; }); $('stats').replaceChildren(t);
}
function renderTable(tbl, cols, rows) {
  tbl.replaceChildren(); const h = tbl.createTHead().insertRow(); cols.forEach(c => { const th = document.createElement('th'); th.textContent = c; h.append(th); });
  const b = tbl.createTBody(); rows.forEach(r => { const tr = b.insertRow(); cols.forEach(c => { const v = r[c]; tr.insertCell().textContent = v == null ? '-' : (typeof v === 'number' ? fmt(v, c === 'Volume' || c === 'ticks' || c === 'daily_rows' ? 0 : 2) : v); }); });
}
async function renderData() {
  renderTable($('tbl'), ['Date', 'Open', 'High', 'Low', 'Close', 'Volume'], DS.table);
  try { const s = await api('/api/status'); renderTable($('dbTbl'), ['symbol', 'daily_rows', 'first', 'last', 'years', 'ticks'], s.symbols); } catch (e) { /* optional */ }
}

function setTf(tf) {
  S.tf = tf; S.steps = (CONF.default_steps || {})[tf] || 21; $('steps').value = S.steps; $('stepUnit').textContent = UNIT[tf]; setSeg('tfSeg', 't', tf);
  const ch = $('chips'); ch.replaceChildren(); (CHIPS[tf] || []).forEach(n => { const b = el('button', n === S.steps ? 'on' : '', String(n)); b.type = 'button'; b.onclick = () => { $('steps').value = n; chipState(); schedule(); }; ch.append(b); });
}
const chipState = () => document.querySelectorAll('#chips button').forEach(b => b.classList.toggle('on', b.textContent === $('steps').value));
function tfAvailability() { document.querySelectorAll('#tfSeg button').forEach(b => { b.disabled = isIntra(b.dataset.t) && !(isPSX() || S.id === 'sample'); }); }

async function selectDataset(id, pre) {
  S.id = id; FC = null; LAST = null; BARS = null; BT = null; $('btOut').replaceChildren(); $('pdfBtn').disabled = true;
  if (!isPSX() && S.id !== 'sample' && isIntra(S.tf)) setTf('1D');
  tfAvailability(); renderMarket(MKT); busy('Loading data...');
  try { DS = pre || await api(`/api/dataset?id=${enc(id)}&window=${S.cal}`); renderStats(); renderData(); }
  catch (e) { DS = null; alertMsg(e.message); }
  renderHeader(); busy(false);
  await loadBars(); if (window.Anim) window.Anim.wipe($('chMain')); if (DS) await runForecast();
  return !!DS;
}

// ---------------- events ----------------
document.querySelectorAll('#tabs .tab').forEach(b => b.onclick = () => {
  document.querySelectorAll('#tabs .tab').forEach(x => x.classList.toggle('on', x === b));
  document.querySelectorAll('.panel').forEach(p => p.classList.toggle('hidden', p.id !== 'tab-' + b.dataset.tab));
  document.querySelectorAll('#tab-' + b.dataset.tab + ' .chart').forEach(c => { try { Plotly.Plots.resize(c); } catch (e) { /* hidden */ } });
});
document.querySelectorAll('#periodSeg button').forEach(b => b.onclick = async () => {      // 1Y / 3Y / 5Y / 10Y / All: statistics, estimation window and chart range
  const y = +b.dataset.y; S.cal = y; setSeg('periodSeg', 'y', y); setSeg('calib', 'y', y); const per = {'1D': 252, '1W': 52, '1M': 12}[S.tf];
  if (per) { S.limit = y ? y * per : 0; setSeg('limSeg', 'l', S.limit); } if (!DS) return; $('useEst').checked = true;
  try { DS = await api(`/api/dataset?id=${enc(S.id)}&window=${S.cal}`); renderStats(); } catch (e) { alertMsg(e.message); }
  await loadBars(); if (window.Anim) window.Anim.wipe($('chMain')); runForecast();
});
document.querySelectorAll('#limSeg button').forEach(b => b.onclick = () => { S.limit = +b.dataset.l; setSeg('limSeg', 'l', S.limit); loadBars(); });
document.querySelectorAll('#ctype button').forEach(b => b.onclick = () => { if (b.disabled) return; S.ctype = b.dataset.c; setSeg('ctype', 'c', S.ctype); drawMain(); });
$('smaT').onchange = e => { S.sma = e.target.checked; drawMain(); }; $('volT').onchange = e => { S.vol = e.target.checked; drawMain(); }; $('fcT').onchange = e => { S.fc = e.target.checked; drawMain(); };
document.querySelectorAll('#calib button').forEach(b => b.onclick = async () => { S.cal = +b.dataset.y; setSeg('calib', 'y', S.cal); setSeg('periodSeg', 'y', S.cal); if (!DS) return; $('useEst').checked = true; DS = await api(`/api/dataset?id=${enc(S.id)}&window=${S.cal}`); renderStats(); runForecast(); });
$('steps').oninput = () => { chipState(); schedule(); }; $('seed').oninput = schedule;
['mu', 'sigma'].forEach(id => $(id).oninput = () => { $('useEst').checked = false; schedule(); }); $('s0').oninput = () => { $('useLive').checked = false; schedule(); };
$('useEst').onchange = schedule; $('useLive').onchange = schedule; $('runBtn').onclick = runForecast;
document.querySelectorAll('#btH button, #btW button').forEach(b => b.onclick = () => { b.parentElement.querySelectorAll('button').forEach(x => x.classList.toggle('on', x === b)); });
$('btRun').onclick = runBacktest;
$('syncBtn').onclick = async () => {
  if (!isPSX()) return alertMsg('Select a PSX stock first.', 'warn'); busy('Downloading history...');
  try { const r = await api('/api/sync', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({symbol: S.id.slice(4)})}); alertMsg(`${r.symbol}: ${r.rows} rows, ${r.years} years from ${r.source}`, 'ok'); await selectDataset(S.id); }
  catch (e) { alertMsg(e.message); } finally { busy(false); }
};
$('pdfBtn').onclick = async () => {
  if (!LAST) return; busy('Building PDF...');
  try {
    const p = LAST.params;
    const r = await fetch(API + '/api/report', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({dataset_id: S.id, tf: p.tf, steps: p.steps, n_sims: p.n_sims, seed: p.seed, s0: p.s0, mu: p.mu, sigma: p.sigma, window_years: S.cal})});
    if (!r.ok) throw new Error((await r.json()).error || 'Report failed');
    const a = el('a'); a.href = URL.createObjectURL(await r.blob()); a.download = 'stock_scenario_report.pdf'; a.click(); alertMsg('PDF report downloaded.', 'ok');
  } catch (e) { alertMsg(e.message); } finally { busy(false); }
};
$('otherSel').onchange = e => { if (e.target.value) selectDataset(e.target.value); };
$('csvFile').onchange = async ev => {
  const f = ev.target.files[0]; if (!f) return; const fd = new FormData(); fd.append('file', f); busy('Validating CSV...');
  try { const d = await api('/api/upload', {method: 'POST', body: fd}); const o = el('option', '', 'Uploaded: ' + f.name.slice(0, 40)); o.value = d.info.id; $('otherSel').append(o); $('otherSel').value = d.info.id; busy(false); await selectDataset(d.info.id, d); alertMsg('CSV uploaded and validated.', 'ok'); }
  catch (e) { alertMsg(e.message); } finally { busy(false); ev.target.value = ''; }
};
$('themeBtn').onclick = () => { const t = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark'; document.documentElement.dataset.theme = t; localStorage.setItem('theme', t); drawMain(); if (LAST) renderForecast(LAST); drawBacktest(); };

// ---------------- start ----------------
async function init() {
  try { CONF = await api('/api/stocks'); } catch (e) { alertMsg('Cannot reach the backend API: ' + e.message); return; }
  const seg = $('tfSeg'); CONF.timeframes.forEach(t => { const b = el('button', '', t); b.type = 'button'; b.dataset.t = t; b.onclick = () => { if (b.disabled) return; setTf(t); loadBars(); if (DS) runForecast(); }; seg.append(b); });
  const ns = $('nsims'); CONF.sim_counts.forEach(n => { const b = el('button', n === S.n ? 'on' : '', n.toLocaleString()); b.type = 'button'; b.dataset.n = n; b.onclick = () => { S.n = n; setSeg('nsims', 'n', n); schedule(); }; ns.append(b); });
  setTf('1D');
  setInterval(() => { $('clock').textContent = new Date().toLocaleTimeString('en-GB', {timeZone: 'Asia/Karachi'}) + ' PKT'; }, 1000);
  await refreshMarket();
  if (!(await selectDataset('psx:MEBL'))) await selectDataset('sample');
  setInterval(async () => {
    if (document.hidden) return; const old = LIVE && LIVE.price; await refreshMarket();
    if (isPSX()) { await loadBars(); if (LIVE && old != null && LIVE.price !== old) $('runBtn').classList.add('pulse'); }
  }, 30000);
}
init();
})();
