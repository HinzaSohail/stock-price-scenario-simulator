// Small, dependency-free animation helpers shared by both pages. Everything works with animations switched off.
window.Anim = (() => {
  const reduced = window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches;
  let on = localStorage.getItem('anim') !== 'off' && !reduced, io = null;
  const apply = () => document.body && document.body.classList.toggle('anim-off', !on);
  const ease = t => 1 - Math.pow(1 - t, 3);
  const fmtNum = (v, o) => (o.sign && v > 0 ? '+' : '') + (o.prefix || '') + Number(v).toLocaleString(undefined, {minimumFractionDigits: o.dec ?? 2, maximumFractionDigits: o.dec ?? 2}) + (o.suffix || '');

  function countUp(el, to, o = {}) {                       // smooth count-up from the previously shown value
    if (to == null || isNaN(to)) { el.textContent = '-'; return; }
    const from = parseFloat(el.dataset.v), start = isNaN(from) ? 0 : from, ms = o.ms || 700; el.dataset.v = to;
    if (!on || start === to) { el.textContent = fmtNum(to, o); return; }
    const t0 = performance.now();
    (function step(t) { const k = Math.min(1, (t - t0) / ms); el.textContent = fmtNum(start + (to - start) * ease(k), o); if (k < 1) requestAnimationFrame(step); else el.textContent = fmtNum(to, o); })(t0);
  }
  function reveal(root) {                                  // fade/slide sections in when they scroll into view
    const nodes = [...(root || document).querySelectorAll('.reveal:not(.in)')];
    if (!on || !('IntersectionObserver' in window)) { nodes.forEach(n => n.classList.add('in')); return; }
    io = io || new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { e.target.classList.add('in'); io.unobserve(e.target); } }), {threshold: 0.08});
    nodes.forEach(n => io.observe(n));
  }
  const stagger = (nodes, step = 60) => nodes.forEach((n, i) => { n.style.animationDelay = (on ? i * step : 0) + 'ms'; });
  const wipe = el => { if (!on || !el) return; el.classList.remove('wipe'); void el.offsetWidth; el.classList.add('wipe'); };

  const VIZ = {
    data: '<div class="pbar"><i></i></div>',
    sim: '<div class="simviz"><i></i><i></i><i></i><i></i><i></i></div>',
    gnn: '<svg class="gviz" width="220" height="110" viewBox="0 0 220 110"><g stroke="currentColor" fill="none" stroke-width="1.5">' +
         '<line x1="30" y1="55" x2="80" y2="20"/><line x1="30" y1="55" x2="80" y2="90"/><line x1="80" y1="20" x2="140" y2="55"/><line x1="80" y1="90" x2="140" y2="55"/>' +
         '<line x1="80" y1="20" x2="80" y2="90"/><line x1="140" y1="55" x2="195" y2="25"/><line x1="140" y1="55" x2="195" y2="88"/></g>' +
         '<g fill="currentColor"><circle cx="30" cy="55" r="8"/><circle cx="80" cy="20" r="8"/><circle cx="80" cy="90" r="8"/><circle cx="140" cy="55" r="9"/><circle cx="195" cy="25" r="7"/><circle cx="195" cy="88" r="7"/></g></svg>'};
  function loading(mode, text) {
    const box = document.getElementById('loading'); if (!box) return;
    box.className = 'loading mode-' + mode;
    const v = document.getElementById('loadViz'); if (v) v.innerHTML = VIZ[mode] || '';
    document.getElementById('loadTxt').textContent = text || 'Working...';
  }
  const done = () => { const b = document.getElementById('loading'); if (b) b.classList.add('hidden'); };
  function setOn(v) { on = v; localStorage.setItem('anim', v ? 'on' : 'off'); apply(); }
  document.addEventListener('DOMContentLoaded', () => { apply(); const t = document.getElementById('animBtn'); if (t) { t.textContent = on ? 'Motion: on' : 'Motion: off'; t.onclick = () => { setOn(!on); t.textContent = on ? 'Motion: on' : 'Motion: off'; }; } });
  return {get on() { return on; }, setOn, countUp, reveal, stagger, wipe, loading, done};
})();
