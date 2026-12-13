// Console drawer shared by both viewer pages: shows server warnings/errors and reports browser errors to the server log.
(() => {
  // Never throws or logs on failure, so reporting an error can't cause another report.
  const send = (level, msg, tb) => {
    try { fetch('/api/log', { method: 'POST', body: JSON.stringify({ level, msg: String(msg), tb: tb || '' }) }).catch(() => {}); } catch (_) {}
  };
  addEventListener('error', e => send('error', `${e.message} (${(e.filename || '').split('/').pop()}:${e.lineno})`, e.error && e.error.stack));
  addEventListener('unhandledrejection', e => send('error', `Unhandled promise rejection: ${(e.reason && e.reason.message) || e.reason}`, e.reason && e.reason.stack));
  for (const lvl of ['error', 'warn']) {
    const orig = console[lvl].bind(console);
    console[lvl] = (...a) => { orig(...a); send(lvl === 'error' ? 'error' : 'warning', a.map(x => (x && x.stack) || (typeof x === 'object' ? JSON.stringify(x) : x)).join(' ')); };
  }

  const css = document.createElement('style');
  css.textContent = `
    #cons-btn { position: fixed; left: 50%; bottom: 4px; transform: translateX(-50%); z-index: 50; padding: 2px 10px; font: 12px system-ui, sans-serif;
      background: #2a2a30; color: #ddd; border: 1px solid #444; border-radius: 10px; cursor: pointer; opacity: .85; }
    #cons-btn.bad { background: #5a1d28; border-color: #a33; color: #fff; opacity: 1; }
    #cons { position: fixed; left: 0; right: 0; bottom: 0; height: 240px; z-index: 49; background: #15151a; color: #ddd; border-top: 1px solid #444;
      display: none; flex-direction: column; font: 12px ui-monospace, Consolas, monospace; }
    #cons.open { display: flex; }
    #cons .bar { display: flex; gap: 8px; align-items: center; padding: 4px 8px; background: #22222a; font-family: system-ui, sans-serif; }
    #cons .bar button { font: inherit; background: #2a2a30; color: #ddd; border: 1px solid #444; border-radius: 4px; padding: 1px 8px; cursor: pointer; }
    #cons .bar .file { flex: 1; color: #889; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    #cons .list { flex: 1; overflow: auto; padding: 4px 8px; }
    #cons .e { padding: 2px 0; border-bottom: 1px solid #25252c; white-space: pre-wrap; word-break: break-word; }
    #cons .e .t { color: #778; } #cons .e .src { color: #89a; }
    #cons .ERROR, #cons .CRITICAL { color: #ff8a8a; } #cons .WARNING { color: #f0c36a; }
    #cons details pre { margin: 2px 0 4px 12px; color: #aab; }`;
  document.head.append(css);

  const btn = Object.assign(document.createElement('button'), { id: 'cons-btn', textContent: 'Console', title: 'Server and browser errors' });
  const box = document.createElement('div'); box.id = 'cons';
  box.innerHTML = `<div class="bar"><b>Console</b><span class="file"></span>
    <button id="cons-copy">Copy</button><button id="cons-clear">Clear</button><button id="cons-close">Close</button></div><div class="list"></div>`;
  document.body.append(btn, box);
  const list = box.querySelector('.list');
  let last = 0, unseen = 0, all = [];

  const fmt = t => new Date(t * 1000).toLocaleTimeString();
  function add(e) {
    all.push(e);
    const d = document.createElement('div'); d.className = `e ${e.level}`;
    const head = `<span class="t">${fmt(e.t)}</span> <span class="src">[${e.level} ${e.source}]</span> `;
    const esc = s => s.replace(/[&<>]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]));
    d.innerHTML = head + esc(e.msg) + (e.tb ? `<details><summary>traceback</summary><pre>${esc(e.tb)}</pre></details>` : '');
    const stick = list.scrollTop + list.clientHeight >= list.scrollHeight - 8;
    list.append(d); if (stick) list.scrollTop = list.scrollHeight;
  }
  function badge() {
    btn.textContent = unseen ? `Console (${unseen})` : 'Console';
    btn.classList.toggle('bad', unseen > 0);
  }
  async function poll() {
    try {
      const j = await (await fetch(`/api/log?since=${last}`)).json();
      box.querySelector('.file').textContent = `log file: ${j.file}`;
      for (const e of j.entries) { add(e); last = e.id; if (!box.classList.contains('open')) unseen++; }
      if (j.entries.length) badge();
    } catch (_) { /* server gone: nothing to show */ }
  }
  btn.onclick = () => { box.classList.toggle('open'); if (box.classList.contains('open')) { unseen = 0; badge(); list.scrollTop = list.scrollHeight; } };
  box.querySelector('#cons-close').onclick = () => box.classList.remove('open');
  box.querySelector('#cons-clear').onclick = async () => { await fetch('/api/log', { method: 'DELETE' }); list.innerHTML = ''; all = []; unseen = 0; badge(); };
  box.querySelector('#cons-copy').onclick = () => navigator.clipboard.writeText(all.map(e => `${fmt(e.t)} [${e.level} ${e.source}] ${e.msg}${e.tb ? '\n' + e.tb : ''}`).join('\n'));
  poll(); setInterval(poll, 2000);
})();
