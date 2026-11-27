/* =====================================================================
 * app.js — 화면(UI) 연결
 * ---------------------------------------------------------------------
 * 데이터 패널, LM Studio 연결 설정, 대화창, 결과 카드(그래프·표)를 그린다.
 * ===================================================================== */
(function (DN) {
  'use strict';

  /* ★ 본인 정보로 바꾸세요 (표제란 '작성' 칸에 표시됩니다) */
  const AUTHOR = '조선해양공학과 2229257 이민호';

  const $ = (s) => document.querySelector(s);
  const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const el = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html !== undefined) e.innerHTML = html; return e; };
  const log = $('#log');
  let busy = false;

  /* ------------------------------------------------------------ 설정 저장 */
  const STORE = 'data-navigator-settings';
  function loadSettings() {
    try { Object.assign(DN.llm.config, JSON.parse(localStorage.getItem(STORE) || '{}')); } catch (e) { /* 저장소 사용 불가 시 기본값 */ }
  }
  function saveSettings() {
    try { localStorage.setItem(STORE, JSON.stringify(DN.llm.config)); } catch (e) { /* 무시 */ }
  }

  /* ------------------------------------------------------------ 간단한 마크다운 → HTML (LLM 답변 표시용) */
  function md(src) {
    const inline = (s) => esc(s)
      .replace(/`([^`]+)`/g, '<code>$1</code>')
      .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
      .replace(/(^|[^*\w])\*([^*\n]+)\*(?!\w)/g, '$1<em>$2</em>');
    const lines = String(src || '').replace(/\r/g, '').split('\n');
    let html = '', i = 0;
    const isTableRow = (l) => /^\s*\|.*\|\s*$/.test(l);
    while (i < lines.length) {
      const l = lines[i];
      if (/^\s*```/.test(l)) {
        const buf = []; i++;
        while (i < lines.length && !/^\s*```/.test(lines[i])) buf.push(lines[i++]);
        i++; html += `<pre><code>${esc(buf.join('\n'))}</code></pre>`; continue;
      }
      if (isTableRow(l) && i + 1 < lines.length && /^\s*\|?\s*:?-{2,}/.test(lines[i + 1])) {
        const cells = (r) => r.trim().replace(/^\||\|$/g, '').split('|').map((c) => inline(c.trim()));
        let t = '<table><thead><tr>' + cells(l).map((c) => `<th>${c}</th>`).join('') + '</tr></thead><tbody>';
        i += 2;
        while (i < lines.length && isTableRow(lines[i])) t += '<tr>' + cells(lines[i++]).map((c) => `<td>${c}</td>`).join('') + '</tr>';
        html += t + '</tbody></table>'; continue;
      }
      const h = l.match(/^\s*(#{1,6})\s+(.*)/);
      if (h) { html += `<h4>${inline(h[2])}</h4>`; i++; continue; }
      if (/^\s*([-*•])\s+/.test(l)) {
        let t = '<ul>';
        while (i < lines.length && /^\s*([-*•])\s+/.test(lines[i])) t += `<li>${inline(lines[i++].replace(/^\s*[-*•]\s+/, ''))}</li>`;
        html += t + '</ul>'; continue;
      }
      if (/^\s*\d+[.)]\s+/.test(l)) {
        let t = '<ol>';
        while (i < lines.length && /^\s*\d+[.)]\s+/.test(lines[i])) t += `<li>${inline(lines[i++].replace(/^\s*\d+[.)]\s+/, ''))}</li>`;
        html += t + '</ol>'; continue;
      }
      if (/^\s*(-{3,}|\*{3,})\s*$/.test(l)) { html += '<hr>'; i++; continue; }
      if (!l.trim()) { i++; continue; }
      const para = [inline(lines[i++])]; // 최소 한 줄은 소비 (스트리밍 중 미완성 표 등으로 무한 반복 방지)
      while (i < lines.length && lines[i].trim() && !/^\s*(```|#{1,6}\s|[-*•]\s|\d+[.)]\s)/.test(lines[i]) && !isTableRow(lines[i])) para.push(inline(lines[i++]));
      html += `<p>${para.join('<br>')}</p>`;
    }
    return html;
  }

  /* ------------------------------------------------------------ 스크롤 */
  function scrollDown(force) {
    const near = log.scrollHeight - log.scrollTop - log.clientHeight < 160;
    if (force || near) log.scrollTop = log.scrollHeight;
  }

  /* ------------------------------------------------------------ 결과 카드 그리기 */
  function renderBlocks(blocks) {
    const wrap = el('div', 'tool-body');
    for (const b of blocks || []) {
      if (b.type === 'equation') {
        wrap.append(el('div', 'eq', `<span class="eq-text">${esc(b.text)}</span>${b.note ? `<span class="eq-note">${esc(b.note)}</span>` : ''}`));
      } else if (b.type === 'metrics') {
        wrap.append(el('dl', 'metrics', b.items.map(([k, v]) => `<div><dt>${esc(k)}</dt><dd>${esc(v)}</dd></div>`).join('')));
      } else if (b.type === 'chart') {
        const fig = el('figure', 'fig', b.svg);
        const cap = el('figcaption', '', `<span>${esc(b.caption || '')}</span>`);
        const btn = el('button', 'link-btn', 'PNG로 저장');
        btn.type = 'button';
        btn.addEventListener('click', () => savePng(fig.querySelector('svg')));
        cap.append(btn);
        fig.append(cap);
        wrap.append(fig);
      } else if (b.type === 'table') {
        wrap.append(el('table', 'tbl', `<thead><tr>${b.head.map((h) => `<th>${esc(h)}</th>`).join('')}</tr></thead><tbody>${b.rows.map((r) => `<tr${r.includes('선택') ? ' class="pick"' : ''}>${r.map((c) => `<td>${esc(c)}</td>`).join('')}</tr>`).join('')}</tbody>`));
      } else if (b.type === 'note') {
        wrap.append(el('p', 'note', esc(b.text)));
      }
    }
    return wrap;
  }

  /** 그래프(SVG) → PNG 파일로 저장 (노션·보고서에 붙여넣기 좋게 2배 해상도) */
  function savePng(svg) {
    const xml = new XMLSerializer().serializeToString(svg);
    const vb = svg.viewBox.baseVal, scale = 2;
    const img = new Image();
    img.onload = () => {
      const c = document.createElement('canvas');
      c.width = vb.width * scale; c.height = vb.height * scale;
      const ctx = c.getContext('2d');
      ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, c.width, c.height);
      ctx.drawImage(img, 0, 0, c.width, c.height);
      c.toBlob((blob) => {
        const a = document.createElement('a');
        a.href = URL.createObjectURL(blob);
        a.download = (svg.getAttribute('aria-label') || 'chart').replace(/[\\/:*?"<>|]/g, '_') + '.png';
        document.body.append(a); a.click(); a.remove();
        setTimeout(() => URL.revokeObjectURL(a.href), 3000);
      });
    };
    img.src = 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(xml);
  }

  const argText = (args) => Object.entries(args || {})
    .filter(([, v]) => v !== undefined && v !== null && v !== '')
    .map(([k, v]) => `${k}=${Array.isArray(v) ? `[${v.slice(0, 6).join(', ')}${v.length > 6 ? ', …' : ''}]` : typeof v === 'object' ? JSON.stringify(v) : v}`)
    .join(', ');

  /* ------------------------------------------------------------ 대화 한 턴 */
  function makeTurn(box) {
    return {
      botText() {
        const b = el('div', 'bot waiting');
        b.textContent = '답변을 기다리는 중';
        box.append(b);
        scrollDown();
        const body = el('div', 'bot-body');
        let think = null, started = false;
        const start = () => { if (!started) { started = true; b.classList.remove('waiting'); b.textContent = ''; b.append(body); } };
        const setThink = (r, live) => {
          if (!r) return;
          start();
          if (!think) { think = el('details', 'think', '<summary></summary><div></div>'); b.insertBefore(think, body); }
          think.querySelector('summary').textContent = live ? '생각하는 중…' : '생각 과정 보기';
          think.querySelector('div').textContent = r;
        };
        return {
          stream({ reasoning, answer }) { start(); if (reasoning) setThink(reasoning, !answer); body.innerHTML = md(answer); scrollDown(); },
          reasoning(r) { setThink(r, true); scrollDown(); },
          done(content, reasoning) {
            if (!content && !reasoning) { b.remove(); return; }
            start();
            if (reasoning) setThink(reasoning, false);
            body.innerHTML = md(content || '');
            if (!content) body.remove();
            scrollDown();
          },
        };
      },
      toolCard(label, args) {
        const card = el('div', 'tool');
        const head = el('div', 'tool-head', `<span class="run">프로그램 실행</span><b>${esc(label)}</b><code>${esc(argText(args) || '기본 설정')}</code>`);
        card.append(head);
        box.append(card);
        scrollDown();
        let prog = null;
        return {
          progress(p) {
            if (!prog) { prog = el('div', 'progress', '<div class="bar"><i></i></div><span></span>'); card.append(prog); }
            prog.querySelector('i').style.width = `${Math.round((p.frac || 0) * 100)}%`;
            prog.querySelector('span').textContent = p.text || '';
            scrollDown();
          },
          result(res) {
            if (prog) prog.remove();
            head.querySelector('b').textContent = res.title || label;
            if (res.source) head.querySelector('code').insertAdjacentHTML('beforebegin', `<span class="src">${esc(res.source)}</span>`);
            card.append(renderBlocks(res.blocks));
            scrollDown();
          },
          error(msg) {
            if (prog) prog.remove();
            card.classList.add('failed');
            const body = el('div', 'tool-body');
            body.append(el('p', 'err-msg', esc(msg)));
            card.append(body);
            scrollDown();
          },
        };
      },
      note(text) { box.append(el('p', 'note', esc(text))); scrollDown(); },
      error(text) { box.append(el('p', 'err-msg', esc(text))); scrollDown(); },
      suggest(g, onClick) {
        const s = el('div', 'suggest', '<span>LLM이 프로그램을 실행하지 않았어요. 바로 실행하려면:</span>');
        const btn = el('button', 'chip', esc(g.label || '실행'));
        btn.type = 'button';
        btn.addEventListener('click', () => { s.remove(); onClick(); });
        s.append(btn);
        box.append(s);
        scrollDown();
      },
      finish() { box.querySelectorAll('.bot.waiting').forEach((b) => b.remove()); },
    };
  }

  const ui = {
    beginTurn(text) {
      const w = log.querySelector('.welcome');
      if (w) w.remove();
      const box = el('div', 'turn');
      log.append(box);
      if (text) {
        const u = el('div', 'msg-user');
        const p = el('p');
        p.textContent = text;
        u.append(p);
        box.append(u);
      }
      setBusy(true);
      scrollDown(true);
      return makeTurn(box);
    },
    refreshStatus,
    idle() { setBusy(false); },
  };

  function setBusy(b) {
    busy = b;
    const btn = $('#sendBtn');
    btn.textContent = b ? '중지' : '보내기';
    btn.classList.toggle('stop', b);
    log.setAttribute('aria-busy', String(b));
  }

  /* ------------------------------------------------------------ 첫 화면 */
  const PREV = 'https://skylee031218.github.io/regression-analyzer/';
  function renderWelcome() {
    const ds = DN.data.active();
    const w = el('section', 'welcome');
    w.innerHTML = `
      <h2>무엇을 분석할까요?</h2>
      <p>이번 학기에 만든 프로그램들을 채팅으로 운용합니다. 요청하면 LLM이 알맞은 프로그램을 골라 실행하고, 결과 그래프와 수치를 해석해 줍니다. 지금은 <b>${esc(ds.title)}</b>가 선택되어 있습니다.</p>
      <ol class="journey" aria-label="과제 흐름">
        <li><span>과제 1 · 9월</span><b>회귀 분석기</b><p>최소제곱법과 경사하강법으로 직선·곡선 회귀</p><a href="${PREV}" target="_blank" rel="noopener">이전 사이트</a></li>
        <li><span>과제 2 · 10월</span><b>인공신경망</b><p>MLP·역전파·Adam, 선체 단위 평가</p><a href="${PREV}" target="_blank" rel="noopener">이전 사이트</a></li>
        <li><span>과제 3 · 11월</span><b>LLM 대화창</b><p>LM Studio의 Qwen3를 웹에서 대화로 사용</p><a href="${PREV}llm-chat.html" target="_blank" rel="noopener">이전 사이트</a></li>
        <li class="now"><span>기말</span><b>Data Navigator</b><p>LLM이 과제 1·2 코드를 도구로 불러 실행</p><a href="guide.html">설명서</a></li>
      </ol>
      <p class="status-line" id="welcomeStatus"></p>`;
    log.append(w);
    refreshStatus();
  }

  /* ------------------------------------------------------------ 추천 질문 */
  const CHIPS = {
    yacht: ['배의 속도와 물의 저항을 선형회귀로 분석해줘', '곡선 차수를 자동으로 골라 회귀해줘', '6개 입력으로 저항을 예측하는 신경망을 만들어줘', '처음 보는 선체로 모델 비교해줘', 'Froude 수 0.35일 때 저항은?', '경사하강법이 뭐야?'],
  };
  function renderChips() {
    const ds = DN.data.active();
    const x = ds.defaults.x.split('_')[0], y = ds.defaults.y.split('_')[0];
    const o = ds.defaults.output.split('_')[0];
    const list = CHIPS[ds.name] || ['이 데이터의 기초 통계를 보여줘', `${DN.josa(x, '와/과')} ${DN.josa(y, '를/을')} 선형회귀로 분석해줘`, `${x}-${y} 관계에 맞는 비선형 모델을 골라줘`, `신경망으로 ${DN.josa(o, '를/을')} 예측해줘`, '세 모델 비교해줘'];
    const box = $('#chips');
    box.innerHTML = '';
    for (const q of [...list, '이 프로그램은 어떻게 만들었어?']) {
      const c = el('button', 'chip', esc(q));
      c.type = 'button';
      c.addEventListener('click', () => send(q));
      box.append(c);
    }
  }

  /* ------------------------------------------------------------ 데이터 패널 */
  function renderData() {
    const sel = $('#dsSelect');
    sel.innerHTML = DN.data.list().map((d) => `<option value="${esc(d.name)}"${d.name === DN.data.activeName ? ' selected' : ''}>${esc(d.title)}</option>`).join('');
    const ds = DN.data.active();
    $('#dsDesc').textContent = ds.description;
    const cols = ds.columns, show = Math.min(ds.n, 40);
    const role = (c) => (c === ds.defaults.x ? ' class="role-x" title="기본 x (입력)"' : c === ds.defaults.y ? ' class="role-y" title="기본 y (출력)"' : '');
    let t = `<table><thead><tr>${cols.map((c) => `<th${role(c)}>${esc(c)}</th>`).join('')}</tr></thead><tbody>`;
    for (let i = 0; i < show; i++) t += `<tr>${cols.map((c) => `<td>${esc(typeof ds.data[c][i] === 'number' ? DN.math.fmt(ds.data[c][i], 6) : ds.data[c][i] ?? '')}</td>`).join('')}</tr>`;
    t += '</tbody></table>';
    t += `<div class="preview-foot">${ds.n}행 × ${cols.length}열${ds.n > show ? ` (처음 ${show}행 표시)` : ''} · ${esc(ds.source)}</div>`;
    $('#preview').innerHTML = t;
    $('#tbData').textContent = `${ds.title} · ${ds.n}행`;
    renderChips();
  }

  async function importText(text, title) {
    const ds = DN.data.addFromText(text, title);
    const turn = ui.beginTurn(null);
    turn.note(`'${ds.title}' 데이터를 불러왔습니다: ${ds.n}행, 숫자 열 ${ds.numeric.join(', ')}. 기본 x = ${ds.defaults.x}, y = ${ds.defaults.y}`);
    turn.finish();
    setBusy(false);
  }

  async function importFile(file) {
    try { await importText(await DN.data.readFile(file), file.name); }
    catch (e) {
      const turn = ui.beginTurn(null);
      turn.error(`'${file.name}'을(를) 불러오지 못했습니다: ${e.message}`);
      setBusy(false);
    }
  }

  /* ------------------------------------------------------------ 연결 상태 */
  function refreshStatus() {
    const c = DN.llm.config;
    const dot = $('#tbServer .dot'), txt = $('#tbServer .tb-server-text');
    dot.className = 'dot ' + (c.offline ? 'rule' : DN.llm.connected ? 'ok' : 'off');
    txt.textContent = c.offline ? '규칙 모드' : DN.llm.connected ? '연결됨' : '연결 안 됨';
    $('#tbModel').textContent = c.offline ? 'LLM 사용 안 함' : DN.llm.connected ? (c.model || '모델 없음') : '—';
    $('#tbModel').title = c.model || '';

    const ms = $('#modelSelect');
    ms.innerHTML = DN.llm.models.length
      ? DN.llm.models.map((m) => `<option value="${esc(m.id)}"${m.id === c.model ? ' selected' : ''}>${esc(m.id)}${m.loaded ? ' (로드됨)' : ''}</option>`).join('')
      : '<option value="">연결 후 선택</option>';

    const hint = c.offline
      ? '규칙 모드: 키워드로 요청을 파악해 프로그램을 실행합니다.'
      : DN.llm.connected ? `LM Studio의 ${c.model || '모델'}이(가) 답합니다.` : 'LM Studio에 연결되지 않으면 규칙 모드로 처리합니다.';
    $('#modeHint').textContent = hint;
    const ws = $('#welcomeStatus');
    if (ws) {
      ws.innerHTML = c.offline
        ? '지금은 <b>규칙 모드</b>입니다. LLM 없이 키워드로 프로그램을 실행합니다.'
        : DN.llm.connected
          ? `<b>LM Studio 연결됨</b> · ${esc(c.model || '')}`
          : 'LM Studio에 연결되어 있지 않습니다. 이 상태에서도 아래 추천 질문으로 프로그램을 실행해 볼 수 있습니다 (규칙 모드). 연결 방법은 왼쪽 "LM Studio 연결"에 있습니다.';
    }
  }

  async function checkConnection(showMsg = true) {
    const st = $('#connStatus');
    if (showMsg) { st.className = 'conn-status'; st.textContent = '연결 확인 중…'; }
    try {
      const list = await DN.llm.listModels();
      $('#baseUrl').value = DN.llm.config.baseUrl; // 1234/1235 자동으로 찾은 주소 표시
      saveSettings();
      st.className = 'conn-status ok';
      st.textContent = list.length ? `연결됨 · 모델 ${list.length}개 (${list.filter((m) => m.loaded).length}개 로드됨)` : '연결됐지만 모델이 없습니다. LM Studio에서 모델을 내려받아 로드하세요.';
    } catch (e) {
      st.className = 'conn-status err';
      st.textContent = e.message;
    }
    refreshStatus();
  }

  /* ------------------------------------------------------------ 보내기 */
  function send(text) {
    text = (text ?? $('#input').value).trim();
    if (!text || busy) return;
    $('#input').value = '';
    autosize();
    DN.agent.send(text, ui);
  }
  function autosize() { const t = $('#input'); t.style.height = 'auto'; t.style.height = Math.min(t.scrollHeight, 180) + 'px'; }

  /* ------------------------------------------------------------ 이벤트 연결 */
  function bind() {
    $('#composer').addEventListener('submit', (e) => { e.preventDefault(); if (busy) DN.agent.stop(); else send(); });
    $('#input').addEventListener('keydown', (e) => {
      // 한글 조합 중(isComposing)에는 Enter로 보내지 않는다
      if (e.key === 'Enter' && !e.shiftKey && !e.isComposing && e.keyCode !== 229) { e.preventDefault(); if (!busy) send(); }
    });
    $('#input').addEventListener('input', autosize);
    $('#clearBtn').addEventListener('click', () => {
      if (busy) DN.agent.stop();
      DN.agent.reset();
      log.innerHTML = '';
      renderWelcome();
    });

    $('#dsSelect').addEventListener('change', (e) => DN.data.setActive(e.target.value));
    $('#uploadBtn').addEventListener('click', () => $('#fileInput').click());
    $('#fileInput').addEventListener('change', (e) => { const f = e.target.files[0]; if (f) importFile(f); e.target.value = ''; });

    const dlg = $('#pasteDialog');
    $('#pasteBtn').addEventListener('click', () => { $('#pasteErr').textContent = ''; dlg.showModal(); $('#pasteText').focus(); });
    $('#pasteOk').addEventListener('click', async () => {
      try {
        DN.data.parseDelimited($('#pasteText').value); // 먼저 검사
        await importText($('#pasteText').value, $('#pasteName').value.trim() || '붙여넣은 데이터');
        $('#pasteText').value = '';
        dlg.close();
      } catch (e) { $('#pasteErr').textContent = e.message; }
    });

    // 끌어다 놓기
    let depth = 0;
    const overlay = $('#dropOverlay');
    const hasFiles = (e) => [...(e.dataTransfer?.types || [])].includes('Files');
    window.addEventListener('dragenter', (e) => { if (!hasFiles(e)) return; depth++; overlay.hidden = false; });
    window.addEventListener('dragleave', () => { depth = Math.max(0, depth - 1); if (!depth) overlay.hidden = true; });
    window.addEventListener('dragover', (e) => { if (hasFiles(e)) e.preventDefault(); });
    window.addEventListener('drop', (e) => {
      if (!hasFiles(e)) return;
      e.preventDefault(); depth = 0; overlay.hidden = true;
      const f = e.dataTransfer.files[0];
      if (f) importFile(f);
    });

    // 연결 설정
    const c = DN.llm.config;
    $('#baseUrl').value = c.baseUrl;
    $('#temp').value = c.temperature;
    $('#tempOut').textContent = c.temperature;
    $('#streamChk').checked = c.stream;
    $('#offlineChk').checked = c.offline;
    $('#baseUrl').addEventListener('change', (e) => { c.baseUrl = e.target.value.trim() || 'http://localhost:1234/v1'; DN.llm.connected = false; saveSettings(); checkConnection(); });
    $('#modelSelect').addEventListener('change', (e) => { c.model = e.target.value; saveSettings(); refreshStatus(); });
    $('#refreshBtn').addEventListener('click', () => checkConnection());
    $('#temp').addEventListener('input', (e) => { c.temperature = Number(e.target.value); $('#tempOut').textContent = c.temperature; saveSettings(); });
    $('#streamChk').addEventListener('change', (e) => { c.stream = e.target.checked; saveSettings(); });
    $('#offlineChk').addEventListener('change', (e) => { c.offline = e.target.checked; saveSettings(); refreshStatus(); if (!c.offline) checkConnection(); });

    // 모바일 패널
    const panel = $('#panel'), menu = $('#menuBtn');
    menu.addEventListener('click', () => { const o = panel.classList.toggle('open'); menu.setAttribute('aria-expanded', String(o)); });
    document.addEventListener('click', (e) => {
      if (panel.classList.contains('open') && !panel.contains(e.target) && !menu.contains(e.target)) { panel.classList.remove('open'); menu.setAttribute('aria-expanded', 'false'); }
    });
  }

  /* ------------------------------------------------------------ 시작 */
  function init() {
    loadSettings();
    DN.data.loadSamples();
    DN.data.onChange(renderData);
    $('#tbAuthor').textContent = AUTHOR;
    bind();
    renderData();
    renderWelcome();
    if (!DN.llm.config.offline) {
      checkConnection(false).then(() => { if (!DN.llm.connected) $('#connDetails').open = true; });
    }
    $('#input').focus();
  }

  DN.ui = { md, savePng };
  init();
})(window.DN = window.DN || {});
