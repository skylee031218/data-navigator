/* =====================================================================
 * chart.js — SVG 그래프 그리기 (외부 라이브러리 없음, 인터넷 없이 동작)
 * ---------------------------------------------------------------------
 * DN.chart.xy({ series: [...] })  → 산점도/선/잔차/막대 그래프 SVG 문자열
 * DN.chart.hbars({ items: [...] }) → 가로 막대 그래프 (변수 중요도 등)
 * ===================================================================== */
(function (DN) {
  'use strict';
  const M = DN.math;

  const C = {
    ink: '#142B4C', steel: '#5A6B7B', rule: '#D3DCE2', grid: '#E6ECEF',
    hull: '#B3303A', sea: '#1F7A8C', ochre: '#B7791F', paper: '#FFFFFF',
  };
  const FONT = "'IBM Plex Sans KR','Pretendard','Noto Sans KR','Malgun Gothic',sans-serif";
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

  function tickLabel(v, step) {
    const ax = Math.abs(v);
    if (ax >= 1e6 || (ax > 0 && ax < 1e-3)) return v.toExponential(1);
    const dec = Math.max(0, Math.min(6, -Math.floor(Math.log10(step) + 1e-9)));
    return v.toLocaleString('ko-KR', { minimumFractionDigits: dec, maximumFractionDigits: dec });
  }

  /**
   * xy 그래프
   * series 항목: { type: 'scatter'|'line'|'segments'|'bars', points: [[x,y],...] 또는 segments: [[x1,y1,x2,y2]] 또는 bars: [[x0,x1,h]],
   *               color, label, dash, size, opacity }
   */
  /** 글자 폭 대략 계산 (한글은 넓게) */
  const textW = (s, size) => [...String(s)].reduce((w, ch) => w + (ch.charCodeAt(0) > 0x2E80 ? size * 0.98 : size * 0.58), 0);

  /** 축 범위 안에 들어가는 보기 좋은 눈금 */
  function ticksIn(lo, hi, count) {
    const { step } = M.niceTicks(lo, hi, count);
    const ticks = [];
    for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-9; v += step) ticks.push(Number(v.toPrecision(12)));
    return { ticks, lo, hi, step };
  }

  function xy(opt) {
    const W = opt.width || 640, H = opt.height || 360;
    const legend = opt.series.filter((s) => s.label);
    // 범례는 그래프 위쪽(제목 아래)에 한 줄로 배치해서 데이터를 가리지 않게 한다
    const legendRows = [];
    {
      let row = [], wsum = 0;
      for (const s of legend) {
        const w = 26 + textW(s.label, 12) + 16;
        if (row.length && wsum + w > W - 80) { legendRows.push(row); row = []; wsum = 0; }
        row.push({ s, w }); wsum += w;
      }
      if (row.length) legendRows.push(row);
    }
    const pad = { l: 66, r: 18, t: (opt.title ? 34 : 12) + legendRows.length * 20 + 8, b: 50 };
    const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
    const yLog = !!opt.yLog;
    const ty = (v) => (yLog ? Math.log10(Math.max(v, 1e-12)) : v);

    // 데이터 범위 계산
    let xs = [], ys = [];
    for (const s of opt.series) {
      if (s.points) for (const [x, y] of s.points) { xs.push(x); ys.push(ty(y)); }
      if (s.segments) for (const [x1, y1, x2, y2] of s.segments) { xs.push(x1, x2); ys.push(ty(y1), ty(y2)); }
      if (s.bars) for (const [x0, x1, h] of s.bars) { xs.push(x0, x1); ys.push(ty(h)); if (!yLog) ys.push(0); }
    }
    xs = xs.filter(Number.isFinite); ys = ys.filter(Number.isFinite);
    let xmin = opt.xMin ?? M.min(xs), xmax = opt.xMax ?? M.max(xs);
    let ymin = opt.yMin ?? M.min(ys), ymax = opt.yMax ?? M.max(ys);
    if (xmin === xmax) { xmin -= 1; xmax += 1; }
    if (ymin === ymax) { ymin -= 1; ymax += 1; }

    let xt, yt;
    if (yLog) {
      const lo = Math.floor(ymin), hi = Math.ceil(ymax);
      yt = { ticks: M.range(hi - lo + 1).map((k) => lo + k), lo, hi, step: 1 };
    } else {
      const span = ymax - ymin;
      let lo = ymin - span * 0.06, hi = ymax + span * 0.06;
      if (ymin >= 0 && lo < 0) lo = 0; // 값이 모두 0 이상이면 축이 음수로 내려가지 않게
      yt = ticksIn(lo, hi, 6);
    }
    const xspan = xmax - xmin;
    xt = ticksIn(xmin - xspan * 0.03, xmax + xspan * 0.03, 7);
    const X = (v) => pad.l + ((v - xt.lo) / (xt.hi - xt.lo)) * pw;
    const Y = (v) => pad.t + ph - ((ty(v) - yt.lo) / (yt.hi - yt.lo)) * ph;
    const Yraw = (t) => pad.t + ph - ((t - yt.lo) / (yt.hi - yt.lo)) * ph;

    const out = [];
    out.push(`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(opt.title || '그래프')}" font-family="${esc(FONT)}" class="dn-chart">`);
    out.push(`<rect x="0" y="0" width="${W}" height="${H}" fill="${C.paper}"/>`);
    if (opt.title) out.push(`<text x="${pad.l}" y="22" font-size="14" font-weight="600" fill="${C.ink}">${esc(opt.title)}</text>`);

    // 격자와 눈금
    for (const t of yt.ticks) {
      const y = Yraw(t);
      out.push(`<line x1="${pad.l}" y1="${y}" x2="${pad.l + pw}" y2="${y}" stroke="${C.grid}"/>`);
      const lbl = yLog ? tickLabel(Math.pow(10, t), Math.pow(10, t)) : tickLabel(t, yt.step);
      out.push(`<text x="${pad.l - 8}" y="${y + 4}" font-size="11" text-anchor="end" fill="${C.steel}">${lbl}</text>`);
    }
    for (const t of xt.ticks) {
      const x = X(t);
      out.push(`<line x1="${x}" y1="${pad.t}" x2="${x}" y2="${pad.t + ph}" stroke="${C.grid}"/>`);
      out.push(`<text x="${x}" y="${pad.t + ph + 18}" font-size="11" text-anchor="middle" fill="${C.steel}">${tickLabel(t, xt.step)}</text>`);
    }
    out.push(`<rect x="${pad.l}" y="${pad.t}" width="${pw}" height="${ph}" fill="none" stroke="${C.ink}" stroke-opacity="0.55"/>`);
    if (opt.xLabel) out.push(`<text x="${pad.l + pw / 2}" y="${H - 10}" font-size="12" text-anchor="middle" fill="${C.ink}">${esc(opt.xLabel)}</text>`);
    if (opt.yLabel) out.push(`<text transform="translate(16 ${pad.t + ph / 2}) rotate(-90)" font-size="12" text-anchor="middle" fill="${C.ink}">${esc(opt.yLabel)}</text>`);

    // 그래프 영역 밖으로 선이 나가지 않도록 클리핑
    const clipId = 'clip' + Math.random().toString(36).slice(2, 8);
    out.push(`<clipPath id="${clipId}"><rect x="${pad.l}" y="${pad.t}" width="${pw}" height="${ph}"/></clipPath>`);
    out.push(`<g clip-path="url(#${clipId})">`);
    for (const s of opt.series) {
      const col = s.color || C.ink;
      if (s.type === 'bars') {
        for (const [x0, x1, h] of s.bars) {
          const y = Y(h), y0 = yLog ? pad.t + ph : Y(0);
          out.push(`<rect x="${X(x0) + 1}" y="${Math.min(y, y0)}" width="${Math.max(1, X(x1) - X(x0) - 2)}" height="${Math.abs(y0 - y)}" fill="${col}" fill-opacity="${s.opacity ?? 0.35}" stroke="${col}" stroke-opacity="0.8"/>`);
        }
      } else if (s.type === 'segments') {
        for (const [x1, y1, x2, y2] of s.segments) {
          out.push(`<line x1="${X(x1)}" y1="${Y(y1)}" x2="${X(x2)}" y2="${Y(y2)}" stroke="${col}" stroke-width="${s.width || 1}" stroke-opacity="${s.opacity ?? 0.7}"${s.dash ? ` stroke-dasharray="${s.dash}"` : ''}/>`);
        }
      } else if (s.type === 'line') {
        const pts = s.points.filter(([x, y]) => Number.isFinite(x) && Number.isFinite(ty(y)));
        const d = pts.map(([x, y], i) => `${i ? 'L' : 'M'}${X(x).toFixed(1)},${Y(y).toFixed(1)}`).join('');
        out.push(`<path d="${d}" fill="none" stroke="${col}" stroke-width="${s.width || 2.2}"${s.dash ? ` stroke-dasharray="${s.dash}"` : ''} stroke-linejoin="round"/>`);
      } else {
        const r = s.size || 3.6;
        for (const [x, y] of s.points) {
          if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
          out.push(`<circle cx="${X(x).toFixed(1)}" cy="${Y(y).toFixed(1)}" r="${r}" fill="${s.hollow ? C.paper : col}" fill-opacity="${s.opacity ?? 0.85}" stroke="${col}" stroke-width="1.2"/>`);
        }
      }
    }
    out.push('</g>');

    // 범례 (제목 아래 줄)
    legendRows.forEach((row, r) => {
      let lx = pad.l;
      const y = (opt.title ? 34 : 12) + r * 20 + 12;
      for (const { s, w } of row) {
        const col = s.color || C.ink;
        if (s.type === 'scatter') out.push(`<circle cx="${lx + 8}" cy="${y - 4}" r="4" fill="${s.hollow ? C.paper : col}" stroke="${col}" stroke-width="1.2"/>`);
        else if (s.type === 'bars') out.push(`<rect x="${lx + 2}" y="${y - 10}" width="12" height="11" fill="${col}" fill-opacity="0.35" stroke="${col}"/>`);
        else out.push(`<line x1="${lx}" y1="${y - 4}" x2="${lx + 18}" y2="${y - 4}" stroke="${col}" stroke-width="2.2"${s.dash ? ` stroke-dasharray="${s.dash}"` : ''}/>`);
        out.push(`<text x="${lx + 25}" y="${y}" font-size="12" fill="${C.ink}">${esc(s.label)}</text>`);
        lx += w;
      }
    });
    out.push('</svg>');
    return out.join('');
  }

  /** 가로 막대 그래프 (예: 입력 변수 중요도) */
  function hbars(opt) {
    const items = opt.items; // [{label, value}]
    const W = opt.width || 640, rowH = 30;
    const pad = { l: Math.min(W * 0.42, Math.max(90, ...items.map((d) => textW(d.label, 12))) + 22), r: 96, t: opt.title ? 40 : 16, b: 16 };
    const H = pad.t + pad.b + items.length * rowH;
    const vmax = Math.max(...items.map((d) => d.value), 1e-12);
    const pw = W - pad.l - pad.r;
    const out = [`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(opt.title || '막대 그래프')}" font-family="${esc(FONT)}" class="dn-chart">`,
      `<rect width="${W}" height="${H}" fill="${C.paper}"/>`];
    if (opt.title) out.push(`<text x="16" y="22" font-size="14" font-weight="600" fill="${C.ink}">${esc(opt.title)}</text>`);
    items.forEach((d, i) => {
      const y = pad.t + i * rowH;
      const w = Math.max(2, (d.value / vmax) * pw);
      out.push(`<text x="${pad.l - 10}" y="${y + 19}" font-size="12" text-anchor="end" fill="${C.ink}">${esc(d.label)}</text>`);
      out.push(`<rect x="${pad.l}" y="${y + 6}" width="${w}" height="${rowH - 12}" fill="${i === 0 ? C.hull : C.ink}" fill-opacity="${i === 0 ? 0.85 : 0.55}"/>`);
      out.push(`<text x="${pad.l + w + 8}" y="${y + 19}" font-size="12" fill="${C.steel}">${esc(d.text ?? M.fmt(d.value, 3))}</text>`);
    });
    out.push('</svg>');
    return out.join('');
  }

  DN.chart = { xy, hbars, colors: C };
})(window.DN = window.DN || {});
