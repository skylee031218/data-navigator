/* =====================================================================
 * data.js — 데이터 관리 (예시 데이터, CSV 불러오기, 열 찾기)
 * ---------------------------------------------------------------------
 * 데이터는 "열(column) 이름 → 값 배열" 형태로 저장한다.
 *   예) { '선속_knot': [10, 10.5, ...], '동력_kW': [2600, ...] }
 * 예시 데이터 3종은 조선해양 공식(배수량 식, 어드미럴티 계수 식)에
 * 잡음을 더해 생성한 '연습용' 데이터다. 실제 공공데이터는 CSV로 불러온다.
 * ===================================================================== */
(function (DN) {
  'use strict';
  const M = DN.math;

  const D = {
    sets: {},        // name → dataset
    order: [],       // 표시 순서
    activeName: null,
    listeners: [],
  };

  /** 데이터셋 객체 만들기: columns(순서), data(열→배열), defaults(기본 x,y,입력,출력) */
  D.make = ({ name, title, description = '', source = '', columns, data, defaults = {} }) => {
    const n = data[columns[0]].length;
    const numeric = columns.filter((c) => data[c].every((v) => v === null || typeof v === 'number'));
    const nums = numeric.length ? numeric : columns;
    const ds = { name, title, description, source, columns, data, n, numeric, defaults: {} };
    ds.defaults.x = defaults.x || nums[0];
    ds.defaults.y = defaults.y || nums[nums.length - 1];
    ds.defaults.output = defaults.output || ds.defaults.y;
    ds.defaults.inputs = defaults.inputs || numeric.filter((c) => c !== ds.defaults.output);
    return ds;
  };

  D.add = (ds, activate = false) => {
    if (!D.sets[ds.name]) D.order.push(ds.name);
    D.sets[ds.name] = ds;
    if (activate || !D.activeName) D.activeName = ds.name;
    D.emit();
    return ds;
  };
  D.list = () => D.order.map((k) => D.sets[k]);
  D.active = () => D.sets[D.activeName];
  D.setActive = (name) => { if (D.sets[name]) { D.activeName = name; D.emit(); } };
  D.onChange = (fn) => D.listeners.push(fn);
  D.emit = () => D.listeners.forEach((fn) => fn());

  /** 데이터셋 이름(또는 제목)으로 찾기. 없으면 오류 메시지에 목록을 담아 LLM이 다시 시도하게 한다 */
  D.get = (name) => {
    if (!name) return D.active();
    if (D.sets[name]) return D.sets[name];
    const key = String(name).toLowerCase().replace(/\s/g, '');
    const hit = D.list().find((d) =>
      d.name.toLowerCase() === key ||
      d.title.replace(/\s/g, '').toLowerCase().includes(key) ||
      key.includes(d.name.toLowerCase()));
    if (hit) return hit;
    throw new DN.ToolError(`데이터 '${name}'을(를) 찾을 수 없습니다. 사용 가능: ${D.order.join(', ')}`);
  };

  /** 열 이름 찾기: 완전 일치 → 대소문자 무시 → 단위/밑줄 제거 후 일치 → 부분 일치 */
  D.resolveColumn = (ds, name) => {
    if (name === undefined || name === null || name === '') return null;
    const cols = ds.columns;
    if (cols.includes(name)) return name;
    const norm = (s) => String(s).toLowerCase().replace(/\(.*?\)|\[.*?\]/g, '').replace(/[\s_\-]/g, '');
    const target = norm(name);
    let hit = cols.find((c) => c.toLowerCase() === String(name).toLowerCase())
      || cols.find((c) => norm(c) === target)
      || cols.find((c) => norm(c).startsWith(target) || target.startsWith(norm(c.split('_')[0])))
      || cols.find((c) => norm(c).includes(target) || target.includes(norm(c)));
    if (!hit) throw new DN.ToolError(`열 '${name}'이(가) '${ds.title}'에 없습니다. 사용 가능한 열: ${ds.columns.join(', ')}`);
    return hit;
  };

  /** 여러 열을 골라, 하나라도 비어 있는 행은 빼고 숫자 배열로 반환 */
  D.select = (ds, cols) => {
    for (const c of cols) {
      if (!ds.numeric.includes(c)) throw new DN.ToolError(`열 '${c}'은(는) 숫자 열이 아니라 분석할 수 없습니다.`);
    }
    const out = cols.map(() => []);
    let dropped = 0;
    for (let i = 0; i < ds.n; i++) {
      const row = cols.map((c) => ds.data[c][i]);
      if (row.some((v) => v === null || !Number.isFinite(v))) { dropped++; continue; }
      row.forEach((v, k) => out[k].push(v));
    }
    return { arrays: out, n: out[0].length, dropped };
  };

  /* ---------------------------------------------------------------
   * CSV / TSV 파싱 (따옴표, BOM, 쉼표·탭·세미콜론 구분자 지원)
   * ------------------------------------------------------------- */
  D.parseDelimited = (text) => {
    text = text.replace(/^﻿/, '').replace(/\r\n?/g, '\n').trim();
    if (!text) throw new Error('내용이 비어 있습니다.');
    const first = text.split('\n')[0];
    const counts = { '\t': (first.match(/\t/g) || []).length, ',': (first.match(/,/g) || []).length, ';': (first.match(/;/g) || []).length };
    const delim = Object.entries(counts).sort((a, b) => b[1] - a[1])[0][1] > 0
      ? Object.entries(counts).sort((a, b) => b[1] - a[1])[0][0]
      : /\s{2,}| /.test(first) ? ' ' : ',';

    const rows = [];
    let row = [], field = '', q = false;
    for (let i = 0; i < text.length; i++) {
      const ch = text[i];
      if (q) {
        if (ch === '"' && text[i + 1] === '"') { field += '"'; i++; }
        else if (ch === '"') q = false;
        else field += ch;
      } else if (ch === '"') q = true;
      else if (ch === delim || (delim === ' ' && /\s/.test(ch) && ch !== '\n')) {
        if (delim === ' ' && field === '') continue;
        row.push(field); field = '';
      } else if (ch === '\n') { row.push(field); rows.push(row); row = []; field = ''; }
      else field += ch;
    }
    row.push(field); rows.push(row);

    const clean = rows.filter((r) => r.some((c) => c.trim() !== ''));
    if (clean.length < 2) throw new Error('최소 2줄(머리글 + 데이터 1줄) 이상이 필요합니다.');
    let header = clean[0].map((h, i) => h.trim() || `열${i + 1}`);
    let body = clean.slice(1);
    // 첫 줄이 숫자뿐이면 머리글이 없는 것으로 보고 x, y ... 이름을 붙인다
    if (header.every((h) => toNum(h) !== null)) {
      body = clean;
      header = header.map((_, i) => (header.length === 2 ? ['x', 'y'][i] : `x${i + 1}`));
    }
    // 중복 열 이름 방지
    const seen = {};
    header = header.map((h) => { seen[h] = (seen[h] || 0) + 1; return seen[h] > 1 ? `${h}_${seen[h]}` : h; });

    const data = {};
    header.forEach((h, j) => {
      const raw = body.map((r) => (r[j] ?? '').trim());
      const nums = raw.map(toNum);
      const numericShare = nums.filter((v) => v !== null).length / Math.max(1, raw.filter((s) => s !== '').length);
      data[h] = numericShare >= 0.9 ? nums : raw;
    });
    return { columns: header, data };
  };

  function toNum(s) {
    if (s === undefined || s === null) return null;
    const t = String(s).trim().replace(/,(?=\d{3}(\D|$))/g, '').replace(/\s/g, '');
    if (t === '' || t === '-' || /^(nan|na|null|none)$/i.test(t)) return null;
    const v = Number(t);
    return Number.isFinite(v) ? v : null;
  }

  /** 파일 → 텍스트. 한국어 엑셀 CSV(CP949/EUC-KR)도 자동 처리 */
  D.readFile = async (file) => {
    const buf = await file.arrayBuffer();
    try {
      return new TextDecoder('utf-8', { fatal: true }).decode(buf);
    } catch (e) {
      return new TextDecoder('euc-kr').decode(buf);
    }
  };

  /** 업로드/붙여넣기 데이터를 데이터셋으로 등록 */
  D.addFromText = (text, title) => {
    const { columns, data } = D.parseDelimited(text);
    let base = 'user_' + title.replace(/\.[^.]+$/, '').replace(/[^\w가-힣]+/g, '_').slice(0, 24);
    let name = base, k = 2;
    while (D.sets[name]) name = `${base}_${k++}`;
    const ds = D.make({ name, title: title.replace(/\.[^.]+$/, ''), description: '직접 불러온 데이터', source: '사용자 업로드', columns, data });
    if (ds.numeric.length < 2) throw new Error('숫자로 된 열이 2개 이상 필요합니다. 머리글과 숫자 형식을 확인해 주세요.');
    return D.add(ds, true);
  };

  /* ---------------------------------------------------------------
   * 예시 데이터 (조선해양 공식 + 정규분포 잡음, seed 고정)
   * ------------------------------------------------------------- */
  function sampleDraft() {
    // 배수량 Δ = ρ·L·B·T·Cb  (ρ=1.025 t/m³)  →  흘수 T에 대해 '선형'
    const rng = M.rng(7), L = 180, B = 30, Cb = 0.78;
    const T = [], disp = [];
    for (let i = 0; i < 24; i++) {
      const t = 5 + i * 0.3 + (rng() - 0.5) * 0.12;
      T.push(Number(t.toFixed(2)));
      disp.push(Math.round(1.025 * L * B * t * Cb * (1 + 0.015 * M.randn(rng))));
    }
    return D.make({
      name: 'ship_draft', title: '흘수-배수량 (예시)',
      description: '길이 180 m, 폭 30 m, 방형계수 0.78인 선박의 흘수별 배수량. 배수량 = 1.025 × L × B × T × Cb 에 ±1.5% 잡음을 더한 연습용 데이터입니다.',
      source: '배수량 공식으로 생성한 예시 데이터',
      columns: ['흘수_m', '배수량_t'], data: { '흘수_m': T, '배수량_t': disp },
      defaults: { x: '흘수_m', y: '배수량_t' },
    });
  }

  function sampleSpeed() {
    // 소요동력 P ≈ P0 + k·V³  →  선속 V에 대해 '비선형(3차)'
    const rng = M.rng(11);
    const V = [], P = [];
    for (let i = 0; i < 25; i++) {
      const v = 10 + i * 0.5;
      V.push(v);
      P.push(Math.round((300 + 2.3 * v ** 3) * (1 + 0.04 * M.randn(rng))));
    }
    return D.make({
      name: 'ship_speed', title: '선속-소요동력 (예시)',
      description: '선속(knot)에 따른 주기관 소요동력(kW). 저항이 속도의 약 2~3제곱에 비례하므로 동력은 속도의 약 3제곱에 비례합니다. ±4% 잡음을 더한 연습용 데이터입니다.',
      source: '동력 ∝ V³ 관계로 생성한 예시 데이터',
      columns: ['선속_knot', '동력_kW'], data: { '선속_knot': V, '동력_kW': P },
      defaults: { x: '선속_knot', y: '동력_kW' },
    });
  }

  function sampleFleet() {
    // 어드미럴티 계수 식: P = Δ^(2/3) · V³ / C  →  입력 5개, '고차원 비선형'
    const rng = M.rng(23);
    const cols = { '길이_m': [], '폭_m': [], '흘수_m': [], '방형계수': [], '선속_knot': [], '동력_kW': [] };
    for (let i = 0; i < 300; i++) {
      const L = 100 + rng() * 200;
      const B = L / (5.6 + rng() * 1.6);
      const T = B / (2.4 + rng() * 0.8);
      const Cb = 0.58 + rng() * 0.27;
      const V = 12 + rng() * 12;
      const disp = 1.025 * L * B * T * Cb;
      const C = 480 * (1 + 0.05 * M.randn(rng));
      const P = disp ** (2 / 3) * V ** 3 / C;
      cols['길이_m'].push(Number(L.toFixed(1)));
      cols['폭_m'].push(Number(B.toFixed(1)));
      cols['흘수_m'].push(Number(T.toFixed(2)));
      cols['방형계수'].push(Number(Cb.toFixed(3)));
      cols['선속_knot'].push(Number(V.toFixed(1)));
      cols['동력_kW'].push(Math.round(P));
    }
    return D.make({
      name: 'ship_fleet', title: '선박 제원-동력 (예시, 다변수)',
      description: '선박 300척의 길이·폭·흘수·방형계수·선속(입력 5개)과 소요동력. 어드미럴티 계수 식 P = Δ^(2/3)·V³/C 에 ±5% 잡음을 더한 연습용 데이터로, 인공신경망 실습에 맞습니다.',
      source: '어드미럴티 계수 식으로 생성한 예시 데이터',
      columns: Object.keys(cols), data: cols,
      defaults: { x: '선속_knot', y: '동력_kW', output: '동력_kW', inputs: ['길이_m', '폭_m', '흘수_m', '방형계수', '선속_knot'] },
    });
  }

  D.loadSamples = () => {
    D.add(sampleDraft());
    D.add(sampleSpeed());
    D.add(sampleFleet());
    D.activeName = 'ship_speed';
    D.emit();
  };

  DN.data = D;
})(window.DN = window.DN || {});
