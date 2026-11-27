/* =====================================================================
 * data.js — 데이터 관리 (UCI 요트 데이터, CSV 불러오기, 열 찾기)
 * ---------------------------------------------------------------------
 * 데이터는 "열(column) 이름 → 값 배열" 형태로 저장한다.
 *   예) { '선속_knot': [10, 10.5, ...], '동력_kW': [2600, ...] }
 * 기본 데이터는 과제 1·2에서 쓴 UCI Yacht Hydrodynamics 공공데이터이고,
 * 다른 데이터는 CSV 파일이나 엑셀 표 붙여넣기로 불러온다.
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
    const alias = ds.aliases && Object.entries(ds.aliases).find(([a]) => a.toLowerCase() === String(name).replace(/\s/g, '').toLowerCase());
    if (alias) return alias[1];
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
   * 기본 데이터: UCI Yacht Hydrodynamics (과제 1·2에서 쓴 공공데이터)
   *   22개 선체 × 14개 속도 = 308행
   *   과제 2 nn.js 의 parseTextTable() 로 읽는다 (열 이름도 과제 때 정한 YACHT_COLS)
   * ------------------------------------------------------------- */
  function yacht() {
    const t = DN.NN_PARSE(DN.YACHT_RAW);
    const data = {};
    t.columns.forEach((c, j) => { data[c] = t.rows.map((r) => Number(r[j])); });
    const [lcb, cp, ld, bt, lb, fr, rr] = t.columns;
    const ds = D.make({
      name: 'yacht', title: '요트 선체 저항 (UCI 공공데이터)',
      description: '델프트 공대 수조 실험 데이터. 선체 22척의 모양 값 5개(부심위치, 주형계수, 길이-배수량비, 폭-흘수비, 길이-폭비)와 속도(Froude 수)에 따른 물의 저항(잉여저항). 과제 1·2에서 사용한 원본 파일입니다.',
      source: 'UCI Machine Learning Repository · Yacht Hydrodynamics',
      columns: t.columns, data,
      defaults: { x: fr, y: rr, output: rr, inputs: [lcb, cp, ld, bt, lb, fr] },
    });
    ds.groupBy = [lcb, cp, ld, bt, lb];   // 같은 선체를 묶는 열 (선체 단위 평가용)
    ds.aliases = {
      '속도': fr, 'froude': fr, '프루드': fr, '선속': fr,
      '저항': rr, 'resistance': rr, '잉여저항': rr,
      'lcb': lcb, '부심': lcb, 'cp': cp, '주형': cp,
      '배수량비': ld, '흘수비': bt, '길이폭비': lb,
    };
    return ds;
  }

  D.loadSamples = () => {
    D.add(yacht(), true);
  };

  /** 화면·대화용 짧은 이름: '배의 속도(Froude)' → '배의 속도', '동력_kW' → '동력' */
  D.shortName = (col) => String(col).replace(/\(.*?\)|\[.*?\]/g, '').split('_')[0].trim() || String(col);
  /** 사용자가 대화에서 이 열을 부를 수 있는 말들 (공백 제거, 소문자) */
  D.keysOf = (ds, col) => {
    const base = D.shortName(col).replace(/\s/g, '').toLowerCase();
    const al = Object.entries(ds.aliases || {}).filter(([, c]) => c === col).map(([a]) => a.toLowerCase());
    return [...new Set([base, ...al])].filter((k) => k.length >= 2);
  };

  DN.data = D;
})(window.DN = window.DN || {});
