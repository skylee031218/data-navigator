/* =====================================================================
 * math.js — 통계·선형대수 기본 함수 모음
 * ---------------------------------------------------------------------
 * 수업 "2. 통계 복습"에서 배운 평균, 분산, 표준편차, Z점수와
 * 회귀식 계산에 필요한 연립방정식 풀이(가우스 소거법)를 직접 구현했다.
 * 외부 라이브러리 없이 브라우저만으로 동작한다.
 * ===================================================================== */
(function (DN) {
  'use strict';
  const M = {};

  M.sum = (a) => { let s = 0; for (const v of a) s += v; return s; };
  M.mean = (a) => M.sum(a) / a.length;

  /** 분산: 표본분산은 (n-1)로 나눈다 (불편추정량) */
  M.variance = (a, sample = true) => {
    const m = M.mean(a);
    let ss = 0;
    for (const v of a) ss += (v - m) ** 2;
    const d = a.length - (sample && a.length > 1 ? 1 : 0);
    return ss / d;
  };
  /** 표준편차 = √분산 */
  M.std = (a, sample = true) => Math.sqrt(M.variance(a, sample));

  M.min = (a) => { let m = Infinity; for (const v of a) if (v < m) m = v; return m; };
  M.max = (a) => { let m = -Infinity; for (const v of a) if (v > m) m = v; return m; };
  M.median = (a) => {
    const s = [...a].sort((p, q) => p - q);
    const k = Math.floor(s.length / 2);
    return s.length % 2 ? s[k] : (s[k - 1] + s[k]) / 2;
  };

  /** 피어슨 상관계수 r */
  M.corr = (x, y) => {
    const mx = M.mean(x), my = M.mean(y);
    let sxy = 0, sxx = 0, syy = 0;
    for (let i = 0; i < x.length; i++) {
      const dx = x[i] - mx, dy = y[i] - my;
      sxy += dx * dy; sxx += dx * dx; syy += dy * dy;
    }
    return sxy / Math.sqrt(sxx * syy);
  };

  /** 결정계수 R² = 1 - SSE/SST (1에 가까울수록 모델이 데이터를 잘 설명) */
  M.r2 = (y, yhat) => {
    const my = M.mean(y);
    let sse = 0, sst = 0;
    for (let i = 0; i < y.length; i++) {
      sse += (y[i] - yhat[i]) ** 2;
      sst += (y[i] - my) ** 2;
    }
    return sst === 0 ? NaN : 1 - sse / sst;
  };
  /** RMSE: 평균 제곱 오차의 제곱근 (원래 단위로 오차 크기를 보여줌) */
  M.rmse = (y, yhat) => {
    let s = 0;
    for (let i = 0; i < y.length; i++) s += (y[i] - yhat[i]) ** 2;
    return Math.sqrt(s / y.length);
  };
  M.mae = (y, yhat) => {
    let s = 0;
    for (let i = 0; i < y.length; i++) s += Math.abs(y[i] - yhat[i]);
    return s / y.length;
  };

  /**
   * 연립방정식 A·x = b 풀이 (부분 피벗 가우스 소거법)
   * 다항 회귀의 정규방정식 (XᵀX)c = Xᵀy 를 풀 때 사용한다.
   */
  M.solve = (A, b) => {
    const n = b.length;
    const a = A.map((row, i) => [...row, b[i]]);
    for (let col = 0; col < n; col++) {
      // 1) 절댓값이 가장 큰 행을 피벗으로 (수치 안정성)
      let piv = col;
      for (let r = col + 1; r < n; r++) if (Math.abs(a[r][col]) > Math.abs(a[piv][col])) piv = r;
      if (Math.abs(a[piv][col]) < 1e-14) throw new Error('행렬이 특이(singular)해서 해를 구할 수 없습니다. 데이터 점이 너무 적거나 x값이 모두 같을 수 있어요.');
      [a[col], a[piv]] = [a[piv], a[col]];
      // 2) 아래 행들의 해당 열을 0으로 만든다
      for (let r = col + 1; r < n; r++) {
        const f = a[r][col] / a[col][col];
        for (let c = col; c <= n; c++) a[r][c] -= f * a[col][c];
      }
    }
    // 3) 후진 대입
    const x = new Array(n).fill(0);
    for (let r = n - 1; r >= 0; r--) {
      let s = a[r][n];
      for (let c = r + 1; c < n; c++) s -= a[r][c] * x[c];
      x[r] = s / a[r][r];
    }
    return x;
  };

  /** 재현 가능한 난수 (seed가 같으면 항상 같은 결과) — mulberry32 */
  M.rng = (seed = 42) => {
    let t = seed >>> 0;
    return () => {
      t = (t + 0x6D2B79F5) >>> 0;
      let r = Math.imul(t ^ (t >>> 15), 1 | t);
      r ^= r + Math.imul(r ^ (r >>> 7), 61 | r);
      return ((r ^ (r >>> 14)) >>> 0) / 4294967296;
    };
  };
  /** 표준정규분포 N(0,1) 난수 — Box-Muller 변환 */
  M.randn = (rng) => {
    let u = 0, v = 0;
    while (u === 0) u = rng();
    while (v === 0) v = rng();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  };
  M.shuffle = (arr, rng) => {
    const a = [...arr];
    for (let i = a.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [a[i], a[j]] = [a[j], a[i]];
    }
    return a;
  };
  M.range = (n) => Array.from({ length: n }, (_, i) => i);
  M.linspace = (a, b, n) => Array.from({ length: n }, (_, i) => a + (b - a) * i / (n - 1));

  /** 정규분포 확률밀도함수 */
  M.normalPdf = (x, mu, sigma) => Math.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * Math.sqrt(2 * Math.PI));

  /** 화면 표시용 숫자 포맷 (유효숫자 기준) */
  M.fmt = (x, sig = 4) => {
    if (x === null || x === undefined || Number.isNaN(x)) return '—';
    if (!Number.isFinite(x)) return x > 0 ? '∞' : '-∞';
    const ax = Math.abs(x);
    if (ax !== 0 && (ax < 1e-3 || ax >= 1e9)) return x.toExponential(sig - 1);
    if (ax >= 1000) return x.toLocaleString('ko-KR', { maximumFractionDigits: 1 });
    return String(Number(x.toPrecision(sig)));
  };
  /** LLM에 넘길 숫자 (불필요하게 긴 소수 제거) */
  M.round = (x, sig = 5) => (Number.isFinite(x) ? Number(x.toPrecision(sig)) : x);

  /** 그래프 눈금용 '보기 좋은' 숫자 간격 */
  M.niceTicks = (min, max, count = 6) => {
    if (min === max) { min -= 1; max += 1; }
    const span = max - min;
    const raw = span / Math.max(1, count - 1);
    const mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const norm = raw / mag;
    const step = (norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10) * mag;
    const lo = Math.floor(min / step) * step;
    const hi = Math.ceil(max / step) * step;
    const ticks = [];
    for (let v = lo; v <= hi + step * 0.5; v += step) ticks.push(Number(v.toPrecision(12)));
    return { ticks, lo, hi, step };
  };

  /** 한국어 조사 붙이기: josa('선속', '와/과') → '선속과' */
  DN.josa = (word, pair) => {
    const [a, b] = pair.split('/');
    const ch = String(word).trim().slice(-1).charCodeAt(0);
    if (ch < 0xAC00 || ch > 0xD7A3) return word + a;
    const jong = (ch - 0xAC00) % 28;
    if (pair === '으로/로' || pair === '로/으로') return word + (jong === 0 || jong === 8 ? '로' : '으로');
    return word + (jong ? b : a);
  };

  DN.math = M;
})(window.DN = window.DN || {});
