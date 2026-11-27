/* =====================================================================
 * nn-core.js — [과제 2] 인공신경망의 계산 코드 (원본 그대로)
 * ---------------------------------------------------------------------
 * 출처: https://github.com/skylee031218/regression-analyzer  (nn.js)
 * 2번 과제 nn.js 의 1~4장(수학 도구, 신경망 MLP, 학습 준비 Trainer, 데이터 읽기)을
 * 수정 없이 가져왔다. 5장(인공신경망 탭 화면)은 이 사이트에서 쓰지 않으므로 뺐다.
 * 기말 과제에서는 LLM이 이 Trainer 를 '도구'로 불러서 신경망을 학습시킨다.
 * ===================================================================== */
/* ============================================================
   nn.js · 인공신경망 탭 (회귀 분석기에 덧붙이는 파일)
   - 라이브러리 없이 신경망(순전파, 역전파, Adam)을 직접 구현
   - index.html 에는 <script src="nn.js"></script> 한 줄만 추가하면 된다
   ============================================================ */
(function (root) {
'use strict';

/* ==========================================================
   1. 수학 도구
   ========================================================== */
function mulberry32(seed) {                 // 시드를 주면 항상 같은 난수가 나온다 (결과 재현용)
  let a = seed | 0;
  return function () {
    a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function randn(rng) {                       // 표준정규분포 난수 (Box-Muller)
  let u = 0;
  while (u === 0) u = rng();
  const v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}
function shuffle(arr, rng) {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const t = arr[i]; arr[i] = arr[j]; arr[j] = t;
  }
  return arr;
}
const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
const stdev = (a, m) => Math.sqrt(a.reduce((s, v) => s + (v - m) ** 2, 0) / a.length) || 1;
function median(a) {
  const s = [...a].sort((x, y) => x - y), n = s.length;
  return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
}
function r2score(y, yp) {
  const m = mean(y);
  let ssr = 0, sst = 0;
  for (let i = 0; i < y.length; i++) { ssr += (y[i] - yp[i]) ** 2; sst += (y[i] - m) ** 2; }
  return sst === 0 ? 0 : 1 - ssr / sst;
}
function rmse(y, yp) {
  let s = 0;
  for (let i = 0; i < y.length; i++) s += (y[i] - yp[i]) ** 2;
  return Math.sqrt(s / y.length);
}
function corr(a, b) {
  const ma = mean(a), mb = mean(b);
  let sab = 0, saa = 0, sbb = 0;
  for (let i = 0; i < a.length; i++) {
    sab += (a[i] - ma) * (b[i] - mb); saa += (a[i] - ma) ** 2; sbb += (b[i] - mb) ** 2;
  }
  return sab / (Math.sqrt(saa * sbb) || 1);
}

/* 최소제곱법 : (FᵀF)θ = Fᵀy 를 가우스 소거법으로 푼다 (회귀 탭과 같은 방법) */
function lstsq(F, y) {
  const k = F[0].length;
  const A = Array.from({ length: k }, () => Array(k).fill(0));
  const b = Array(k).fill(0);
  for (let r = 0; r < F.length; r++) {
    for (let p = 0; p < k; p++) {
      b[p] += F[r][p] * y[r];
      for (let q = 0; q < k; q++) A[p][q] += F[r][p] * F[r][q];
    }
  }
  for (let p = 0; p < k; p++) A[p][p] += 1e-9;           // 수치 안정용
  const M = A.map((row, i) => [...row, b[i]]);
  for (let c = 0; c < k; c++) {
    let piv = c;
    for (let r = c + 1; r < k; r++) if (Math.abs(M[r][c]) > Math.abs(M[piv][c])) piv = r;
    const t = M[c]; M[c] = M[piv]; M[piv] = t;
    for (let r = 0; r < k; r++) {
      if (r === c) continue;
      const f = M[r][c] / M[c][c];
      for (let q = c; q <= k; q++) M[r][q] -= f * M[c][q];
    }
  }
  return M.map((row, i) => row[k] / row[i]);
}

/* ==========================================================
   2. 신경망 (다층 퍼셉트론)
      입력층 → 은닉층 … → 출력층
      각 노드 : 입력 × 가중치(weight) 를 모두 더하고 편향(bias)을 더한 뒤
               활성화 함수에 넣어서 비선형으로 만든다.
      출력층은 값을 그대로 내보낸다 (회귀 문제이므로).
   ========================================================== */
const ACT = {
  relu:    { label: 'ReLU',      f: x => (x > 0 ? x : 0),         d: (z, a) => (z > 0 ? 1 : 0) },
  sigmoid: { label: '시그모이드', f: x => 1 / (1 + Math.exp(-x)),  d: (z, a) => a * (1 - a) },
  tanh:    { label: 'tanh',      f: Math.tanh,                    d: (z, a) => 1 - a * a },
};

class MLP {
  constructor(sizes, actName, seed) {
    this.sizes = sizes;
    this.actName = actName;
    this.act = ACT[actName];
    this.L = sizes.length - 1;                       // 가중치가 있는 층의 개수
    const rng = mulberry32(seed);
    this.W = []; this.b = []; this.gW = []; this.gb = [];
    this.mW = []; this.vW = []; this.mb = []; this.vb = [];
    for (let l = 1; l <= this.L; l++) {
      const nin = sizes[l - 1], nout = sizes[l];
      // 처음 가중치는 작은 난수로 시작한다. (ReLU 는 He 방식, 나머지는 Xavier 방식)
      const std = (l < this.L && actName === 'relu') ? Math.sqrt(2 / nin) : Math.sqrt(1 / nin);
      const W = new Float64Array(nin * nout);
      for (let i = 0; i < W.length; i++) W[i] = randn(rng) * std;
      this.W[l] = W;
      this.b[l] = new Float64Array(nout);
      this.gW[l] = new Float64Array(W.length);
      this.gb[l] = new Float64Array(nout);
      this.mW[l] = new Float64Array(W.length); this.vW[l] = new Float64Array(W.length);
      this.mb[l] = new Float64Array(nout);     this.vb[l] = new Float64Array(nout);
    }
    this.t = 0;                                       // Adam 의 걸음 수
    this.a = sizes.map(n => new Float64Array(n));     // 각 층의 출력값
    this.z = sizes.map(n => new Float64Array(n));     // 활성화 함수에 넣기 전 값
    this.delta = sizes.map(n => new Float64Array(n)); // 역전파로 내려오는 오차
  }

  /* 순전파 : 입력 → 출력 */
  forward(x) {
    const { a, z, W, b, sizes, L, act } = this;
    a[0].set(x);
    for (let l = 1; l <= L; l++) {
      const nin = sizes[l - 1], nout = sizes[l], Wl = W[l], bl = b[l], prev = a[l - 1];
      for (let o = 0; o < nout; o++) {
        let s = bl[o];
        const base = o * nin;
        for (let i = 0; i < nin; i++) s += Wl[base + i] * prev[i];
        z[l][o] = s;
        a[l][o] = (l === L) ? s : act.f(s);
      }
    }
    return a[L][0];
  }

  /* 한 번의 학습 : 미니배치의 평균 기울기를 구해(역전파) Adam 으로 가중치를 고친다 */
  step(X, Y, idx, lr) {
    const { sizes, L, W, gW, gb, a, z, delta, act } = this;
    for (let l = 1; l <= L; l++) { gW[l].fill(0); gb[l].fill(0); }
    const B = idx.length;
    let loss = 0;
    for (let n = 0; n < B; n++) {
      const k = idx[n];
      const err = this.forward(X[k]) - Y[k];
      loss += err * err;
      delta[L][0] = (2 * err) / B;                    // 오차(MSE)를 출력값으로 미분
      for (let l = L; l >= 1; l--) {                  // 출력층에서 입력층 쪽으로 거꾸로
        const nin = sizes[l - 1], nout = sizes[l];
        const dl = delta[l], prev = a[l - 1], gWl = gW[l], gbl = gb[l];
        for (let o = 0; o < nout; o++) {
          const d = dl[o];
          gbl[o] += d;
          const base = o * nin;
          for (let i = 0; i < nin; i++) gWl[base + i] += d * prev[i];
        }
        if (l > 1) {                                  // 합성함수 미분법(체인 룰)으로 한 층 아래로 전달
          const Wl = W[l], dprev = delta[l - 1];
          for (let i = 0; i < nin; i++) {
            let s = 0;
            for (let o = 0; o < nout; o++) s += Wl[o * nin + i] * dl[o];
            dprev[i] = s * act.d(z[l - 1][i], a[l - 1][i]);
          }
        }
      }
    }
    // Adam : 기울기의 평균(m)과 크기(v)를 보고 걸음 크기를 알아서 조절하는 경사하강법
    this.t++;
    const b1 = 0.9, b2 = 0.999, eps = 1e-8;
    const c1 = 1 - Math.pow(b1, this.t), c2 = 1 - Math.pow(b2, this.t);
    for (let l = 1; l <= L; l++) {
      const Wl = W[l], g = gW[l], m = this.mW[l], v = this.vW[l];
      for (let i = 0; i < Wl.length; i++) {
        m[i] = b1 * m[i] + (1 - b1) * g[i];
        v[i] = b2 * v[i] + (1 - b2) * g[i] * g[i];
        Wl[i] -= lr * (m[i] / c1) / (Math.sqrt(v[i] / c2) + eps);
      }
      const bl = this.b[l], gbl = gb[l], mb = this.mb[l], vb = this.vb[l];
      for (let i = 0; i < bl.length; i++) {
        mb[i] = b1 * mb[i] + (1 - b1) * gbl[i];
        vb[i] = b2 * vb[i] + (1 - b2) * gbl[i] * gbl[i];
        bl[i] -= lr * (mb[i] / c1) / (Math.sqrt(vb[i] / c2) + eps);
      }
    }
    return loss / B;
  }
}

/* ==========================================================
   3. 학습 준비 : 데이터 나누기, 표준화, 비교용 회귀
   ========================================================== */
/* 학습용 / 시험용으로 나눈다. mode 'group' 이면 같은 그룹(같은 선체)이 한쪽에만 들어간다. */
function makeSplit(n, keys, mode, seed, frac) {
  const rng = mulberry32(seed);
  const tr = [], te = [];
  if (mode === 'group' && keys) {
    const counts = {};
    keys.forEach(k => { counts[k] = (counts[k] || 0) + 1; });
    const groups = shuffle(Object.keys(counts), rng);
    const testSet = new Set();
    let cnt = 0;
    const target = Math.round(n * frac);
    for (const g of groups) { if (cnt >= target) break; testSet.add(g); cnt += counts[g]; }
    for (let i = 0; i < n; i++) (testSet.has(keys[i]) ? te : tr).push(i);
  } else {
    const idx = shuffle(Array.from({ length: n }, (_, i) => i), rng);
    const nte = Math.round(n * frac);
    for (let i = 0; i < n; i++) (i < nte ? te : tr).push(idx[i]);
  }
  return { tr, te };
}

class Trainer {
  /* cfg : { X(원본 입력 행렬), y(원본 출력), keys, hidden:[노드수…], act, lr, epochs, seed, split } */
  constructor(cfg) {
    this.cfg = cfg;
    const n = cfg.X.length, d = cfg.X[0].length;
    this.n = n; this.d = d;
    const sp = makeSplit(n, cfg.keys, cfg.split, cfg.seed, 0.2);
    this.tr = sp.tr; this.te = sp.te;

    // 표준화 : 평균을 0, 표준편차를 1로 맞춘다 (학습용 데이터의 평균과 표준편차만 사용)
    this.xm = []; this.xs = [];
    for (let j = 0; j < d; j++) {
      const col = this.tr.map(i => cfg.X[i][j]);
      const m = mean(col);
      this.xm.push(m); this.xs.push(stdev(col, m));
    }
    const ytr = this.tr.map(i => cfg.y[i]);
    this.ym = mean(ytr); this.ys = stdev(ytr, this.ym);
    this.Xn = cfg.X.map(r => r.map((v, j) => (v - this.xm[j]) / this.xs[j]));
    this.Yn = cfg.y.map(v => (v - this.ym) / this.ys);

    this.net = new MLP([d, ...cfg.hidden, 1], cfg.act, cfg.seed);
    this.rng = mulberry32(cfg.seed + 1);
    this.epoch = 0;
    this.hist = { epoch: [], train: [], test: [] };   // 오차(MSE, 원래 단위)
    this.batch = 32;
    this.buildBaselines();
  }

  normRow(row) { return row.map((v, j) => (v - this.xm[j]) / this.xs[j]); }

  predictRaw(row) { return this.net.forward(this.normRow(row)) * this.ys + this.ym; }

  mse(idx) {
    let s = 0;
    for (const i of idx) { const e = (this.net.forward(this.Xn[i]) - this.Yn[i]); s += e * e; }
    return (s / idx.length) * this.ys * this.ys;
  }

  runEpochs(k) {
    const order = this.tr.slice();
    for (let e = 0; e < k && this.epoch < this.cfg.epochs; e++) {
      shuffle(order, this.rng);
      for (let s = 0; s < order.length; s += this.batch) {
        this.net.step(this.Xn, this.Yn, order.slice(s, s + this.batch), this.cfg.lr);
      }
      this.epoch++;
      this.hist.epoch.push(this.epoch);
      this.hist.train.push(this.mse(this.tr));
      this.hist.test.push(this.mse(this.te));
    }
  }
  get finished() { return this.epoch >= this.cfg.epochs; }

  /* 학습용 / 시험용 점수 */
  evaluate() {
    const out = {};
    for (const [name, idx] of [['train', this.tr], ['test', this.te]]) {
      const act = idx.map(i => this.cfg.y[i]);
      const pred = idx.map(i => this.net.forward(this.Xn[i]) * this.ys + this.ym);
      out[name] = { r2: r2score(act, pred), rmse: rmse(act, pred), act, pred };
    }
    return out;
  }

  /* 비교용 모델 3개 : 직선(입력 1개), 곡선(입력 1개), 선형회귀(입력 전체) */
  buildBaselines() {
    const { cfg, d } = this;
    const ytr = this.tr.map(i => cfg.y[i]);
    // 1) 입력 전체를 쓰는 선형회귀
    const Fm = idx => idx.map(i => [1, ...this.Xn[i]]);
    const cMulti = lstsq(Fm(this.tr), ytr);
    const multi = {
      label: `선형 회귀 (입력 ${d}개 전부)`,
      predictNorm: xn => cMulti[0] + xn.reduce((s, v, j) => s + cMulti[j + 1] * v, 0),
    };
    // 2) 출력과 가장 관련이 큰 입력 1개로 직선, 3차 곡선 (회귀 탭과 같은 방식)
    let best = 0, bc = -1;
    for (let j = 0; j < d; j++) {
      const c = Math.abs(corr(this.tr.map(i => this.Xn[i][j]), ytr));
      if (c > bc) { bc = c; best = j; }
    }
    this.bestVar = best;
    const polyModel = deg => {
      const cols = [];
      for (let k = 1; k <= deg; k++) {
        const raw = this.tr.map(i => Math.pow(this.Xn[i][best], k));
        const m = mean(raw);
        cols.push({ m, s: stdev(raw, m) });
      }
      const feat = xv => [1, ...cols.map((c, k) => (Math.pow(xv, k + 1) - c.m) / c.s)];
      const th = lstsq(this.tr.map(i => feat(this.Xn[i][best])), ytr);
      return xn => feat(xn[best]).reduce((s, v, k) => s + v * th[k], 0);
    };
    const lin1 = { label: `직선 (입력 1개)`, predictNorm: polyModel(1) };
    const cub1 = { label: `3차 곡선 (입력 1개)`, predictNorm: polyModel(3) };
    this.baselines = [lin1, cub1, multi];
    for (const m of this.baselines) {
      m.predictRaw = row => m.predictNorm(this.normRow(row));
      for (const [name, idx] of [['train', this.tr], ['test', this.te]]) {
        const act = idx.map(i => cfg.y[i]);
        const pred = idx.map(i => m.predictNorm(this.Xn[i]));
        m[name] = { r2: r2score(act, pred), rmse: rmse(act, pred) };
      }
    }
  }
}

/* ==========================================================
   4. 데이터 읽기 (회귀 탭의 함수가 있으면 그걸 쓰고, 없으면 간단히 직접)
   ========================================================== */
const YACHT_COLS = ['부심위치(LCB)', '주형계수(Cp)', '길이-배수량비', '폭-흘수비', '길이-폭비',
                    '배의 속도(Froude)', '물의 저항(Resistance)'];
const isNum = v => v !== '' && v !== null && v !== undefined && !isNaN(Number(v));

function parseTextTable(text) {
  const lines = text.split(/\r?\n/).filter(l => l.trim());
  if (!lines.length) throw new Error('파일에 데이터가 없어요.');
  const delim = /[,;\t]/.test(lines[0]) ? /[,;\t]/ : /\s+/;
  const raw = lines.map(l => l.trim().split(delim).map(s => s.trim()));
  const hasHeader = !raw[0].every(isNum);
  let columns = hasHeader ? raw[0] : raw[0].map((_, i) => `${i + 1}번 열`);
  if (!hasHeader && raw[0].length === 7) columns = YACHT_COLS.slice();
  const rows = (hasHeader ? raw.slice(1) : raw).map(r => columns.map((_, i) => r[i]));
  return { columns, rows };
}

/* 숫자 열만 골라낸다 */
function numericColumns(t) {
  return t.columns.map((_, i) => i).filter(i => {
    const vals = t.rows.map(r => r[i]).filter(v => String(v === undefined || v === null ? '' : v).trim() !== '');
    return vals.length >= 3 && vals.filter(isNum).length / vals.length > 0.9;
  });
}
/* ==========================================================
   6. 공개 (원본 nn.js 의 6장에서 화면 시작 코드만 뺐다)
   ========================================================== */
const api = { MLP, Trainer, makeSplit, lstsq, mulberry32, parseTextTable, numericColumns, r2score, rmse, ACT };
if (typeof module !== 'undefined' && module.exports) module.exports = api;
root.NN = api;

})(typeof window !== 'undefined' ? window : globalThis);
