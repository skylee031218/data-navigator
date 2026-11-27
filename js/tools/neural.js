/* =====================================================================
 * tools/neural.js — [과제 2] 인공신경망 프로그램 (다층 퍼셉트론, MLP)
 * ---------------------------------------------------------------------
 * 구조: 입력층 → 은닉층(여러 개) → 출력층
 *
 *   한 층의 계산:  z = W·a + b        ← 가중치(W)와 편향(b)의 '선형' 결합
 *                  a' = f(z)          ← 활성화 함수 f로 '비선형'을 만든다
 *   활성화 함수가 없으면 층을 아무리 쌓아도 결국 직선(선형) 하나와 같다.
 *
 *   활성화 함수     f(z)                     미분 f'(z)
 *   ReLU            max(0, z)                z>0 이면 1, 아니면 0
 *   tanh            (eᶻ−e⁻ᶻ)/(eᶻ+e⁻ᶻ)        1 − a²
 *   sigmoid         1/(1+e⁻ᶻ)                a(1 − a)
 *   → e^x 꼴이라 미분이 자기 자신으로 표현되어 계산이 빠르다.
 *
 * 학습(= 가장 좋은 W, b 찾기):
 *   1) 순전파: 입력을 넣어 예측값 ŷ 계산
 *   2) 손실:   MSE = 평균((ŷ − y)²)
 *   3) 역전파: 합성함수 미분법(연쇄법칙)으로 ∂손실/∂W, ∂손실/∂b 계산
 *   4) 갱신:   W ← W − 학습률 × 기울기   (경사하강법, 여기서는 개선형인 Adam 사용)
 *   입력과 출력은 Z점수 (x − 평균)/표준편차 로 표준화해서 학습한다.
 * ===================================================================== */
(function (DN) {
  'use strict';
  const M = DN.math, T = DN.tools, CH = DN.chart;

  const ACT = {
    relu: { f: (z) => (z > 0 ? z : 0), d: (z) => (z > 0 ? 1 : 0), name: 'ReLU' },
    tanh: { f: Math.tanh, d: (z, a) => 1 - a * a, name: 'tanh' },
    sigmoid: { f: (z) => 1 / (1 + Math.exp(-z)), d: (z, a) => a * (1 - a), name: 'sigmoid' },
  };

  class MLP {
    constructor(sizes, actName, rng) {
      this.sizes = sizes;
      this.actName = actName;
      this.act = ACT[actName];
      this.W = []; this.b = [];
      for (let l = 0; l < sizes.length - 1; l++) {
        const nin = sizes[l], nout = sizes[l + 1];
        // 가중치 초기값: ReLU는 He 초기화, tanh/sigmoid는 Xavier 초기화
        const scale = actName === 'relu' ? Math.sqrt(2 / nin) : Math.sqrt(1 / nin);
        this.W.push(Float64Array.from({ length: nout * nin }, () => M.randn(rng) * scale));
        this.b.push(new Float64Array(nout));
      }
    }
    get paramCount() { return this.W.reduce((s, w, l) => s + w.length + this.b[l].length, 0); }

    /** 순전파: 각 층의 z(활성화 전)와 a(활성화 후)를 모두 저장 (역전파에 필요) */
    forward(x) {
      const zs = [], as = [Float64Array.from(x)];
      const L = this.W.length;
      for (let l = 0; l < L; l++) {
        const nin = this.sizes[l], nout = this.sizes[l + 1], W = this.W[l], b = this.b[l], a = as[l];
        const z = new Float64Array(nout), out = new Float64Array(nout);
        for (let o = 0; o < nout; o++) {
          let s = b[o];
          for (let i = 0; i < nin; i++) s += W[o * nin + i] * a[i];
          z[o] = s;
          out[o] = l === L - 1 ? s : this.act.f(s); // 출력층은 회귀이므로 활성화 없이(항등함수)
        }
        zs.push(z); as.push(out);
      }
      return { zs, as };
    }
    predict(x) { const { as } = this.forward(x); return as[as.length - 1][0]; }

    /** 미니배치 하나에 대해 기울기 계산 (역전파) */
    gradients(batchX, batchY) {
      const L = this.W.length;
      const gW = this.W.map((w) => new Float64Array(w.length));
      const gb = this.b.map((b) => new Float64Array(b.length));
      const B = batchX.length;
      for (let s = 0; s < B; s++) {
        const { zs, as } = this.forward(batchX[s]);
        // 출력층의 오차 신호: ∂MSE/∂ŷ = 2(ŷ − y)/B
        let delta = Float64Array.of((2 * (as[L][0] - batchY[s])) / B);
        for (let l = L - 1; l >= 0; l--) {
          const nin = this.sizes[l], nout = this.sizes[l + 1], W = this.W[l], aPrev = as[l];
          for (let o = 0; o < nout; o++) {
            gb[l][o] += delta[o];
            for (let i = 0; i < nin; i++) gW[l][o * nin + i] += delta[o] * aPrev[i];
          }
          if (l > 0) {
            // 연쇄법칙: 이전 층으로 오차를 되돌려 보내면서 활성화 함수의 미분을 곱한다
            const prev = new Float64Array(nin);
            for (let i = 0; i < nin; i++) {
              let s2 = 0;
              for (let o = 0; o < nout; o++) s2 += W[o * nin + i] * delta[o];
              prev[i] = s2 * this.act.d(zs[l - 1][i], aPrev[i]);
            }
            delta = prev;
          }
        }
      }
      return { gW, gb };
    }
    snapshot() { return { W: this.W.map((w) => Float64Array.from(w)), b: this.b.map((b) => Float64Array.from(b)) }; }
    restore(s) { this.W = s.W.map((w) => Float64Array.from(w)); this.b = s.b.map((b) => Float64Array.from(b)); }
  }

  /** Adam 최적화: 기울기의 이동평균(m)과 제곱의 이동평균(v)으로 보폭을 자동 조절하는 경사하강법 */
  class Adam {
    constructor(net, lr) {
      this.lr = lr; this.t = 0; this.b1 = 0.9; this.b2 = 0.999; this.eps = 1e-8;
      this.mW = net.W.map((w) => new Float64Array(w.length)); this.vW = net.W.map((w) => new Float64Array(w.length));
      this.mb = net.b.map((b) => new Float64Array(b.length)); this.vb = net.b.map((b) => new Float64Array(b.length));
    }
    step(net, { gW, gb }) {
      this.t++;
      const { b1, b2, eps, lr } = this;
      const c1 = 1 - b1 ** this.t, c2 = 1 - b2 ** this.t;
      const upd = (P, G, Mm, V) => {
        for (let k = 0; k < P.length; k++) {
          Mm[k] = b1 * Mm[k] + (1 - b1) * G[k];
          V[k] = b2 * V[k] + (1 - b2) * G[k] * G[k];
          P[k] -= (lr * (Mm[k] / c1)) / (Math.sqrt(V[k] / c2) + eps);
        }
      };
      for (let l = 0; l < net.W.length; l++) { upd(net.W[l], gW[l], this.mW[l], this.vW[l]); upd(net.b[l], gb[l], this.mb[l], this.vb[l]); }
    }
  }

  const tick = () => new Promise((r) => setTimeout(r, 0));
  const mse = (net, X, Y) => { let s = 0; for (let i = 0; i < X.length; i++) s += (net.predict(X[i]) - Y[i]) ** 2; return s / Math.max(1, X.length); };

  /**
   * 신경망 학습 전체 과정 (다른 도구에서도 재사용)
   * cols: 입력 열 배열들, y: 출력 배열
   */
  async function trainNetwork(cols, y, opt = {}, ctx = {}) {
    const hidden = opt.hidden || [16, 16];
    const act = opt.activation || 'tanh';
    const epochs = opt.epochs || 500;
    const lr = opt.lr || 0.01;
    const n = y.length, nIn = cols.length;
    const rng = M.rng(opt.seed || 2026);

    // 데이터 나누기: 테스트 20%(최종 채점용, 학습에 절대 사용 안 함)
    //               나머지 중 15%는 검증용(언제 학습을 멈출지 고르는 데만 사용)
    const { train: trainAll, test } = opt.split || T.split(n, 0.2, 1);
    let train = trainAll, val = [];
    if (opt.earlyStop !== false && trainAll.length >= 40) {
      const k = Math.round(trainAll.length * 0.15);
      val = trainAll.slice(0, k); train = trainAll.slice(k);
    }

    // Z점수 표준화 (평균과 표준편차는 학습 데이터에서만 계산)
    const xm = cols.map((c) => M.mean(T.pick(c, train)));
    const xs = cols.map((c) => M.std(T.pick(c, train), false) || 1);
    const ym = M.mean(T.pick(y, train)), ys = M.std(T.pick(y, train), false) || 1;
    const rowZ = (i) => cols.map((c, j) => (c[i] - xm[j]) / xs[j]);
    const Xtr = train.map(rowZ), Ytr = train.map((i) => (y[i] - ym) / ys);
    const watch = val.length ? val : test;             // 그래프에 함께 그릴 데이터
    const Xw = watch.map(rowZ), Yw = watch.map((i) => (y[i] - ym) / ys);

    const net = new MLP([nIn, ...hidden, 1], act, rng);
    const opt2 = new Adam(net, lr);
    const batch = Math.min(32, Xtr.length);
    const history = [];
    let best = { loss: Infinity, epoch: epochs, snap: null };
    let last = performance.now();

    for (let ep = 1; ep <= epochs; ep++) {
      const order = M.shuffle(M.range(Xtr.length), rng);
      for (let s = 0; s < order.length; s += batch) {
        const ids = order.slice(s, s + batch);
        opt2.step(net, net.gradients(ids.map((i) => Xtr[i]), ids.map((i) => Ytr[i])));
      }
      const lt = mse(net, Xtr, Ytr), lw = Xw.length ? mse(net, Xw, Yw) : lt;
      history.push([ep, lt, lw]);
      // 검증 손실이 가장 낮았던 시점의 가중치를 기억 (조기 종료 아이디어)
      if (val.length && lw < best.loss) best = { loss: lw, epoch: ep, snap: net.snapshot() };

      if (performance.now() - last > 40 || ep === epochs) {
        if (ctx.signal && ctx.signal.aborted) throw new DN.ToolError('학습을 중지했습니다.');
        ctx.progress && ctx.progress({ frac: ep / epochs, text: `학습 ${ep}/${epochs}회 · 학습 손실 ${M.fmt(lt, 3)}${Xw.length ? ` · ${val.length ? '검증' : '테스트'} 손실 ${M.fmt(lw, 3)}` : ''}` });
        await tick();
        last = performance.now();
      }
    }
    if (best.snap) net.restore(best.snap);

    const predictRaw = (vals) => net.predict(vals.map((v, j) => (v - xm[j]) / xs[j])) * ys + ym;
    return { net, history, bestEpoch: best.epoch, earlyStopped: !!best.snap, watchLabel: val.length ? '검증 손실' : '테스트 손실', train, val, test, xm, xs, predictRaw, act, hidden, epochs, lr };
  }

  async function run(args, ctx = {}) {
    let cols, y, inputs, output, dsTitle, dropped = 0;
    const xv = T.numArray(args.x_values), yv = T.numArray(args.y_values);
    if (xv && yv) {
      if (xv.length !== yv.length) throw new DN.ToolError('x 값과 y 값의 개수가 다릅니다.');
      cols = [xv]; y = yv; inputs = ['x']; output = 'y'; dsTitle = '대화에서 입력한 데이터';
    } else {
      const ds = DN.data.get(args.dataset);
      if (args.dataset && ds.name !== DN.data.activeName) DN.data.setActive(ds.name);
      output = DN.data.resolveColumn(ds, args.output || args.y || ds.defaults.output);
      let inp = args.inputs;
      if (typeof inp === 'string') inp = inp.split(/[,\s]+/).filter(Boolean);
      if (!inp || !inp.length) inp = args.x ? [args.x] : ds.defaults.inputs.filter((c) => c !== output);
      if (!inp.length) inp = ds.numeric.filter((c) => c !== output);
      inputs = [...new Set(inp.map((c) => DN.data.resolveColumn(ds, c)))].filter((c) => c !== output);
      if (!inputs.length) throw new DN.ToolError('입력으로 쓸 열이 없습니다.');
      const sel = DN.data.select(ds, [...inputs, output]);
      cols = sel.arrays.slice(0, -1); y = sel.arrays[sel.arrays.length - 1]; dropped = sel.dropped; dsTitle = ds.title;
    }
    T.requireN(y.length, 8, '인공신경망');

    let hidden = args.hidden_layers;
    if (typeof hidden === 'string') hidden = hidden.split(/[,\s]+/).map(Number);
    if (typeof hidden === 'number') hidden = [hidden];
    hidden = (Array.isArray(hidden) && hidden.length ? hidden : [16, 16]).map((h) => Math.max(1, Math.min(128, Math.round(Number(h)) || 16))).slice(0, 4);
    const activation = ACT[String(args.activation || '').toLowerCase()] ? String(args.activation).toLowerCase() : 'tanh';
    const epochs = Math.max(50, Math.min(5000, Math.round(Number(args.epochs) || 500)));
    const lr = Math.max(1e-4, Math.min(0.5, Number(args.learning_rate) || 0.01));

    const res = await trainNetwork(cols, y, { hidden, activation, epochs, lr }, ctx);
    const pred = M.range(y.length).map((i) => res.predictRaw(cols.map((c) => c[i])));
    const evalIdx = res.test.length ? res.test : res.train;
    const yTe = T.pick(y, evalIdx), pTe = T.pick(pred, evalIdx);
    const yTr = T.pick(y, res.train), pTr = T.pick(pred, res.train);
    const r2Test = M.r2(yTe, pTe), rmseTest = M.rmse(yTe, pTe), r2Train = M.r2(yTr, pTr);

    // 입력 변수 중요도 (순열 중요도): 한 열을 무작위로 섞었을 때 오차가 얼마나 커지는지
    let importance = null;
    if (inputs.length > 1) {
      const rng = M.rng(99);
      importance = inputs.map((name, j) => {
        const shuffled = M.shuffle(evalIdx.map((i) => cols[j][i]), rng);
        const p = evalIdx.map((i, k) => res.predictRaw(cols.map((c, jj) => (jj === j ? shuffled[k] : c[i]))));
        return { label: name, value: Math.max(0, M.rmse(yTe, p) / (rmseTest || 1e-12) - 1) * 100 };
      }).sort((a, b) => b.value - a.value);
    }

    const means = Object.fromEntries(inputs.map((c, j) => [c, M.mean(cols[j])]));
    T.models.neural = {
      kind: 'neural', label: '인공신경망', inputs, output, means,
      ranges: Object.fromEntries(inputs.map((c, j) => [c, [M.min(cols[j]), M.max(cols[j])]])),
      predict: (o) => res.predictRaw(inputs.map((c) => (o[c] !== undefined ? o[c] : means[c]))),
    };
    T.models.latest = 'neural';

    const structure = `입력 ${inputs.length} → ${hidden.map((h) => `은닉 ${h}`).join(' → ')} → 출력 1`;
    const hist = res.history.filter((_, i) => i % Math.ceil(res.history.length / 300) === 0 || i === res.history.length - 1);
    const blocks = [
      { type: 'equation', text: structure, note: `활성화 함수 ${ACT[activation].name} · 가중치와 편향 ${res.net.paramCount}개 · 학습률 ${lr} · ${epochs}회 학습` },
      T.metrics([['R² (테스트)', M.fmt(r2Test, 4)], ['RMSE (테스트)', M.fmt(rmseTest, 4)], ['R² (학습)', M.fmt(r2Train, 4)], ['학습/검증/테스트', `${res.train.length} / ${res.val.length} / ${res.test.length}개`]]),
      { type: 'chart', caption: res.earlyStopped ? `검증 손실이 가장 낮았던 ${res.bestEpoch}회차의 가중치를 최종 모델로 사용했습니다 (조기 종료). 테스트 데이터는 학습에 쓰지 않고 마지막 채점에만 썼습니다.` : '데이터가 적어 검증 세트 없이 끝까지 학습했습니다.', svg: CH.xy({
        title: '학습 곡선 (손실이 줄어드는 과정)', xLabel: '학습 횟수 (epoch)', yLabel: '손실 MSE (로그 눈금)', yLog: true,
        series: [
          { type: 'line', points: hist.map(([e, a]) => [e, a]), color: CH.colors.sea, label: '학습 손실' },
          ...(res.val.length || res.test.length ? [{ type: 'line', points: hist.map(([e, , b]) => [e, b]), color: CH.colors.hull, dash: '6 4', label: res.watchLabel }] : []),
        ],
      }) },
    ];
    if (inputs.length === 1) {
      const x = cols[0];
      blocks.push({ type: 'chart', caption: dsTitle, svg: CH.xy({
        title: `신경망 예측 곡선: ${output} vs ${inputs[0]}`, xLabel: inputs[0], yLabel: output,
        series: [
          { type: 'line', points: T.curve((v) => res.predictRaw([v]), M.min(x), M.max(x)), color: CH.colors.hull, label: '신경망 예측' },
          { type: 'scatter', points: [...res.train, ...res.val].map((i) => [x[i], y[i]]), color: CH.colors.ink, label: '학습 데이터' },
          { type: 'scatter', points: res.test.map((i) => [x[i], y[i]]), color: CH.colors.hull, hollow: true, label: '테스트 데이터' },
        ],
      }) });
    } else {
      const lo = Math.min(M.min(y), M.min(pred)), hi = Math.max(M.max(y), M.max(pred));
      blocks.push({ type: 'chart', caption: '점이 대각선에 가까울수록 정확한 예측입니다.', svg: CH.xy({
        title: `실제값 vs 예측값 (${output})`, xLabel: `실제 ${output}`, yLabel: `예측 ${output}`,
        series: [
          { type: 'line', points: [[lo, lo], [hi, hi]], color: CH.colors.steel, dash: '4 4', width: 1.4, label: '완벽한 예측' },
          { type: 'scatter', points: [...res.train, ...res.val].map((i) => [y[i], pred[i]]), color: CH.colors.ink, label: '학습 데이터' },
          { type: 'scatter', points: res.test.map((i) => [y[i], pred[i]]), color: CH.colors.hull, hollow: true, label: '테스트 데이터' },
        ],
      }) });
      blocks.push({ type: 'chart', caption: '해당 입력을 무작위로 섞었을 때 테스트 오차가 늘어난 비율. 클수록 예측에 중요한 변수입니다.', svg: CH.hbars({
        title: '입력 변수 중요도', items: importance.map((d) => ({ ...d, text: `+${M.fmt(d.value, 3)}%` })),
      }) });
    }

    return {
      title: '인공신경망 · ' + structure,
      forLLM: {
        model: 'neural_network_mlp', data: dsTitle, inputs, output, structure, activation: ACT[activation].name,
        parameters: res.net.paramCount, epochs, learning_rate: lr, best_epoch: res.bestEpoch,
        n_train: res.train.length, n_validation: res.val.length, n_test: res.test.length, early_stopped: res.earlyStopped,
        r2_test: M.round(r2Test, 4), rmse_test: M.round(rmseTest, 4), r2_train: M.round(r2Train, 4),
        overfitting_suspected: r2Train - r2Test > 0.1,
        input_importance_percent: importance ? Object.fromEntries(importance.map((d) => [d.label, M.round(d.value, 3)])) : undefined,
        dropped_rows: dropped,
      },
      blocks,
      text: `**${inputs.join(', ')} → ${output}** 를 예측하는 인공신경망을 학습했습니다.\n\n- 구조: ${structure} (활성화 함수 ${ACT[activation].name}, 가중치·편향 ${res.net.paramCount}개)\n- 테스트 데이터(학습에 안 쓴 ${res.test.length}개) R² = **${M.fmt(r2Test, 4)}**, RMSE = ${M.fmt(rmseTest, 4)}\n- 학습 R² = ${M.fmt(r2Train, 4)} ${r2Train - r2Test > 0.1 ? '→ 학습 성능이 테스트보다 훨씬 좋아 **과적합 의심**' : '→ 학습과 테스트 성능이 비슷해 과적합은 크지 않습니다'}${importance ? `\n- 가장 중요한 입력: **${importance[0].label}** (섞으면 오차 +${M.fmt(importance[0].value, 3)}%)` : ''}`,
    };
  }

  T.register({
    name: 'neural_network',
    label: '인공신경망',
    train: trainNetwork, MLP, ACT,
    schema: {
      description: '인공신경망(MLP) 회귀. 입력 열 여러 개로 출력 열 하나를 예측하도록 학습하고 학습 곡선, 예측 정확도, 입력 변수 중요도를 보여준다.',
      parameters: {
        type: 'object',
        properties: {
          dataset: { type: 'string', description: '데이터 이름. 생략하면 현재 데이터' },
          inputs: { type: 'array', items: { type: 'string' }, description: '입력 열 이름 목록. 생략하면 출력 열을 뺀 모든 숫자 열' },
          output: { type: 'string', description: '예측할 출력 열 이름' },
          hidden_layers: { type: 'array', items: { type: 'integer' }, description: '은닉층별 뉴런 수. 기본 [16,16]' },
          activation: { type: 'string', enum: ['relu', 'tanh', 'sigmoid'], description: '활성화 함수. 기본 tanh' },
          epochs: { type: 'integer', description: '학습 횟수 50~5000. 기본 500' },
          learning_rate: { type: 'number', description: '학습률. 기본 0.01' },
        },
      },
    },
    run,
  });
})(window.DN = window.DN || {});
