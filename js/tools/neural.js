/* =====================================================================
 * tools/neural.js — 인공신경망 도구  (계산: 과제 2 nn.js 의 MLP·Trainer 코드)
 * ---------------------------------------------------------------------
 * LLM이 "신경망으로 예측해줘"라고 판단하면 이 도구를 부른다.
 * 실제 계산은 js/assignments/nn-core.js 에 있는 과제 2 원본 코드가 한다.
 *
 *   NN.Trainer  : 학습/시험 데이터 나누기(무작위 20% 또는 선체 단위), 표준화,
 *                 비교용 회귀 모델 3개(직선, 3차 곡선, 입력 전체 선형회귀) 준비
 *   NN.MLP      : 순전파 z = Σ(w·x) + b → a = f(z),  역전파(체인 룰),  Adam 최적화
 *
 * 이 파일이 하는 일은 '연결'이다.
 *   ① 대화에서 받은 열 이름으로 Trainer 에 넣을 X, y, 선체 열쇠를 만든다
 *   ② 학습을 조금씩 나눠 돌리며 진행 상황을 화면에 보여준다
 *   ③ 결과(학습 곡선, 예측 vs 실제, 모델 비교, 변수 중요도)를 그래프로 만든다
 * ===================================================================== */
(function (DN) {
  'use strict';
  const M = DN.math, T = DN.tools, CH = DN.chart;
  const tick = () => new Promise((r) => setTimeout(r, 0));
  const SEED = 42; // 과제 2와 같은 난수 시드 → 같은 설정이면 같은 결과

  /** 대화 인자 → Trainer 입력 (X 행렬, y, 선체 열쇠) */
  function prepare(args) {
    const xv = T.numArray(args.x_values), yv = T.numArray(args.y_values);
    if (xv && yv) {
      if (xv.length !== yv.length) throw new DN.ToolError('x 값과 y 값의 개수가 다릅니다.');
      return { X: xv.map((v) => [v]), y: yv, keys: null, inputs: ['x'], output: 'y', dsTitle: '대화에서 입력한 데이터', dropped: 0, cols: [xv] };
    }
    const ds = DN.data.get(args.dataset);
    if (args.dataset && ds.name !== DN.data.activeName) DN.data.setActive(ds.name);
    const output = DN.data.resolveColumn(ds, args.output || args.y || ds.defaults.output);
    let inp = args.inputs;
    if (typeof inp === 'string') inp = inp.split(/[,，]+/).map((s) => s.trim()).filter(Boolean);
    if (!inp || !inp.length) inp = args.x ? [args.x] : ds.defaults.inputs.filter((c) => c !== output);
    if (!inp.length) inp = ds.numeric.filter((c) => c !== output);
    const inputs = [...new Set(inp.map((c) => DN.data.resolveColumn(ds, c)))].filter((c) => c !== output);
    if (!inputs.length) throw new DN.ToolError('입력으로 쓸 열이 없습니다.');
    const group = ds.groupBy || [];
    const sel = DN.data.select(ds, [...inputs, output, ...group]);
    const a = sel.arrays, n = sel.n, d = inputs.length;
    const X = M.range(n).map((i) => inputs.map((_, j) => a[j][i]));
    const y = a[d];
    const keys = group.length ? M.range(n).map((i) => group.map((_, g) => a[d + 1 + g][i]).join(',')) : null;
    return { X, y, keys, inputs, output, dsTitle: ds.title, dropped: sel.dropped, cols: inputs.map((_, j) => a[j]), aliases: ds.aliases };
  }

  /** 과제 2의 Trainer 로 학습 (화면이 멈추지 않게 조금씩 나눠서) */
  async function train(cfg, ctx = {}, label = '') {
    const tr = new window.NN.Trainer(cfg);
    const per = Math.max(1, Math.round(cfg.epochs / 120)); // 과제 2 화면과 같은 단위로 나눠야 결과가 같다
    let last = 0;
    while (!tr.finished) {
      tr.runEpochs(per);
      if (performance.now() - last > 40 || tr.finished) {
        if (ctx.signal && ctx.signal.aborted) throw new DN.ToolError('학습을 중지했습니다.');
        const h = tr.hist;
        ctx.progress && ctx.progress({ frac: tr.epoch / cfg.epochs, text: `${label}학습 ${tr.epoch.toLocaleString()} / ${cfg.epochs.toLocaleString()}번 · 학습 오차 ${M.fmt(h.train[h.train.length - 1], 3)} · 시험 오차 ${M.fmt(h.test[h.test.length - 1], 3)}` });
        await tick();
        last = performance.now();
      }
    }
    return tr;
  }

  /** 인자 정리 (과제 2 화면의 선택지와 같은 범위) */
  function options(args, hasKeys) {
    let hidden = args.hidden_layers;
    if (typeof hidden === 'string') hidden = hidden.split(/[,\s]+/).map(Number);
    if (typeof hidden === 'number') hidden = [hidden];
    hidden = (Array.isArray(hidden) && hidden.length ? hidden : [16, 16]).map((h) => Math.max(1, Math.min(64, Math.round(Number(h)) || 16))).slice(0, 3);
    const act = window.NN.ACT[String(args.activation || '').toLowerCase()] ? String(args.activation).toLowerCase() : 'relu';
    const epochs = Math.max(50, Math.min(3000, Math.round(Number(args.epochs) || 1000)));
    const lr = Math.max(0.0005, Math.min(0.1, Number(args.learning_rate) || 0.01));
    const wantHull = /hull|group|선체/i.test(String(args.split || ''));
    const split = wantHull && hasKeys ? 'group' : 'random';
    return { hidden, act, epochs, lr, split, hullIgnored: wantHull && !hasKeys };
  }

  const paramCount = (net) => { let s = 0; for (let l = 1; l <= net.L; l++) s += net.W[l].length + net.b[l].length; return s; };
  const splitLabel = (tr, split) => (split === 'group' ? `선체 단위 (처음 보는 선체 ${new Set(tr.te.map((i) => tr.cfg.keys[i])).size}척)` : '무작위 20%');

  async function run(args, ctx = {}) {
    const p = prepare(args);
    T.requireN(p.y.length, 30, '인공신경망');
    const o = options(args, !!p.keys);
    const cfg = { X: p.X, y: p.y, keys: p.keys, hidden: o.hidden, act: o.act, lr: o.lr, epochs: o.epochs, seed: SEED, split: o.split };
    const tr = await train(cfg, ctx);
    const ev = tr.evaluate();
    const structure = `입력 ${p.inputs.length} → ${o.hidden.map((h) => `은닉 ${h}`).join(' → ')} → 출력 1`;
    const actLabel = window.NN.ACT[o.act].label;

    // 입력 변수 중요도 (기말에서 추가): 시험 데이터에서 한 입력만 무작위로 섞었을 때 오차가 얼마나 커지나
    let importance = null;
    if (p.inputs.length > 1) {
      const rng = M.rng(99), te = tr.te, base = ev.test.rmse || 1e-12;
      importance = p.inputs.map((name, j) => {
        const sh = M.shuffle(te.map((i) => p.X[i][j]), rng);
        const pred = te.map((i, k) => tr.predictRaw(p.X[i].map((v, jj) => (jj === j ? sh[k] : v))));
        return { label: DN.data.shortName(name), value: Math.max(0, M.rmse(ev.test.act, pred) / base - 1) * 100 };
      }).sort((a, b) => b.value - a.value);
    }

    const means = Object.fromEntries(p.inputs.map((c, j) => [c, M.mean(p.cols[j])]));
    T.models.neural = {
      kind: 'neural', label: '인공신경망', aliases: p.aliases, inputs: p.inputs, output: p.output, means,
      ranges: Object.fromEntries(p.inputs.map((c, j) => [c, [M.min(p.cols[j]), M.max(p.cols[j])]])),
      predict: (obj) => tr.predictRaw(p.inputs.map((c) => (obj[c] !== undefined ? obj[c] : means[c]))),
    };
    T.models.latest = 'neural';

    const models = [{ label: '인공신경망', test: ev.test, train: ev.train }, ...tr.baselines];
    const best = [...models].sort((a, b) => a.test.rmse - b.test.rmse)[0];
    const h = tr.hist, stepN = Math.max(1, Math.ceil(h.epoch.length / 300));
    const hi = h.epoch.map((e, i) => i).filter((i) => i % stepN === 0 || i === h.epoch.length - 1);
    const blocks = [
      { type: 'equation', text: structure, note: `활성화 함수 ${actLabel} · 가중치와 편향 ${paramCount(tr.net)}개 · 학습 ${o.epochs.toLocaleString()}번 · 학습 속도 ${o.lr} · 시험 데이터 ${splitLabel(tr, o.split)}` },
      T.metrics([['R² (시험)', M.fmt(ev.test.r2, 4)], ['RMSE (시험)', M.fmt(ev.test.rmse, 4)], ['R² (학습)', M.fmt(ev.train.r2, 4)], ['학습 / 시험', `${tr.tr.length} / ${tr.te.length}개`]]),
      { type: 'chart', caption: '시험 오차가 학습 오차와 함께 줄어들면 잘 배우는 중이고, 시험 오차만 다시 올라가면 과적합입니다.', svg: CH.xy({
        title: '학습 곡선 (과제 2 Trainer)', xLabel: '학습 횟수 (epoch)', yLabel: '오차 MSE (로그 눈금)', yLog: true,
        series: [
          { type: 'line', points: hi.map((i) => [h.epoch[i], h.train[i]]), color: CH.colors.sea, label: '학습 데이터 오차' },
          { type: 'line', points: hi.map((i) => [h.epoch[i], h.test[i]]), color: CH.colors.hull, dash: '6 4', label: '시험 데이터 오차' },
        ],
      }) },
    ];
    if (p.inputs.length === 1) {
      const x = p.cols[0];
      blocks.push({ type: 'chart', caption: p.dsTitle, svg: CH.xy({
        title: `신경망 예측 곡선: ${DN.data.shortName(p.output)} vs ${DN.data.shortName(p.inputs[0])}`, xLabel: p.inputs[0], yLabel: p.output,
        series: [
          { type: 'line', points: T.curve((v) => tr.predictRaw([v]), M.min(x), M.max(x)), color: CH.colors.hull, label: '신경망 예측' },
          { type: 'scatter', points: tr.tr.map((i) => [p.X[i][0], p.y[i]]), color: CH.colors.ink, size: 3, label: '학습 데이터' },
          { type: 'scatter', points: tr.te.map((i) => [p.X[i][0], p.y[i]]), color: CH.colors.hull, hollow: true, label: '시험 데이터' },
        ],
      }) });
    } else {
      const all = [...ev.train.act, ...ev.test.act, ...ev.train.pred, ...ev.test.pred];
      const lo = M.min(all), hiV = M.max(all);
      blocks.push({ type: 'chart', caption: '점이 대각선에 가까울수록 정확한 예측입니다.', svg: CH.xy({
        title: `실제값 vs 예측값 (${DN.data.shortName(p.output)})`, xLabel: `실제 ${p.output}`, yLabel: `예측 ${p.output}`,
        series: [
          { type: 'line', points: [[lo, lo], [hiV, hiV]], color: CH.colors.steel, dash: '4 4', width: 1.4, label: '완벽한 예측' },
          { type: 'scatter', points: ev.train.act.map((a, i) => [a, ev.train.pred[i]]), color: CH.colors.ink, size: 3, label: '학습 데이터' },
          { type: 'scatter', points: ev.test.act.map((a, i) => [a, ev.test.pred[i]]), color: CH.colors.hull, hollow: true, label: '시험 데이터' },
        ],
      }) });
    }
    blocks.push({ type: 'table', head: ['같은 시험 데이터로 비교', '시험 R²', '시험 RMSE', ''], rows: models.map((m) => [m.label, M.fmt(m.test.r2, 4), M.fmt(m.test.rmse, 4), m === best ? '선택' : '']) });
    if (importance) {
      blocks.push({ type: 'chart', caption: '해당 입력을 무작위로 섞었을 때 시험 오차가 늘어난 비율. 클수록 예측에 중요한 변수입니다 (기말 과제에서 추가).', svg: CH.hbars({
        title: '입력 변수 중요도', items: importance.map((d) => ({ ...d, text: `+${M.fmt(d.value, 3)}%` })),
      }) });
    }
    if (o.hullIgnored) blocks.push({ type: 'note', text: '이 데이터에는 선체 구분 정보가 없어 무작위 20%로 시험했습니다.' });

    return {
      title: '인공신경망 · ' + structure,
      source: '과제 2 코드 · nn.js Trainer',
      forLLM: {
        model: 'neural_network_mlp', engine: '과제 2 nn.js (MLP + Adam, Trainer)', data: p.dsTitle, inputs: p.inputs, output: p.output,
        structure, activation: actLabel, parameters: paramCount(tr.net), epochs: o.epochs, learning_rate: o.lr,
        test_split: splitLabel(tr, o.split), n_train: tr.tr.length, n_test: tr.te.length,
        r2_test: M.round(ev.test.r2, 4), rmse_test: M.round(ev.test.rmse, 4), r2_train: M.round(ev.train.r2, 4),
        comparison_same_test_data: models.map((m) => ({ model: m.label, r2_test: M.round(m.test.r2, 4), rmse_test: M.round(m.test.rmse, 4) })),
        best_model: best.label,
        input_importance_percent: importance ? Object.fromEntries(importance.map((d) => [d.label, M.round(d.value, 3)])) : undefined,
        dropped_rows: p.dropped,
      },
      blocks,
      text: `과제 2에서 만든 신경망 코드로 **${p.inputs.map(DN.data.shortName).join(', ')} → ${DN.data.shortName(p.output)}** 예측 모델을 학습했습니다.\n\n- 구조: ${structure} (활성화 함수 ${actLabel})\n- 시험 데이터(${splitLabel(tr, o.split)}) R² = **${M.fmt(ev.test.r2, 4)}**, RMSE = ${M.fmt(ev.test.rmse, 4)}\n- 같은 시험 데이터에서 가장 정확한 모델: **${best.label}**${importance ? `\n- 가장 중요한 입력: **${importance[0].label}**` : ''}`,
    };
  }

  T.register({
    name: 'neural_network',
    label: '인공신경망',
    prepare, train, options, splitLabel,
    schema: {
      description: '과제 2의 신경망 코드(nn.js)로 다층 퍼셉트론을 학습한다. 여러 입력 열로 출력 열을 예측하고, 학습 곡선, 예측 vs 실제, 직선·3차 곡선·선형회귀와의 비교, 입력 변수 중요도를 보여준다. split=hull이면 처음 보는 선체로 시험한다.',
      parameters: {
        type: 'object',
        properties: {
          dataset: { type: 'string', description: '데이터 이름. 생략하면 현재 데이터' },
          inputs: { type: 'array', items: { type: 'string' }, description: '입력 열 이름 목록. 생략하면 출력 열을 뺀 모든 숫자 열' },
          output: { type: 'string', description: '예측할 출력 열 이름' },
          hidden_layers: { type: 'array', items: { type: 'integer' }, description: '은닉층별 노드 수 (1~3층, 4/8/16/32 등). 기본 [16,16]' },
          activation: { type: 'string', enum: ['relu', 'tanh', 'sigmoid'], description: '활성화 함수. 기본 relu' },
          epochs: { type: 'integer', description: '학습 횟수. 기본 1000' },
          learning_rate: { type: 'number', description: '학습 속도. 기본 0.01' },
          split: { type: 'string', enum: ['random', 'hull'], description: '시험 데이터: random(무작위 20%) 또는 hull(선체 단위, 처음 보는 선체로 평가)' },
        },
      },
    },
    run,
  });
})(window.DN = window.DN || {});
