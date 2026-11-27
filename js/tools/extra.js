/* =====================================================================
 * tools/extra.js — 세 프로그램을 묶어 쓰는 보조 도구
 *   describe_data   : 기초 통계량 (평균·분산·표준편차·정규분포 확인)
 *   predict         : 마지막으로 학습한 모델로 새 값 예측
 *   compare_models  : 선형 vs 비선형 vs 신경망 성능 비교
 * ===================================================================== */
(function (DN) {
  'use strict';
  const M = DN.math, T = DN.tools, CH = DN.chart;

  /* ------------------------------------------------------------ 기초 통계 */
  function statsOf(v) {
    const mean = M.mean(v), sd = M.std(v);
    const z = v.map((x) => (x - mean) / (sd || 1));
    return {
      n: v.length, mean, sd, variance: sd * sd, min: M.min(v), median: M.median(v), max: M.max(v),
      within1sd: z.filter((q) => Math.abs(q) <= 1).length / v.length,
      outliers: z.filter((q) => Math.abs(q) > 3).length,
    };
  }

  async function describe(args) {
    const ds = DN.data.get(args.dataset);
    if (args.dataset && ds.name !== DN.data.activeName) DN.data.setActive(ds.name);

    if (args.column) {
      const col = DN.data.resolveColumn(ds, args.column);
      const v = DN.data.select(ds, [col]).arrays[0];
      const s = statsOf(v);
      // 히스토그램 구간 수: 스터지스 공식 k = 1 + log₂n
      const k = Math.max(5, Math.ceil(1 + Math.log2(v.length)));
      const w = (s.max - s.min) / k || 1;
      const bins = M.range(k).map((i) => [s.min + i * w, s.min + (i + 1) * w, 0]);
      for (const x of v) bins[Math.min(k - 1, Math.floor((x - s.min) / w))][2]++;
      const pdf = T.curve((x) => M.normalPdf(x, s.mean, s.sd) * v.length * w, s.min - w, s.max + w);
      return {
        title: `기초 통계 · ${col}`,
        forLLM: { data: ds.title, column: col, n: s.n, mean: M.round(s.mean), std: M.round(s.sd), variance: M.round(s.variance), min: s.min, median: s.median, max: s.max, share_within_1sd: M.round(s.within1sd, 3), outliers_over_3sd: s.outliers },
        blocks: [
          T.metrics([['평균', M.fmt(s.mean)], ['표준편차', M.fmt(s.sd)], ['분산', M.fmt(s.variance)], ['중앙값', M.fmt(s.median)], ['최솟값', M.fmt(s.min)], ['최댓값', M.fmt(s.max)]]),
          { type: 'chart', caption: `평균 ± 1σ 안에 ${M.fmt(s.within1sd * 100, 3)}%가 있습니다 (정규분포라면 약 68%).`, svg: CH.xy({
            title: `${col} 분포와 정규분포 곡선`, xLabel: col, yLabel: '개수',
            series: [
              { type: 'bars', bars: bins, color: CH.colors.ink, label: '히스토그램' },
              { type: 'line', points: pdf, color: CH.colors.hull, label: `정규분포 N(${M.fmt(s.mean, 3)}, ${M.fmt(s.sd, 3)}²)` },
            ],
          }) },
        ],
        text: `**${col}** (${s.n}개)\n\n- 평균 ${M.fmt(s.mean)}, 표준편차 ${M.fmt(s.sd)}, 분산 ${M.fmt(s.variance)}\n- 범위 ${M.fmt(s.min)} ~ ${M.fmt(s.max)}, 중앙값 ${M.fmt(s.median)}\n- 평균 ± 1σ 안에 ${M.fmt(s.within1sd * 100, 3)}% (정규분포면 약 68%)\n- |Z| > 3 인 이상치: ${s.outliers}개`,
      };
    }

    const cols = ds.numeric;
    const target = ds.defaults.output;
    const rows = [], forCols = {};
    for (const c of cols) {
      const s = statsOf(DN.data.select(ds, [c]).arrays[0]);
      rows.push([c, s.n, M.fmt(s.mean), M.fmt(s.sd), M.fmt(s.min), M.fmt(s.max)]);
      forCols[c] = { mean: M.round(s.mean), std: M.round(s.sd), min: s.min, max: s.max };
    }
    const blocks = [{ type: 'table', head: ['열', '개수', '평균', '표준편차', '최솟값', '최댓값'], rows }];
    const corr = {};
    if (cols.length > 1 && cols.includes(target)) {
      for (const c of cols) if (c !== target) { const a = DN.data.select(ds, [c, target]).arrays; corr[c] = M.corr(a[0], a[1]); }
      const items = Object.entries(corr).map(([label, r]) => ({ label, value: Math.abs(r), text: `r = ${M.fmt(r, 3)}` })).sort((a, b) => b.value - a.value);
      blocks.push({ type: 'chart', caption: '상관계수 r은 −1~1. 절댓값이 클수록 직선 관계가 강합니다.', svg: CH.hbars({ title: `${target}와(과)의 상관계수 |r|`, items }) });
    }
    return {
      title: `기초 통계 · ${ds.title}`,
      forLLM: { data: ds.title, rows: ds.n, columns: forCols, correlation_with_output: Object.fromEntries(Object.entries(corr).map(([k, v]) => [k, M.round(v, 3)])), output_column: target },
      blocks,
      text: `**${ds.title}**: ${ds.n}행, 숫자 열 ${cols.length}개 (${cols.join(', ')})` + (Object.keys(corr).length ? `\n\n${target}와(과) 상관이 가장 큰 열은 **${Object.entries(corr).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))[0][0]}** 입니다.` : ''),
    };
  }

  /* ------------------------------------------------------------ 예측 */
  async function predict(args) {
    const key = !args.model || args.model === 'latest' ? T.models.latest : args.model;
    const m = T.models[key];
    if (!m || typeof m !== 'object') throw new DN.ToolError(`아직 학습된 ${key ? ({ linear: '선형회귀', nonlinear: '비선형회귀', neural: '신경망' }[key] || key) : ''} 모델이 없습니다. 먼저 회귀분석이나 신경망을 실행해 주세요.`);

    const rows = [];
    let inputsObj = args.inputs;
    if (typeof inputsObj === 'string') { try { inputsObj = JSON.parse(inputsObj); } catch (e) { inputsObj = null; } }
    const xs = T.numArray(args.x_values);
    if (inputsObj && typeof inputsObj === 'object' && !Array.isArray(inputsObj) && Object.keys(inputsObj).length) {
      const fake = { columns: m.inputs, title: m.label };
      const o = {};
      for (const [k, v] of Object.entries(inputsObj)) o[DN.data.resolveColumn(fake, k)] = Number(v);
      rows.push(o);
    } else if (xs && xs.length) {
      if (m.inputs.length === 1) xs.forEach((v) => rows.push({ [m.inputs[0]]: v }));
      else if (xs.length === m.inputs.length) rows.push(Object.fromEntries(m.inputs.map((c, j) => [c, xs[j]])));
      else throw new DN.ToolError(`이 모델은 입력이 ${m.inputs.length}개(${m.inputs.join(', ')})입니다. inputs에 열 이름과 값을 넣어 주세요.`);
    } else throw new DN.ToolError('예측할 입력값을 x_values 또는 inputs로 알려 주세요.');

    const results = rows.map((o) => ({ ...o, [m.output]: m.predict(o) }));
    const filled = m.means ? m.inputs.filter((c) => rows[0][c] === undefined) : [];
    const outside = [];
    if (m.ranges) for (const o of rows) for (const [c, [lo, hi]] of Object.entries(m.ranges)) if (o[c] !== undefined && (o[c] < lo || o[c] > hi)) outside.push(`${c}=${o[c]} (학습 범위 ${M.fmt(lo)}~${M.fmt(hi)})`);

    return {
      title: `예측 · ${m.label}`,
      forLLM: { model: m.label, equation: m.equation, predictions: results.map((r) => Object.fromEntries(Object.entries(r).map(([k, v]) => [k, M.round(v, 5)]))), filled_with_mean: filled.length ? filled : undefined, extrapolation_warning: outside.length ? outside : undefined },
      blocks: [
        ...(m.equation ? [{ type: 'equation', text: m.equation, note: m.label }] : []),
        { type: 'table', head: [...m.inputs, `예측 ${m.output}`], rows: results.map((r) => [...m.inputs.map((c) => M.fmt(r[c] ?? m.means?.[c])), M.fmt(r[m.output])]) },
        ...(filled.length ? [{ type: 'note', text: `값을 주지 않은 입력(${filled.join(', ')})은 평균값으로 채웠습니다.` }] : []),
        ...(outside.length ? [{ type: 'note', text: `학습 범위를 벗어난 값이 있어 예측이 부정확할 수 있습니다(외삽): ${outside.join(', ')}` }] : []),
      ],
      text: results.map((r) => `- ${m.inputs.filter((c) => r[c] !== undefined).map((c) => `${c} = ${M.fmt(r[c])}`).join(', ') || '평균 입력'} → **${m.output} ≈ ${M.fmt(r[m.output])}**`).join('\n') + (outside.length ? '\n\n⚠ 학습 데이터 범위 밖의 값이라 예측이 부정확할 수 있습니다.' : ''),
    };
  }

  /* ------------------------------------------------------------ 모델 비교 */
  async function compare(args, ctx = {}) {
    const { x, y, xName, yName, dsTitle } = T.getXY(args);
    T.requireN(x.length, 12, '모델 비교');
    const { train, test } = T.split(x.length, 0.25, 5);
    const xtr = T.pick(x, train), ytr = T.pick(y, train), xte = T.pick(x, test), yte = T.pick(y, test);

    ctx.progress && ctx.progress({ frac: 0.05, text: '선형회귀 계산 중' });
    const lin = T.linear_regression.fit(xtr, ytr);
    ctx.progress && ctx.progress({ frac: 0.15, text: '비선형회귀 차수 선택 중' });
    const nl = T.nonlinear_regression.autoSelect(xtr, ytr, { minDegree: 2 }).chosen; // 비선형만 후보로
    const nn = await T.neural_network.train([xtr], ytr, { hidden: [16, 16], activation: 'tanh', epochs: 1200, lr: 0.01, split: { train: M.range(xtr.length), test: [] } }, {
      signal: ctx.signal,
      progress: (p) => ctx.progress && ctx.progress({ frac: 0.2 + 0.8 * p.frac, text: '신경망 ' + p.text }),
    });
    const models = [
      { label: '선형회귀', f: lin.predict, color: CH.colors.steel, dash: '6 4', eq: `y = ${M.fmt(lin.a, 4)}x ${lin.b < 0 ? '−' : '+'} ${M.fmt(Math.abs(lin.b), 4)}` },
      { label: `비선형 (${nl.label})`, f: nl.predict, color: CH.colors.sea, eq: nl.equation },
      { label: '인공신경망', f: (v) => nn.predictRaw([v]), color: CH.colors.hull, eq: '16-16 tanh MLP' },
    ].map((m) => ({ ...m, r2: M.r2(yte, xte.map(m.f)), rmse: M.rmse(yte, xte.map(m.f)), r2Train: M.r2(ytr, xtr.map(m.f)) }));
    const best = [...models].sort((a, b) => a.rmse - b.rmse)[0];

    return {
      title: `모델 비교 · ${yName} vs ${xName}`,
      forLLM: {
        data: dsTitle, x: xName, y: yName, n_train: train.length, n_test: test.length,
        results: models.map((m) => ({ model: m.label, equation: m.eq, r2_test: M.round(m.r2, 4), rmse_test: M.round(m.rmse, 4), r2_train: M.round(m.r2Train, 4) })),
        best_model: best.label,
      },
      blocks: [
        { type: 'table', head: ['모델', '검증 R²', '검증 RMSE', '학습 R²'], rows: models.map((m) => [m.label + (m === best ? ' ★' : ''), M.fmt(m.r2, 4), M.fmt(m.rmse, 4), M.fmt(m.r2Train, 4)]) },
        { type: 'chart', caption: `같은 학습 데이터(${train.length}개)로 만들고, 처음 보는 검증 데이터(${test.length}개)로 채점했습니다.`, svg: CH.xy({
          title: '세 모델 비교', xLabel: xName, yLabel: yName,
          series: [
            ...models.map((m) => ({ type: 'line', points: T.curve(m.f, M.min(x), M.max(x)), color: m.color, dash: m.dash, label: m.label })),
            { type: 'scatter', points: xtr.map((v, i) => [v, ytr[i]]), color: CH.colors.ink, size: 3, label: '학습 데이터' },
            { type: 'scatter', points: xte.map((v, i) => [v, yte[i]]), color: CH.colors.hull, hollow: true, size: 4, label: '검증 데이터' },
          ],
        }) },
      ],
      text: `같은 데이터로 세 모델을 비교했습니다 (검증 데이터 ${test.length}개 기준).\n\n${models.map((m) => `- ${m.label}: R² ${M.fmt(m.r2, 4)}, RMSE ${M.fmt(m.rmse, 4)}`).join('\n')}\n\n가장 정확한 모델은 **${best.label}** 입니다.`,
    };
  }

  T.register({
    name: 'describe_data',
    label: '기초 통계',
    schema: {
      description: '데이터의 기초 통계량(평균, 표준편차, 분산, 최솟값, 최댓값)과 상관계수를 보여준다. column을 주면 그 열의 히스토그램과 정규분포 곡선을 그린다.',
      parameters: { type: 'object', properties: { dataset: { type: 'string', description: '데이터 이름. 생략하면 현재 데이터' }, column: { type: 'string', description: '분포를 볼 열 이름 (선택)' } } },
    },
    run: describe,
  });
  T.register({
    name: 'predict',
    label: '예측',
    schema: {
      description: '이미 학습한 모델(선형회귀, 비선형회귀, 신경망)로 새로운 입력값의 결과를 예측한다. 모델이 없으면 먼저 회귀나 신경망 도구를 실행해야 한다.',
      parameters: {
        type: 'object',
        properties: {
          model: { type: 'string', enum: ['latest', 'linear', 'nonlinear', 'neural'], description: '사용할 모델. 기본 latest(가장 최근 모델)' },
          x_values: { type: 'array', items: { type: 'number' }, description: '입력이 하나인 모델의 x 값 목록' },
          inputs: { type: 'object', description: '입력이 여러 개인 신경망용 {열 이름: 값}' },
        },
      },
    },
    run: predict,
  });
  T.register({
    name: 'compare_models',
    label: '모델 비교',
    schema: {
      description: '같은 x, y 데이터로 선형회귀, 비선형회귀, 인공신경망을 모두 학습해 검증 데이터 정확도를 비교한다.',
      parameters: { type: 'object', properties: { dataset: { type: 'string' }, x: { type: 'string', description: '독립변수 열' }, y: { type: 'string', description: '종속변수 열' } } },
    },
    run: compare,
  });
})(window.DN = window.DN || {});
