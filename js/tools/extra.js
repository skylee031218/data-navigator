/* =====================================================================
 * tools/extra.js — 세 프로그램을 묶어 쓰는 보조 도구
 *   describe_data   : 기초 통계량 (평균·분산·표준편차·정규분포 확인)
 *   predict         : 마지막으로 학습한 모델로 새 값 예측
 *   compare_models  : 직선 · 3차 곡선 · 선형회귀 · 신경망 비교 (과제 2 Trainer 사용)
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
      const fake = { columns: m.inputs, title: m.label, aliases: m.aliases };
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

  /* ------------------------------------------------------------ 모델 비교 (과제 2 Trainer 의 비교 모델 사용) */
  async function compare(args, ctx = {}) {
    const NNT = T.neural_network;
    const p = NNT.prepare(args);
    T.requireN(p.y.length, 30, '모델 비교');
    const o = NNT.options(args, !!p.keys);
    const s = String(args.split || '').toLowerCase();
    const modes = /hull|group|선체/.test(s) && p.keys ? ['group'] : /random|무작위/.test(s) || !p.keys ? ['random'] : ['random', 'group'];
    const short = (m) => (m === 'group' ? '선체 단위' : '무작위 20%');

    const results = [];
    for (let k = 0; k < modes.length; k++) {
      const cfg = { X: p.X, y: p.y, keys: p.keys, hidden: o.hidden, act: o.act, lr: o.lr, epochs: o.epochs, seed: 42, split: modes[k] };
      const tr = await NNT.train(cfg, {
        signal: ctx.signal,
        progress: (pr) => ctx.progress && ctx.progress({ frac: (k + pr.frac) / modes.length, text: `[${short(modes[k])}] ${pr.text}` }),
      });
      const ev = tr.evaluate();
      const models = [{ label: '인공신경망', test: ev.test }, ...tr.baselines];
      results.push({ mode: modes[k], label: NNT.splitLabel(tr, modes[k]), models, best: [...models].sort((a, b) => a.test.rmse - b.test.rmse)[0] });
    }
    const changed = results.length > 1 && results[0].best.label !== results[1].best.label;

    return {
      title: `모델 비교 · ${DN.data.shortName(p.output)} 예측`,
      source: '과제 1·2 코드 · nn.js Trainer',
      forLLM: {
        data: p.dsTitle, inputs: p.inputs, output: p.output,
        results: results.map((r) => ({ test_split: r.label, best: r.best.label, models: r.models.map((m) => ({ model: m.label, r2_test: M.round(m.test.r2, 4), rmse_test: M.round(m.test.rmse, 4) })) })),
        conclusion_changes_with_split: changed,
      },
      blocks: [
        { type: 'table', head: ['시험 데이터', '모델', '시험 R²', '시험 RMSE', ''], rows: results.flatMap((r) => r.models.map((m) => [short(r.mode), m.label, M.fmt(m.test.r2, 4), M.fmt(m.test.rmse, 4), m === r.best ? '선택' : ''])) },
        { type: 'chart', caption: `모든 모델을 같은 학습 데이터로 만들고, 같은 시험 데이터로 채점했습니다. ${results.map((r) => r.label).join(' / ')}`, svg: CH.hbars({
          title: '시험 R² 비교 (1에 가까울수록 정확)',
          items: results.flatMap((r) => r.models.map((m) => ({ label: `${m.label.replace(/ \(.*\)/, '')} · ${short(r.mode)}`.slice(0, 22), value: Math.max(0, m.test.r2), text: `R² ${M.fmt(m.test.r2, 3)}` }))),
        }) },
        ...(changed ? [{ type: 'note', text: `시험 방법에 따라 가장 좋은 모델이 달라졌습니다: 무작위 20%에서는 ${results[0].best.label}, 처음 보는 선체에서는 ${results[1].best.label}.` }] : []),
      ],
      text: `같은 데이터로 모델 4개(직선, 3차 곡선, 입력 전체 선형회귀, 인공신경망)를 비교했습니다.\n\n${results.map((r) => `- **${r.label}**: 가장 정확한 모델은 **${r.best.label}** (시험 R² ${M.fmt(r.best.test.r2, 4)})`).join('\n')}${changed ? '\n\n시험 방법에 따라 결론이 달라집니다. 처음 보는 선체에서는 단순한 모델이 더 안정적일 수 있습니다.' : ''}`,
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
      description: '과제 2의 비교 기능으로 직선(입력 1개), 3차 곡선(입력 1개), 입력 전체 선형회귀, 인공신경망 4개 모델을 같은 시험 데이터로 비교한다. 요트 데이터는 무작위 20%와 선체 단위 두 가지 시험 방법을 모두 보여준다.',
      parameters: {
        type: 'object',
        properties: {
          dataset: { type: 'string' },
          output: { type: 'string', description: '예측할 출력 열' },
          inputs: { type: 'array', items: { type: 'string' }, description: '입력 열 목록. 생략하면 전부' },
          split: { type: 'string', enum: ['both', 'random', 'hull'], description: '시험 방법. 기본 both' },
        },
      },
    },
    run: compare,
  });
})(window.DN = window.DN || {});
