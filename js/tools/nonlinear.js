/* =====================================================================
 * tools/nonlinear.js — [과제 1] 비선형회귀 프로그램
 * ---------------------------------------------------------------------
 * 지원 모델
 *   ① 다항식   y = c₀ + c₁x + c₂x² + … + c_d x^d    (정규방정식으로 풀이)
 *   ② 지수     y = a·e^(bx)   → ln y = ln a + b·x   (로그 변환 후 선형회귀)
 *   ③ 거듭제곱 y = a·x^b      → ln y = ln a + b·ln x
 *
 * 다항식 정규방정식:  (XᵀX)·c = Xᵀy,  X의 각 행 = [1, x, x², …, x^d]
 *   x를 그대로 거듭제곱하면 숫자가 너무 커져 계산이 불안정하므로
 *   먼저 Z점수 t = (x − 평균)/표준편차 로 바꿔서 푼 뒤 원래 x의 계수로 되돌린다.
 *
 * 차수 자동 선택 (교차검증):
 *   차수를 높이면 학습 데이터 오차는 계속 줄지만, 처음 보는 데이터 오차는
 *   어느 순간부터 다시 커진다(과적합). 데이터를 k묶음으로 나눠 번갈아
 *   검증하는 k-겹 교차검증 오차가 가장 작은 모델을 고른다.
 * ===================================================================== */
(function (DN) {
  'use strict';
  const M = DN.math, T = DN.tools, CH = DN.chart;

  /** (αx+β)를 펼쳐서 t의 다항식 계수 → x의 다항식 계수로 변환 */
  function expandStandardized(c, mu, sigma) {
    const alpha = 1 / sigma, beta = -mu / sigma;
    const result = new Array(c.length).fill(0);
    let power = [1];
    for (let k = 0; k < c.length; k++) {
      for (let j = 0; j < power.length; j++) result[j] += c[k] * power[j];
      const next = new Array(power.length + 1).fill(0);
      for (let j = 0; j < power.length; j++) { next[j] += power[j] * beta; next[j + 1] += power[j] * alpha; }
      power = next;
    }
    return result;
  }

  function fitPoly(x, y, d) {
    if (x.length <= d) throw new DN.ToolError(`${d}차 다항식에는 데이터가 최소 ${d + 1}개 필요합니다.`);
    const mu = M.mean(x), sigma = M.std(x, false) || 1;
    const A = M.range(d + 1).map(() => new Array(d + 1).fill(0));
    const b = new Array(d + 1).fill(0);
    for (let i = 0; i < x.length; i++) {
      const t = (x[i] - mu) / sigma;
      const tp = [1];
      for (let k = 1; k <= 2 * d; k++) tp.push(tp[k - 1] * t);
      for (let r = 0; r <= d; r++) {
        b[r] += y[i] * tp[r];
        for (let c = 0; c <= d; c++) A[r][c] += tp[r + c];
      }
    }
    for (let r = 0; r <= d; r++) A[r][r] += 1e-10 * x.length; // 아주 작은 릿지항 (수치 안정)
    const c = M.solve(A, b);
    const predict = (v) => { const t = (v - mu) / sigma; let s = 0, p = 1; for (const ck of c) { s += ck * p; p *= t; } return s; };
    const coef = expandStandardized(c, mu, sigma);
    return { kind: 'poly', degree: d, params: d + 1, coef, predict, equation: T.polyString(coef), label: `${d}차 다항식` };
  }

  function fitExp(x, y) {
    if (y.some((v) => v <= 0)) throw new DN.ToolError('지수 모델은 y가 모두 0보다 커야 합니다.');
    const lin = T.linear_regression.fit(x, y.map(Math.log));
    const a = Math.exp(lin.b), b = lin.a;
    return { kind: 'exp', params: 2, a, b, predict: (v) => a * Math.exp(b * v), equation: `y = ${M.fmt(a, 4)}·e^(${M.fmt(b, 4)}x)`, label: '지수 모델' };
  }

  function fitPower(x, y) {
    if (y.some((v) => v <= 0) || x.some((v) => v <= 0)) throw new DN.ToolError('거듭제곱 모델은 x, y가 모두 0보다 커야 합니다.');
    const lin = T.linear_regression.fit(x.map(Math.log), y.map(Math.log));
    const a = Math.exp(lin.b), b = lin.a;
    return { kind: 'power', params: 2, a, b, predict: (v) => a * Math.pow(v, b), equation: `y = ${M.fmt(a, 4)}·x^${M.fmt(b, 4)}`, label: '거듭제곱 모델' };
  }

  /** k-겹 교차검증 RMSE (데이터가 12개 미만이면 하나씩 빼는 LOO 방식) */
  function cvRmse(x, y, fitFn, seed = 3) {
    const n = x.length, k = n < 12 ? n : 5;
    const idx = M.shuffle(M.range(n), M.rng(seed));
    let se = 0, cnt = 0;
    for (let f = 0; f < k; f++) {
      const test = idx.filter((_, i) => i % k === f);
      const train = idx.filter((_, i) => i % k !== f);
      let m;
      try { m = fitFn(T.pick(x, train), T.pick(y, train)); } catch (e) { return Infinity; }
      for (const i of test) { se += (y[i] - m.predict(x[i])) ** 2; cnt++; }
    }
    return Math.sqrt(se / cnt);
  }

  /** 후보 모델들을 교차검증으로 비교해서 가장 좋은 것 고르기 (다른 도구에서도 사용) */
  function autoSelect(x, y, { includeExpPower = true, maxDegree = 6, minDegree = 1 } = {}) {
    const maxD = Math.max(minDegree, Math.min(maxDegree, x.length - 3));
    const cands = [];
    for (let d = minDegree; d <= maxD; d++) {
      const m = fitPoly(x, y, d);
      cands.push({ ...m, trainRmse: M.rmse(y, x.map(m.predict)), cv: cvRmse(x, y, (a, b) => fitPoly(a, b, d)) });
    }
    if (includeExpPower) {
      for (const fn of [fitExp, fitPower]) {
        try {
          const m = fn(x, y);
          cands.push({ ...m, trainRmse: M.rmse(y, x.map(m.predict)), cv: cvRmse(x, y, fn) });
        } catch (e) { /* 조건이 맞지 않는 모델은 건너뜀 */ }
      }
    }
    const best = Math.min(...cands.map((c) => c.cv));
    // 오차가 최솟값의 3% 이내면 더 단순한(계수가 적은) 모델을 선택 — 오컴의 면도날
    const chosen = cands.filter((c) => c.cv <= best * 1.03).sort((a, b) => a.params - b.params || a.cv - b.cv)[0];
    return { chosen, cands };
  }

  async function run(args) {
    const { x, y, xName, yName, dsTitle, dropped } = T.getXY(args);
    T.requireN(x.length, 4, '비선형회귀');
    let model = String(args.model || '').toLowerCase();
    const degree = args.degree !== undefined && args.degree !== null && args.degree !== '' ? Math.round(Number(args.degree)) : null;
    if (!model) model = degree ? 'poly' : 'auto';
    if (!['auto', 'poly', 'exp', 'power'].includes(model)) model = 'auto';

    let fit, cands = null;
    if (model === 'poly') {
      const d = Math.min(8, Math.max(2, degree || 2));
      fit = fitPoly(x, y, d);
    } else if (model === 'exp') fit = fitExp(x, y);
    else if (model === 'power') fit = fitPower(x, y);
    else ({ chosen: fit, cands } = autoSelect(x, y));

    const yhat = x.map(fit.predict);
    const r2 = M.r2(y, yhat), rmse = M.rmse(y, yhat);
    const cv = fit.cv ?? cvRmse(x, y, fit.kind === 'poly' ? (a, b) => fitPoly(a, b, fit.degree) : fit.kind === 'exp' ? fitExp : fitPower);
    const overfit = cv > rmse * 1.6;

    T.models.nonlinear = { kind: 'nonlinear', label: fit.label, inputs: [xName], output: yName, equation: fit.equation, predict: (o) => fit.predict(o[xName]), ranges: { [xName]: [M.min(x), M.max(x)] } };
    T.models.latest = 'nonlinear';

    const xmin = M.min(x), xmax = M.max(x);
    const blocks = [
      { type: 'equation', text: fit.equation, note: fit.label + (cands ? ' (교차검증으로 자동 선택)' : '') },
      T.metrics([['R² (결정계수)', M.fmt(r2, 4)], ['RMSE (학습)', M.fmt(rmse, 4)], ['RMSE (교차검증)', M.fmt(cv, 4)], ['데이터 수', `${x.length}개`]]),
      { type: 'chart', caption: dsTitle, svg: CH.xy({
        title: `${fit.label}: ${yName} vs ${xName}`, xLabel: xName, yLabel: yName,
        series: [
          { type: 'line', points: T.curve(fit.predict, xmin, xmax), color: CH.colors.hull, label: fit.label },
          { type: 'scatter', points: x.map((xi, i) => [xi, y[i]]), color: CH.colors.ink, label: '데이터' },
        ],
      }) },
    ];

    if (cands) {
      const polys = cands.filter((c) => c.kind === 'poly');
      blocks.push({ type: 'chart', caption: '차수를 높이면 학습 오차는 계속 줄지만, 교차검증 오차가 다시 커지면 과적합입니다.', svg: CH.xy({
        title: '다항식 차수별 오차 (과적합 확인)', xLabel: '다항식 차수', yLabel: 'RMSE',
        series: [
          { type: 'line', points: polys.map((c) => [c.degree, c.trainRmse]), color: CH.colors.sea, label: '학습 오차' },
          { type: 'scatter', points: polys.map((c) => [c.degree, c.trainRmse]), color: CH.colors.sea },
          { type: 'line', points: polys.map((c) => [c.degree, c.cv]), color: CH.colors.hull, dash: '6 4', label: '교차검증 오차' },
          { type: 'scatter', points: polys.map((c) => [c.degree, c.cv]), color: CH.colors.hull },
        ],
      }) });
      blocks.push({ type: 'table', head: ['모델', '학습 RMSE', '교차검증 RMSE', ''], rows: cands.map((c) => [c.label, M.fmt(c.trainRmse, 4), M.fmt(c.cv, 4), c === fit ? '선택' : '']) });
    }

    return {
      title: '비선형회귀 · ' + fit.label,
      forLLM: {
        model: fit.kind === 'poly' ? `polynomial_degree_${fit.degree}` : fit.kind, data: dsTitle, x: xName, y: yName, n: x.length,
        equation: fit.equation, r2: M.round(r2, 4), rmse_train: M.round(rmse, 4), rmse_cross_validation: M.round(cv, 4),
        overfitting_suspected: overfit, auto_selected: !!cands,
        candidates: cands ? cands.map((c) => ({ model: c.label, rmse_train: M.round(c.trainRmse, 4), rmse_cv: M.round(c.cv, 4) })) : undefined,
        dropped_rows: dropped,
      },
      blocks,
      text: `**${xName} → ${yName}** 관계를 **${fit.label}**${cands ? '(교차검증 오차가 가장 작은 모델 자동 선택)' : ''}로 분석했습니다.\n\n- 회귀식: **${fit.equation}**\n- R² = **${M.fmt(r2, 4)}**, 학습 RMSE = ${M.fmt(rmse, 4)}, 교차검증 RMSE = ${M.fmt(cv, 4)}\n- ${overfit ? '교차검증 오차가 학습 오차보다 크게 높아 **과적합이 의심**됩니다. 차수를 낮춰 보세요.' : '학습 오차와 검증 오차의 차이가 작아 과적합 징후는 크지 않습니다.'}`,
    };
  }

  T.register({
    name: 'nonlinear_regression',
    label: '비선형회귀',
    fitPoly, fitExp, fitPower, autoSelect, cvRmse,
    schema: {
      description: '비선형회귀. 다항식(차수 지정), 지수, 거듭제곱 모델로 곡선을 맞춘다. model=auto면 교차검증으로 최적 모델과 차수를 자동 선택한다.',
      parameters: {
        type: 'object',
        properties: {
          dataset: { type: 'string', description: '데이터 이름. 생략하면 현재 데이터' },
          x: { type: 'string', description: '독립변수 열 이름' },
          y: { type: 'string', description: '종속변수 열 이름' },
          model: { type: 'string', enum: ['auto', 'poly', 'exp', 'power'], description: 'auto(자동 선택), poly(다항식), exp(지수), power(거듭제곱)' },
          degree: { type: 'integer', description: '다항식 차수 2~8 (model=poly일 때)' },
          x_values: { type: 'array', items: { type: 'number' }, description: '채팅에 직접 준 x 값' },
          y_values: { type: 'array', items: { type: 'number' }, description: '채팅에 직접 준 y 값' },
        },
      },
    },
    run,
  });
})(window.DN = window.DN || {});
