/* =====================================================================
 * tools/nonlinear.js — 비선형회귀 도구  (계산: 과제 1 회귀 분석기의 Reg 코드)
 * ---------------------------------------------------------------------
 * 곡선 y = c₀ + c₁x + c₂x² + … + c_d x^d  (d = 2~5차)
 *   과제 1의 Reg.fit(x, y, d) 가 다음을 모두 해 준다.
 *   ① Reg.features : [x, x², …, x^d] 를 만들고 각 열을 평균 0, 표준편차 1로 표준화
 *   ② Reg.leastSquares : (XᵀX)θ = Xᵀy 를 가우스 소거법으로 풀기 (최소제곱법)
 *   ③ Reg.gradientDescent : 같은 문제를 경사하강법으로 풀어 결과 확인
 *   ④ Reg.toOriginal : 표준화한 계수를 원래 x 기준 계수로 되돌리기
 *
 * 기말 과제에서 추가한 것 — 차수 자동 선택 (k-겹 교차검증)
 *   차수를 높이면 학습 데이터의 오차는 계속 줄지만, 처음 보는 데이터의 오차는
 *   어느 순간부터 다시 커진다(과적합). 데이터를 k묶음으로 나눠 번갈아 시험하는
 *   교차검증 오차가 가장 작은 차수를 고른다.
 * ===================================================================== */
(function (DN) {
  'use strict';
  const M = DN.math, T = DN.tools, CH = DN.chart;
  const MAX_DEGREE = 5; // 과제 1 회귀 분석기와 같은 범위 (2~5차)

  /** d차 곡선 맞추기. withGD=false면 최소제곱법만 (교차검증처럼 여러 번 맞출 때) */
  function fitPoly(x, y, d, withGD = true) {
    if (x.length <= d + 1) throw new DN.ToolError(`${d}차 곡선에는 데이터가 최소 ${d + 2}개 필요합니다.`);
    const coef = withGD ? null : T.regLS(x, y, d);
    const fit = withGD ? window.Reg.fit(x, y, d) : null;
    const c = coef || fit.cLS;
    return {
      degree: d, params: d + 1, coef: c, fit,
      predict: (v) => window.Reg.predict(c, v),
      equation: T.polyString(c), label: d === 1 ? '1차 (직선)' : `${d}차 곡선`,
    };
  }

  /** k-겹 교차검증 (데이터가 12개 미만이면 하나씩 빼는 방식). RMSE와 R²를 함께 돌려준다 */
  function crossValidate(x, y, d, seed = 3) {
    const n = x.length, k = n < 12 ? n : 5;
    const idx = M.shuffle(M.range(n), M.rng(seed));
    const pred = new Array(n);
    for (let f = 0; f < k; f++) {
      const test = idx.filter((_, i) => i % k === f);
      const train = idx.filter((_, i) => i % k !== f);
      let m;
      try { m = fitPoly(T.pick(x, train), T.pick(y, train), d, false); } catch (e) { return { rmse: Infinity, r2: -Infinity }; }
      for (const i of test) pred[i] = m.predict(x[i]);
    }
    return { rmse: M.rmse(y, pred), r2: M.r2(y, pred) };
  }

  /** 1~5차를 모두 시험해서 교차검증 오차가 가장 작은 차수 고르기 (3% 이내면 더 단순한 쪽) */
  function autoSelect(x, y, { minDegree = 1, maxDegree = MAX_DEGREE } = {}) {
    const maxD = Math.max(minDegree, Math.min(maxDegree, x.length - 3));
    const cands = [];
    for (let d = minDegree; d <= maxD; d++) {
      const m = fitPoly(x, y, d, false);
      const yp = x.map(m.predict);
      const cv = crossValidate(x, y, d);
      cands.push({ ...m, trainRmse: M.rmse(y, yp), trainR2: M.r2(y, yp), cv: cv.rmse, cvR2: cv.r2 });
    }
    const best = Math.min(...cands.map((c) => c.cv));
    const chosen = cands.filter((c) => c.cv <= best * 1.03).sort((a, b) => a.degree - b.degree)[0];
    return { chosen, cands };
  }

  async function run(args) {
    const { x, y, xName, yName, dsTitle, dropped, aliases } = T.getXY(args);
    T.requireN(x.length, 5, '비선형회귀');
    const asked = args.degree !== undefined && args.degree !== null && args.degree !== '' ? Math.round(Number(args.degree)) : null;
    const auto = !asked; // 차수를 안 정하면 자동 선택

    // 차수별 비교는 항상 계산 (과제 1의 '차수별 R²' 그래프)
    const { chosen, cands } = autoSelect(x, y);
    const d = auto ? chosen.degree : Math.min(MAX_DEGREE, Math.max(2, asked));
    const fit = fitPoly(x, y, d, true);          // 최종 모델은 최소제곱법 + 경사하강법 모두
    const yhat = x.map(fit.predict);
    const r2 = M.r2(y, yhat), rmse = M.rmse(y, yhat);
    const cv = cands.find((c) => c.degree === d) || { cv: crossValidate(x, y, d).rmse };
    const overfit = cv.cv > rmse * 1.6;

    T.models.nonlinear = { kind: 'nonlinear', label: fit.label, aliases, inputs: [xName], output: yName, equation: fit.equation, predict: (o) => fit.predict(o[xName]), ranges: { [xName]: [M.min(x), M.max(x)] } };
    T.models.latest = 'nonlinear';

    const xmin = M.min(x), xmax = M.max(x);
    const gd = T.gdChart(fit.fit);
    const blocks = [
      { type: 'equation', text: fit.equation, note: `${fit.label}${auto ? ' · 교차검증으로 자동 선택' : ''} · 최소제곱법 (과제 1 Reg.fit)` },
      T.metrics([['R² (결정계수)', M.fmt(r2, 4)], ['RMSE (학습)', M.fmt(rmse, 4)], ['RMSE (교차검증)', M.fmt(cv.cv, 4)], ['데이터 수', `${x.length}개`]]),
      { type: 'chart', caption: dsTitle, svg: CH.xy({
        title: `${fit.label}: ${DN.data.shortName(yName)} vs ${DN.data.shortName(xName)}`, xLabel: xName, yLabel: yName,
        series: [
          { type: 'line', points: T.curve(fit.predict, xmin, xmax), color: CH.colors.hull, label: fit.label },
          { type: 'scatter', points: x.map((xi, i) => [xi, y[i]]), color: CH.colors.ink, size: 3, label: '데이터' },
        ],
      }) },
      { type: 'chart', caption: '학습 R²는 차수를 높일수록 계속 오르지만, 처음 보는 데이터로 잰 교차검증 R²가 떨어지기 시작하면 과적합입니다.', svg: CH.xy({
        title: '차수별 R² (학습 vs 교차검증)', xLabel: '곡선 차수', yLabel: 'R²',
        series: [
          { type: 'line', points: cands.map((c) => [c.degree, c.trainR2]), color: CH.colors.sea, label: '학습 R²' },
          { type: 'scatter', points: cands.map((c) => [c.degree, c.trainR2]), color: CH.colors.sea },
          { type: 'line', points: cands.map((c) => [c.degree, c.cvR2]), color: CH.colors.hull, dash: '6 4', label: '교차검증 R²' },
          { type: 'scatter', points: cands.map((c) => [c.degree, c.cvR2]), color: CH.colors.hull },
        ],
      }) },
      gd,
      { type: 'table', head: ['차수', '학습 R²', '교차검증 R²', '교차검증 RMSE', ''], rows: cands.map((c) => [c.label, M.fmt(c.trainR2, 4), M.fmt(c.cvR2, 4), M.fmt(c.cv, 4), c.degree === d ? '선택' : '']) },
    ];

    return {
      title: '비선형회귀 · ' + fit.label,
      source: '과제 1 코드 · Reg.fit',
      forLLM: {
        model: `polynomial_degree_${d}`, engine: '과제 1 회귀 분석기 Reg (최소제곱법 + 경사하강법)', data: dsTitle, x: xName, y: yName, n: x.length,
        equation: fit.equation, r2: M.round(r2, 4), rmse_train: M.round(rmse, 4), rmse_cross_validation: M.round(cv.cv, 4),
        overfitting_suspected: overfit, auto_selected: auto,
        by_degree: cands.map((c) => ({ degree: c.degree, r2_train: M.round(c.trainR2, 4), r2_cv: M.round(c.cvR2, 4) })),
        gradient_descent_check: gd.check, dropped_rows: dropped,
      },
      blocks,
      text: `**${xName} → ${yName}** 관계를 과제 1 회귀 코드로 **${fit.label}**${auto ? '(교차검증 오차가 가장 작은 차수 자동 선택)' : ''}에 맞췄습니다.\n\n- 회귀식: **${fit.equation}**\n- R² = **${M.fmt(r2, 4)}**, 학습 RMSE = ${M.fmt(rmse, 4)}, 교차검증 RMSE = ${M.fmt(cv.cv, 4)}\n- ${overfit ? '교차검증 오차가 학습 오차보다 크게 높아 **과적합이 의심**됩니다. 차수를 낮춰 보세요.' : '학습 오차와 교차검증 오차의 차이가 작아 과적합 징후는 크지 않습니다.'}\n- 확인: ${gd.check}`,
    };
  }

  T.register({
    name: 'nonlinear_regression',
    label: '비선형회귀',
    fitPoly, autoSelect, crossValidate,
    schema: {
      description: '과제 1의 회귀 분석기 코드로 다항식 곡선(2~5차) 비선형회귀를 실행한다. degree를 생략하면 교차검증으로 가장 알맞은 차수를 자동으로 고르고, 차수별 R²와 경사하강법 오차 그래프를 보여준다.',
      parameters: {
        type: 'object',
        properties: {
          dataset: { type: 'string', description: '데이터 이름. 생략하면 현재 데이터' },
          x: { type: 'string', description: '독립변수 열 이름' },
          y: { type: 'string', description: '종속변수 열 이름' },
          degree: { type: 'integer', description: '곡선 차수 2~5. 생략하면 자동 선택' },
          x_values: { type: 'array', items: { type: 'number' }, description: '채팅에 직접 준 x 값' },
          y_values: { type: 'array', items: { type: 'number' }, description: '채팅에 직접 준 y 값' },
        },
      },
    },
    run,
  });
})(window.DN = window.DN || {});
