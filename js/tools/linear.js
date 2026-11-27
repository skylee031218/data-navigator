/* =====================================================================
 * tools/linear.js — 선형회귀 도구  (계산: 과제 1 회귀 분석기의 Reg 코드)
 * ---------------------------------------------------------------------
 * LLM이 "선형회귀 해줘"라고 판단하면 이 도구를 부른다.
 * 실제 계산은 js/assignments/reg-core.js 에 있는 과제 1 원본 코드가 한다.
 *
 *   최소제곱법:  잔차 제곱합 Σ(yᵢ − (a·xᵢ + b))² 을 a, b로 미분해 0이 되는
 *               식 (XᵀX)θ = Xᵀy 를 가우스 소거법으로 푼다   → Reg.leastSquares
 *   경사하강법:  θ ← θ − 학습률 × 기울기 를 오차가 줄지 않을 때까지 반복 → Reg.gradientDescent
 *   두 방법의 결과가 같은지 확인해서 함께 보여준다.
 * ===================================================================== */
(function (DN) {
  'use strict';
  const M = DN.math, T = DN.tools, CH = DN.chart;

  /** 직선 y = ax + b (과제 1 Reg.fit 을 1차로 호출) */
  function fitLinear(x, y, withGD = true) {
    if (M.max(x) === M.min(x)) throw new DN.ToolError('x 값이 모두 같아서 기울기를 구할 수 없습니다.');
    if (!withGD) {
      const [b, a] = T.regLS(x, y, 1);
      return { a, b, predict: (v) => a * v + b };
    }
    const fit = window.Reg.fit(x, y, 1);
    const [b, a] = fit.cLS;            // Reg 의 계수 순서: [c0, c1] = [절편, 기울기]
    return { a, b, predict: (v) => a * v + b, fit };
  }

  async function run(args) {
    const { x, y, xName, yName, dsTitle, dropped, aliases } = T.getXY(args);
    T.requireN(x.length, 3, '선형회귀');

    const model = fitLinear(x, y);
    const yhat = x.map(model.predict);
    const r2 = M.r2(y, yhat), rmse = M.rmse(y, yhat), r = M.corr(x, y);
    const eq = `y = ${M.fmt(model.a, 5).replace(/^-/, '−')}x ${model.b < 0 ? '−' : '+'} ${M.fmt(Math.abs(model.b), 5)}`;

    T.models.linear = { kind: 'linear', label: '선형회귀', aliases, inputs: [xName], output: yName, equation: eq, predict: (o) => model.predict(o[xName]), ranges: { [xName]: [M.min(x), M.max(x)] } };
    T.models.latest = 'linear';

    const xmin = M.min(x), xmax = M.max(x);
    const residual = CH.xy({
      title: `${DN.data.shortName(yName)} = a·${DN.data.shortName(xName)} + b`,
      xLabel: xName, yLabel: yName,
      series: [
        { type: 'segments', segments: x.map((xi, i) => [xi, y[i], xi, yhat[i]]), color: CH.colors.ochre, opacity: 0.8, label: '잔차 d' },
        { type: 'line', points: [[xmin, model.predict(xmin)], [xmax, model.predict(xmax)]], color: CH.colors.hull, label: '회귀선 (최소제곱법)' },
        { type: 'scatter', points: x.map((xi, i) => [xi, y[i]]), color: CH.colors.ink, size: 3, label: '데이터' },
      ],
    });
    const gd = T.gdChart(model.fit);

    const quality = r2 >= 0.9 ? '매우 잘 맞습니다' : r2 >= 0.7 ? '대체로 잘 맞습니다' : r2 >= 0.4 ? '일부만 설명합니다. 곡선(비선형) 모델을 시도해 보세요' : '거의 설명하지 못합니다. 비선형 모델을 시도해 보세요';
    return {
      title: '선형회귀 · 최소제곱법 + 경사하강법',
      source: '과제 1 코드 · Reg.fit',
      forLLM: {
        model: 'linear', engine: '과제 1 회귀 분석기 Reg (최소제곱법 + 경사하강법)', data: dsTitle, x: xName, y: yName, n: x.length,
        slope_a: M.round(model.a), intercept_b: M.round(model.b), equation: eq,
        r2: M.round(r2, 4), rmse: M.round(rmse, 4), correlation_r: M.round(r, 4),
        gradient_descent_steps: model.fit.steps, gradient_descent_check: gd.check,
        dropped_rows: dropped,
      },
      blocks: [
        { type: 'equation', text: eq, note: '최소제곱법 (과제 1 Reg.leastSquares)' },
        T.metrics([['R² (결정계수)', M.fmt(r2, 4)], ['RMSE', M.fmt(rmse, 4)], ['상관계수 r', M.fmt(r, 4)], ['데이터 수', `${x.length}개`]]),
        { type: 'chart', svg: residual, caption: `${dsTitle} · 주황 세로선은 잔차(실제값 − 예측값)` },
        gd,
      ],
      text: `**${xName}**와 **${yName}**의 관계를 과제 1에서 만든 회귀 코드(최소제곱법)로 구했습니다.\n\n- 회귀식: **${eq}**\n- R² = **${M.fmt(r2, 4)}** → 직선이 데이터를 ${quality}.\n- RMSE = ${M.fmt(rmse, 4)}\n- 확인: ${gd.check}`,
    };
  }

  T.register({
    name: 'linear_regression',
    label: '선형회귀',
    fit: fitLinear,
    schema: {
      description: '과제 1의 회귀 분석기 코드로 단순 선형회귀 y=ax+b를 실행한다. 최소제곱법과 경사하강법 결과, 잔차 그래프, 경사하강법 오차 감소 그래프를 보여준다.',
      parameters: {
        type: 'object',
        properties: {
          dataset: { type: 'string', description: '데이터 이름. 생략하면 현재 선택된 데이터' },
          x: { type: 'string', description: '독립변수(원인) 열 이름' },
          y: { type: 'string', description: '종속변수(결과) 열 이름' },
          x_values: { type: 'array', items: { type: 'number' }, description: '사용자가 채팅에 숫자를 직접 준 경우의 x 값' },
          y_values: { type: 'array', items: { type: 'number' }, description: '사용자가 채팅에 숫자를 직접 준 경우의 y 값' },
        },
      },
    },
    run,
  });
})(window.DN = window.DN || {});
