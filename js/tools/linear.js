/* =====================================================================
 * tools/linear.js — [과제 1] 선형회귀 프로그램
 * ---------------------------------------------------------------------
 * 최소제곱법(Least Squares)으로 y = ax + b 를 구한다.
 *
 *   잔차 dᵢ = yᵢ − (a·xᵢ + b)
 *   목표: 잔차 제곱합 S = Σ dᵢ² 를 최소로 만드는 a, b 찾기
 *   ∂S/∂a = 0, ∂S/∂b = 0 을 풀면
 *       a = Σ(xᵢ − x̄)(yᵢ − ȳ) / Σ(xᵢ − x̄)²
 *       b = ȳ − a·x̄
 * ===================================================================== */
(function (DN) {
  'use strict';
  const M = DN.math, T = DN.tools, CH = DN.chart;

  /** 최소제곱법 계산 (순수 함수 — 다른 도구에서도 재사용) */
  function fitLinear(x, y) {
    const mx = M.mean(x), my = M.mean(y);
    let sxy = 0, sxx = 0;
    for (let i = 0; i < x.length; i++) {
      sxy += (x[i] - mx) * (y[i] - my);
      sxx += (x[i] - mx) ** 2;
    }
    if (sxx === 0) throw new DN.ToolError('x 값이 모두 같아서 기울기를 구할 수 없습니다.');
    const a = sxy / sxx;
    const b = my - a * mx;
    return { a, b, predict: (v) => a * v + b };
  }

  async function run(args) {
    const { x, y, xName, yName, dsTitle, dropped } = T.getXY(args);
    T.requireN(x.length, 3, '선형회귀');

    const model = fitLinear(x, y);
    const yhat = x.map(model.predict);
    const r2 = M.r2(y, yhat), rmse = M.rmse(y, yhat), r = M.corr(x, y);
    const eq = `y = ${M.fmt(model.a, 5).replace(/^-/, "−")}x ${model.b < 0 ? '−' : '+'} ${M.fmt(Math.abs(model.b), 5)}`;

    // 예측 도구에서 다시 쓸 수 있도록 저장
    T.models.linear = { kind: 'linear', label: '선형회귀', inputs: [xName], output: yName, equation: eq, predict: (o) => model.predict(o[xName]), ranges: { [xName]: [M.min(x), M.max(x)] } };
    T.models.latest = 'linear';

    // 그래프: 데이터 점 + 회귀선 + 잔차(세로선)
    const xmin = M.min(x), xmax = M.max(x);
    const svg = CH.xy({
      title: `${yName} = a·${xName} + b`,
      xLabel: xName, yLabel: yName,
      series: [
        { type: 'segments', segments: x.map((xi, i) => [xi, y[i], xi, yhat[i]]), color: CH.colors.ochre, opacity: 0.8, label: '잔차 d' },
        { type: 'line', points: [[xmin, model.predict(xmin)], [xmax, model.predict(xmax)]], color: CH.colors.hull, label: '회귀선' },
        { type: 'scatter', points: x.map((xi, i) => [xi, y[i]]), color: CH.colors.ink, label: '데이터' },
      ],
    });

    const quality = r2 >= 0.9 ? '매우 잘 맞습니다' : r2 >= 0.7 ? '대체로 잘 맞습니다' : r2 >= 0.4 ? '어느 정도만 설명합니다' : '거의 설명하지 못합니다. 비선형 모델을 시도해 보세요';
    return {
      title: '선형회귀 · 최소제곱법',
      forLLM: {
        model: 'linear', data: dsTitle, x: xName, y: yName, n: x.length,
        slope_a: M.round(model.a), intercept_b: M.round(model.b), equation: eq,
        r2: M.round(r2, 4), rmse: M.round(rmse, 4), correlation_r: M.round(r, 4),
        dropped_rows: dropped,
      },
      blocks: [
        { type: 'equation', text: eq },
        T.metrics([['R² (결정계수)', M.fmt(r2, 4)], ['RMSE', M.fmt(rmse, 4)], ['상관계수 r', M.fmt(r, 4)], ['데이터 수', `${x.length}개`]]),
        { type: 'chart', svg, caption: `${dsTitle} · 주황 세로선은 잔차(실제값 − 예측값)` },
      ],
      text: `**${xName}**와 **${yName}**의 관계를 최소제곱법으로 구했습니다.\n\n- 회귀식: **${eq}**\n- ${xName}이 1 증가하면 ${yName}은 약 **${M.fmt(model.a, 4)}** 변합니다.\n- R² = **${M.fmt(r2, 4)}** → 직선이 데이터를 ${quality}.\n- RMSE = ${M.fmt(rmse, 4)} (예측이 평균적으로 이 정도 빗나감)`,
    };
  }

  T.register({
    name: 'linear_regression',
    label: '선형회귀',
    fit: fitLinear,
    schema: {
      description: '최소제곱법 단순 선형회귀 y=ax+b. 두 변수의 직선 관계를 분석하고 그래프를 그린다.',
      parameters: {
        type: 'object',
        properties: {
          dataset: { type: 'string', description: '데이터 이름. 생략하면 현재 선택된 데이터' },
          x: { type: 'string', description: '독립변수 열 이름' },
          y: { type: 'string', description: '종속변수 열 이름' },
          x_values: { type: 'array', items: { type: 'number' }, description: '사용자가 채팅에 숫자를 직접 준 경우의 x 값' },
          y_values: { type: 'array', items: { type: 'number' }, description: '사용자가 채팅에 숫자를 직접 준 경우의 y 값' },
        },
      },
    },
    run,
  });
})(window.DN = window.DN || {});
