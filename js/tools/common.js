/* =====================================================================
 * tools/common.js — 도구(프로그램) 공통 부품
 * ---------------------------------------------------------------------
 * 이 시스템에서 "도구(tool)"란 LLM이 대화 중에 호출할 수 있는 함수다.
 * 각 도구는 아래 형태를 따른다.
 *   {
 *     name:   'linear_regression',            // LLM이 부르는 이름
 *     label:  '선형회귀',                      // 화면 표시 이름
 *     schema: { description, parameters },     // LLM에게 알려줄 사용 설명서(JSON Schema)
 *     run:    async (args, ctx) => result      // 실제 계산
 *   }
 * run()이 돌려주는 result:
 *   { title, forLLM(LLM에게 보낼 요약 수치), blocks(화면에 그릴 표·그래프), text(LLM 없이 쓸 설명) }
 * ===================================================================== */
(function (DN) {
  'use strict';
  const M = DN.math;

  /** 사용자에게 보여줄 수 있는 '예상된' 오류 (잘못된 열 이름 등) */
  class ToolError extends Error {}
  DN.ToolError = ToolError;

  const T = {
    registry: [],
    models: {},          // 마지막으로 학습한 모델 저장 (예측 도구에서 재사용)
    register(tool) { T.registry.push(tool); T[tool.name] = tool; },
    get(name) { return T.registry.find((t) => t.name === name); },
    /** OpenAI/LM Studio 형식의 tools 배열 */
    schemas() {
      return T.registry.map((t) => ({ type: 'function', function: { name: t.name, description: t.schema.description, parameters: t.schema.parameters } }));
    },
  };

  /** 숫자 배열 인자 정리: "1,2,3" 문자열이나 ["1","2"]로 와도 숫자 배열로 */
  T.numArray = (v) => {
    if (v === undefined || v === null) return null;
    if (typeof v === 'string') v = v.split(/[\s,;]+/).filter(Boolean);
    if (!Array.isArray(v)) v = [v];
    const out = v.map(Number);
    if (out.some((n) => !Number.isFinite(n))) throw new ToolError('숫자 목록에 숫자가 아닌 값이 있습니다.');
    return out;
  };

  /**
   * x, y 데이터 준비
   *  - x_values / y_values 로 직접 숫자를 받았으면 그것을 사용 (채팅에 숫자를 붙여넣은 경우)
   *  - 아니면 데이터셋에서 열을 찾는다 (열 이름이 없으면 데이터셋 기본값)
   */
  T.getXY = (args) => {
    const xv = T.numArray(args.x_values), yv = T.numArray(args.y_values);
    if (xv && yv) {
      if (xv.length !== yv.length) throw new ToolError(`x 값(${xv.length}개)과 y 값(${yv.length}개)의 개수가 다릅니다.`);
      return { x: xv, y: yv, xName: args.x_name || args.x || 'x', yName: args.y_name || args.y || 'y', dsTitle: '대화에서 입력한 데이터', dropped: 0 };
    }
    const ds = DN.data.get(args.dataset);
    if (args.dataset && ds.name !== DN.data.activeName) DN.data.setActive(ds.name);
    const xName = DN.data.resolveColumn(ds, args.x || ds.defaults.x);
    const yName = DN.data.resolveColumn(ds, args.y || ds.defaults.y);
    if (xName === yName) throw new ToolError('x와 y에 같은 열을 지정했습니다. 서로 다른 열을 골라 주세요.');
    const { arrays, dropped } = DN.data.select(ds, [xName, yName]);
    return { x: arrays[0], y: arrays[1], xName, yName, dsTitle: ds.title, dsName: ds.name, dropped, aliases: ds.aliases };
  };

  T.requireN = (n, min, what) => {
    if (n < min) throw new ToolError(`${what}에는 데이터 점이 최소 ${min}개 필요합니다 (현재 ${n}개).`);
  };

  /** 학습/검증 데이터 나누기 (seed 고정 → 매번 같은 결과) */
  T.split = (n, testRatio = 0.2, seed = 1) => {
    const idx = M.shuffle(M.range(n), M.rng(seed));
    const nTest = n >= 15 ? Math.max(3, Math.round(n * testRatio)) : 0;
    return { test: idx.slice(0, nTest), train: idx.slice(nTest) };
  };
  T.pick = (arr, idx) => idx.map((i) => arr[i]);

  /** 다항식 계수(오름차순) → 보기 좋은 식 문자열 */
  const SUP = { '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴', '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹' };
  T.polyString = (coef, v = 'x') => {
    const parts = [];
    for (let k = coef.length - 1; k >= 0; k--) {
      const c = coef[k];
      if (Math.abs(c) < 1e-12) continue;
      const mag = M.fmt(Math.abs(c), 4);
      const term = k === 0 ? mag : k === 1 ? `${mag}${v}` : `${mag}${v}${String(k).split('').map((d) => SUP[d]).join('')}`;
      parts.push({ sign: c < 0 ? '−' : '+', term });
    }
    if (!parts.length) return 'y = 0';
    return 'y = ' + parts.map((p, i) => (i === 0 ? (p.sign === '−' ? '−' : '') + p.term : ` ${p.sign} ${p.term}`)).join('');
  };

  /** 화면용 지표 블록 */
  T.metrics = (items) => ({ type: 'metrics', items });

  /* ---------------- 과제 1 Reg 코드를 쓰는 공통 함수 ---------------- */

  /** 최소제곱법만 빠르게 (교차검증처럼 여러 번 맞출 때): 과제 1 Reg 의 함수 조합 */
  T.regLS = (x, y, d) => {
    const R = window.Reg;
    const { X, means, stds } = R.features(x, d);
    const { A, b } = R.gram(X, y);
    return R.toOriginal(R.leastSquares(A, b), means, stds);
  };

  /**
   * 경사하강법 결과 확인 + 오차 감소 그래프 (과제 1의 '경사하강법 오차 감소' 기능)
   * 판정 기준과 문구는 과제 1 화면과 같다: MSE 가 최소제곱법 공식의 최솟값과 같은지 본다.
   */
  T.gdChart = (fit) => {
    const same = Math.abs(fit.mse - fit.mseLS) <= 1e-4 * fit.mseLS;
    const diff = (fit.mse - fit.mseLS) / fit.mseLS;
    const check = `경사하강법 ${fit.steps.toLocaleString()}걸음 · MSE ${M.fmt(fit.mse, 5)} · 최소제곱법 공식의 최솟값과 ${same ? '같음 ✓' : `거의 같음 (공식 MSE ${M.fmt(fit.mseLS, 5)}) · 차수가 높을수록 바닥까지 가는 데 오래 걸려요`}`;
    if (fit.steps < 10) return { type: 'note', text: check + ' (입력이 하나인 직선이라 몇 걸음 만에 바닥에 도착했어요)', diff, same, check };
    const L = fit.losses, stepN = Math.max(1, Math.ceil(L.length / 300));
    const pts = L.map((v, i) => [i + 1, v]).filter((_, i) => i % stepN === 0 || i === L.length - 1);
    return {
      type: 'chart', caption: check, diff, same, check,
      svg: DN.chart.xy({
        title: '경사하강법 오차 감소 (과제 1 Reg.gradientDescent)', xLabel: '반복 횟수', yLabel: '오차 MSE (로그 눈금)', yLog: true,
        series: [{ type: 'line', points: pts, color: DN.chart.colors.sea, label: '경사하강법 오차' }],
      }),
    };
  };

  /** 그래프에 그릴 매끈한 곡선 점 */
  T.curve = (fn, xmin, xmax, n = 160) => M.linspace(xmin, xmax, n).map((x) => [x, fn(x)]);

  DN.tools = T;
})(window.DN = window.DN || {});
