/* =====================================================================
 * reg-core.js — [과제 1] 회귀 분석기의 계산 코드 (원본 그대로)
 * ---------------------------------------------------------------------
 * 출처: https://github.com/skylee031218/regression-analyzer  (index.html 의 Reg 객체)
 * 1번 과제에서 직접 만든 최소제곱법·경사하강법 코드를 수정 없이 가져왔다.
 * 기말 과제에서는 LLM이 이 함수들을 '도구'로 불러서 회귀분석을 실행한다.
 * ===================================================================== */
const Reg = {
  /* [x, x², ..., x^d] 를 만들고 각 열을 평균 0, 표준편차 1 로 맞춘다 (표준화).
     x 와 x³ 의 크기 차이가 너무 크면 경사하강법이 폭주하기 때문이다. */
  features(x, d) {
    const n = x.length, means = [], stds = [];
    const cols = [];
    for (let k = 1; k <= d; k++) {
      const col = x.map(v => Math.pow(v, k));
      const m = col.reduce((a, b) => a + b, 0) / n;
      const s = Math.sqrt(col.reduce((a, b) => a + (b - m) ** 2, 0) / n) || 1;
      means.push(m); stds.push(s);
      cols.push(col.map(v => (v - m) / s));
    }
    const X = x.map((_, i) => [1, ...cols.map(c => c[i])]);
    return { X, means, stds };
  },

  /* 표준화한 열로 구한 계수를 원래 x 기준 계수 [c0, c1, ..., cd] 로 되돌린다 */
  toOriginal(theta, means, stds) {
    const c = theta.slice(1).map((t, k) => t / stds[k]);
    const c0 = theta[0] - c.reduce((a, ck, k) => a + ck * means[k], 0);
    return [c0, ...c];
  },

  predict(c, x) { return c.reduce((a, ck, k) => a + ck * Math.pow(x, k), 0); },

  r2(y, yp) {
    const m = y.reduce((a, b) => a + b, 0) / y.length;
    let ssr = 0, sst = 0;
    y.forEach((v, i) => { ssr += (v - yp[i]) ** 2; sst += (v - m) ** 2; });
    return 1 - ssr / sst;
  },

  mse(y, yp) { return y.reduce((a, v, i) => a + (v - yp[i]) ** 2, 0) / y.length; },

  /* XᵀX 와 Xᵀy 를 미리 계산해 둔다 */
  gram(X, y) {
    const k = X[0].length;
    const A = Array.from({ length: k }, () => Array(k).fill(0));
    const b = Array(k).fill(0);
    X.forEach((row, i) => {
      for (let p = 0; p < k; p++) {
        b[p] += row[p] * y[i];
        for (let q = 0; q < k; q++) A[p][q] += row[p] * row[q];
      }
    });
    return { A, b, yy: y.reduce((a, v) => a + v * v, 0) };
  },

  /* ── 최소제곱법 : 잔차 제곱합을 각 계수로 미분해 0 이 되는 식 (XᵀX)θ = Xᵀy 를 푼다 ── */
  leastSquares(A, b) {
    const k = b.length;
    const M = A.map((row, i) => [...row, b[i]]);
    for (let col = 0; col < k; col++) {             // 가우스 소거법
      let piv = col;
      for (let r = col + 1; r < k; r++) if (Math.abs(M[r][col]) > Math.abs(M[piv][col])) piv = r;
      [M[col], M[piv]] = [M[piv], M[col]];
      for (let r = 0; r < k; r++) {
        if (r === col) continue;
        const f = M[r][col] / M[col][col];
        for (let c = col; c <= k; c++) M[r][c] -= f * M[col][c];
      }
    }
    return M.map((row, i) => row[k] / row[i]);
  },

  /* ── 경사하강법 ──
     손실 L(θ) = (1/n) Σ (y - Xθ)²   (잔차 제곱의 평균)
     기울기 ∇L = -(2/n) Xᵀ(y - Xθ) = (2/n)(XᵀXθ - Xᵀy)
     갱신   θ ← θ - 학습률 × 기울기
     XᵀX, Xᵀy 를 미리 구해 두면 데이터가 많아도 한 걸음 계산이 빠르다. */
  gradientDescent(A, b, yy, n, maxSteps = 300000) {
    const k = b.length;
    // 학습률 : 너무 크면 튕겨 나가고(발산) 너무 작으면 느리다.
    // 표준화한 열의 개수에 맞춰, 튕겨 나가지 않는 가장 큰 값으로 정한다.
    const lr = 1 / (A.reduce((a, row, i) => a + row[i], 0) / n);
    let theta = Array(k).fill(0);                    // 1) 0 에서 출발
    const losses = [];
    for (let step = 0; step < maxSteps; step++) {
      const At = A.map(row => row.reduce((a, v, q) => a + v * theta[q], 0));
      const loss = (theta.reduce((a, t, p) => a + t * At[p], 0)
                    - 2 * theta.reduce((a, t, p) => a + t * b[p], 0) + yy) / n;
      losses.push(loss);
      const grad = At.map((v, p) => (2 / n) * (v - b[p]));   // 2) 기울기 계산
      theta = theta.map((t, p) => t - lr * grad[p]);          // 3) 내려가는 쪽으로 이동
      const L = losses.length;                                // 4) 더 안 줄면 멈춤
      if (L > 1 && Math.abs(losses[L - 2] - losses[L - 1]) < 1e-12 * Math.max(1, losses[L - 1])) break;
    }
    return { theta, losses };
  },

  /* 한 번에 : 차수 d 로 회귀 */
  fit(x, y, d, withGD = true) {
    const { X, means, stds } = this.features(x, d);
    const { A, b, yy } = this.gram(X, y);
    const cLS = this.toOriginal(this.leastSquares(A, b), means, stds);
    if (!withGD) return { r2: this.r2(y, x.map(v => this.predict(cLS, v))) };
    const gd = this.gradientDescent(A, b, yy, x.length);
    const cGD = this.toOriginal(gd.theta, means, stds);
    const yp = x.map(v => this.predict(cGD, v));
    const mseLS = this.mse(y, x.map(v => this.predict(cLS, v)));
    return { cLS, cGD, losses: gd.losses, steps: gd.losses.length,
             r2: this.r2(y, yp), mse: this.mse(y, yp), mseLS };
  },
};

window.Reg = Reg; // 다른 파일(도구)에서 쓰도록 공개
