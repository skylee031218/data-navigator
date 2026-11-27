/* =====================================================================
 * agent.js — 챗봇의 두뇌: LLM ↔ 도구 실행을 이어주는 반복 루프
 * ---------------------------------------------------------------------
 *  사용자 메시지
 *     ↓
 *  [LLM] 무엇을 할지 결정 ──(도구 호출)──▶ [도구] 계산·그래프
 *     ↑                                         │
 *     └────────────── 결과 수치 ◀────────────────┘
 *     ↓ (더 부를 도구가 없으면)
 *  최종 답변 (결과 해석)
 *
 * LM Studio에 연결되지 않았을 때는 '규칙 모드'로 동작한다.
 * 키워드로 요청을 파악해 같은 도구를 실행하므로, LLM 없이도 프로그램을 쓸 수 있다.
 * ===================================================================== */
(function (DN) {
  'use strict';
  const M = DN.math;

  const A = { history: [], controller: null, busy: false };
  const MAX_TOOL_ROUNDS = 4;
  const MAX_HISTORY = 14;

  /* ------------------------------------------------------------------
   * 시스템 프롬프트: 챗봇의 역할 + 프로그램 설명서 + 현재 데이터 상황
   * 로컬 모델은 문맥 길이가 짧은 경우가 많아 간결하게 유지한다.
   * ---------------------------------------------------------------- */
  A.systemPrompt = () => {
    const ds = DN.data.active();
    const dsLine = (d) => `- ${d.name} "${d.title}" (${d.n}행) 숫자 열: ${d.numeric.join(', ')} | 기본 x=${d.defaults.x}, y=${d.defaults.y}`;
    const others = DN.data.list().filter((d) => d !== ds).map(dsLine).join('\n');
    const models = ['linear', 'nonlinear', 'neural'].map((k) => DN.tools.models[k]).filter(Boolean)
      .map((m) => `- ${m.label}: ${m.inputs.join(', ')} → ${m.output}${m.equation ? ` (${m.equation})` : ''}`).join('\n');

    const yacht = DN.data.sets.yacht ? '\n요트 데이터: 선체 22척 × 속도 14단계 = 308행. 입력은 선체 모양 5개(부심위치 LCB, 주형계수 Cp, 길이-배수량비, 폭-흘수비, 길이-폭비)와 배의 속도(Froude 수), 출력은 물의 저항(잉여저항). 속도가 빠를수록 저항이 급격히 커지는 비선형 관계다.' : '';

    return `너는 "Data Navigator"의 데이터 분석 도우미다. 동아대 조선해양공학과 학생이 데이터처리개론 수업에서 직접 만든 프로그램을 사용자가 대화로 실행하도록 돕는다.
- 과제 1 회귀 분석기(Reg: 최소제곱법 + 경사하강법) → linear_regression, nonlinear_regression
- 과제 2 인공신경망(nn.js: MLP, 역전파, Adam, Trainer) → neural_network, compare_models
- 과제 3 LM Studio 로컬 LLM 연결 → 지금 대화하는 너

규칙
1. 분석, 계산, 그래프, 예측 요청은 반드시 도구를 호출해서 처리한다. 수치를 추측하거나 지어내지 않는다.
2. 열 이름은 아래 [데이터]에 적힌 이름을 그대로 쓴다. 사용자가 숫자를 직접 주면 x_values, y_values에 넣는다.
3. 도구 결과를 받으면 핵심 수치(식, R², RMSE)를 인용해 3~6문장으로 해석하고, 조선해양 관점의 의미와 다음에 해볼 분석을 하나 제안한다.
4. 개념 질문과 사용법 질문은 도구 없이 [설명서]를 바탕으로 쉽게 답한다.
5. 한국어로 답한다. 수식은 LaTeX 없이 y = 2.1x + 3 처럼 쓴다.

[설명서]
- 선형회귀: 최소제곱법으로 잔차 제곱합 Σ(y−(ax+b))²을 최소로 하는 a, b를 구하고, 경사하강법으로도 같은 답이 나오는지 확인한다. R²가 1에 가까울수록 잘 맞는다.
- 비선형회귀: 2~5차 다항식 곡선. degree를 안 주면 k-겹 교차검증 오차가 가장 작은 차수를 고른다. 차수가 너무 높으면 학습 R²는 올라도 교차검증 R²가 떨어지는 과적합이 생긴다.
- 인공신경망: 입력층-은닉층-출력층. z = Σ(w·x) + b에 활성화 함수(ReLU, tanh, 시그모이드)를 적용해 비선형을 만든다. 역전파(체인 룰)로 기울기를 구하고 Adam으로 학습한다. 기본은 은닉층 16-16, ReLU, 1000번, 학습 속도 0.01, 시드 42.
- 시험 방법: split=random은 무작위 20%, split=hull은 선체 단위(학습에 없던 선체로 평가). 무작위로 나누면 신경망이 가장 좋지만, 처음 보는 선체에서는 속도 하나만 쓴 3차 곡선이 더 정확했다(과제 2 결론). 선체가 22척뿐이라 신경망이 선체 값을 외운 것으로 보인다.
- compare_models: 직선, 3차 곡선, 입력 전체 선형회귀, 인공신경망 4개를 같은 시험 데이터로 비교한다.
- 신경망이 필요한 이유: 입력 변수가 많은 고차원 문제, 식의 형태를 미리 정하기 어려운 비선형 관계.
- 사용법: 왼쪽 패널에서 데이터 선택 또는 CSV 불러오기 → 채팅으로 요청 → 결과 그래프는 PNG로 저장 가능.${yacht}

[데이터]
현재 선택: ${dsLine(ds)}
${others ? '그 외:\n' + others : ''}
[학습된 모델]
${models || '- 아직 없음'}`;
  };

  /** 문맥 길이를 넘지 않도록 최근 대화만 보낸다 (도구 호출-결과 짝이 끊기지 않게 user 메시지 경계에서 자름) */
  A.recentHistory = () => {
    let h = A.history;
    if (h.length > MAX_HISTORY) {
      let start = h.length - MAX_HISTORY;
      while (start < h.length && h[start].role !== 'user') start++;
      h = h.slice(start);
    }
    return h;
  };

  A.reset = () => { A.history = []; };
  A.stop = () => { if (A.controller) A.controller.abort(); };

  /** 도구 하나 실행 → 화면에 결과 카드를 그리고 LLM에게 줄 요약을 돌려준다 */
  async function runTool(name, args, turn) {
    const tool = DN.tools.get(name);
    const card = turn.toolCard(tool ? tool.label : name, args || {});
    if (!tool) {
      const msg = `'${name}'이라는 도구는 없습니다. 사용 가능: ${DN.tools.registry.map((t) => t.name).join(', ')}`;
      card.error(msg);
      return { forLLM: { error: msg } };
    }
    try {
      const res = await tool.run(args || {}, { progress: card.progress, signal: A.controller.signal });
      card.result(res);
      return res;
    } catch (e) {
      if (!(e instanceof DN.ToolError)) console.error(e);
      card.error(e.message);
      return { forLLM: { error: e.message } };
    }
  }

  /* ------------------------------------------------------------------
   * 메시지 보내기 (메인 루프)
   * ---------------------------------------------------------------- */
  A.send = async (text, ui) => {
    if (A.busy) return;
    A.busy = true;
    A.controller = new AbortController();
    const turn = ui.beginTurn(text);
    A.history.push({ role: 'user', content: text });

    try {
      if (DN.llm.config.offline) {
        await offline(text, turn);
        return;
      }
      if (!DN.llm.connected && Date.now() - (A.lastCheck || 0) > 30000) {
        A.lastCheck = Date.now();
        try { await DN.llm.listModels(); } catch (e) { /* 아래에서 규칙 모드로 */ }
        ui.refreshStatus();
      }
      if (!DN.llm.connected) {
        await offline(text, turn, 'LM Studio에 연결되어 있지 않아 규칙 모드로 처리했습니다. 왼쪽 "LM Studio 연결"에서 연결하면 LLM이 직접 답합니다.');
        return;
      }

      let rounds = 0, usedTool = false;
      for (;;) {
        const messages = [{ role: 'system', content: A.systemPrompt() }, ...A.recentHistory()];
        const bubble = turn.botText();
        const r = await DN.llm.chat(messages, {
          tools: rounds < MAX_TOOL_ROUNDS ? DN.tools.schemas() : undefined,
          onText: (t) => bubble.stream(DN.llm.splitThink(t)),
          onReasoning: (t) => bubble.reasoning(t),
          signal: A.controller.signal,
        });
        bubble.done(r.content, r.reasoning);

        if (r.toolCalls.length && rounds < MAX_TOOL_ROUNDS) {
          rounds++; usedTool = true;
          A.history.push({
            role: 'assistant', content: r.content || '',
            tool_calls: r.toolCalls.map((c) => ({ id: c.id, type: 'function', function: { name: c.name, arguments: c.rawArgs } })),
          });
          for (const c of r.toolCalls) {
            const res = await runTool(c.name, c.args, turn);
            A.history.push({ role: 'tool', tool_call_id: c.id, content: JSON.stringify(res.forLLM) });
            if (A.controller.signal.aborted) throw new DOMException('aborted', 'AbortError');
          }
          continue; // 결과를 들고 다시 LLM에게
        }

        A.history.push({ role: 'assistant', content: r.content || '(빈 응답)' });
        if (!r.content && !r.toolCalls.length) bubble.done('모델이 빈 답을 보냈습니다. 다시 질문하거나 다른 모델을 골라 보세요.', r.reasoning);
        // LLM이 도구를 안 불렀지만 분석 요청처럼 보이면 '직접 실행' 버튼을 제안
        if (!usedTool) {
          const g = A.route(text);
          if (g.tool || g.steps) turn.suggest(g, () => A.runDirect(g, ui));
        }
        break;
      }
    } catch (e) {
      if (e.name === 'AbortError') turn.note('중지했습니다.');
      else if (e instanceof DN.llm.LLMError && e.kind === 'connection') {
        ui.refreshStatus();
        await offline(text, turn, e.message + ' 이번 요청은 규칙 모드로 처리했습니다.');
      } else {
        console.error(e);
        turn.error(e.message || String(e));
      }
    } finally {
      A.busy = false;
      turn.finish();
      ui.idle();
    }
  };

  /** 제안 버튼/추천 질문으로 도구를 바로 실행 */
  A.runDirect = async (g, ui) => {
    if (A.busy) return;
    A.busy = true;
    A.controller = new AbortController();
    const turn = ui.beginTurn(null);
    try { await runSteps(g, turn, '직접 실행'); }
    finally { A.busy = false; turn.finish(); ui.idle(); }
  };

  /* ------------------------------------------------------------------
   * 규칙 모드 (LLM 없이 키워드로 의도 파악)
   * ---------------------------------------------------------------- */
  async function runSteps(g, turn, prefix) {
    const steps = g.steps || [{ tool: g.tool, args: g.args }];
    for (const st of steps) {
      const res = await runTool(st.tool, st.args, turn);
      const body = res.text || '';
      if (body) turn.botText().done(body);
      A.history.push({ role: 'assistant', content: `[${prefix} ${st.tool} 결과] ${JSON.stringify(res.forLLM)}` });
      if (res.forLLM && res.forLLM.error) break;
      if (A.controller.signal.aborted) break;
    }
  }

  async function offline(text, turn, reason) {
    if (reason && !A.offlineNoticeShown) { turn.note(reason); A.offlineNoticeShown = true; }
    const g = A.route(text);
    if (g.tool || g.steps) await runSteps(g, turn, '규칙 모드');
    else {
      turn.botText().done(g.answer);
      A.history.push({ role: 'assistant', content: g.answer });
    }
  }

  const FAQ = [
    [/최소\s*제곱|least\s*square/i, '**최소제곱법**은 데이터 점과 직선 사이의 세로 거리(잔차 d)를 제곱해서 모두 더한 값 Σ(y − (ax+b))²이 가장 작아지도록 a, b를 고르는 방법입니다. 잔차 제곱합을 각 계수로 미분해 0이 되는 식 (XᵀX)θ = Xᵀy 를 가우스 소거법으로 풉니다 (과제 1 Reg.leastSquares).\n\n선형회귀 결과 그래프의 주황색 세로선이 바로 잔차입니다.'],
    [/경사\s*하강/i, '**경사하강법**은 오차(MSE)가 줄어드는 방향, 즉 기울기의 반대쪽으로 계수를 조금씩 옮기는 방법입니다.\n\nθ ← θ − 학습률 × 기울기\n\n과제 1 회귀 분석기에 직접 구현했고(Reg.gradientDescent), 회귀 결과마다 "경사하강법 오차 감소" 그래프로 나옵니다. 한 번에 푸는 최소제곱법과 같은 답에 도달하는지도 함께 확인합니다. 신경망의 Adam도 경사하강법을 개선한 방법입니다.'],
    [/선체\s*단위|처음\s*보는\s*선체|hull/i, '**선체 단위 평가**는 과제 2에서 만든 시험 방법입니다. 요트 데이터는 선체 22척을 각각 14개 속도로 실험한 것이라, 무작위로 나누면 같은 선체의 다른 속도가 학습에 들어가 "이미 본 선체"를 맞히게 됩니다. 선체 단위로 나누면 학습에 없던 선체로 평가하므로 새 배를 설계할 때와 더 비슷합니다.\n\n"모델 비교해줘"라고 하면 두 방법의 결과를 나란히 볼 수 있어요. 무작위에서는 신경망이, 처음 보는 선체에서는 3차 곡선이 더 정확했습니다.'],
    [/요트|yacht|froude|프루드|데이터.*(출처|뭐야|설명)/i, '**요트 데이터 (UCI Yacht Hydrodynamics)**는 델프트 공대 수조 실험 결과로, 선체 22척 × 속도 14단계 = 308행입니다.\n\n- 입력: 부심위치(LCB), 주형계수(Cp), 길이-배수량비, 폭-흘수비, 길이-폭비, 배의 속도(Froude 수 Fn = V/√(gL))\n- 출력: 물의 저항(배수량당 잉여저항)\n\n속도가 빨라지면 조파저항 때문에 저항이 급격히 커져서, 직선으로는 R² 0.66밖에 안 되고 곡선이나 신경망이 필요합니다.'],
    [/결정\s*계수|R²|R2|r제곱|알스퀘어/i, '**결정계수 R²**는 모델이 y의 변동을 얼마나 설명하는지를 0~1로 나타냅니다. R² = 1 − (잔차 제곱합 / 전체 제곱합). 1에 가까울수록 잘 맞고, 0이면 평균값으로 찍는 것과 다르지 않습니다.'],
    [/과적합|오버피팅|overfit/i, '**과적합**은 모델이 학습 데이터의 잡음까지 외워서, 처음 보는 데이터에서는 오히려 성능이 떨어지는 현상입니다. 곡선 차수를 너무 높이거나 신경망을 너무 오래 학습시키면 생깁니다. "비선형 모델 자동으로 골라줘"라고 하면 차수별 R²(학습 vs 교차검증) 그래프로 확인할 수 있어요.'],
    [/활성화\s*함수|activation|relu|시그모이드|sigmoid|tanh/i, '**활성화 함수**는 신경망의 각 노드에서 선형 결합 z = Σ(w·x) + b 를 비선형으로 바꿔 주는 함수입니다. 이게 없으면 층을 여러 개 쌓아도 결국 직선 하나와 같아요.\n\n- ReLU: max(0, z)\n- 시그모이드: 1/(1+e⁻ᶻ), 출력 0~1\n- tanh: 출력 −1~1\n\ne^x 꼴이라 미분이 쉬워 역전파 계산이 빠릅니다. "tanh로 신경망 학습해줘"처럼 바꿔 볼 수 있어요.'],
    [/신경망.*(왜|이유|필요|나은)|왜.*신경망|선형회귀.*한계/i, '선형·비선형 회귀의 한계는 두 가지입니다.\n\n1. **고차원 문제**: 입력 변수가 많아지면(LCB, Cp, 길이-배수량비, 폭-흘수비, 길이-폭비, 속도) 식을 사람이 정하기 어렵습니다.\n2. **비선형성**: 곡선의 형태(2차? 3차?)를 미리 정해 줘야 합니다.\n\n인공신경망은 가중치와 활성화 함수로 이런 관계를 데이터에서 스스로 학습합니다. 다만 요트 데이터처럼 선체가 22척뿐이면, 처음 보는 선체에서는 단순한 3차 곡선이 더 나을 수도 있어요. "모델 비교해줘"로 확인해 보세요.'],
    [/정규\s*분포|표준\s*화|z\s*점수|z값|표준편차/i, '**표준화(Z점수)**는 z = (x − 평균) / 표준편차 로 단위가 다른 값들을 같은 기준(평균 0, 표준편차 1)으로 맞추는 것입니다. 정규분포라면 평균 ± 1σ 안에 약 68%, ± 2σ 안에 약 95%가 들어갑니다. 회귀(Reg.features)와 신경망(Trainer) 모두 학습 전에 표준화합니다. "저항 분포 보여줘"처럼 요청하면 히스토그램과 정규분포 곡선을 볼 수 있어요.'],
    [/과제|어떻게\s*만들|구조|원리|작동/i, '**이 프로그램의 구조**\n\n1. 과제 1 회귀 분석기의 Reg 코드 → 선형·비선형회귀 도구\n2. 과제 2 nn.js의 신경망 코드 → 신경망·모델 비교 도구\n3. 과제 3에서 설치한 LM Studio(Qwen3) → 대화를 이해하는 두뇌\n\n사용자가 말하면 LLM이 어떤 도구를 어떤 값으로 실행할지 정하고(도구 호출), 브라우저가 과제 코드로 계산한 뒤, LLM이 결과를 해석합니다. LLM은 숫자를 직접 만들지 않습니다.'],
    [/lm\s*studio|연결|서버|cors/i, '**LM Studio 연결 방법**\n\n- 새 버전(Bionic): 왼쪽 아래 설정 → Local Model API → Local API Server 켜기 → CORS 켜기\n- 예전 버전: Developer 탭 → Status를 Running → Server Settings에서 Enable CORS\n\n그다음 왼쪽 "LM Studio 연결"에서 "연결 확인"을 누르세요. 1234와 1235 포트는 자동으로 찾습니다. 브라우저가 로컬 네트워크 접근을 물으면 허용을 누르세요.'],
  ];

  /** 텍스트에서 숫자 목록 추출 ("1, 2, 3" / "1 2 3") */
  const nums = (s) => (s.match(/-?\d+(?:\.\d+)?/g) || []).map(Number);
  const esc = (k) => k.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  /** 텍스트(공백 제거·소문자)에서 열이 처음 언급된 위치 (-1이면 없음) */
  const posOf = (tl, ds, c) => {
    const ps = DN.data.keysOf(ds, c).map((k) => tl.indexOf(k)).filter((p) => p >= 0);
    return ps.length ? Math.min(...ps) : -1;
  };

  /** "속도 0.35, lcb -2.3" 처럼 '열 이름 + 숫자' 짝 찾기 */
  function pairsIn(text) {
    const tl = text.toLowerCase(), out = {};
    for (const d of DN.data.list()) {
      for (const c of d.numeric) {
        for (const k of DN.data.keysOf(d, c)) {
          const mm = tl.match(new RegExp(esc(k) + '\\s*[:=은는이가]?\\s*(-?\\d+(?:\\.\\d+)?)'));
          if (mm && out[c] === undefined) out[c] = Number(mm[1]);
        }
      }
    }
    return out;
  }

  /** 예측 요청 처리: 알맞은 모델을 고르고, 모델이 없으면 먼저 학습 후 예측 (여러 단계) */
  function routePredict(text, tl, target, base) {
    const T = DN.tools;
    const pairs = pairsIn(text);
    const pairCols = Object.keys(pairs);
    const values = nums(text.replace(/\d차/g, ''));

    if (pairCols.length >= 2) {
      const m = T.models.neural;
      if (m && pairCols.every((c) => m.inputs.includes(c))) return { tool: 'predict', args: { model: 'neural', inputs: pairs }, label: '신경망으로 예측' };
      const d = DN.data.list().find((x) => pairCols.every((c) => x.numeric.includes(c))) || target;
      const out = d.defaults.output;
      return {
        steps: [
          { tool: 'neural_network', args: { dataset: d.name, inputs: d.numeric.filter((c) => c !== out), output: out } },
          { tool: 'predict', args: { model: 'neural', inputs: pairs } },
        ],
        label: '신경망 학습 후 예측',
      };
    }
    // 입력이 하나인 모델: 언급된 열을 입력으로 쓰는 모델(곡선 우선) → 가장 최근 모델
    const single = ['nonlinear', 'linear'].map((k) => T.models[k]).filter((m) => m && m.inputs.length === 1);
    const mentionedIn = single.find((m) => posOf(tl, target, m.inputs[0]) >= 0 || (target.defaults.x === m.inputs[0] && posOf(tl, target, target.defaults.y) >= 0));
    const latest = T.models[T.models.latest];
    const m = mentionedIn || (latest && latest.inputs.length === 1 && latest.inputs[0] === target.defaults.x ? latest : null);
    const xv = pairCols.length === 1 ? [pairs[pairCols[0]]] : values;
    if (m) return { tool: 'predict', args: { model: m.kind, x_values: xv }, label: '예측 실행' };
    return {
      steps: [
        { tool: 'nonlinear_regression', args: { ...base } },
        { tool: 'predict', args: { model: 'nonlinear', x_values: xv } },
      ],
      label: '곡선 회귀 후 예측',
    };
  }

  /** 키워드로 의도를 파악해 {tool, args} / {steps} / {answer}를 돌려준다 */
  A.route = (text) => {
    const t = text.replace(/\s+/g, '');
    const tl = t.toLowerCase();
    const ds = DN.data.active();

    // 대상 데이터 고르기: 제목이 언급되었거나, 언급된 열 이름이 가장 많은 데이터 (같으면 현재 데이터)
    const titleKeys = (d) => { const full = d.title.replace(/\s*\(.*\)/, '').replace(/\s/g, '').toLowerCase(); return [full, full.split('-')[0]].filter((k) => k.length >= 3); };
    const score = (d) => d.numeric.filter((c) => posOf(tl, d, c) >= 0).length + (titleKeys(d).some((k) => tl.includes(k)) ? 10 : 0);
    let target = ds, best = score(ds);
    for (const d of DN.data.list()) { const sc = score(d); if (sc > best) { best = sc; target = d; } }
    // 열 이름 언급 순서대로 (예: "속도와 저항" → x=속도, y=저항)
    const mentions = target.numeric.map((c) => ({ c, pos: posOf(tl, target, c) }))
      .filter((m) => m.pos >= 0).sort((a, b) => a.pos - b.pos).map((m) => m.c);
    const base = target !== ds ? { dataset: target.name } : {};
    const xy = mentions.length >= 2 ? { x: mentions[0], y: mentions[1] } : {};
    const hull = /선체단위|처음보는|새로운선체|새선체|hull/i.test(t) ? { split: 'hull' } : {};

    // 채팅에 직접 숫자를 준 경우: "x: 1,2,3 y: 2,4,6"
    const mx = text.match(/x\s*[:=]\s*([-\d.,\s]+?)\s*(?:,?\s*y\s*[:=])/i);
    const my = text.match(/y\s*[:=]\s*([-\d.,\s]+)/i);
    const inline = mx && my ? { x_values: nums(mx[1]), y_values: nums(my[1]) } : null;

    const faq = FAQ.find(([re]) => re.test(text));
    const isConcept = /(뭐야|무엇|란\?|이란|설명해|알려줘|뜻|의미|왜|어떻게)/.test(t) && !/(분석해|돌려|실행|그려|만들어|예측해|학습시켜|학습해|비교해|평가해|회귀해)/.test(t);
    if (faq && isConcept) return { answer: faq[1] };
    if (/사용법|도움말|help|뭘할수|무엇을할수|기능/.test(t)) return { answer: helpText() };
    if (/^(안녕|하이|hi|hello|반가)/i.test(t)) return { answer: '안녕하세요! Data Navigator입니다. ' + helpText() };

    if (/비교|어떤모델이|뭐가더|가장좋은모델/.test(t)) {
      return { tool: 'compare_models', args: { ...base, ...hull, ...(mentions.length >= 2 ? { output: mentions[mentions.length - 1] } : {}) }, label: '모델 비교 실행' };
    }
    if (/예측|추정|얼마|일때|이면|일경우|필요한|저항은/.test(t) && nums(text.replace(/\d차/g, '')).length && !/학습|만들어/.test(t)) {
      return routePredict(text, tl, target, base);
    }
    if (/신경망|딥러닝|뉴럴|neural|mlp|인공지능모델/i.test(t)) {
      const args = { ...base, ...hull };
      if (mentions.length >= 2) { args.output = mentions[mentions.length - 1]; args.inputs = mentions.slice(0, -1); }
      if (/tanh/i.test(t)) args.activation = 'tanh';
      if (/sigmoid|시그모이드/i.test(t)) args.activation = 'sigmoid';
      return { tool: 'neural_network', args: inline ? { x_values: inline.x_values, y_values: inline.y_values } : args, label: '인공신경망 학습' };
    }
    if (/비선형|다항|곡선|[2-9]차|nonlinear|polynomial/i.test(t)) {
      const deg = t.match(/([2-9])차/);
      const args = { ...base, ...xy, ...(inline || {}) };
      if (deg) args.degree = Math.min(5, Number(deg[1]));
      return { tool: 'nonlinear_regression', args, label: '비선형회귀 실행' };
    }
    if (/선형|회귀|직선|최소제곱|경사하강|linear|regression/i.test(t)) return { tool: 'linear_regression', args: { ...base, ...xy, ...(inline || {}) }, label: '선형회귀 실행' };
    if (/통계|평균|분산|표준편차|요약|분포|히스토그램|상관|데이터.*(보여|설명|알려)/.test(t)) {
      const col = /분포|히스토그램/.test(t) && mentions.length ? { column: mentions[0] } : {};
      return { tool: 'describe_data', args: { ...base, ...col }, label: '기초 통계 보기' };
    }
    if (faq) return { answer: faq[1] };
    return { answer: helpText(true) };
  };

  function helpText(unknown) {
    const ds = DN.data.active();
    const x = DN.data.shortName(ds.defaults.x), y = DN.data.shortName(ds.defaults.y);
    return `${unknown ? '요청을 정확히 이해하지 못했어요. ' : ''}이렇게 말해 보세요 (현재 데이터: **${ds.title}**).\n\n- "기초 통계 보여줘" / "${x} 분포 보여줘"\n- "${DN.josa(x, '와/과')} ${y} 선형회귀 해줘"\n- "곡선 차수 자동으로 골라줘" / "3차 곡선으로 회귀해줘"\n- "신경망으로 ${DN.josa(y, '를/을')} 예측해줘" / "처음 보는 선체로 평가해줘"\n- "모델 비교해줘"\n- "경사하강법이 뭐야?", "이 프로그램은 어떻게 만들었어?" 같은 질문\n\n직접 숫자를 넣을 수도 있어요: "x: 1,2,3,4,5 y: 2.1,3.9,6.2,8.1,9.8 선형회귀 해줘"`;
  }
  A.helpText = helpText;

  DN.agent = A;
})(window.DN = window.DN || {});
