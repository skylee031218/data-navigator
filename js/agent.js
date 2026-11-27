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

    return `너는 "Data Navigator"의 데이터 분석 도우미다. 조선해양공학과 학생이 데이터처리개론 수업에서 만든 프로그램(선형회귀, 비선형회귀, 인공신경망)을 사용자가 대화로 실행하도록 돕는다.

규칙
1. 분석, 계산, 그래프, 예측 요청은 반드시 도구를 호출해서 처리한다. 수치를 추측하거나 지어내지 않는다.
2. 열 이름은 아래 [데이터]에 적힌 이름을 그대로 쓴다. 사용자가 숫자를 직접 주면 x_values, y_values에 넣는다.
3. 도구 결과를 받으면 핵심 수치(식, R², RMSE)를 인용해 3~6문장으로 해석하고, 조선해양 관점의 의미와 다음에 해볼 분석을 하나 제안한다.
4. 개념 질문과 사용법 질문은 도구 없이 [설명서]를 바탕으로 쉽게 답한다.
5. 한국어로 답한다. 수식은 LaTeX 없이 y = 2.1x + 3 처럼 쓴다.

[설명서]
- 선형회귀: 최소제곱법으로 잔차 제곱합 Σ(y−(ax+b))²을 최소로 하는 a, b를 구한다. R²가 1에 가까울수록 잘 맞는다.
- 비선형회귀: 다항식(2~8차), 지수 y=a·e^(bx), 거듭제곱 y=a·x^b. model=auto면 k-겹 교차검증 오차가 가장 작은 모델을 고른다. 차수가 너무 높으면 학습 오차는 줄어도 검증 오차가 커지는 과적합이 생긴다.
- 인공신경망: 입력층-은닉층-출력층. 각 층은 가중치·편향의 선형 결합에 활성화 함수(ReLU, tanh, sigmoid)를 적용해 비선형을 만든다. 역전파(연쇄법칙)로 기울기를 구하고 Adam 경사하강법으로 학습한다. 입력과 출력은 Z점수로 표준화하고, 데이터를 학습/검증/테스트로 나눈다.
- 신경망이 필요한 이유: 입력 변수가 많은 고차원 문제, 식의 형태를 미리 정하기 어려운 비선형 관계.
- 사용법: 왼쪽 패널에서 데이터 선택 또는 CSV 불러오기 → 채팅으로 요청 → 결과 그래프는 PNG로 저장 가능.
- 예시 데이터 3종은 배수량 공식, 동력∝선속³, 어드미럴티 계수 식으로 만든 연습용 데이터다.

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
    [/최소\s*제곱|least\s*square/i, '**최소제곱법**은 데이터 점과 직선 사이의 세로 거리(잔차 d)를 제곱해서 모두 더한 값 Σ(y − (ax+b))²이 가장 작아지도록 a, b를 고르는 방법입니다.\n\n- 기울기 a = Σ(x − x̄)(y − ȳ) / Σ(x − x̄)²\n- 절편 b = ȳ − a·x̄\n\n선형회귀 결과 그래프의 주황색 세로선이 바로 잔차입니다.'],
    [/결정\s*계수|R²|R2|r제곱|알스퀘어/i, '**결정계수 R²**는 모델이 y의 변동을 얼마나 설명하는지를 0~1로 나타냅니다. R² = 1 − (잔차 제곱합 / 전체 제곱합). 1에 가까울수록 잘 맞고, 0이면 평균값으로 찍는 것과 다르지 않습니다.'],
    [/과적합|오버피팅|overfit/i, '**과적합**은 모델이 학습 데이터의 잡음까지 외워서, 처음 보는 데이터에서는 오히려 성능이 떨어지는 현상입니다. 다항식 차수를 너무 높이거나 신경망을 너무 오래 학습시키면 생깁니다. 이 프로그램은 교차검증과 검증 데이터로 이를 확인합니다. "비선형 모델 자동으로 골라줘"라고 하면 차수별 오차 그래프를 볼 수 있어요.'],
    [/활성화\s*함수|activation|relu|시그모이드|sigmoid|tanh/i, '**활성화 함수**는 신경망의 각 뉴런에서 선형 결합 z = w·x + b 를 비선형으로 바꿔 주는 함수입니다. 이게 없으면 층을 여러 개 쌓아도 결국 직선 하나와 같아요.\n\n- ReLU: max(0, z)\n- sigmoid: 1/(1+e⁻ᶻ), 출력 0~1\n- tanh: 출력 −1~1\n\ne^x 꼴이라 미분이 쉬워 역전파 계산이 빠릅니다.'],
    [/신경망.*(왜|이유|필요)|왜.*신경망|선형회귀.*한계/i, '선형·비선형 회귀의 한계는 두 가지입니다.\n\n1. **고차원 문제**: 입력 변수가 많아지면(길이, 폭, 흘수, 방형계수, 선속…) 식을 사람이 정하기 어렵습니다.\n2. **비선형성**: 곡선의 형태(2차? 3차? 지수?)를 미리 정해 줘야 합니다.\n\n인공신경망은 가중치와 활성화 함수로 이런 관계를 데이터에서 스스로 학습합니다. "선박 제원-동력" 데이터로 신경망을 돌려 보세요.'],
    [/정규\s*분포|표준\s*화|z\s*점수|z값|표준편차/i, '**표준화(Z점수)**는 z = (x − 평균) / 표준편차 로 단위가 다른 값들을 같은 기준(평균 0, 표준편차 1)으로 맞추는 것입니다. 정규분포라면 평균 ± 1σ 안에 약 68%, ± 2σ 안에 약 95%가 들어갑니다. 신경망은 학습 전에 입력과 출력을 모두 표준화합니다. "선속 분포 보여줘"처럼 요청하면 히스토그램과 정규분포 곡선을 볼 수 있어요.'],
    [/lm\s*studio|연결|서버|cors/i, '**LM Studio 연결 방법**\n\n1. LM Studio에서 모델을 내려받고 로드합니다 (도구 사용을 지원하는 Qwen2.5 Instruct 계열 추천).\n2. Developer 탭에서 서버를 시작합니다 (기본 주소 http://localhost:1234).\n3. 서버 설정에서 CORS를 켭니다. 터미널이라면 `lms server start --cors`.\n4. 왼쪽 "LM Studio 연결"에서 "연결 확인"을 누릅니다.'],
  ];

  /** 텍스트에서 숫자 목록 추출 ("1, 2, 3" / "1 2 3") */
  const nums = (s) => (s.match(/-?\d+(?:\.\d+)?/g) || []).map(Number);

  const keyOf = (c) => c.split('_')[0];

  /** "길이 200, 폭 32" 처럼 '열 이름 + 숫자' 짝 찾기 */
  function pairsIn(text, cols) {
    const out = {};
    for (const c of cols) {
      const mm = text.match(new RegExp(keyOf(c).replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + '\\s*[:=은는이가]?\\s*(-?\\d+(?:\\.\\d+)?)'));
      if (mm) out[c] = Number(mm[1]);
    }
    return out;
  }

  /** 예측 요청 처리: 알맞은 모델을 고르고, 모델이 없으면 먼저 학습 후 예측 (여러 단계) */
  function routePredict(text, t, target, base) {
    const T = DN.tools;
    const allCols = [...new Set(DN.data.list().flatMap((d) => d.numeric))];
    const pairs = pairsIn(text, allCols);
    const pairCols = Object.keys(pairs);
    const values = nums(text.replace(/\d차/g, ''));

    if (pairCols.length >= 2) {
      const m = T.models.neural;
      if (m && pairCols.every((c) => m.inputs.includes(c))) return { tool: 'predict', args: { model: 'neural', inputs: pairs }, label: '신경망으로 예측' };
      const d = DN.data.list().find((x) => pairCols.every((c) => x.numeric.includes(c))) || target;
      const out = d.defaults.output;
      const inputs = d.numeric.filter((c) => c !== out);
      return {
        steps: [
          { tool: 'neural_network', args: { dataset: d.name, inputs, output: out } },
          { tool: 'predict', args: { model: 'neural', inputs: pairs } },
        ],
        label: '신경망 학습 후 예측',
      };
    }
    // 입력이 하나인 모델: 언급된 열을 입력으로 쓰는 모델 → 가장 최근 모델 순으로
    const single = ['nonlinear', 'linear'].map((k) => T.models[k]).filter((m) => m && m.inputs.length === 1);
    const mentionedIn = single.find((m) => t.includes(keyOf(m.inputs[0])) || (target.defaults.x === m.inputs[0] && t.includes(keyOf(target.defaults.y))));
    const latest = T.models[T.models.latest];
    const m = mentionedIn || (latest && latest.inputs.length === 1 && (latest.inputs[0] === target.defaults.x) ? latest : null);
    if (m) return { tool: 'predict', args: { model: m.kind, x_values: values }, label: '예측 실행' };
    // 알맞은 모델이 없으면: 현재 데이터로 회귀 모델을 먼저 만들고 예측
    return {
      steps: [
        { tool: 'nonlinear_regression', args: { ...base, model: 'auto' } },
        { tool: 'predict', args: { model: 'nonlinear', x_values: values } },
      ],
      label: '회귀 모델을 만든 뒤 예측',
    };
  }

  /** 키워드로 의도를 파악해 {tool, args} 또는 {answer}를 돌려준다 */
  A.route = (text) => {
    const t = text.replace(/\s+/g, '');
    const ds = DN.data.active();

    // 대상 데이터 고르기: 제목이 언급되었거나, 언급된 열 이름이 가장 많은 데이터 (같으면 현재 데이터)
    const titleKeys = (d) => { const full = d.title.replace(/\s*\(.*\)/, '').replace(/\s/g, ''); return [full, full.split('-')[0]].filter((k) => k.length >= 3); };
    const score = (d) => d.numeric.filter((c) => t.includes(keyOf(c))).length
      + (titleKeys(d).some((k) => t.includes(k)) ? 10 : 0);
    let target = ds, best = score(ds);
    for (const d of DN.data.list()) { const sc = score(d); if (sc > best) { best = sc; target = d; } }
    // 열 이름 언급 순서대로 (예: "흘수와 배수량" → x=흘수, y=배수량)
    const mentions = target.numeric
      .map((c) => ({ c, pos: t.indexOf(keyOf(c)) }))
      .filter((m) => m.pos >= 0).sort((a, b) => a.pos - b.pos).map((m) => m.c);
    const base = target !== ds ? { dataset: target.name } : {};
    const xy = mentions.length >= 2 ? { x: mentions[0], y: mentions[1] } : {};

    // 채팅에 직접 숫자를 준 경우: "x: 1,2,3 y: 2,4,6"
    const mx = text.match(/x\s*[:=]\s*([-\d.,\s]+?)\s*(?:,?\s*y\s*[:=])/i);
    const my = text.match(/y\s*[:=]\s*([-\d.,\s]+)/i);
    const inline = mx && my ? { x_values: nums(mx[1]), y_values: nums(my[1]) } : null;

    const faq = FAQ.find(([re]) => re.test(text));
    const isConcept = /(뭐야|무엇|란\?|이란|설명해|알려줘|뜻|의미|왜)/.test(t) && !/(분석해|돌려|실행|그려|만들어|예측해|학습시켜|비교해)/.test(t);
    if (faq && isConcept) return { answer: faq[1] };
    if (/사용법|도움말|help|뭘할수|무엇을할수|기능/.test(t)) return { answer: helpText() };
    if (/^(안녕|하이|hi|hello|반가)/i.test(t)) return { answer: '안녕하세요! Data Navigator입니다. ' + helpText() };

    if (/비교|어떤모델이|뭐가더|가장좋은모델/.test(t)) return { tool: 'compare_models', args: { ...base, ...xy }, label: '세 모델 비교 실행' };

    if (/예측|추정|얼마|일때|이면|일경우|필요한/.test(t) && nums(text.replace(/\d차/g, '')).length && !/학습|만들어/.test(t)) {
      return routePredict(text, t, target, base);
    }
    if (/신경망|딥러닝|뉴럴|neural|mlp|인공지능모델/i.test(t)) {
      const args = { ...base };
      if (mentions.length >= 2) { args.output = mentions[mentions.length - 1]; args.inputs = mentions.slice(0, -1); }
      if (/relu/i.test(t)) args.activation = 'relu';
      if (/sigmoid|시그모이드/i.test(t)) args.activation = 'sigmoid';
      return { tool: 'neural_network', args: inline ? { x_values: inline.x_values, y_values: inline.y_values } : args, label: '인공신경망 학습' };
    }
    if (/비선형|다항|곡선|[2-8]차|지수|거듭제곱|nonlinear|polynomial/i.test(t)) {
      const deg = t.match(/([2-8])차/);
      const args = { ...base, ...xy, ...(inline || {}) };
      if (deg) { args.model = 'poly'; args.degree = Number(deg[1]); }
      else if (/거듭제곱/.test(t)) args.model = 'power';
      else if (/지수/.test(t)) args.model = 'exp';
      else args.model = 'auto';
      return { tool: 'nonlinear_regression', args, label: '비선형회귀 실행' };
    }
    if (/선형|회귀|직선|최소제곱|linear|regression/i.test(t)) return { tool: 'linear_regression', args: { ...base, ...xy, ...(inline || {}) }, label: '선형회귀 실행' };
    if (/통계|평균|분산|표준편차|요약|분포|히스토그램|상관|데이터.*(보여|설명|알려)/.test(t)) {
      const col = /분포|히스토그램/.test(t) && mentions.length ? { column: mentions[0] } : {};
      return { tool: 'describe_data', args: { ...base, ...col }, label: '기초 통계 보기' };
    }
    if (faq) return { answer: faq[1] };
    return { answer: helpText(true) };
  };

  function helpText(unknown) {
    const ds = DN.data.active();
    const x = keyOf(ds.defaults.x), y = keyOf(ds.defaults.y), o = keyOf(ds.defaults.output);
    return `${unknown ? '요청을 정확히 이해하지 못했어요. ' : ''}이렇게 말해 보세요 (현재 데이터: **${ds.title}**).\n\n- "기초 통계 보여줘" / "${x} 분포 보여줘"\n- "${DN.josa(x, '와/과')} ${y} 선형회귀 해줘"\n- "비선형 모델 자동으로 골라줘" / "3차 다항식으로 회귀해줘"\n- "신경망으로 ${o} 예측 모델 만들어줘"\n- "세 모델 비교해줘"\n- "최소제곱법이 뭐야?" 같은 개념 질문\n\n직접 숫자를 넣을 수도 있어요: "x: 1,2,3,4,5 y: 2.1,3.9,6.2,8.1,9.8 선형회귀 해줘"`;
  }
  A.helpText = helpText;

  DN.agent = A;
})(window.DN = window.DN || {});
