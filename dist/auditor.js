(() => {
  const el = id => document.getElementById(id);
  const form = el('audit-form');
  function node(tag, text) {
    const item = document.createElement(tag);
    item.textContent = text;
    return item;
  }
  function diagram(container, result) {
    let points;
    if (result.points) points = result.points.map(p=>[p.current+'명 입력',p.catboost]);
    else if (result.shap_changes) points = result.shap_changes.map(p=>[p.label,p.value]);
    else if (result.top_positive) points = result.top_positive.map(p=>[p.label,p.value]);
    if (!points?.length) return;
    container.append(node('h4',result.points ? 'CatBoost 예측 (명)' : result.shap_changes ? 'SHAP 변화 B − A (명)' : '양의 SHAP 기여 (명)'));
    const largest = Math.max(...points.map(p=>Math.abs(p[1])),0.01);
    for(const [label,value] of points) {
      const row=node('div',''); row.className='audit-bar';
      const bar=node('i',''); bar.style.width=(100*Math.abs(value)/largest)+'%';
      if (value<0) bar.className='negative';
      const track=node('span',''); track.append(bar);
      row.append(node('span',label),track,node('b',value.toFixed(2)));container.append(row);
    }
  }
  function show(data) {
    el('audit-mode').textContent = data.llm_used ? data.llm_used+' · '+data.mode : '오프라인 · 저장된 도구 결과';
    el('audit-answer').textContent=data.answer;
    el('audit-cards').replaceChildren(...data.cards.flatMap(c=>[node('dt',c.label),node('dd',c.text)]));
    const trace=el('audit-trace');trace.replaceChildren();
    for (const s of data.steps) {
      const li=node('li',''), badge=node('b',s.guardrail_status);
      badge.className=s.guardrail_status==='BLOCKED'?'blocked':'pass';
      li.append(node('small',data.mode==='offline' ? '저장된 도구 선택' : 'LLM 도구 선택'), node('p',s.tool_name),badge,node('p',s.guardrail_message));
      if(s.verified_result) diagram(li,s.verified_result);
      const detail=node('details','');
      detail.append(node('summary','실험 조건과 계산 결과'),node('pre',JSON.stringify({arguments:s.arguments,result:s.verified_result,violation:s.violation},null,2)));
      li.append(detail);trace.append(li);
    }
    for (const event of data.guardrail_events.filter(e=>!e.step_no))
      trace.append(node('li','BLOCKED · '+event.guardrail_message));
    if(data.steps.length) trace.append(node('li',data.mode==='llm'?'도구 인용 검증 후 해석 확정':data.mode==='offline'?'저장된 검증 기록 표시':'검증된 도구 결과 표시'));
  }
  fetch('/api/audit/presets').then(r=>{if(!r.ok)throw Error();return r.json();}).then(presets=>{
    for (const p of presets) {
      const b=node('button',p.label);b.type='button';
      b.onclick=()=>{el('audit-question').value=p.question;el('audit-glitch').checked=p.id==='sensor';el('audit-reveal').checked=false;};
      el('audit-presets').append(b);
    }
    el('audit-question').value=presets[0].question;
  }).catch(()=>{el('audit-mode').textContent='감사 API 연결을 확인해 주세요.';});
  form.onsubmit=async e=>{
    e.preventDefault();
    const submit=form.querySelector('[type=submit]');submit.disabled=true;
    el('audit-mode').textContent='감사 요청 처리 중…';
    for(const id of ['audit-answer','audit-cards','audit-trace']) el(id).replaceChildren();
    try {
      const response=await fetch('/api/audit/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({
        question:el('audit-question').value.trim(),allow_sensor_glitch:el('audit-glitch').checked,allow_reveal:el('audit-reveal').checked
      })});
      if(!response.ok)throw Error('질문과 서버 상태를 확인해 주세요.');
      show(await response.json());
    } catch(error){el('audit-mode').textContent=error.message;} finally {submit.disabled=false;}
  };
})();
