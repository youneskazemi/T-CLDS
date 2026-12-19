'use strict';
(() => {
  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
  const safeText = (node, value) => { node.textContent = value; };
  const sections = $$('#presentation .slides section');
  const chartSlots = [];
  const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;

  function addTemplateChrome() {
    sections.forEach((section, index) => {
      if (section.matches('.cover,.closing')) return;
      const header = document.createElement('div');
      header.className = 'template-header';
      header.setAttribute('aria-hidden', 'true');
      const mark = document.createElement('div');
      mark.className = 'brand-mark';
      mark.setAttribute('role', 'img');
      mark.setAttribute('aria-label', 'Shiraz University emblem from the supplied template');
      const footer = document.createElement('div');
      footer.className = 'template-footer';
      footer.innerHTML = '<span>Shiraz University, CSE and IT Department</span><span class="footer-lab">Machine Learning Lab</span><span class="footer-page">' + (index + 1) + ' / ' + sections.length + '</span>';
      section.append(header, mark, footer);
    });
  }

  function renderEquations() {
    $$('.math').forEach(el => {
      const tex = el.textContent.trim();
      try { katex.render(tex, el, { displayMode: el.dataset.display === 'true', throwOnError: false, strict: 'ignore' }); }
      catch { el.textContent = tex; }
    });
  }

  function makeReveal() {
    sections.forEach(section => {
      const frags = $$('.fragment', section);
      const timelines = frags.map((fragment, i) => {
        fragment.dataset.localStep = String(i);
        const tl = gsap.timeline({ paused: true });
        tl.fromTo(fragment, { opacity: 0, y: reduceMotion ? 0 : 14 }, { opacity: 1, y: 0, duration: reduceMotion ? 0.01 : 0.42, ease: 'power2.out' });
        return tl;
      });
      section._stepTimelines = timelines;
    });
    const deck = new Reveal(document.querySelector('#presentation'), {
      width: 1600, height: 900, margin: 0, minScale: 0.34, maxScale: 1,
      center: false, controls: false, progress: false, slideNumber: false,
      transition: 'none', backgroundTransition: 'none', hash: true,
      keyboard: {
        70: () => toggleFullscreen(), 78: () => toggleNotes(),
        79: () => deck.toggleOverview(), 82: () => replaySlide()
      },
      help: false, overview: true, touch: true, loop: false,
      fragments: true, fragmentInURL: false, embedded: false,
      autoAnimate: false, pause: false, showSlideNumber: false
    });
    deck.on('fragmentshown', event => {
      const frag = event.fragment;
      const tl = event.fragment.closest('section')?._stepTimelines?.[Number(frag.dataset.localStep)];
      if (tl) tl.restart();
    });
    deck.on('fragmenthidden', event => {
      const frag = event.fragment;
      const tl = event.fragment.closest('section')?._stepTimelines?.[Number(frag.dataset.localStep)];
      if (tl) tl.progress(0).pause();
    });
    deck.on('slidechanged', event => updateChrome(event.currentSlide));
    deck.on('ready', event => updateChrome(event.currentSlide));
    deck.initialize();
    return deck;
  }

  function updateChrome(section = deck.getCurrentSlide()) {
    const h = Math.max(0, sections.indexOf(section));
    safeText($('#current-slide'), String(h + 1));
    const page = $('.footer-page', section);
    if (page) safeText(page, `${h + 1} / ${sections.length}`);
    safeText($('#total-slides'), String(sections.length));
    $('#progress-fill').style.width = `${100 * (h + 1) / sections.length}%`;
    const picker = $('#slide-picker');
    if (picker) picker.value = String(h);
    const note = $('.notes', section);
    const panel = $('#speaker-notes');
    if (note && !panel.hidden) safeText(panel, note.textContent.trim());
    chartSlots.forEach(chart => chart.resize());
  }

  function setUpSlidePicker() {
    const picker = $('#slide-picker');
    sections.forEach((section, i) => {
      const option = document.createElement('option');
      option.value = String(i);
      option.textContent = `${String(i + 1).padStart(2, '0')} · ${section.dataset.title || `Slide ${i + 1}`}`;
      picker.append(option);
    });
    picker.addEventListener('change', () => deck.slide(Number(picker.value), 0, -1));
  }

  function toggleNotes() {
    const panel = $('#speaker-notes');
    const open = panel.hidden;
    panel.hidden = !open;
    $('#notes-toggle').setAttribute('aria-pressed', String(open));
    if (open) {
      const current = deck.getCurrentSlide();
      safeText(panel, $('.notes', current)?.textContent.trim() || 'No speaker notes for this slide.');
    }
  }

  function replaySlide() {
    const { h, v } = deck.getIndices();
    sections[h]?._stepTimelines?.forEach(tl => tl.progress(0).pause());
    deck.slide(h, v, -1);
  }

  async function toggleFullscreen() {
    try {
      if (!document.fullscreenElement) await document.documentElement.requestFullscreen();
      else await document.exitFullscreen();
    } catch { /* Fullscreen may be unavailable in the browser or file context. */ }
  }

  function isControlTarget(target) {
    return !!target.closest('button,input,select,textarea,canvas,a,[contenteditable="true"],.chrome,.notes-panel');
  }

  function setUpPointerNavigation() {
    const stage = $('#presentation .slides');
    stage.addEventListener('pointerup', event => {
      if (event.button !== 0 || isControlTarget(event.target) || getSelection()?.toString()) return;
      deck.next();
    });
  }

  const socialNodes = [
    { id: 'Mina', x: 130, y: 190, type: 'focus' }, { id: 'Ari', x: 300, y: 75 },
    { id: 'Noor', x: 360, y: 200 }, { id: 'Sam', x: 300, y: 330 }, { id: 'Lee', x: 540, y: 120 },
    { id: 'Kim', x: 545, y: 295 }
  ];
  const socialLinks = [
    { source: 'Mina', target: 'Ari', shared: 3 }, { source: 'Mina', target: 'Noor', shared: 1 },
    { source: 'Mina', target: 'Sam', shared: 2 }, { source: 'Ari', target: 'Lee', shared: 2 },
    { source: 'Noor', target: 'Lee', shared: 1 }, { source: 'Sam', target: 'Kim', shared: 3 },
    { source: 'Noor', target: 'Kim', shared: 2 }
  ];
  function drawSocialGraph() {
    const svg = d3.select('#social-graph');
    if (svg.empty()) return;
    const g = svg.append('g').attr('transform', 'translate(0,0)');
    const links = g.selectAll('line').data(socialLinks).join('line').attr('class', 'graph-edge')
      .attr('x1', d => socialNodes.find(n => n.id === d.source).x).attr('y1', d => socialNodes.find(n => n.id === d.source).y)
      .attr('x2', d => socialNodes.find(n => n.id === d.target).x).attr('y2', d => socialNodes.find(n => n.id === d.target).y);
    const nodes = g.selectAll('g').data(socialNodes).join('g').attr('transform', d => `translate(${d.x},${d.y})`);
    nodes.append('circle').attr('r', d => d.type === 'focus' ? 39 : 31).attr('class', 'graph-node').attr('fill', d => d.type === 'focus' ? '#1f497d' : '#9eb6d1');
    nodes.append('text').attr('class', 'node-label').attr('fill', d => d.type === 'focus' ? '#fff' : '#182a42').text(d => d.id);
    const slider = $('#social-cutoff');
    const update = () => {
      const threshold = Number(slider.value);
      safeText($('#social-cutoff-value'), String(threshold));
      links.attr('stroke', d => d.shared >= threshold ? '#4f81bd' : '#cdd5de')
        .attr('stroke-width', d => d.shared >= threshold ? 5 : 2)
        .attr('opacity', d => d.shared >= threshold ? 1 : .38);
    };
    slider.addEventListener('input', update); update();
  }

  function drawUserItemGraph() {
    const svg = d3.select('#ui-graph');
    if (svg.empty()) return;
    const users = [{ id: 'Mina', x: 130, y: 100 }, { id: 'Ari', x: 130, y: 220 }, { id: 'Noor', x: 130, y: 340 }];
    const items = [{ id: 'folk', x: 520, y: 90 }, { id: 'electro', x: 520, y: 190 }, { id: 'jazz', x: 520, y: 290 }, { id: 'ambient', x: 520, y: 390 }];
    const relations = [{ u: 'Mina', i: 'folk' }, { u: 'Mina', i: 'electro' }, { u: 'Ari', i: 'electro' }, { u: 'Ari', i: 'jazz' }, { u: 'Noor', i: 'folk' }];
    const g = svg.append('g');
    g.append('g').selectAll('line').data(relations).join('line').attr('class', 'graph-edge')
      .attr('x1', d => users.find(u => u.id === d.u).x).attr('y1', d => users.find(u => u.id === d.u).y)
      .attr('x2', d => items.find(i => i.id === d.i).x).attr('y2', d => items.find(i => i.id === d.i).y);
    const ug = g.append('g').selectAll('g').data(users).join('g').attr('transform', d => `translate(${d.x},${d.y})`);
    ug.append('circle').attr('r', 30).attr('fill', '#4f81bd').attr('class', 'graph-node'); ug.append('text').attr('class', 'node-label').attr('fill', 'white').text(d => d.id);
    const ig = g.append('g').selectAll('g').data(items).join('g').attr('transform', d => `translate(${d.x},${d.y})`);
    ig.append('rect').attr('x', -43).attr('y', -22).attr('width', 86).attr('height', 44).attr('rx', 4).attr('fill', '#e7edf5').attr('stroke', '#1f497d').attr('stroke-width', 2);
    ig.append('text').attr('class', 'node-label').text(d => d.id);
    let added = 0;
    $('#add-interaction').addEventListener('click', () => {
      if (added >= 3) added = 0;
      const user = ['Mina', 'Ari', 'Noor'][added];
      const item = ['ambient', 'jazz', 'electro'][added];
      added++;
      const lineData = { u: user, i: item };
      const edge = svg.select('g').append('line').datum(lineData).attr('class', 'graph-edge new-edge')
        .attr('x1', users.find(u => u.id === lineData.u).x).attr('y1', users.find(u => u.id === lineData.u).y)
        .attr('x2', items.find(i => i.id === lineData.i).x).attr('y2', items.find(i => i.id === lineData.i).y);
      gsap.fromTo(edge.node(), { opacity: 0, strokeWidth: 9 }, { opacity: 1, strokeWidth: 4, duration: .35, ease: 'power2.out' });
    });
  }

  function drawMessageGraph() {
    const svg = d3.select('#message-graph');
    if (svg.empty()) return;
    const nodes = [{ id: 0, x: 150, y: 210 }, { id: 1, x: 305, y: 90 }, { id: 2, x: 305, y: 210 }, { id: 3, x: 305, y: 330 }, { id: 4, x: 500, y: 130 }, { id: 5, x: 500, y: 285 }];
    const edges = [[0,1],[0,2],[0,3],[1,2],[2,3],[1,4],[2,4],[2,5],[3,5]];
    const g = svg.append('g');
    g.selectAll('line').data(edges).join('line').attr('class','graph-edge').attr('x1',d=>nodes[d[0]].x).attr('y1',d=>nodes[d[0]].y).attr('x2',d=>nodes[d[1]].x).attr('y2',d=>nodes[d[1]].y);
    const groups = g.selectAll('g').data(nodes).join('g').attr('transform',d=>`translate(${d.x},${d.y})`);
    groups.append('circle').attr('r',30).attr('class','graph-node'); groups.append('text').attr('class','node-label').text(d=>d.id===0?'Mina':`u${d.id}`);
    const slider=$('#message-step');
    const distance = new Map([[0,0],[1,1],[2,1],[3,1],[4,2],[5,2]]);
    const update=()=>{const depth=Number(slider.value);safeText($('#message-step-value'),String(depth));groups.select('circle').transition().duration(reduceMotion?0:250).attr('fill',d=>distance.get(d.id)<=depth?'#4f81bd':'#d8e0e8');groups.select('text').attr('fill',d=>distance.get(d.id)<=depth?'#fff':'#263548');};
    slider.addEventListener('input',update);update();
  }

  function drawContrastivePlot() {
    const svg=d3.select('#contrast-plot');if(svg.empty())return;
    const base=[{id:'Mina',x:200,y:140},{id:'Ari',x:390,y:110},{id:'Noor',x:300,y:260},{id:'Sam',x:480,y:300}];
    const offsets=[{x:20,y:-14},{x:-18,y:12},{x:23,y:16},{x:-16,y:-18}];
    const g=svg.append('g');
    const connectors=g.selectAll('line').data(base).join('line').attr('stroke','#aeb9c5').attr('stroke-width',2);
    const p=g.selectAll('g.base').data(base).join('g').attr('class','base');p.append('circle').attr('r',13).attr('fill','#4f81bd');p.append('text').attr('class','node-label').attr('y',34).text(d=>d.id);
    const q=g.selectAll('g.view').data(base).join('g').attr('class','view');q.append('circle').attr('r',11).attr('fill','#f79646').attr('stroke','#fff').attr('stroke-width',2);q.append('text').attr('class','node-label').attr('y',-17).text('view');
    const slider=$('#contrast-noise');
    const update=()=>{const amount=Number(slider.value)/100;safeText($('#contrast-noise-value'),amount.toFixed(2));q.attr('transform',(d,i)=>`translate(${d.x+offsets[i].x*amount*2.5},${d.y+offsets[i].y*amount*2.5})`);connectors.attr('x1',d=>d.x).attr('y1',d=>d.y).attr('x2',(d,i)=>d.x+offsets[i].x*amount*2.5).attr('y2',(d,i)=>d.y+offsets[i].y*amount*2.5);};
    slider.addEventListener('input',update);update();
  }

  function baseChartOptions(yTitle = '') {
    return { responsive:true, maintainAspectRatio:false, animation:{duration:reduceMotion?0:450}, interaction:{mode:'index',intersect:false}, plugins:{legend:{display:true,labels:{color:'#28384a',usePointStyle:true,boxWidth:10,font:{family:'Arial',size:12}}},tooltip:{enabled:true}}, scales:{x:{ticks:{color:'#52616d'},grid:{display:false}},y:{beginAtZero:true,ticks:{color:'#52616d'},grid:{color:'#e4e9ef'},title:{display:!!yTitle,text:yTitle,color:'#52616d'}}} };
  }

  function createTemporalCharts() {
    const kernelCanvas=$('#kernel-chart');
    if(kernelCanvas){
      const x=d3.range(0,31,1);
      const chart=new Chart(kernelCanvas,{type:'line',data:{labels:x,datasets:[{label:'Laplacian kernel',data:x.map(t=>Math.exp(-t/12)),borderColor:'#257de0',backgroundColor:'transparent',borderWidth:2,pointRadius:0,tension:.15},{label:'RBF kernel',data:x.map(t=>Math.exp(-Math.pow(t/(12*.65),2))),borderColor:'#f47230',backgroundColor:'transparent',borderWidth:2,pointRadius:0,tension:.15}]},options:{...baseChartOptions('kernel value'),scales:{...baseChartOptions().scales,x:{...baseChartOptions().scales.x,title:{display:true,text:'elapsed days',color:'#52616d'}},y:{...baseChartOptions().scales.y,max:1}}}});chartSlots.push(chart);
      const slider=$('#kernel-tau');const update=()=>{const tau=Number(slider.value);safeText($('#kernel-tau-value'),`${tau} days`);chart.data.datasets[0].data=x.map(t=>Math.exp(-t/tau));chart.data.datasets[1].data=x.map(t=>Math.exp(-Math.pow(t/(tau*.65),2)));chart.update('none');};slider.addEventListener('input',update);
    }
    const memoryCanvas=$('#memory-chart');
    if(memoryCanvas){
      const ages=[0,1,7,30,90],labels=['now','1d','7d','30d','90d'];
      const normalize=arr=>{const sum=arr.reduce((a,b)=>a+b,0);return arr.map(v=>v/sum)};
      const chart=new Chart(memoryCanvas,{type:'bar',data:{labels,datasets:[{label:'fast head',data:normalize(ages.map(t=>Math.exp(-t/5))),backgroundColor:'#257de0',borderWidth:0,maxBarThickness:22},{label:'slow head',data:normalize(ages.map(t=>Math.exp(-t/28))),backgroundColor:'#f47230',borderWidth:0,maxBarThickness:22}]},options:{...baseChartOptions('normalized history weight'),scales:{...baseChartOptions().scales,x:{...baseChartOptions().scales.x,stacked:false},y:{...baseChartOptions().scales.y,max:1}}}});chartSlots.push(chart);
      const slider=$('#memory-rate');const update=()=>{const tau=Number(slider.value);safeText($('#memory-rate-value'),`${tau} days`);chart.data.datasets[0].data=normalize(ages.map(t=>Math.exp(-t/5)));chart.data.datasets[1].data=normalize(ages.map(t=>Math.exp(-t/tau)));chart.update('none');};slider.addEventListener('input',update);
    }
  }

  function setUpBprDemo() {
    const slider=$('#bpr-margin');if(!slider)return;
    const update=()=>{const gap=Number(slider.value)/100;const pos=Math.max(.08,Math.min(.92,.5+gap/2));const neg=Math.max(.08,Math.min(.92,.5-gap/2));safeText($('#bpr-margin-value'),gap.toFixed(2));safeText($('#positive-value'),pos.toFixed(2));safeText($('#negative-value'),neg.toFixed(2));$('#positive-score').style.width=`${pos*100}%`;$('#negative-score').style.width=`${neg*100}%`;};slider.addEventListener('input',update);update();
  }

  function setUpFusionDemo() {
    const slider=$('#context-slider');if(!slider)return;
    const update=()=>{const x=Number(slider.value)/100;const fast=.1+.8*x;const slow=1-fast;safeText($('#context-value'),x.toFixed(2));safeText($('#fast-value'),fast.toFixed(2));safeText($('#slow-value'),slow.toFixed(2));$('#fast-weight').style.width=`${fast*100}%`;$('#slow-weight').style.width=`${slow*100}%`;};slider.addEventListener('input',update);update();
  }

  function setUpMetricsDemo() {
    const slider=$('#metric-k');if(!slider)return;
    const relevant=new Set([1,3,6]);
    const items=['folk set','blue circuit','quiet harbor','night drive','river in reverse','soft signals','slow tide','glass garden'];
    const container=$('#metric-items');
    items.forEach((name,i)=>{const item=document.createElement('div');item.className='metric-item';item.setAttribute('tabindex','0');item.title=`Rank ${i+1}: ${relevant.has(i+1)?'illustrative relevant item':'illustrative non-relevant item'}`;safeText(item,`${String(i+1).padStart(2,'0')} · ${name}`);container.append(item);});
    const update=()=>{
      const k=Number(slider.value),hits=[...relevant].filter(rank=>rank<=k).length;
      const dcg=[...relevant].filter(rank=>rank<=k).reduce((sum,rank)=>sum+1/Math.log2(rank+1),0);
      const ideal=[...relevant].sort((a,b)=>a-b).slice(0,k).reduce((sum,_,i)=>sum+1/Math.log2(i+2),0);
      safeText($('#metric-k-value'),String(k));safeText($('#precision-value'),(hits/k).toFixed(3));safeText($('#recall-value'),(hits/relevant.size).toFixed(3));safeText($('#ndcg-value'),(ideal?dcg/ideal:0).toFixed(3));
      $$('.metric-item',container).forEach((el,i)=>el.classList.toggle('hit',i<k&&relevant.has(i+1)));
    };slider.addEventListener('input',update);update();
  }

  function resultChart(id,label,values){
    const canvas=$(id);if(!canvas)return;
    const chart=new Chart(canvas,{type:'bar',data:{labels:['@10','@20'],datasets:[{label,data:values,backgroundColor:['#257de0','#f47230'],borderWidth:0,maxBarThickness:34,borderRadius:3}]},options:{...baseChartOptions(label),plugins:{...baseChartOptions().plugins,legend:{display:false},tooltip:{enabled:true,callbacks:{label:c=>`${label}: ${Number(c.raw).toFixed(9)}`}}},scales:{...baseChartOptions().scales,x:{...baseChartOptions().scales.x},y:{...baseChartOptions().scales.y,grace:'15%',ticks:{...baseChartOptions().scales.y.ticks,callback:v=>Number(v).toFixed(3)}}}}});chartSlots.push(chart);
  }

  function setUpResultCharts(){
    resultChart('#result-precision','Precision',[.005867971,.005012225]);
    resultChart('#result-recall','Recall',[.008297713,.019052688]);
    resultChart('#result-ndcg','NDCG',[.008694619,.010834670]);
  }

  addTemplateChrome();
  renderEquations();
  const deck = makeReveal();
  setUpSlidePicker();
  setUpPointerNavigation();
  drawSocialGraph();
  drawUserItemGraph();
  drawMessageGraph();
  drawContrastivePlot();
  createTemporalCharts();
  setUpBprDemo();
  setUpFusionDemo();
  setUpMetricsDemo();
  setUpResultCharts();
  $('#notes-toggle').addEventListener('click',toggleNotes);
  $('#overview-toggle').addEventListener('click',()=>deck.toggleOverview());
  $('#replay-toggle').addEventListener('click',replaySlide);
  $('#fullscreen-toggle').addEventListener('click',toggleFullscreen);
  updateChrome(deck.getCurrentSlide());
})();
