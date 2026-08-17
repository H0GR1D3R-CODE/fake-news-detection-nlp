/* =============================================================================
   app.js - dashboard behaviour
   ============================================================================= */

(() => {
  'use strict';

  const $  = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

  const state = {
    analysis: null,
    activeStep: 1,
    batch: [],
    samples: { REAL: [], FAKE: [] },
    lastPick: { REAL: null, FAKE: null },
    live: [],
  };

  /* ---------------------------------------------------------------- util --- */

  function toast(message, kind = '') {
    const host = $('#toastHost');
    const node = document.createElement('div');
    node.className = 'toast ' + kind;
    node.textContent = message;
    host.appendChild(node);
    setTimeout(() => {
      node.style.transition = 'opacity .3s, transform .3s';
      node.style.opacity = 0;
      node.style.transform = 'translateY(8px)';
      setTimeout(() => node.remove(), 300);
    }, 3600);
  }

  const esc = s => String(s).replace(/[&<>"']/g,
    c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  async function api(url, options) {
    const res = await fetch(url, options);
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `Request failed (${res.status})`);
    return data;
  }

  function busy(button, on) {
    button.classList.toggle('busy', on);
    button.disabled = on;
  }

  /* ------------------------------------------------------------- reveals --- */

  const io = new IntersectionObserver((entries) => {
    entries.forEach((entry, i) => {
      if (!entry.isIntersecting) return;
      setTimeout(() => entry.target.classList.add('in'), i * 70);
      io.unobserve(entry.target);
    });
  }, { threshold: 0.08, rootMargin: '0px 0px -40px 0px' });

  $$('.reveal').forEach(node => io.observe(node));

  /* count-up numbers in the hero */
  const counters = new IntersectionObserver((entries) => {
    entries.forEach(entry => {
      if (!entry.isIntersecting) return;
      const node = entry.target;
      const to = parseFloat(node.dataset.to) || 0;
      const dec = parseInt(node.dataset.dec, 10) || 0;
      const started = performance.now();
      const dur = 1400;
      (function tick(now) {
        const p = Math.min((now - started) / dur, 1);
        const eased = 1 - Math.pow(1 - p, 3);
        node.textContent = dec
          ? (to * eased).toFixed(dec)
          : Math.round(to * eased).toLocaleString();
        if (p < 1) requestAnimationFrame(tick);
      })(started);
      counters.unobserve(node);
    });
  }, { threshold: 0.4 });
  $$('.count').forEach(n => counters.observe(n));

  /* ------------------------------------------------------ nav + progress --- */

  const sections = $$('main section');
  const navLinks = $$('#railNav a');

  function onScroll() {
    const max = document.documentElement.scrollHeight - innerHeight;
    $('#scrollBar').style.width = (max > 0 ? (scrollY / max) * 100 : 0) + '%';

    let current = sections[0]?.id;
    for (const sec of sections) {
      if (sec.getBoundingClientRect().top <= innerHeight * 0.35) current = sec.id;
    }
    navLinks.forEach(a => a.classList.toggle('active', a.dataset.target === current));
  }
  addEventListener('scroll', onScroll, { passive: true });
  onScroll();

  const rail = $('.rail');
  $('#railToggle')?.addEventListener('click', () => rail.classList.toggle('open'));
  navLinks.forEach(a => a.addEventListener('click', () => rail.classList.remove('open')));

  /* ------------------------------------------------------------ analyzer --- */

  const input = $('#articleInput');
  const analyzeBtn = $('#analyzeBtn');

  function updateCount() {
    const v = input.value;
    const words = v.trim() ? v.trim().split(/\s+/).length : 0;
    $('#charCount').textContent =
      `${v.length.toLocaleString()} characters · ${words.toLocaleString()} words`;
  }
  input.addEventListener('input', updateCount);
  updateCount();

  input.addEventListener('keydown', e => {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') { e.preventDefault(); analyze(); }
  });

  $('#clearBtn').addEventListener('click', () => {
    input.value = '';
    updateCount();
    input.focus();
  });

  async function analyze() {
    const text = input.value.trim();
    if (text.split(/\s+/).length < 5) {
      toast('Paste a longer article — at least a few sentences.', 'err');
      return;
    }
    busy(analyzeBtn, true);
    try {
      const data = await api('/api/analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text }),
      });
      state.analysis = data;
      renderVerdict(data);
      renderEvidence(data);
      renderStepper(data.pipeline);
      showStep(1);
      toast(`Classified as ${data.verdict} in ${data.elapsed_ms} ms`, 'ok');
    } catch (err) {
      toast(err.message, 'err');
    } finally {
      busy(analyzeBtn, false);
    }
  }
  analyzeBtn.addEventListener('click', analyze);

  /* ------------------------------------------------------------- verdict --- */

  function renderVerdict(d) {
    $('#verdictEmpty').hidden = true;
    $('#verdictBody').hidden = false;

    const isFake = d.verdict === 'FAKE';
    const word = $('#verdictWord');
    word.textContent = d.verdict;
    word.className = 'verdict-word ' + (isFake ? 'fake' : 'real');

    // The verdict lands like a rubber stamp hitting the page: reset then
    // re-trigger the CSS transition on the next frame so repeat analyses
    // re-play the stamp motion instead of sitting there already-stamped.
    const stamp = $('#verdictStamp');
    stamp.classList.remove('show', 'fake', 'real');
    void stamp.offsetWidth;
    stamp.classList.add(isFake ? 'fake' : 'real');
    requestAnimationFrame(() => stamp.classList.add('show'));

    let shown = 0;
    const target = d.confidence;
    const t0 = performance.now();
    (function tick(now) {
      const p = Math.min((now - t0) / 1100, 1);
      shown = target * (1 - Math.pow(1 - p, 3));
      $('#verdictConf').textContent = shown.toFixed(1);
      if (p < 1) requestAnimationFrame(tick);
    })(t0);

    $('#consensus').innerHTML = d.votes.map(v => {
      const cls = v.verdict === 'FAKE' ? 'fake' : 'real';
      const pct = (v.fake_probability * 100).toFixed(1);
      return `<div class="vote">
        <span class="vote-name">${esc(v.label)}</span>
        <span class="vote-tag ${cls}">${v.verdict}</span>
        <span class="vote-bar"><i class="${cls}" data-w="${pct}"></i></span>
      </div>`;
    }).join('');
    requestAnimationFrame(() => {
      $$('#consensus .vote-bar i').forEach((bar, i) => {
        const pct = parseFloat(bar.dataset.w);
        setTimeout(() => {
          bar.style.width = (bar.classList.contains('fake') ? pct : 100 - pct) + '%';
        }, 100 + i * 110);
      });
    });

    if (d.summary) {
      $('#pullFake').style.width = d.summary.fake_pull + '%';
      $('#pullFakeVal').textContent = d.summary.fake_pull + '%';
      $('#pullRealVal').textContent = d.summary.real_pull + '%';
    }

    const agree = d.agreement ? 'all three models agree' : 'models disagree';
    $('#latency').textContent =
      `${d.word_count.toLocaleString()} words · ${d.elapsed_ms} ms · ${agree}`;
  }

  /* ------------------------------------------------------------ evidence --- */

  // Plausible editor's shorthand for why a term reads as fake or genuine.
  // Derived from the term text itself, not a separate model — every label
  // stays honest to what the linear model actually weighted.
  function shorthand(s) {
    const t = s.term.toLowerCase();
    if (s.direction === 'real') {
      if (/^(reuters|monday|tuesday|wednesday|thursday|friday|percent|washington|president|spokes)/.test(t))
        return 'wire-service phrasing';
      return 'measured, sourced language';
    }
    if (/(breaking|shocking|exposed|slam|destroy|bombshell|you won|wake up|hoax|scandal|epic|obliterat|insane)/.test(t))
      return 'sensational phrasing';
    if (/^(trump|obama|hillary|clinton|biden|america)/.test(t))
      return 'politically charged term';
    return 'unverified framing';
  }

  function renderEvidence(d) {
    if (!d.signals || !d.signals.length) { $('#evidenceCard').hidden = true; return; }
    $('#evidenceCard').hidden = false;
    $('#evidenceCard').classList.add('in');
    $('#evidenceSub').textContent =
      `Weighted by ${d.summary?.explainer || 'the linear model'} — tf-idf × coefficient`;

    // Number the strongest signals so the copy can carry margin notes, like
    // a copy editor's numbered annotations referencing circled phrases.
    const ranked = [...d.signals]
      .sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution))
      .slice(0, 6);
    const noteFor = new Map(ranked.map((s, i) => [s.contribution.toFixed(5), i + 1]));

    $('#highlightView').innerHTML = (d.highlight || []).map(span => {
      if (!span.d) return esc(span.t);
      const num = noteFor.get(span.w.toFixed(5));
      const badge = num
        ? `<span class="note-num" style="animation-delay:${num * 90}ms">${num}</span>` : '';
      return `<mark class="${span.d}" data-w="${span.w > 0 ? '+' : ''}${span.w.toFixed(4)}">${esc(span.t)}${badge}</mark>`;
    }).join('');

    $('#marginNotes').innerHTML = ranked.map((s, i) => `
      <div class="margin-note ${s.direction}" style="animation-delay:${(i + 1) * 90 + 150}ms">
        <b>${i + 1}</b><span>&ldquo;${esc(s.term)}&rdquo;</span> <i>— ${esc(shorthand(s))}</i>
      </div>`).join('');

    const peak = Math.max(...d.signals.map(s => Math.abs(s.contribution))) || 1;
    $('#termsView').innerHTML = d.signals.map(s => {
      const share = (Math.abs(s.contribution) / peak) * 50;
      return `<div class="term-row">
        <span class="t" title="${esc(s.term)}">${esc(s.term)}</span>
        <span class="b"><i class="${s.direction}" style="width:${share.toFixed(1)}%"></i></span>
        <span class="v">${s.contribution > 0 ? '+' : ''}${s.contribution.toFixed(4)}</span>
      </div>`;
    }).join('');
  }

  $$('#evidenceToggle button').forEach(btn => {
    btn.addEventListener('click', () => {
      $$('#evidenceToggle button').forEach(b => b.classList.toggle('on', b === btn));
      const showText = btn.dataset.view === 'text';
      $('#highlightView').hidden = !showText;
      $('#termsView').hidden = showText;
    });
  });

  /* ------------------------------------------------------------- stepper --- */

  const STEP_CAPTIONS = ['Collect', 'Preprocess', 'Tokenize', 'Normalize',
                         'Features', 'Models', 'Classify', 'Evaluate'];

  function renderStepper(pipeline) {
    if (!pipeline) return;
    $('#stepperNodes').innerHTML = pipeline.map((s, i) => `
      <button class="snode" data-step="${s.step}">
        <span class="bub">${s.step}</span>
        <span class="cap">${STEP_CAPTIONS[i] || s.title}</span>
      </button>`).join('');

    $$('.snode').forEach(node =>
      node.addEventListener('click', () => showStep(+node.dataset.step)));
  }

  function showStep(n) {
    const pipeline = state.analysis?.pipeline;
    if (!pipeline) return;
    const stage = pipeline.find(s => s.step === n);
    if (!stage) return;
    state.activeStep = n;

    $$('.snode').forEach(node => {
      const step = +node.dataset.step;
      node.classList.toggle('on', step === n);
      node.classList.toggle('done', step < n);
    });
    $('#stepperFill').style.width = ((n - 1) / (pipeline.length - 1)) * 100 + '%';

    $('#stageEmpty').hidden = true;
    const body = $('#stageBody');
    body.hidden = false;
    body.innerHTML = `
      <div class="stage-head">
        <div>
          <h3>Step ${stage.step} — ${esc(stage.title)}</h3>
          <p class="muted">${esc(stage.detail)}</p>
        </div>
        <div class="stage-stat">${esc(stage.stat)}</div>
      </div>
      <div id="stageContent"></div>`;
    body.style.opacity = 0;
    requestAnimationFrame(() => {
      body.style.transition = 'opacity .35s ease';
      body.style.opacity = 1;
    });

    $('#stageContent').innerHTML = renderStage(stage);
  }

  function renderStage(s) {
    switch (s.kind) {
      case 'text':
        return `<div class="stage-text">${esc(s.body)}</div>`;

      case 'tokens':
        return `<div class="tok-wrap">${s.tokens.map(t => `<span class="tok">${esc(t)}</span>`).join('')}</div>`;

      case 'pairs':
        if (!s.pairs.length) return '<p class="muted">No tokens changed at this stage.</p>';
        return `<div class="pair-grid">${s.pairs.map(p => `
          <div class="pair">
            <span class="a">${esc(p.from)}</span> → <span class="b">${esc(p.lemma)}</span>
            <span class="s">porter stem: ${esc(p.stem)}</span>
          </div>`).join('')}</div>`;

      case 'features': {
        const blocks = Object.entries(s.blocks).map(([k, v]) => `
          <div class="block"><b>${v.toLocaleString()}</b><span>${esc(k.replace(/_/g, ' '))}</span></div>`).join('');
        const terms = s.terms.length
          ? `<p class="muted" style="margin:4px 0 10px">Highest tf-idf terms in this article</p>
             <div class="tok-wrap">${s.terms.map(t =>
               `<span class="tok">${esc(t.term)} <b style="color:var(--red-deep)">${t.value}</b></span>`).join('')}</div>`
          : '';
        return `<div class="block-grid">${blocks}</div>${terms}`;
      }

      case 'votes':
        return `<div class="consensus">${s.votes.map(v => {
          const cls = v.verdict === 'FAKE' ? 'fake' : 'real';
          const pct = (v.fake_probability * 100).toFixed(1);
          return `<div class="vote">
            <span class="vote-name">${esc(v.label)} — P(fake) = ${pct}%</span>
            <span class="vote-tag ${cls}">${v.verdict}</span>
            <span class="vote-bar"><i class="${cls}" style="width:${cls === 'fake' ? pct : 100 - pct}%"></i></span>
          </div>`;
        }).join('')}</div>`;

      case 'verdict': {
        const cls = s.verdict === 'FAKE' ? 'fake' : 'real';
        return `<div style="text-align:center;padding:26px 0">
          <div class="verdict-word ${cls}" style="font-size:44px">${s.verdict}</div>
          <p class="muted" style="margin-top:10px">
            Ensemble probability of being fake: <b style="color:var(--ink)">${(s.probability * 100).toFixed(2)}%</b>
          </p></div>`;
      }

      case 'metrics':
        if (!s.metrics.length) return '<p class="muted">Run train.py to populate the evaluation metrics.</p>';
        return `<div class="table-scroll"><table class="data">
          <thead><tr><th>Model</th><th style="text-align:right">Accuracy</th>
          <th style="text-align:right">Precision</th><th style="text-align:right">Recall</th>
          <th style="text-align:right">F1</th></tr></thead>
          <tbody>${s.metrics.map(m => `<tr>
            <td>${esc(m.label)}</td>
            <td class="num">${(m.accuracy * 100).toFixed(2)}%</td>
            <td class="num">${(m.precision * 100).toFixed(2)}%</td>
            <td class="num">${(m.recall * 100).toFixed(2)}%</td>
            <td class="num">${(m.f1 * 100).toFixed(2)}%</td></tr>`).join('')}
          </tbody></table></div>`;

      default:
        return '';
    }
  }

  /* -------------------------------------------------------------- samples --- */

  async function loadSamples() {
    try {
      const data = await api('/api/samples');
      (data.samples || []).forEach(s => state.samples[s.label]?.push(s));
      state.live = data.live || [];
      populateTicker(data.samples || [], state.live);
    } catch { /* the buttons simply stay inert; ticker stays hidden */ }
  }

  // The wire ticker mixes two things: headlines pulled live from a real news
  // feed just now, tagged with what the model itself thinks of them (not a
  // canned verdict - genuinely computed on the spot); and a handful of known
  // fake examples from the training set for contrast, since there's no
  // equivalent live source of intentionally fabricated news. Content is
  // duplicated once so the marquee loop has no visible seam.
  function populateTicker(samples, live) {
    const track = $('#tickerTrack');
    if (!track) return;

    const liveItems = (live || []).map(item => {
      const cls = item.verdict === 'FAKE' ? 'fake' : 'real';
      const tag = `LIVE · ${item.verdict || '…'}`;
      return `<span class="ticker-item"><b class="live ${cls}">${tag}</b>${esc(item.title)}</span>`;
    });

    const fakeHistorical = samples.filter(s => s.label === 'FAKE').slice(0, 10).map(s =>
      `<span class="ticker-item"><b class="fake">FLAGGED</b>${esc(s.title)}</span>`
    );

    const merged = [...liveItems, ...fakeHistorical];
    if (!merged.length) return;

    // Interleave rather than blocking live/historical into two runs.
    const shuffled = merged
      .map(html => [Math.random(), html])
      .sort((a, b) => a[0] - b[0])
      .map(pair => pair[1]);

    track.innerHTML = shuffled.join('') + shuffled.join('');
  }

  // Random, not round-robin - and never the same article twice in a row,
  // so repeated clicks actually feel like pulling from a wire service
  // rather than replaying one fixed default.
  function randomPick(kind) {
    const pool = state.samples[kind];
    if (!pool || !pool.length) return null;
    if (pool.length === 1) return pool[0];
    let pick;
    do {
      pick = pool[Math.floor(Math.random() * pool.length)];
    } while (pick === state.lastPick[kind]);
    state.lastPick[kind] = pick;
    return pick;
  }

  $$('#sampleChips [data-sample]').forEach(btn => {
    btn.addEventListener('click', () => {
      const kind = btn.dataset.sample;

      // A genuine-clipping pull has a real chance of surfacing an actual
      // live headline instead of a historical dataset row - there's no
      // equivalent for "fake", since fabricating a live example wouldn't
      // be honest.
      if (kind === 'REAL' && state.live.length && Math.random() < 0.4) {
        const pick = state.live[Math.floor(Math.random() * state.live.length)];
        input.value = pick.text;
        updateCount();
        input.scrollTop = 0;
        toast(`Loaded a live headline from ${pick.source || 'the wire'} just now`);
        return;
      }

      const pick = randomPick(kind);
      if (!pick) { toast('Sample articles are unavailable.', 'err'); return; }
      input.value = pick.text;
      updateCount();
      input.scrollTop = 0;
      const subject = pick.subject ? ` (${pick.subject})` : '';
      toast(`Loaded a ${kind.toLowerCase()} article from the dataset${subject}`);
    });
  });

  /* ---------------------------------------------------------- model lab --- */

  async function loadMetrics() {
    let m;
    try { m = await api('/api/metrics'); } catch { return; }

    Charts.groupedBars($('#metricBars'), m.models);
    Charts.rocCurves($('#rocChart'), m.models);
    Charts.confusion($('#confusionHost'), m.models);
    Charts.cvFolds($('#cvHost'), m.cross_validation);

    const best = m.best_model;
    $('#metricTable').innerHTML = `
      <thead><tr>
        <th>Model</th><th style="text-align:right">Accuracy</th><th style="text-align:right">Precision</th>
        <th style="text-align:right">Recall</th><th style="text-align:right">F1</th>
        <th style="text-align:right">ROC-AUC</th><th style="text-align:right">Train (s)</th>
      </tr></thead>
      <tbody>${m.models.map(r => `
        <tr class="${r.name === best ? 'best' : ''}">
          <td>${esc(r.label)}${r.name === best ? ' <span class="pill real">BEST</span>' : ''}</td>
          <td class="num">${(r.accuracy * 100).toFixed(2)}%</td>
          <td class="num">${(r.precision * 100).toFixed(2)}%</td>
          <td class="num">${(r.recall * 100).toFixed(2)}%</td>
          <td class="num">${(r.f1 * 100).toFixed(2)}%</td>
          <td class="num">${r.roc_auc ? r.roc_auc.toFixed(4) : '—'}</td>
          <td class="num">${r.train_seconds || '—'}</td>
        </tr>`).join('')}
      </tbody>`;

    const cv = m.cross_validation;
    $('#runtimeInfo').innerHTML = [
      ['Articles used', m.articles.toLocaleString()],
      ['Train / test', `${m.train_size.toLocaleString()} / ${m.test_size.toLocaleString()}`],
      ['Feature dimensions', m.features.total_features.toLocaleString()],
      ['LSA variance retained', m.features.lsa_variance != null ? (m.features.lsa_variance * 100).toFixed(1) + '%' : '—'],
      ['Tokenizer', m.preprocessing.tokenizer],
      ['Lemmatizer', m.preprocessing.lemmatizer],
      ['Cross validation', cv ? `${(cv.mean * 100).toFixed(2)}% ± ${(cv.std * 100).toFixed(2)}` : 'skipped'],
      ['Training time', `${(m.elapsed_seconds / 60).toFixed(1)} min`],
      ['Python', `${m.environment.python} on ${m.environment.platform}`],
      ['Generated', m.generated.replace('T', ' ')],
    ].map(([k, v]) => `<div class="kv-row"><span>${esc(k)}</span><b>${esc(v)}</b></div>`).join('');
  }

  /* ---------------------------------------------------------- dataset --- */

  async function loadDataset() {
    let d;
    try { d = await api('/api/dataset'); } catch { return; }

    Charts.donut($('#donutHost'), d.real, d.fake);
    Charts.subjectBars($('#subjectHost'), d.subjects);
    Charts.lengthHistogram($('#lengthHost'), d.length_bins, d.length_real, d.length_fake);
    Charts.termCloud($('#cloudFake'), d.top_terms.fake, 'fake');
    Charts.termCloud($('#cloudReal'), d.top_terms.real, 'real');
  }

  /* ------------------------------------------------------------- gaps --- */

  async function loadGaps() {
    let g;
    try { g = await api('/api/gaps'); } catch {
      $('#gap1Note').textContent = 'Run train.py to generate the gap analysis.';
      return;
    }

    /* Gap 1 - feature ablation */
    const g1 = g.gap1_contextual_understanding;
    if (g1) {
      Charts.ablation($('#gap1Chart'), g1.conditions);
      const gain = (g1.gain * 100).toFixed(2);
      const base = g1.conditions[0], full = g1.conditions[g1.conditions.length - 1];
      $('#gap1Note').innerHTML =
        `Adding character n-grams, LSA vectors and stylometric features moved accuracy from
         <b>${(base.accuracy * 100).toFixed(2)}%</b> to <b>${(full.accuracy * 100).toFixed(2)}%</b>
         — a gain of <b>${gain} points</b> over the plain bag-of-words baseline used in the
         base paper, on a ${g1.sample_size.toLocaleString()}-article sample.`;
    }

    /* Gap 2a - source leakage */
    const leak = g.gap2_source_leakage;
    if (leak) {
      const drop = (leak.accuracy_drop * 100).toFixed(2);
      const cls = leak.accuracy_drop > 0.005 ? 'down' : 'flat';
      $('#probeLeak .probe-body').innerHTML = `
        <p class="muted">The Reuters dateline appears in
           <b style="color:var(--ink)">${leak.marker_share.REAL}%</b> of genuine articles and
           <b style="color:var(--ink)">${leak.marker_share.FAKE}%</b> of fake ones.</p>
        <div class="delta ${cls}"><b>${drop > 0 ? '−' : '+'}${Math.abs(drop)}</b><span>points once removed</span></div>
        <div class="compare">
          ${compareRow('With source artefacts', leak.with_artifacts.accuracy)}
          ${compareRow('Dateline stripped', leak.stripped.accuracy, true)}
        </div>`;
    }

    /* Gap 2b - temporal shift */
    const time = g.gap2_temporal;
    const timeBody = $('#probeTime .probe-body');
    if (time && time.available) {
      const drop = (time.accuracy_drop * 100).toFixed(2);
      const cls = time.accuracy_drop > 0.005 ? 'down' : 'flat';
      timeBody.innerHTML = `
        <p class="muted">Trained on articles up to <b style="color:var(--ink)">${time.cutoff}</b>,
           tested on the ${time.test_size.toLocaleString()} that came after.</p>
        <div class="delta ${cls}"><b>${drop > 0 ? '−' : '+'}${Math.abs(drop)}</b><span>points vs a random split</span></div>
        <div class="compare">
          ${compareRow('Random split (control)', time.random_split.accuracy)}
          ${compareRow('Chronological split', time.chronological.accuracy, true)}
        </div>`;
    } else {
      timeBody.innerHTML = `<p class="muted">${esc(time?.reason || 'Not available for this run.')}</p>`;
    }

    /* Gap 2c - held-out domain */
    const dom = g.gap2_domain_transfer;
    if (dom && dom.domains?.length) {
      $('#domainHost').innerHTML = `
        <h4 style="font-family:var(--display);font-size:14px;margin:6px 0 10px">Held-out domain transfer</h4>
        <div class="table-scroll"><table class="data">
          <thead><tr><th>Subject withheld from training</th><th>Class</th>
          <th style="text-align:right">Articles</th><th style="text-align:right">Recall</th></tr></thead>
          <tbody>${dom.domains.map(r => `<tr>
            <td>${esc(r.subject)}</td>
            <td><span class="pill ${r.class.toLowerCase()}">${r.class}</span></td>
            <td class="num">${r.articles.toLocaleString()}</td>
            <td class="num">${(r.recall * 100).toFixed(2)}%</td></tr>`).join('')}
          </tbody></table></div>`;

      const worst = dom.worst;
      $('#gap2Note').innerHTML =
        `Mean recall on a completely unseen subject is <b>${(dom.mean_recall * 100).toFixed(2)}%</b>,
         but it collapses to <b>${(worst.recall * 100).toFixed(2)}%</b> on
         <b>${esc(worst.subject)}</b>. ${esc(dom.note)}. Together with the source-leakage result,
         this is direct evidence for the generalisation gap identified in the literature review.`;
    }
  }

  function compareRow(label, value, alt = false) {
    return `<div class="compare-row${alt ? ' alt' : ''}">
      <span class="cl">${esc(label)}</span>
      <span class="cv">${(value * 100).toFixed(2)}%</span>
      <span class="cb"><i style="width:${(value * 100).toFixed(1)}%"></i></span>
    </div>`;
  }

  /* -------------------------------------------------------------- batch --- */

  const drop = $('#dropZone');
  const fileInput = $('#fileInput');

  $('#browseBtn').addEventListener('click', e => { e.stopPropagation(); fileInput.click(); });
  drop.addEventListener('click', () => fileInput.click());
  fileInput.addEventListener('change', () => {
    if (fileInput.files[0]) runBatchFile(fileInput.files[0]);
  });

  ['dragenter', 'dragover'].forEach(ev =>
    drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add('over'); }));
  ['dragleave', 'drop'].forEach(ev =>
    drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove('over'); }));
  drop.addEventListener('drop', e => {
    const file = e.dataTransfer.files[0];
    if (file) runBatchFile(file);
  });

  async function runBatchFile(file) {
    const body = new FormData();
    body.append('file', file);
    toast(`Reading ${file.name}…`);
    try {
      renderBatch(await api('/api/batch', { method: 'POST', body }));
    } catch (err) {
      toast(err.message, 'err');
    }
  }

  $('#batchBtn').addEventListener('click', async () => {
    const texts = $('#batchInput').value.split('\n').map(t => t.trim()).filter(Boolean);
    if (!texts.length) { toast('Paste at least one article.', 'err'); return; }
    const btn = $('#batchBtn');
    busy(btn, true);
    try {
      renderBatch(await api('/api/batch', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ texts }),
      }));
    } catch (err) {
      toast(err.message, 'err');
    } finally {
      busy(btn, false);
    }
  });

  function renderBatch(data) {
    state.batch = data.results;
    $('#batchResults').hidden = false;
    $('#batchResults').classList.add('in');
    $('#batchSummary').textContent =
      `${data.total} analyzed — ${data.fake} fake, ${data.real} real` +
      (data.truncated ? ` (limited to the first ${data.limit} rows)` : '');

    $('#batchTable').innerHTML = `
      <thead><tr><th style="width:44px">#</th><th>Preview</th><th>Verdict</th>
      <th style="text-align:right">Confidence</th></tr></thead>
      <tbody>${data.results.map(r => `
        <tr>
          <td class="num">${r.index + 1}</td>
          <td style="max-width:420px">${esc(r.preview)}${r.preview.length >= 140 ? '…' : ''}</td>
          <td><span class="pill ${r.verdict === 'FAKE' ? 'fake' : r.verdict === 'REAL' ? 'real' : 'skip'}">${r.verdict}</span></td>
          <td class="num">${r.confidence != null ? r.confidence.toFixed(1) + '%' : '—'}</td>
        </tr>`).join('')}
      </tbody>`;
    toast(`Batch complete — ${data.fake} fake, ${data.real} real`, 'ok');
  }

  $('#exportBtn').addEventListener('click', async () => {
    if (!state.batch.length) return;
    const res = await fetch('/api/batch/export', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ results: state.batch }),
    });
    const url = URL.createObjectURL(await res.blob());
    const a = document.createElement('a');
    a.href = url;
    a.download = 'batch_results.csv';
    a.click();
    URL.revokeObjectURL(url);
  });

  /* ------------------------------------------------------- typewriter --- */

  // Types the hero headline out like a wire report coming off a teletype.
  // The final text is already server-rendered (so it works with JS off and
  // reads correctly to screen readers); we measure its real height first so
  // retyping it never shifts the layout underneath it.
  function typewriterHeadline() {
    const el = $('#heroHeadline');
    if (!el) return;
    if (matchMedia('(prefers-reduced-motion: reduce)').matches) return;

    const parts = [
      { text: "A machine that reads the news the way an editor does —", br: true },
      { text: "word by word, circling " },
      { text: "what doesn't add up", em: true },
      { text: "." },
    ];

    el.style.minHeight = el.getBoundingClientRect().height + 'px';
    el.innerHTML = '';
    const cursor = document.createElement('span');
    cursor.className = 'type-cursor';
    el.appendChild(cursor);

    let partIdx = 0, charIdx = 0, node = null;

    function typeNext() {
      if (partIdx >= parts.length) return;
      const part = parts[partIdx];
      if (charIdx === 0) {
        node = part.em ? document.createElement('em') : document.createTextNode('');
        el.insertBefore(node, cursor);
      }
      node.textContent += part.text[charIdx];
      charIdx++;
      if (charIdx >= part.text.length) {
        if (part.br) el.insertBefore(document.createElement('br'), cursor);
        partIdx++; charIdx = 0;
        setTimeout(typeNext, 130);
        return;
      }
      setTimeout(typeNext, 16 + Math.random() * 26);
    }
    setTimeout(typeNext, 260);
  }

  /* ------------------------------------------------------- loupe cursor --- */

  // A magnifying glass that follows the pointer over dense, small-set text
  // (marked-up evidence, pipeline output, term clouds) and shows a genuinely
  // enlarged live view of what's underneath — not just a bigger cursor icon.
  function initLoupe() {
    if (!matchMedia('(hover: hover) and (pointer: fine)').matches) return;
    if (matchMedia('(prefers-reduced-motion: reduce)').matches) return;

    const ZONE_SELECTOR = '.highlight, .stage-text, .tok-wrap, .cloud';
    const ZOOM = 1.9, RADIUS = 66;

    const lens = document.createElement('div');
    lens.className = 'cursor-loupe';
    lens.innerHTML =
      '<div class="cursor-loupe-glass"><div class="cursor-loupe-inner"></div>' +
      '<div class="cursor-loupe-glint"></div></div><div class="cursor-loupe-handle"></div>';
    document.body.appendChild(lens);
    const inner = lens.querySelector('.cursor-loupe-inner');

    let active = null;

    function sync(target) {
      inner.innerHTML = target.innerHTML;
      const cs = getComputedStyle(target);
      inner.style.fontFamily = cs.fontFamily;
      inner.style.fontSize = cs.fontSize;
      inner.style.lineHeight = cs.lineHeight;
      inner.style.color = cs.color;
      inner.style.padding = cs.padding;
      inner.style.whiteSpace = cs.whiteSpace === 'nowrap' ? 'nowrap' : 'normal';
      inner.style.width = target.scrollWidth + 'px';
    }

    document.addEventListener('mouseover', e => {
      const t = e.target.closest(ZONE_SELECTOR);
      if (t && t !== active) { active = t; sync(t); lens.classList.add('show'); }
    });
    document.addEventListener('mouseout', e => {
      const t = e.target.closest(ZONE_SELECTOR);
      if (t && !t.contains(e.relatedTarget)) { active = null; lens.classList.remove('show'); }
    });
    document.addEventListener('mousemove', e => {
      if (!active) return;
      const rect = active.getBoundingClientRect();
      const x = (e.clientX - rect.left) + (active.scrollLeft || 0);
      const y = (e.clientY - rect.top) + (active.scrollTop || 0);
      lens.style.left = e.clientX + 'px';
      lens.style.top = e.clientY + 'px';
      inner.style.transform = `scale(${ZOOM})`;
      inner.style.marginLeft = (-x + RADIUS / ZOOM) + 'px';
      inner.style.marginTop = (-y + RADIUS / ZOOM) + 'px';
    }, { passive: true });
  }

  /* ------------------------------------------------------------- tilt card --- */

  // A restrained paper-lift: presentation cards tilt a few degrees toward
  // the cursor, like picking a sheet up off a desk. Interactive cards
  // (the editor textarea, the CSV drop zone) are excluded so typing and
  // dragging never fight the effect.
  function initTilt() {
    if (!matchMedia('(hover: hover) and (pointer: fine)').matches) return;
    if (matchMedia('(prefers-reduced-motion: reduce)').matches) return;

    const MAX_DEG = 4.5;
    document.addEventListener('mousemove', e => {
      const card = e.target.closest?.('.card:not(.editor):not(.drop)');
      if (!card) return;
      const rect = card.getBoundingClientRect();
      const px = (e.clientX - rect.left) / rect.width - 0.5;
      const py = (e.clientY - rect.top) / rect.height - 0.5;
      card.style.transform =
        `perspective(900px) rotateX(${(-py * MAX_DEG).toFixed(2)}deg) rotateY(${(px * MAX_DEG).toFixed(2)}deg)`;
    }, { passive: true });
    document.addEventListener('mouseout', e => {
      const card = e.target.closest?.('.card:not(.editor):not(.drop)');
      if (card && !card.contains(e.relatedTarget)) card.style.transform = '';
    });
  }

  /* ---------------------------------------------------------------- boot --- */

  typewriterHeadline();
  initLoupe();
  initTilt();

  if (window.APP_READY) {
    loadMetrics();
    loadDataset();
    loadGaps();
    loadSamples();
  }
})();
