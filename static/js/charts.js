/* =============================================================================
   charts.js - small SVG charting helpers, ledger style
   Written by hand rather than pulling in a library, so the dashboard has no
   external dependencies and works with no internet connection. Flat ink
   fills and dotted rules, matching the print-ledger visual language rather
   than glossy gradient SaaS charts.
   ============================================================================= */

const Charts = (() => {

  const NS = 'http://www.w3.org/2000/svg';
  const INK = '#201C14';
  const INK_SOFT = '#5B5442';
  const RED = '#9C2B1F';
  const VERIFIED = '#2C5B41';
  const GOLD = '#9C7A2E';
  const LINE = '#D6CAAA';
  const PALETTE = [INK, RED, GOLD, VERIFIED];

  function el(tag, attrs = {}, text) {
    const node = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function svg(host, w, h) {
    host.innerHTML = '';
    const s = el('svg', { viewBox: `0 0 ${w} ${h}`, preserveAspectRatio: 'xMidYMid meet' });
    host.appendChild(s);
    return s;
  }

  function legend(host, items) {
    const box = document.createElement('div');
    box.className = 'legend';
    box.innerHTML = items
      .map(i => `<span><b style="background:${i.color}"></b>${i.label}</span>`)
      .join('');
    host.appendChild(box);
  }

  function grow(node, attr, to, delay = 0) {
    node.setAttribute(attr, attr === 'height' || attr === 'width' ? 0 : node.getAttribute(attr));
    requestAnimationFrame(() => setTimeout(() => {
      node.style.transition = 'all .7s cubic-bezier(.22,1,.36,1)';
      node.setAttribute(attr, to);
    }, delay));
  }

  /* ------------------------------------------------- grouped metric bars --- */
  function groupedBars(host, models) {
    const keys = [
      ['accuracy', 'Accuracy'], ['precision', 'Precision'],
      ['recall', 'Recall'], ['f1', 'F1'],
    ];
    const W = 640, H = 300, padL = 44, padR = 12, padT = 14, padB = 62;
    const plotW = W - padL - padR, plotH = H - padT - padB;
    const s = svg(host, W, H);

    const values = models.flatMap(m => keys.map(([k]) => m[k]));
    const lo = Math.max(0, Math.min(...values) - 0.02);
    const scale = v => plotH - ((v - lo) / (1 - lo)) * plotH;

    for (let i = 0; i <= 4; i++) {
      const v = lo + (1 - lo) * i / 4;
      const y = padT + scale(v);
      s.appendChild(el('line', { x1: padL, y1: y, x2: W - padR, y2: y, class: 'gl', 'stroke-dasharray': '1 4' }));
      s.appendChild(el('text', { x: padL - 8, y: y + 3.5, 'text-anchor': 'end', class: 'tick' },
        (v * 100).toFixed(0) + '%'));
    }

    const groupW = plotW / keys.length;
    const barW = Math.min(20, (groupW - 18) / models.length);

    keys.forEach(([key, label], gi) => {
      const gx = padL + gi * groupW;
      models.forEach((m, mi) => {
        const x = gx + (groupW - barW * models.length) / 2 + mi * barW;
        const y = padT + scale(m[key]);
        const h = Math.max(plotH - scale(m[key]), 1.5);
        const rect = el('rect', {
          x, y: padT + plotH, width: barW - 2.5, height: 0,
          fill: PALETTE[mi % PALETTE.length], class: 'bar',
        });
        rect.appendChild(el('title', {}, `${m.label} — ${label}: ${(m[key] * 100).toFixed(2)}%`));
        s.appendChild(rect);
        grow(rect, 'height', h, gi * 60 + mi * 40);
        setTimeout(() => rect.setAttribute('y', y), gi * 60 + mi * 40 + 20);
      });
      s.appendChild(el('text',
        { x: gx + groupW / 2, y: H - padB + 20, 'text-anchor': 'middle', class: 'tick b' }, label));
    });

    s.appendChild(el('line', { x1: padL, y1: padT + plotH, x2: W - padR, y2: padT + plotH, class: 'ax' }));
    legend(host, models.map((m, i) => ({ label: m.label, color: PALETTE[i % PALETTE.length] })));
  }

  /* --------------------------------------------------------- ROC curves --- */
  function rocCurves(host, models) {
    const W = 400, H = 360;
    const padL = 42, padR = 14, padT = 18, padB = 48;
    const plot = Math.min(W - padL - padR, H - padT - padB);
    const s = svg(host, W, H);
    const x0 = padL, y0 = padT + plot;

    for (let i = 0; i <= 4; i++) {
      const t = i / 4;
      s.appendChild(el('line', { x1: x0, y1: y0 - t * plot, x2: x0 + plot, y2: y0 - t * plot, class: 'gl', 'stroke-dasharray': '1 4' }));
      s.appendChild(el('line', { x1: x0 + t * plot, y1: y0, x2: x0 + t * plot, y2: y0 - plot, class: 'gl', 'stroke-dasharray': '1 4' }));
      s.appendChild(el('text', { x: x0 - 8, y: y0 - t * plot + 3.5, 'text-anchor': 'end', class: 'tick' }, t.toFixed(1)));
      s.appendChild(el('text', { x: x0 + t * plot, y: y0 + 16, 'text-anchor': 'middle', class: 'tick' }, t.toFixed(1)));
    }

    s.appendChild(el('line', {
      x1: x0, y1: y0, x2: x0 + plot, y2: y0 - plot,
      stroke: LINE, 'stroke-width': 1, 'stroke-dasharray': '4 4',
    }));

    const legendItems = [];
    models.filter(m => m.roc_curve).forEach((m, i) => {
      const d = m.roc_curve
        .map(([fpr, tpr], k) => `${k ? 'L' : 'M'}${x0 + fpr * plot} ${y0 - tpr * plot}`)
        .join(' ');
      const path = el('path', {
        d, fill: 'none', stroke: PALETTE[i % PALETTE.length],
        'stroke-width': 2.2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round',
      });
      const len = 900;
      path.setAttribute('stroke-dasharray', len);
      path.setAttribute('stroke-dashoffset', len);
      path.style.transition = 'stroke-dashoffset 1.3s ease';
      s.appendChild(path);
      setTimeout(() => path.setAttribute('stroke-dashoffset', 0), 120 + i * 160);
      legendItems.push({ label: `${m.label} (AUC ${m.roc_auc.toFixed(4)})`, color: PALETTE[i % PALETTE.length] });
    });

    s.appendChild(el('text', { x: x0 + plot / 2, y: H - 6, 'text-anchor': 'middle', class: 'tick b' },
      'False positive rate'));
    s.appendChild(el('text', {
      x: 12, y: y0 - plot / 2, 'text-anchor': 'middle', class: 'tick b',
      transform: `rotate(-90 12 ${y0 - plot / 2})`,
    }, 'True positive rate'));

    legend(host, legendItems);
  }

  /* -------------------------------------------------- confusion matrices --- */
  function confusion(host, models) {
    host.innerHTML = '';
    models.forEach(m => {
      const cm = m.confusion_matrix;
      if (!cm) return;
      const total = cm.flat().reduce((a, b) => a + b, 0) || 1;

      const box = document.createElement('div');
      box.className = 'cm';
      box.innerHTML = `<h5>${m.label}</h5>`;

      const grid = document.createElement('div');
      grid.className = 'cm-grid';
      grid.appendChild(Object.assign(document.createElement('div'), { className: 'cm-lab' }));
      ['Pred real', 'Pred fake'].forEach(t =>
        grid.appendChild(Object.assign(document.createElement('div'), { className: 'cm-lab', textContent: t })));

      [['real', 0], ['fake', 1]].forEach(([name, r]) => {
        grid.appendChild(Object.assign(document.createElement('div'),
          { className: 'cm-lab', textContent: 'Act ' + name }));
        [0, 1].forEach(c => {
          const v = cm[r][c];
          const share = v / total;
          const correct = r === c;
          const cell = document.createElement('div');
          cell.className = 'cm-cell';
          const base = correct ? '44,91,65' : '156,43,31';
          cell.style.background = `rgba(${base},${(0.08 + share * 0.55).toFixed(3)})`;
          cell.style.borderColor = `rgba(${base},.45)`;
          cell.textContent = v.toLocaleString();
          cell.title = `${(share * 100).toFixed(2)}% of the test set`;
          grid.appendChild(cell);
        });
      });

      box.appendChild(grid);
      host.appendChild(box);
    });
  }

  /* ------------------------------------------------------- CV fold chart --- */
  function cvFolds(host, cv) {
    if (!cv) { host.innerHTML = '<p class="muted">Cross validation was skipped for this run.</p>'; return; }
    const W = 420, H = 240, padL = 46, padB = 40, padT = 16, padR = 14;
    const plotW = W - padL - padR, plotH = H - padT - padB;
    const s = svg(host, W, H);

    const lo = Math.max(0, Math.min(...cv.folds) - 0.01);
    const y = v => padT + plotH - ((v - lo) / (1 - lo)) * plotH;

    for (let i = 0; i <= 4; i++) {
      const v = lo + (1 - lo) * i / 4;
      s.appendChild(el('line', { x1: padL, y1: y(v), x2: W - padR, y2: y(v), class: 'gl', 'stroke-dasharray': '1 4' }));
      s.appendChild(el('text', { x: padL - 8, y: y(v) + 3.5, 'text-anchor': 'end', class: 'tick' },
        (v * 100).toFixed(1)));
    }

    const bw = plotW / cv.folds.length;
    cv.folds.forEach((v, i) => {
      const x = padL + i * bw + bw * 0.24;
      const rect = el('rect', {
        x, y: padT + plotH, width: bw * 0.52, height: 0,
        fill: INK, class: 'bar',
      });
      rect.appendChild(el('title', {}, `Fold ${i + 1}: ${(v * 100).toFixed(2)}%`));
      s.appendChild(rect);
      grow(rect, 'height', padT + plotH - y(v), i * 80);
      setTimeout(() => rect.setAttribute('y', y(v)), i * 80 + 20);
      s.appendChild(el('text',
        { x: x + bw * 0.26, y: H - padB + 18, 'text-anchor': 'middle', class: 'tick b' }, `F${i + 1}`));
    });

    s.appendChild(el('line', {
      x1: padL, y1: y(cv.mean), x2: W - padR, y2: y(cv.mean),
      stroke: RED, 'stroke-width': 1.4, 'stroke-dasharray': '5 4',
    }));
    s.appendChild(el('text', { x: W - padR, y: y(cv.mean) - 7, 'text-anchor': 'end', class: 'tick', fill: RED },
      `mean ${(cv.mean * 100).toFixed(2)}%`));
    s.appendChild(el('line', { x1: padL, y1: padT + plotH, x2: W - padR, y2: padT + plotH, class: 'ax' }));
  }

  /* -------------------------------------------------------------- donut --- */
  function donut(host, real, fake) {
    const W = 240, H = 200, cx = 120, cy = 96, r = 66, sw = 22;
    const s = svg(host, W, H);
    const total = real + fake || 1;
    let angle = -Math.PI / 2;

    [[real, VERIFIED, 'Real'], [fake, RED, 'Fake']].forEach(([v, colour, name], i) => {
      const sweep = (v / total) * Math.PI * 2;
      const x1 = cx + r * Math.cos(angle), y1 = cy + r * Math.sin(angle);
      const x2 = cx + r * Math.cos(angle + sweep), y2 = cy + r * Math.sin(angle + sweep);
      const large = sweep > Math.PI ? 1 : 0;
      const arc = el('path', {
        d: `M${x1} ${y1} A${r} ${r} 0 ${large} 1 ${x2} ${y2}`,
        fill: 'none', stroke: colour, 'stroke-width': sw, 'stroke-linecap': 'butt', opacity: 0,
      });
      arc.appendChild(el('title', {}, `${name}: ${v.toLocaleString()} (${(v / total * 100).toFixed(1)}%)`));
      s.appendChild(arc);
      arc.style.transition = 'opacity .6s ease';
      setTimeout(() => arc.setAttribute('opacity', 1), 120 + i * 220);
      angle += sweep;
    });

    s.appendChild(el('circle', { cx, cy, r: r - sw / 2 - 3, fill: 'none', stroke: LINE, 'stroke-width': 1 }));
    s.appendChild(el('text', {
      x: cx, y: cy - 2, 'text-anchor': 'middle', fill: INK,
      'font-family': "'Fraunces',serif", 'font-size': 21, 'font-weight': 700,
    }, total.toLocaleString()));
    s.appendChild(el('text', {
      x: cx, y: cy + 16, 'text-anchor': 'middle', fill: INK_SOFT, 'font-size': 10,
      'font-family': "'Space Mono',monospace",
    }, 'articles'));

    legend(host, [
      { label: `Real — ${real.toLocaleString()}`, color: VERIFIED },
      { label: `Fake — ${fake.toLocaleString()}`, color: RED },
    ]);
  }

  /* ------------------------------------------------- horizontal subjects --- */
  function subjectBars(host, subjects) {
    const rows = subjects.slice(0, 7);
    const W = 300, rowH = 26, H = rows.length * rowH + 16;
    const s = svg(host, W, H);
    const labelW = 108, valueW = 46, barW = W - labelW - valueW;
    const max = Math.max(...rows.map(r => r.real + r.fake)) || 1;

    rows.forEach((r, i) => {
      const y = i * rowH + 8;
      const name = r.subject.length > 15 ? r.subject.slice(0, 14) + '…' : r.subject;
      s.appendChild(el('text', { x: 0, y: y + 12, class: 'tick b' }, name));

      const total = r.real + r.fake;
      let x = labelW;
      [[r.real, VERIFIED], [r.fake, RED]].forEach(([v, colour]) => {
        if (!v) return;
        const w = (v / max) * barW;
        const rect = el('rect', { x, y: y + 3, width: 0, height: 13, fill: colour, opacity: .88 });
        rect.appendChild(el('title', {}, `${r.subject}: ${v.toLocaleString()}`));
        s.appendChild(rect);
        grow(rect, 'width', w, i * 55);
        x += w;
      });
      s.appendChild(el('text', { x: W, y: y + 13, 'text-anchor': 'end', class: 'tick' },
        total.toLocaleString()));
    });
  }

  /* ----------------------------------------------------- length overlay --- */
  function lengthHistogram(host, bins, realCounts, fakeCounts) {
    const W = 320, H = 200, padL = 8, padB = 26, padT = 10;
    const plotW = W - padL - 8, plotH = H - padT - padB;
    const s = svg(host, W, H);
    const max = Math.max(...realCounts, ...fakeCounts) || 1;
    const bw = plotW / bins.length;

    [[realCounts, VERIFIED], [fakeCounts, RED]].forEach(([counts, colour], series) => {
      const pts = counts.map((c, i) =>
        `${padL + i * bw + bw / 2},${padT + plotH - (c / max) * plotH}`);
      const line = el('path', {
        d: `M${pts.join(' L')}`, fill: 'none', stroke: colour,
        'stroke-width': 1.8, 'stroke-linejoin': 'round', opacity: 0,
      });
      s.appendChild(line);
      line.style.transition = 'opacity .7s ease';
      setTimeout(() => line.setAttribute('opacity', .95), 120 + series * 180);
    });

    [0, 500, 1000, 1500, 2000].forEach(v => {
      const x = padL + (v / 2000) * plotW;
      s.appendChild(el('text', { x, y: H - 8, 'text-anchor': 'middle', class: 'tick' },
        v === 2000 ? '2000+' : v));
    });
    s.appendChild(el('line', { x1: padL, y1: padT + plotH, x2: padL + plotW, y2: padT + plotH, class: 'ax' }));

    legend(host, [{ label: 'Real', color: VERIFIED }, { label: 'Fake', color: RED }]);
  }

  /* ---------------------------------------------------------- term cloud --- */
  function termCloud(host, terms, kind) {
    host.innerHTML = '';
    if (!terms || !terms.length) { host.innerHTML = '<p class="muted">No terms available.</p>'; return; }
    const weights = terms.map(t => Math.abs(t.weight));
    const max = Math.max(...weights), min = Math.min(...weights);
    const colour = kind === 'fake' ? RED : VERIFIED;

    terms.slice(0, 28).forEach((t, i) => {
      const norm = max === min ? 0.6 : (Math.abs(t.weight) - min) / (max - min);
      const span = document.createElement('span');
      span.className = 'cw';
      span.textContent = t.term;
      span.style.fontSize = (11.5 + norm * 8).toFixed(1) + 'px';
      span.style.color = colour;
      span.style.opacity = (0.55 + norm * 0.45).toFixed(2);
      span.style.borderColor = colour;
      span.style.background = 'transparent';
      span.style.opacity = 0;
      span.title = `weight ${t.weight}`;
      host.appendChild(span);
      setTimeout(() => { span.style.transition = 'opacity .4s'; span.style.opacity = (0.55 + norm * 0.45).toFixed(2); }, i * 26);
    });
  }

  /* ------------------------------------------------------ ablation chart --- */
  function ablation(host, conditions) {
    const W = 620, H = 250, padL = 210, padT = 12, padB = 34, padR = 56;
    const plotW = W - padL - padR;
    const s = svg(host, W, H);
    const rowH = (H - padT - padB) / conditions.length;

    const accs = conditions.map(c => c.accuracy);
    const lo = Math.max(0, Math.min(...accs) - 0.004);
    const scale = v => ((v - lo) / (1 - lo)) * plotW;

    conditions.forEach((c, i) => {
      const y = padT + i * rowH;
      const label = c.condition.length > 32 ? c.condition.slice(0, 31) + '…' : c.condition;
      s.appendChild(el('text', { x: 0, y: y + rowH / 2 + 4, class: 'tick b' }, label));

      const w = Math.max(scale(c.accuracy), 2);
      const rect = el('rect', {
        x: padL, y: y + rowH * 0.22, width: 0, height: rowH * 0.52,
        fill: i === conditions.length - 1 ? RED : LINE,
      });
      rect.appendChild(el('title', {}, `${c.condition}: ${(c.accuracy * 100).toFixed(2)}% · ${c.features.toLocaleString()} features`));
      s.appendChild(rect);
      grow(rect, 'width', w, i * 110);

      s.appendChild(el('text', {
        x: padL + w + 8, y: y + rowH / 2 + 4, class: 'tick',
        fill: i === conditions.length - 1 ? RED : INK_SOFT,
      }, (c.accuracy * 100).toFixed(2) + '%'));
    });

    s.appendChild(el('line', { x1: padL, y1: padT + (H - padT - padB), x2: W - padR, y2: padT + (H - padT - padB), class: 'ax' }));
  }

  return { groupedBars, rocCurves, confusion, cvFolds, donut, subjectBars, lengthHistogram, termCloud, ablation };
})();
