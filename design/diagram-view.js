/* Zoom, drag, full screen and connection highlighting for the Mermaid diagrams.
   diagrams.js calls window.diagramView(block) once Mermaid has drawn each one. */
(function () {
  var PAD = 20, MAX = 4, STEP = 1.3;
  var touch = window.matchMedia && matchMedia('(pointer: coarse)').matches;
  var TIP = touch
    ? 'Pinch to zoom, drag to move, tap a box to see its connections.'
    : 'Drag to move, Ctrl + scroll to zoom, click a box to see its connections.';
  var ICONS = {
    out: 'M3 8h10', in: 'M8 3v10M3 8h10', reset: 'M3.2 8a4.8 4.8 0 1 0 1.5-3.5M4.4 1.9v2.9h2.9',
    full: 'M6 2.5H2.5V6M10 2.5h3.5V6M6 13.5H2.5V10M10 13.5h3.5V10', close: 'M3.5 3.5l9 9M12.5 3.5l-9 9'
  };
  var clamp = function (n, lo, hi) { return Math.min(hi, Math.max(lo, n)); };
  var all = function (root, q) { return Array.prototype.slice.call(root.querySelectorAll(q)); };
  var words = function (el) {
    var copy = el.cloneNode(true);
    all(copy, 'br').forEach(function (br) { br.replaceWith(' '); });
    return copy.textContent.replace(/\s+/g, ' ').trim();
  };

  function button(name, icon) {
    var b = document.createElement('button');
    b.type = 'button';
    b.className = 'dia-btn';
    setButton(b, name, icon);
    return b;
  }
  function setButton(b, name, icon) {
    b.setAttribute('aria-label', name);
    b.title = name;
    b.innerHTML = '<svg viewBox="0 0 16 16" width="18" height="18" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="' + ICONS[icon] + '"/></svg>';
  }

  /* Returns the boxes in a diagram and the lines between them. */
  function readGraph(svg) {
    var boxes = {}, links = [];
    if (svg.getAttribute('aria-roledescription') === 'sequence') {
      all(svg, '[data-et="participant"]').forEach(function (g) {
        var id = g.getAttribute('data-id');
        boxes[id] = { name: words(g), hit: g, els: [g] };
      });
      all(svg, '.actor-bottom').forEach(function (el) {
        var box = boxes[el.getAttribute('name')];
        if (box) box.els.push(el.tagName.toLowerCase() === 'rect' ? el.parentNode : el);
      });
      all(svg, '[data-et="life-line"]').forEach(function (el) {
        var box = boxes[el.getAttribute('data-id')];
        if (box) box.els.push(el);
      });
      all(svg, '[data-et="message"]').forEach(function (line) {
        var els = [line], el = line.previousElementSibling;
        while (el && el.classList.contains('messageText')) { els.push(el); el = el.previousElementSibling; }
        el = line.nextElementSibling;
        if (el && el.tagName.toLowerCase() === 'line' && !el.hasAttribute('data-et') && !el.getAttribute('class')) { els.push(el); el = el.nextElementSibling; }
        if (el && el.classList.contains('sequenceNumber')) els.push(el);
        links.push({ a: line.getAttribute('data-from'), b: line.getAttribute('data-to'), els: els });
      });
      return { boxes: boxes, links: links };
    }
    all(svg, 'g.node').forEach(function (g) {
      var id = g.id.replace(svg.id + '-', ''), title = g.querySelector('.label-group, .name');
      var key = id.replace(/^(flowchart|classId)-(.+)-\d+$/, '$2');
      boxes[key] = { name: words(title || g), hit: g, els: [g] };
    });
    var groups = {};
    all(svg, 'g.cluster').forEach(function (g) {
      var label = g.querySelector('.cluster-label');
      groups[g.id.replace(svg.id + '-', '')] = { name: label ? words(label) : '', hit: g, els: [g], group: true };
    });
    var labels = {};
    all(svg, 'g.edgeLabel [data-id]').forEach(function (l) { labels[l.getAttribute('data-id')] = l.closest('g.edgeLabel'); });
    var known = function (k) { return boxes[k] || groups[k]; };
    all(svg, 'path[data-edge]').forEach(function (path) {
      var id = path.getAttribute('data-id'), rest = id.replace(/^(L|id)_/, '').replace(/_\d+$/, '');
      for (var i = rest.indexOf('_'); i > 0; i = rest.indexOf('_', i + 1)) {
        var a = rest.slice(0, i), b = rest.slice(i + 1);
        if (known(a) && known(b)) {
          [a, b].forEach(function (k) { if (!boxes[k]) boxes[k] = groups[k]; });
          links.push({ a: a, b: b, els: labels[id] ? [path, labels[id]] : [path] });
          break;
        }
      }
    });
    return { boxes: boxes, links: links };
  }

  window.diagramView = function (block) {
    var svg = block.querySelector('svg'), view = block.parentNode;
    var W = svg.viewBox.baseVal.width, H = svg.viewBox.baseVal.height;
    var title = (block.getAttribute('data-label') || 'Diagram').replace(/ diagram$/, '');

    var box = document.createElement('div'), bar = document.createElement('div'), note = document.createElement('p'), tools = document.createElement('div');
    box.className = 'dia-box';
    bar.className = 'dia-bar';
    note.className = 'dia-note';
    note.setAttribute('role', 'status');
    note.textContent = TIP;
    tools.className = 'dia-tools';
    tools.setAttribute('role', 'group');
    tools.setAttribute('aria-label', 'Controls for ' + title);
    var out = button('Zoom out', 'out'), zin = button('Zoom in', 'in'), reset = button('Reset view', 'reset'), full = button('Full screen', 'full');
    tools.append(out, zin, reset, full);
    bar.append(note, tools);
    view.parentNode.insertBefore(box, view);
    box.append(bar, view);
    view.classList.add('is-live');
    svg.removeAttribute('height');
    svg.style.minWidth = '0';
    svg.style.maxWidth = 'none';

    /* ---- zoom and position ---- */
    var s = 1, x = 0, y = 0, home = 1, least = 1, moved = false, width = 0, dialog = null, first;

    function draw() {
      var vw = view.clientWidth, vh = view.clientHeight, cw = W * s, ch = H * s;
      x = cw + 2 * PAD <= vw ? (vw - cw) / 2 : clamp(x, vw - cw - PAD, PAD);
      y = ch + 2 * PAD <= vh ? (vh - ch) / 2 : clamp(y, vh - ch - PAD, PAD);
      svg.style.width = cw + 'px';
      svg.style.height = ch + 'px';
      svg.style.transform = 'translate(' + x + 'px,' + y + 'px)';
      out.setAttribute('aria-disabled', s <= least * 1.001);
      zin.setAttribute('aria-disabled', s >= MAX * 0.999);
      view.classList.toggle('is-zoomed', !!dialog || ch + 2 * PAD > vh + 1);
    }
    function fit() {
      width = view.clientWidth;
      var room = Math.max(120, width - 2 * PAD);
      if (dialog) {
        home = least = Math.min(1.5, room / W, Math.max(120, view.clientHeight - 2 * PAD) / H);
      } else {
        /* Same starting size as before: fills the column, but never so small that the text is unreadable. */
        home = clamp(room, Math.min(W, Math.max(340, W * 0.62)), W) / W;
        least = Math.min(home, room / W);
        view.style.height = Math.ceil(H * home + 2 * PAD) + 'px';
      }
      s = home; x = PAD; y = PAD; moved = false;
      draw();
      start();
    }
    /* A diagram wider than the page opens on its first box, not on an empty corner. */
    function start() {
      if (dialog || W * s + 2 * PAD <= view.clientWidth) return;
      if (first === undefined) {
        var r = svg.getBoundingClientRect(), into = graph.links.map(function (l) { return l.b; }), top = Infinity, left = Infinity;
        if (!r.width) return;
        first = null;
        if (svg.getAttribute('aria-roledescription') === 'sequence') return;
        keys.forEach(function (k) {
          if (graph.boxes[k].group || into.indexOf(k) >= 0) return;
          var b = graph.boxes[k].hit.getBoundingClientRect();
          if (b.top < top - 2 || (b.top < top + 2 && b.left < left)) { top = b.top; left = b.left; first = (b.left + b.width / 2 - r.left) / r.width * W; }
        });
      }
      if (first === null) return;
      x = view.clientWidth / 2 - first * s;
      draw();
    }
    function zoomAt(next, px, py) {
      next = clamp(next, least, MAX);
      x = px - (px - x) * next / s;
      y = py - (py - y) * next / s;
      s = next; moved = true;
      draw();
    }
    function zoomBy(f) { zoomAt(s * f, view.clientWidth / 2, middle()); }
    /* Zoom around the part of the diagram that is on screen, not the middle of a very tall one. */
    function middle() {
      var r = view.getBoundingClientRect();
      return (clamp(0, r.top, r.bottom) + clamp(innerHeight, r.top, r.bottom)) / 2 - r.top;
    }
    /* Moves the diagram and returns the vertical distance it could not use. */
    function pan(dx, dy) {
      var before = y;
      x += dx; y += dy; moved = true;
      draw();
      return dy - (y - before);
    }

    out.onclick = function () { zoomBy(1 / STEP); };
    zin.onclick = function () { zoomBy(STEP); };
    reset.onclick = function () { select(null); fit(); };

    view.addEventListener('wheel', function (e) {
      var r = view.getBoundingClientRect(), unit = e.deltaMode === 1 ? 16 : 1;
      if (e.ctrlKey || e.metaKey || (dialog && Math.abs(e.deltaY) >= Math.abs(e.deltaX))) {
        e.preventDefault();
        zoomAt(s * Math.exp(-clamp(e.deltaY * unit, -60, 60) * (e.ctrlKey ? 0.008 : 0.004)), e.clientX - r.left, e.clientY - r.top);
      } else if (Math.abs(e.deltaX) > Math.abs(e.deltaY) || e.shiftKey) {
        e.preventDefault();
        pan(-(e.deltaX || e.deltaY) * unit, 0);
      }
    }, { passive: false });

    /* Mouse and pen */
    var from = null, dragged = false;
    view.addEventListener('pointerdown', function (e) {
      dragged = false;
      if (e.pointerType === 'touch' || e.button !== 0) return;
      from = { id: e.pointerId, x: e.clientX, y: e.clientY };
    });
    view.addEventListener('pointermove', function (e) {
      if (!from || e.pointerId !== from.id) return;
      if (!dragged) {
        if (Math.hypot(e.clientX - from.x, e.clientY - from.y) < 5) return;
        dragged = true;
        view.setPointerCapture(e.pointerId);
        view.classList.add('is-dragging');
      }
      pan(e.clientX - from.x, e.clientY - from.y);
      from.x = e.clientX; from.y = e.clientY;
    });
    var drop = function () { from = null; view.classList.remove('is-dragging'); };
    view.addEventListener('pointerup', drop);
    view.addEventListener('pointercancel', drop);
    view.addEventListener('dragstart', function (e) { e.preventDefault(); });

    /* Touch: one finger moves, two fingers zoom. Leftover vertical movement scrolls the page, so nobody gets stuck. */
    var last = null;
    function fingers(e) {
      var t = e.touches, r = view.getBoundingClientRect(), two = t.length > 1;
      var cx = two ? (t[0].clientX + t[1].clientX) / 2 : t[0].clientX, cy = two ? (t[0].clientY + t[1].clientY) / 2 : t[0].clientY;
      return { n: Math.min(2, t.length), x: cx, y: cy, left: r.left, top: r.top, gap: two ? Math.hypot(t[0].clientX - t[1].clientX, t[0].clientY - t[1].clientY) : 0 };
    }
    view.addEventListener('touchstart', function (e) {
      if (e.touches.length === 1) dragged = false;
      if (e.touches.length > 1 && e.cancelable) { e.preventDefault(); dragged = true; }
      last = fingers(e);
      last.sx = last.x; last.sy = last.y;
    }, { passive: false });
    view.addEventListener('touchmove', function (e) {
      if (!last || !e.cancelable) return;
      var now = fingers(e);
      if (now.n !== last.n) { now.sx = now.x; now.sy = now.y; last = now; return; }
      now.sx = last.sx; now.sy = last.sy;
      if (now.n === 1 && !dragged) {
        var ax = Math.abs(now.x - now.sx), ay = Math.abs(now.y - now.sy);
        if (Math.max(ax, ay) < 6) return;
        if (!view.classList.contains('is-zoomed') && ay > ax) { last = null; return; }
        dragged = true;
      }
      e.preventDefault();
      if (now.n === 2) zoomAt(s * now.gap / last.gap, now.x - now.left, now.y - now.top);
      var spare = pan(now.x - last.x, now.y - last.y);
      if (spare && !dialog && now.n === 1) { window.scrollBy({ top: -spare, behavior: 'instant' }); }
      last = now;
    }, { passive: false });
    view.addEventListener('touchend', function (e) {
      if (!e.touches.length) { last = null; return; }
      last = fingers(e); last.sx = last.x; last.sy = last.y;
    });
    view.addEventListener('touchcancel', function () { last = null; });

    /* ---- highlighting ---- */
    var graph = readGraph(svg), keys = Object.keys(graph.boxes), chosen = null;

    /* The caption can take more lines than before. Keep the diagram still under the finger. */
    function select(key) {
      var top = view.getBoundingClientRect().top;
      pick(key);
      var shift = view.getBoundingClientRect().top - top;
      if (shift && !dialog) window.scrollBy({ top: shift, behavior: 'instant' });
    }
    function pick(key) {
      all(svg, '.is-on, .is-picked').forEach(function (el) { el.classList.remove('is-on', 'is-picked'); });
      keys.forEach(function (k) { graph.boxes[k].hit.setAttribute('aria-pressed', k === key); });
      chosen = key;
      svg.classList.toggle('has-pick', !!key);
      if (!key) { note.textContent = TIP; return; }
      var near = [], mark = function (el) { el.classList.add('is-on'); };
      graph.links.forEach(function (l) {
        if (l.a !== key && l.b !== key) return;
        l.els.forEach(mark);
        var other = l.a === key ? l.b : l.a;
        if (other !== key && near.indexOf(other) < 0) near.push(other);
      });
      near.concat(key).forEach(function (k) { graph.boxes[k].els.forEach(mark); });
      graph.boxes[key].els.forEach(function (el) { el.classList.add('is-picked'); });
      note.textContent = '';
      var name = document.createElement('strong');
      name.textContent = graph.boxes[key].name;
      note.append(name, near.length ? ' connects to ' + near.map(function (k) { return graph.boxes[k].name; }).join(', ') + '.' : ' has no connections to other boxes.');
    }
    function show(key) {
      var r = graph.boxes[key].hit.getBoundingClientRect(), v = view.getBoundingClientRect(), m = PAD;
      var dx = r.left < v.left + m ? v.left + m - r.left : r.right > v.right - m ? v.right - m - r.right : 0;
      var dy = r.top < v.top + m ? v.top + m - r.top : r.bottom > v.bottom - m ? v.bottom - m - r.bottom : 0;
      if (dx || dy) pan(dx, dy);
    }
    keys.forEach(function (key, i) {
      var hit = graph.boxes[key].hit;
      hit.classList.add('is-box');
      hit.setAttribute('role', 'button');
      hit.setAttribute('aria-pressed', 'false');
      hit.setAttribute('tabindex', i ? '-1' : '0');
      hit.addEventListener('focus', function () {
        view.scrollLeft = view.scrollTop = 0;
        if (hit.matches(':focus-visible')) show(key);
      });
      hit.addEventListener('keydown', function (e) {
        var step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
        if (step) {
          var next = graph.boxes[keys[(i + step + keys.length) % keys.length]].hit;
          hit.setAttribute('tabindex', '-1');
          next.setAttribute('tabindex', '0');
          next.focus({ preventScroll: !!dialog });
        } else if (e.key === 'Enter' || e.key === ' ') {
          select(chosen === key ? null : key);
        } else return;
        e.preventDefault();
        e.stopPropagation();
      });
    });
    view.addEventListener('click', function (e) {
      if (dragged) { dragged = false; return; }
      var hit = null;
      keys.forEach(function (k) {
        var g = graph.boxes[k];
        if (g.els.some(function (el) { return el.contains(e.target) && !/life-line/.test(el.getAttribute('data-et') || ''); })) { if (!hit || !g.group) hit = k; }
      });
      select(hit && hit !== chosen ? hit : null);
    });

    view.addEventListener('scroll', function () { view.scrollLeft = view.scrollTop = 0; });
    view.addEventListener('keydown', function (e) {
      var d = { ArrowLeft: [60, 0], ArrowRight: [-60, 0], ArrowUp: [0, 60], ArrowDown: [0, -60] }[e.key];
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      if (d) {
        /* At the edge, leave the up and down keys to the page. */
        var ox = x, oy = y;
        pan(d[0], d[1]);
        if (ox === x && oy === y) return;
      } else if (e.key === '+' || e.key === '=') zoomBy(STEP);
      else if (e.key === '-') zoomBy(1 / STEP);
      else if (e.key === '0') fit();
      else if (e.key === 'Escape' && chosen) select(null);
      else return;
      e.preventDefault();
    });

    /* ---- full screen ---- */
    if (!window.HTMLDialogElement) full.hidden = true;
    full.onclick = function () {
      if (dialog) { dialog.close(); return; }
      var gap = document.createElement('div'), top = window.scrollY;
      gap.style.height = box.offsetHeight + 'px';
      gap.className = 'dia-gap';
      dialog = document.createElement('dialog');
      dialog.className = 'dia-full';
      dialog.setAttribute('aria-label', title + ' diagram, full screen');
      box.replaceWith(gap);
      dialog.append(box);
      gap.append(dialog);
      view.style.height = '';
      setButton(full, 'Close full screen', 'close');
      document.documentElement.classList.add('dia-lock');
      dialog.addEventListener('close', function () {
        document.documentElement.classList.remove('dia-lock');
        gap.replaceWith(box);
        dialog = null;
        setButton(full, 'Full screen', 'full');
        fit();
        full.focus({ preventScroll: true });
        window.scrollTo({ top: top, behavior: 'instant' });
      });
      dialog.showModal();
      full.focus();
      fit();
    };

    fit();
    if (window.ResizeObserver) new ResizeObserver(function () {
      if (dialog || view.clientWidth !== width) { if (moved && !dialog) { width = view.clientWidth; draw(); } else if (!moved) fit(); else draw(); }
    }).observe(view);
  };
})();
