/* Draws every <pre class="mermaid"> on the page with Mermaid.js. Edit the text in the page to change a diagram. */
(function () {
  if (!window.mermaid) return;
  var box = '#122338', line = '#7be2f0', text = '#eef5ff', edge = '#4a6a8a', dark = '#0a1626';
  window.mermaid.initialize({
    startOnLoad: false, securityLevel: 'strict', theme: 'base',
    flowchart: { useMaxWidth: false, wrappingWidth: 260, subGraphTitleMargin: { top: 4, bottom: 18 } }, sequence: { useMaxWidth: false }, class: { useMaxWidth: false }, er: { useMaxWidth: false },
    themeVariables: {
      darkMode: true, background: dark, fontFamily: 'Inter, "Segoe UI", Arial, sans-serif', fontSize: '15px',
      primaryColor: box, primaryTextColor: text, primaryBorderColor: edge, secondaryColor: '#14324a', tertiaryColor: '#0e1c31',
      mainBkg: box, nodeBorder: edge, lineColor: line, textColor: text, clusterBkg: '#0e1c31', clusterBorder: '#2b4360', titleColor: '#aabed5',
      edgeLabelBackground: '#1b3048', nodeTextColor: text,
      actorBkg: box, actorBorder: edge, actorTextColor: text, actorLineColor: edge, signalColor: line, signalTextColor: text,
      labelBoxBkgColor: '#14324a', labelBoxBorderColor: edge, labelTextColor: text, loopTextColor: '#aabed5', sequenceNumberColor: '#06111f',
      noteBkgColor: '#14324a', noteTextColor: text, classText: text,
      attributeBackgroundColorOdd: '#0e1c31', attributeBackgroundColorEven: box, rowOdd: '#0e1c31', rowEven: box
    }
  });
  var blocks = Array.prototype.slice.call(document.querySelectorAll('pre.mermaid'));
  var fonts = document.fonts && document.fonts.ready ? document.fonts.ready : Promise.resolve();
  fonts.then(function next() {
    var block = blocks.shift();
    if (!block) { document.documentElement.setAttribute('data-diagrams', 'done'); return; }
    return window.mermaid.run({ nodes: [block] }).then(function () {
      var svg = block.querySelector('svg');
      if (svg) {
        var width = svg.viewBox.baseVal.width;
        svg.removeAttribute('height');
        svg.style.width = '100%';
        svg.style.maxWidth = Math.round(width) + 'px';
        svg.style.minWidth = Math.round(Math.min(width, Math.max(340, width * 0.62))) + 'px';
        var frame = block.parentNode;
        if (frame.scrollWidth > frame.clientWidth + 4) {
          var hint = document.createElement('p');
          hint.className = 'dia-hint';
          hint.textContent = 'Scroll sideways to see the whole diagram.';
          frame.parentNode.insertBefore(hint, frame);
        }
        svg.setAttribute('role', 'img');
        svg.setAttribute('aria-label', block.getAttribute('data-label'));
      }
    }).catch(function () { block.classList.add('is-source'); }).then(next);
  });
})();
