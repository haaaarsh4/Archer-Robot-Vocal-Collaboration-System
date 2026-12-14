(function () {
  'use strict';

  var REDUCED = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  function setVh() {
    document.documentElement.style.setProperty('--vh', (window.innerHeight / 100) + 'px');
  }
  setVh();
  window.addEventListener('resize', setVh);
  window.addEventListener('orientationchange', setVh);

  if (window.ResizeObserver) {
    try { new ResizeObserver(setVh).observe(document.documentElement); } catch (e) {}
  }

  var REST_TITLE = 'Featured Work';
  var REST_SUB = 'Explore some of Archer\u2019s work';

  var state = { i: -1 };
  var home = document.getElementById('page-home');
  var film = document.getElementById('film');
  if (!film) return;

  var strip = document.getElementById('film-strip');
  var titleEl = document.getElementById('film-title');
  var subEl = document.getElementById('film-sub');

  var cards = Array.prototype.slice.call(strip.querySelectorAll('.film-card'));
  var pieces = cards.map(function (c) {
    return {
      page: c.dataset.page,
      work: c.dataset.work || '',
      title: c.dataset.title || '',
      sub: c.dataset.sub || ''
    };
  });

  cards.forEach(function (b, i) {
    b.addEventListener('mouseenter', function () { focusCard(i); });
    b.addEventListener('focus', function () { focusCard(i); });
    b.addEventListener('click', function () { clickCard(i); });
    b.addEventListener('mouseleave', function (e) {
      var to = e.relatedTarget;
      if (to && to.closest && to.closest('.film-card')) return;
      focusCard(-1);
    });
  });

  function letters(text) {

    var out = document.createElement('span');
    var n = 0;
    text.split(' ').forEach(function (word, wi) {
      if (wi) {
        var sp = document.createElement('span');
        sp.className = 'sp';
        sp.style.width = '0.24em';
        sp.style.display = 'inline-block';
        sp.innerHTML = '&nbsp;';
        out.appendChild(sp);
      }
      var w = document.createElement('span');
      w.style.display = 'inline-block';
      w.style.whiteSpace = 'nowrap';
      Array.prototype.forEach.call(word, function (ch) {
        var l = document.createElement('span');
        l.className = 'lt';
        l.style.setProperty('--i', n++);
        l.textContent = ch;
        w.appendChild(l);
      });
      out.appendChild(w);
    });
    return out;
  }

  function write(text, instant) {
    titleEl.classList.remove('writing');
    titleEl.classList.remove('settled');
    void titleEl.offsetWidth;
    titleEl.innerHTML = '';
    titleEl.appendChild(letters(text));
    titleEl.classList.add(instant ? 'settled' : 'writing');
  }

  function focusCard(i, instant) {
    if (i < 0) {
      state.i = -1;
      film.classList.remove('on-plate');
      cards.forEach(function (c) { c.classList.remove('is-focus', 'is-before', 'is-after'); });
      write(REST_TITLE, instant);
      subEl.textContent = REST_SUB;
      return;
    }
    i = (i + pieces.length) % pieces.length;
    if (i === state.i && cards[i].classList.contains('is-focus')) return;
    state.i = i;
    var s = pieces[i];
    cards.forEach(function (c, j) {
      c.classList.toggle('is-focus', j === i);
      c.classList.toggle('is-before', j < i);
      c.classList.toggle('is-after', j > i);
    });
    film.classList.add('on-plate');
    write(s.title, instant);
    subEl.textContent = s.sub;

    if (window.matchMedia('(max-width: 760px)').matches) {
      try { cards[i].scrollIntoView({ block: 'nearest', inline: 'center', behavior: 'smooth' }); } catch (e) {}
    }
  }

  function clickCard(i) {
    if (i === state.i) { openSection(i); return; }
    focusCard(i);
  }

  strip.addEventListener('mouseleave', function () { focusCard(-1); });
  document.addEventListener('mouseleave', function () { focusCard(-1); });
  titleEl.addEventListener('click', function () {
    if (state.i >= 0) openSectionIndex(state.i);
  });
  titleEl.style.cursor = 'pointer';

  var OPEN_EASE = 'cubic-bezier(0.6, 0, 0.1, 1)';
  var OPEN_FADE_EASE = 'cubic-bezier(0.55, 0.085, 0.68, 0.53)';
  var MS_ALIGN = 650;
  var MS_OPEN = 1000;
  var MS_FADE = 500;
  var MS_CHROME = 1500;
  var MS_BLACK_OFF = 420;
  var busy = false;

  function currentShift(el) {
    var m = window.getComputedStyle(el).transform;
    var n = m && /matrix\(([^)]+)\)/.exec(m);
    if (!n) return { x: 0, y: 0 };
    var v = n[1].split(',');
    return { x: parseFloat(v[4]) || 0, y: parseFloat(v[5]) || 0 };
  }

  function revealWork(slug) {
    var row = document.querySelector('#about-rows .row[data-work="' + slug + '"]');
    if (!row) return;
    try { row.scrollIntoView({ block: 'center', behavior: REDUCED ? 'auto' : 'smooth' }); } catch (e) {}
    row.classList.add('is-found');
    window.setTimeout(function () { row.classList.remove('is-found'); }, 2800);
  }
  var chromeUp = document.querySelector('.topbar');
  var chromeCaption = document.getElementById('film-caption');

  function openSectionIndex(i) {
    var card = cards[i];
    var page = card.dataset.page;
    var work = card.dataset.work;
    function land() {
      window.showPage(page);
      if (work) window.setTimeout(function () { revealWork(work); }, 120);
    }
    if (busy) return;
    if (REDUCED) { land(); return; }

    if (arriving) arrived();
    document.body.classList.remove('is-entering');
    busy = true;

    var inner = card.querySelector('.film-inner') || card;
    var r = inner.getBoundingClientRect();
    var base = cards[0].offsetTop;
    var offsets = cards.map(function (c) { return c.offsetTop - base; });
    var settle = 50 - offsets[i];
    var vw = window.innerWidth;
    var vh = window.innerHeight;

    var k = Math.max(vw / r.width, vh / r.height);
    var coverW = Math.round(r.width * k);
    var coverH = Math.round(r.height * k);
    var cx = Math.round((vw - coverW) / 2);
    var cy = Math.round((vh - coverH) / 2);
    var barW = 0.12 * vh;
    var gap = 2 * (parseFloat(window.getComputedStyle(card).marginLeft) || 0);
    var shoveLeft = -(r.left + barW);
    var shoveRight = vw - (r.left + r.width + gap - barW);
    var curtain = r.top - cy;

    document.body.classList.add('is-locked');
    film.classList.add('is-leaving');
    card.style.opacity = '0';

    var sheet = document.createElement('div');
    sheet.className = 'film-sheet';
    sheet.style.width = coverW + 'px';
    sheet.style.height = coverH + 'px';
    sheet.style.transform = 'translate(' + r.left + 'px,' + (r.top + settle) +
      'px) scale(' + (r.width / coverW) + ',' + (r.height / coverH) + ')';
    document.body.appendChild(sheet);

    var lift = document.createElement('div');
    lift.className = 'film-lift';
    lift.style.width = r.width + 'px';
    lift.style.height = r.height + 'px';
    lift.style.transform = 'translate(' + r.left + 'px,' + r.top + 'px)';
    var copy = inner.cloneNode(true);
    copy.style.cssText = 'position:absolute;top:0;left:0;width:100%;height:100%;transition:none;';
    var shot = copy.querySelector('.film-shot');
    if (shot) shot.style.cssText = 'position:absolute;top:0;left:0;width:100%;height:100%;transform:translateX(0);transition:none;';
    var art = copy.querySelector('img');

    if (art) { art.style.filter = 'none'; art.style.opacity = '1'; }
    lift.appendChild(copy);
    document.body.appendChild(lift);

    cards.forEach(function (c, j) {
      if (j === i) return;
      var el = c.querySelector('.film-inner');
      var now = currentShift(el);
      el.style.transition = 'transform ' + MS_ALIGN + 'ms ' + OPEN_EASE;
      el.style.transform = 'translate(' + now.x + 'px,' + (50 - offsets[j]) + 'px)';
    });
    lift.style.transition = 'transform ' + MS_ALIGN + 'ms ' + OPEN_EASE;
    lift.style.transform = 'translate(' + r.left + 'px,' + (r.top + settle) + 'px)';

    if (chromeUp) {
      chromeUp.style.transition = 'transform ' + MS_CHROME + 'ms ' + OPEN_EASE;
      chromeUp.style.transform = 'translateY(' + -curtain + 'px)';
    }
    if (chromeCaption) {
      chromeCaption.style.transition = 'transform ' + MS_CHROME + 'ms ' + OPEN_EASE;
      chromeCaption.style.transform = 'translateY(' + curtain + 'px)';
    }

    window.setTimeout(function () {
      sheet.style.opacity = '1';
      sheet.style.transition = 'transform ' + MS_OPEN + 'ms ' + OPEN_EASE;
      sheet.style.transform = 'translate(' + cx + 'px,' + cy + 'px) scale(1, 1)';
      lift.style.transition = 'transform ' + MS_OPEN + 'ms ' + OPEN_EASE +
        ', opacity ' + MS_FADE + 'ms ' + OPEN_FADE_EASE;
      lift.style.transform = 'translate(' + cx + 'px,' + cy + 'px) scale(' + (coverW / r.width) + ')';
      lift.style.opacity = '0';
      cards.forEach(function (c, j) {
        if (j === i) return;
        var el = c.querySelector('.film-inner');
        el.style.transition = 'transform ' + MS_OPEN + 'ms ' + OPEN_EASE;
        el.style.transform = 'translate(' + (j < i ? shoveLeft : shoveRight) + 'px,' +
          (50 - offsets[j]) + 'px)';
      });
    }, MS_ALIGN);

    window.setTimeout(function () {
      land();
      document.body.classList.remove('is-locked');
      sheet.style.transition = 'opacity ' + MS_BLACK_OFF + 'ms ease';
      sheet.style.opacity = '0';
      window.setTimeout(function () {
        if (lift.parentNode) lift.parentNode.removeChild(lift);
        if (sheet.parentNode) sheet.parentNode.removeChild(sheet);
        card.style.opacity = '';
        cards.forEach(function (c) {
          var el = c.querySelector('.film-inner');
          el.style.transition = '';
          el.style.transform = '';
        });
        if (chromeUp) { chromeUp.style.transition = ''; chromeUp.style.transform = ''; }
        if (chromeCaption) { chromeCaption.style.transition = ''; chromeCaption.style.transform = ''; }
        film.classList.remove('is-leaving');
        busy = false;
      }, MS_BLACK_OFF + 40);
    }, MS_ALIGN + MS_OPEN);
  }
  function openSection(i) { openSectionIndex(i); }

  document.addEventListener('keydown', function (e) {
    if (!home.classList.contains('active')) return;
    if (e.target && /INPUT|TEXTAREA|SELECT/.test(e.target.tagName)) return;
    if (e.key === 'ArrowRight') { focusCard(state.i + 1); e.preventDefault(); }
    else if (e.key === 'ArrowLeft') { focusCard(state.i < 0 ? -1 : state.i - 1); e.preventDefault(); }
    else if (e.key === 'Enter' && state.i >= 0) { openSectionIndex(state.i); }
  });

  var menu = document.getElementById('menu');
  var menuBtn = document.getElementById('menu-btn');
  var menuBack = document.getElementById('menu-back');
  function setMenu(on) {
    if (!menu) return;
    menu.classList.toggle('open', on);
    if (menuBtn) menuBtn.setAttribute('aria-expanded', String(on));
    if (on) {
      document.body.classList.add('is-locked');
      if (menuBack) menuBack.focus();
    } else {
      document.body.classList.remove('is-locked');

      if (menuBack && document.activeElement === menuBack && menuBtn) menuBtn.focus();
    }
  }

  if (menuBtn) menuBtn.addEventListener('click', function () {
    if (document.body.classList.contains('on-home')) {
      setMenu(!menu.classList.contains('open'));
    } else {
      closeToHome();
    }
  });
  if (menu) {

    if (menuBack) menuBack.addEventListener('click', function () { setMenu(false); });
    menu.querySelector('.menu-veil').addEventListener('click', function () { setMenu(false); });
    menu.querySelectorAll('button[data-page]').forEach(function (b) {
      b.addEventListener('click', function () {
        var page = b.dataset.page;
        setMenu(false);
        window.showPage(page);
      });
    });
  }
  document.addEventListener('keydown', function (e) {
    if (e.key === 'Escape') setMenu(false);
  });

  var SETTLE_EASE = 'cubic-bezier(0.22, 1, 0.36, 1)';
  var MS_CLOSE_OUT = 300;
  var MS_CLOSE_BEAT = 220;
  var MS_CLOSE_IN = 460;

  var MS_CLOSE_ROW = 220 + 180 + 520;
  var paperVeilEl = null;
  function paperVeil() {
    if (!paperVeilEl) {

      document.querySelectorAll('.paper-veil').forEach(function (stray) {
        if (stray.parentNode) stray.parentNode.removeChild(stray);
      });
      paperVeilEl = document.createElement('div');
      paperVeilEl.className = 'paper-veil';
      paperVeilEl.setAttribute('aria-hidden', 'true');
      document.body.appendChild(paperVeilEl);
    }
    return paperVeilEl;
  }
  function closeToHome() {
    if (busy) return;
    setMenu(false);

    if (document.body.classList.contains('on-home')) return;

    if (REDUCED) { window.showPage('home'); return; }
    busy = true;
    var v = paperVeil();

    document.body.style.setProperty('--return-wait', MS_CLOSE_BEAT + 'ms');
    document.body.classList.add('is-returning', 'is-closing', 'is-locked');

    var root = document.documentElement;
    var scrollBehaviour = root.style.scrollBehavior;
    root.style.scrollBehavior = 'auto';

    document.body.classList.remove('page-enter');
    v.style.transition = 'none';
    v.style.opacity = '0';
    void v.offsetWidth;
    v.style.transition = 'opacity ' + MS_CLOSE_OUT + 'ms ' + OPEN_EASE;
    v.style.opacity = '1';
    window.setTimeout(function () {
      window.showPage('home');
      root.style.scrollBehavior = scrollBehaviour;
      window.setTimeout(function () {
        document.body.classList.remove('is-locked');

        v.style.transition = 'opacity ' + MS_CLOSE_IN + 'ms ' + SETTLE_EASE;
        v.style.opacity = '0';

        window.setTimeout(function () {
          v.style.transition = 'none';
          document.body.classList.remove('is-closing', 'is-returning');
          busy = false;
        }, Math.max(MS_CLOSE_IN, MS_CLOSE_ROW) + 40);
      }, MS_CLOSE_BEAT);
    }, MS_CLOSE_OUT);
  }

  var currentPage = null;

  var originalShowPage = window.showPage;
  window.showPage = function (name, updateUrl) {
    if (!document.getElementById('page-' + name)) name = 'home';

    if (name === 'home' && currentPage && currentPage !== 'home' &&
        !document.body.classList.contains('is-closing') && !REDUCED) {
      closeToHome();
      return;
    }
    currentPage = name;
    originalShowPage(name, updateUrl === undefined ? true : updateUrl);
    syncShell(name);
    if (!document.body.classList.contains('is-closing')) {
      document.body.classList.remove('page-enter');
      void document.body.offsetWidth;
      document.body.classList.add('page-enter');
    }

    window.requestAnimationFrame(function () { refreshPage(document.getElementById('page-' + name)); });

    if (player && name !== 'about') player.stop();
  };

  function syncShell(name) {
    var onHome = name === 'home';
    document.body.classList.toggle('on-home', onHome);
    document.body.classList.toggle('on-about', name === 'about');

    if (menuBtn) {
      var corner = onHome ? 'All sections' : 'Back to home';
      menuBtn.title = corner;
      menuBtn.setAttribute('aria-label', corner);
    }
    if (menu) {
      menu.querySelectorAll('button[data-page]').forEach(function (b) {
        b.classList.toggle('is-here', b.dataset.page === name);
      });
    }

    if (name === 'home') focusCard(-1, true);
  }

  var topbar = document.querySelector('.topbar');
  function onScroll() {
    if (topbar) topbar.classList.toggle('is-scrolled', window.scrollY > 8);
  }
  window.addEventListener('scroll', onScroll, { passive: true });
  onScroll();

  document.querySelectorAll('[data-lead]').forEach(function (lead) {
    var frag = document.createDocumentFragment();
    Array.prototype.slice.call(lead.childNodes).forEach(function (node) {
      if (node.nodeType === 3) {
        node.textContent.split(/(\s+)/).forEach(function (tok) {
          if (!tok) return;
          if (/^\s+$/.test(tok)) { frag.appendChild(document.createTextNode(tok)); return; }
          var s = document.createElement('span');
          s.className = 'w';
          s.textContent = tok;
          frag.appendChild(s);
        });
      } else {
        frag.appendChild(node);
      }
    });
    lead.innerHTML = '';
    lead.appendChild(frag);
  });

  var STAGE_SEL = '[data-reveal], #page-about .about-sec, #page-about footer,' +
    ' .page:not(#page-home) .section, .page:not(#page-home) hr.divider,' +
    ' .page:not(#page-home) .demo-intro, .page:not(#page-home) .demo-layout,' +
    ' .page:not(#page-home) footer';
  var LINE_SEL = 'p, h1, h2, blockquote, .about-standfirst, .pull, .section-title';
  var stages = Array.prototype.slice.call(document.querySelectorAll(STAGE_SEL));

  function blockish(el) {
    var d = window.getComputedStyle(el).display;
    return d === 'block' || d === 'flex' || d === 'grid' || d === 'list-item' || d === 'table' || d === 'flow-root';
  }

  function onlyText(el) {
    if (!el || el.nodeType !== 1 || !el.textContent.trim()) return false;
    if (el.closest('[data-lead]')) return false;
    var d = window.getComputedStyle(el).display;
    if (d !== 'block' && d !== 'list-item') return false;
    var kids = el.children;
    for (var i = 0; i < kids.length; i++) {
      if (blockish(kids[i])) return false;
    }
    return true;
  }

  function readTokens(el) {
    var items = [], gap = false;
    function walk(parent, template) {
      Array.prototype.slice.call(parent.childNodes).forEach(function (n) {
        if (n.nodeType === 3) {
          var txt = n.textContent, re = /\S+/g, m, last = 0;
          while ((m = re.exec(txt))) {
            if (/\s/.test(txt.slice(last, m.index))) gap = true;
            var holder;
            if (template) { holder = template.cloneNode(false); holder.textContent = m[0]; }
            else { holder = document.createElement('span'); holder.textContent = m[0]; }
            items.push({ node: holder, space: items.length ? gap : false, word: true });
            gap = false;
            last = m.index + m[0].length;
          }

          if (/\s/.test(txt.slice(last))) gap = true;
        } else if (n.nodeType === 1) {
          if (n.children.length) {
            items.push({ node: n, space: items.length ? gap : false, word: false });
            gap = false;
          } else {
            walk(n, n);
          }
        }
      });
    }
    walk(el, null);
    return items;
  }

  function maskBlock(el, b) {
    var rec = el.__stage;
    if (!rec) rec = el.__stage = { html: el.innerHTML, b: b, pending: false };
    else el.innerHTML = rec.html;
    rec.b = b;

    if (!el.getBoundingClientRect().height) {
      rec.pending = true;
      unmask(el, b);
      return;
    }
    rec.pending = false;

    var heightBefore = el.getBoundingClientRect().height;
    var items = readTokens(el);
    if (!items.length) return;

    var probe = document.createDocumentFragment();
    items.forEach(function (it) {
      if (it.space && probe.childNodes.length) probe.appendChild(document.createTextNode(' '));
      probe.appendChild(it.node);
    });
    el.innerHTML = '';
    el.appendChild(probe);

    var wordHeight = 0, words = 0, tall = false;
    items.forEach(function (it) {
      var h = it.node.getBoundingClientRect().height;
      if (it.word) { wordHeight += h; words += 1; }
    });
    wordHeight = words ? wordHeight / words : 0;
    items.forEach(function (it) {
      if (!it.word && wordHeight && it.node.getBoundingClientRect().height > wordHeight * 1.8) tall = true;
    });
    if (tall) { el.innerHTML = rec.html; unmask(el, rec.b); return; }

    var lines = [], lastTop = null;
    items.forEach(function (it) {
      var top = it.node.getBoundingClientRect().top;
      if (lastTop === null || Math.abs(top - lastTop) > 2) { lines.push([]); lastTop = top; }
      lines[lines.length - 1].push(it);
    });

    var out = document.createDocumentFragment();
    lines.forEach(function (group, gi) {
      var ln = document.createElement('span');
      ln.className = 'ln';
      var inner = document.createElement('span');
      inner.className = 'ln-i';
      inner.style.setProperty('--i', String(Math.min(gi, 9)));
      group.forEach(function (it) {
        if (it.space) inner.appendChild(document.createTextNode(' '));
        inner.appendChild(it.node);
      });
      ln.appendChild(inner);
      out.appendChild(ln);
    });
    el.innerHTML = '';
    el.appendChild(out);

    var clipped = false;
    Array.prototype.forEach.call(el.querySelectorAll('.ln'), function (ln) {
      var inner = ln.firstChild;
      if (inner && inner.offsetHeight > ln.clientHeight + 2) clipped = true;
    });
    if (clipped) { el.innerHTML = rec.html; unmask(el, rec.b); return; }

    if (Math.abs(el.getBoundingClientRect().height - heightBefore) > 1) {
      el.innerHTML = rec.html;
      unmask(el, rec.b);
      return;
    }

    el.style.setProperty('--b', String(Math.min(rec.b, 3)));

    el.style.setProperty('--s', Math.min(0.055, 0.3 / Math.max(1, lines.length - 1)) + 's');
    el.setAttribute('data-staged', 'lines');
  }

  function unmask(el, b) {
    el.removeAttribute('data-staged');
    el.setAttribute('data-staged', 'block');
    el.style.setProperty('--b', String(Math.min(b, 3)));
  }

  function stageBlock(stage) {
    walk(stage, 0);
  }
  function walk(parent, b0) {
    var b = b0;
    Array.prototype.forEach.call(parent.children, function (child) {

      if (child.hasAttribute('data-staged')) return;
      var tag = child.tagName.toLowerCase();
      if (tag === 'hr') { child.setAttribute('data-staged', 'rule'); return; }
      if (tag === 'ul' && child.classList.contains('rows')) {
        child.setAttribute('data-staged', 'rows');
        child.style.setProperty('--b', String(Math.min(b, 3)));
        Array.prototype.forEach.call(child.children, function (li, i) {
          li.style.setProperty('--r', String(Math.min(i, 14)));
        });
        b += 1;
        return;
      }

      if (onlyText(child)) { maskBlock(child, b); b += 1; return; }

      var inner = Array.prototype.slice.call(child.querySelectorAll(LINE_SEL)).filter(function (el) {
        return onlyText(el) && !el.hasAttribute('data-staged');
      });
      if (inner.length || child.querySelector('[data-staged]')) {
        child.setAttribute('data-staged', 'wrap');
        inner.forEach(function (el, i) { maskBlock(el, Math.min(b + i, 3)); });
        b += inner.length;
        b = walk(child, b);
        return;
      }

      var kids = Array.prototype.slice.call(child.children);
      if (kids.length > 1 && kids.every(blockish)) {
        child.setAttribute('data-staged', 'group');
        child.style.setProperty('--b', String(Math.min(b, 3)));
        kids.forEach(function (gc, i) { gc.style.setProperty('--g', String(Math.min(i, 12))); });
        b += 1;
        return;
      }
      child.setAttribute('data-staged', 'block');
      child.style.setProperty('--b', String(Math.min(b, 3)));
      b += 1;
    });
    return b;
  }

  function calm(el) {
    if (!el.getAnimations) return Date.now() - (parseFloat(el.dataset.at) || 0) > 1800;
    var running = el.getAnimations({ subtree: true });
    for (var i = 0; i < running.length; i++) {
      if (running[i].playState === 'running') return false;
    }
    return true;
  }

  var units = [];
  function collectUnits() {
    units = Array.prototype.slice.call(document.querySelectorAll('[data-staged]'));

    units = units.concat(Array.prototype.slice.call(document.querySelectorAll('.about-kicker, .section-label, hr.divider')));
  }

  function paintReveals() {
    if (!units.length) return;
    var vh = window.innerHeight || 800;
    var now = Date.now();
    for (var i = 0; i < units.length; i++) {
      var el = units[i];
      var box = el.getBoundingClientRect();

      if (!box.width && !box.height) {
        if (el.classList.contains('on')) el.classList.remove('on');
        el.classList.remove('is-set');
        el.dataset.at = '';
        continue;
      }
      var at = parseFloat(el.dataset.at) || 0;

      var atFoot = (document.documentElement.scrollHeight - window.pageYOffset - vh) < 8;

      if (box.top < vh - 32 || (atFoot && box.top < vh)) {
        if (!at) el.dataset.at = String(now);
        el.classList.add('on');
      } else if (at && box.top > vh + 24 && now - at > 2500 && calm(el)) {
        el.classList.remove('on');
        el.classList.remove('is-set');
        el.dataset.at = '';
      }
    }
  }

  function refreshPage(page) {
    if (!page) return;
    Array.prototype.forEach.call(page.querySelectorAll('[data-staged]'), function (u) {
      var rec = u.__stage;
      if (!rec) return;
      u.innerHTML = rec.html;
      maskBlock(u, rec.b);
    });
    collectUnits();
    paintReveals();
  }

  function remaskUnits() {
    units.forEach(function (u) {
      var rec = u.__stage;
      if (!rec || rec.pending) return;
      if (u.getAttribute('data-staged') !== 'lines') return;
      var hot = !calm(u);
      u.innerHTML = rec.html;
      maskBlock(u, rec.b);
      if (hot && u.getAttribute('data-staged') === 'lines') u.classList.add('is-set');
    });
    paintReveals();
  }

  document.addEventListener('animationend', function (e) {
    var t = e.target;
    if (!t || !t.classList || !t.classList.contains('ln-i')) return;
    if (e.animationName !== 'line-up') return;
    var block = t.parentNode && t.parentNode.parentNode;
    if (!block || !block.classList || !block.classList.contains('on')) return;
    if (block.lastElementChild && t === block.lastElementChild.firstElementChild) block.classList.add('is-set');
  }, true);

  if (stages.length) {
    stages.forEach(function (s) { s.classList.add('stage'); stageBlock(s); });
    collectUnits();

    if (document.fonts && document.fonts.ready && document.fonts.ready.then) {
      document.fonts.ready.then(remaskUnits);
    }
    var revealSettle = 0, revealRest = 0;
    window.addEventListener('scroll', function () {
      window.requestAnimationFrame(paintReveals);

      window.clearTimeout(revealSettle);
      window.clearTimeout(revealRest);
      revealSettle = window.setTimeout(paintReveals, 140);
      revealRest = window.setTimeout(paintReveals, 1500);
    }, { passive: true });
    var revealResize = 0;
    window.addEventListener('resize', function () {
      window.clearTimeout(revealResize);
      revealResize = window.setTimeout(remaskUnits, 220);
    });

    document.documentElement.classList.add('staged');
    paintReveals();
  }

  var leads = Array.prototype.slice.call(document.querySelectorAll('.word-lead'));
  function paintLead(lead) {
    var words = lead.querySelectorAll('.w');
    if (!words.length) return;
    var r = lead.getBoundingClientRect();
    var vh = window.innerHeight || 800;
    var p = (vh * 0.82 - r.top) / Math.max(1, r.height + vh * 0.22);
    p = Math.max(0, Math.min(1, p));
    var upto = Math.ceil(p * words.length);
    words.forEach(function (w, i) { w.classList.toggle('on', i < upto); });
  }
  function paintAll() { leads.forEach(paintLead); }
  if (leads.length) {
    window.addEventListener('scroll', function () { window.requestAnimationFrame(paintAll); }, { passive: true });
    window.addEventListener('resize', paintAll);
    paintAll();
  }

  document.querySelectorAll('[data-row-filter]').forEach(function (bar) {
    var rows = document.querySelectorAll(bar.dataset.rowFilter + ' li.row');
    bar.querySelectorAll('.chip-tab').forEach(function (btn) {
      btn.addEventListener('click', function () {
        bar.querySelectorAll('.chip-tab').forEach(function (b) { b.classList.remove('active'); });
        btn.classList.add('active');
        var f = btn.dataset.filter;

        rows.forEach(function (r) {
          var kinds = (r.dataset.kind || '').split(/\s+/);
          r.classList.toggle('is-hidden', !(f === 'all' || kinds.indexOf(f) > -1));
        });
      });
    });
  });

  var player = null;
  var curvePaint = null;

  var workList = document.getElementById('about-rows');
  if (workList) {
    var take = new Audio();
    var activeRow = null;
    var fillFrame = 0;
    var pendingSeek = null;

    function paintFill() {
      if (!activeRow) return;
      var page = document.getElementById('page-about');
      if (page && !page.classList.contains('active')) { stopTake(); return; }
      var d = take.duration;
      var p = (d && isFinite(d)) ? take.currentTime / d : 0;
      activeRow.style.setProperty('--p', String(Math.max(0, Math.min(1, p))));

      if (curvePaint) curvePaint();
      fillFrame = window.requestAnimationFrame(paintFill);
    }
    function startFill() {
      if (fillFrame) return;
      fillFrame = window.requestAnimationFrame(paintFill);
    }
    function haltFill() {
      if (fillFrame) window.cancelAnimationFrame(fillFrame);
      fillFrame = 0;
    }

    function stopTake() {
      haltFill();
      take.pause();
      document.body.classList.remove('take-loaded');
      if (!activeRow) return;
      activeRow.classList.remove('playing', 'sounding');
      activeRow.style.setProperty('--p', '0');
      activeRow = null;
    }
    function playRow(row) {
      if (activeRow === row) {
        if (take.paused) {
          row.classList.add('sounding');
          take.play().catch(function () {});
          startFill();
        } else {
          take.pause();
          haltFill();
          row.classList.remove('sounding');
        }
        return;
      }
      var btn = row.querySelector('.row-play');
      if (!btn || !btn.dataset.audio) return;
      stopTake();
      activeRow = row;
      take.src = btn.dataset.audio;
      document.body.classList.add('take-loaded');
      row.classList.add('playing', 'sounding');
      take.play().catch(function () {

        stopTake();
      });
      startFill();
    }
    workList.addEventListener('click', function (e) {
      var t = e.target;
      if (!t || !t.closest) return;

      if (t.closest('a')) return;
      var row = t.closest('li.row');
      if (!row) return;
      if (row.querySelector('.row-play[data-audio]')) { playRow(row); return; }
      var video = row.querySelector('.row-play[href]');
      if (video) window.open(video.href, '_blank', 'noopener');
    });
    take.addEventListener('ended', stopTake);
    take.addEventListener('loadedmetadata', function () {

      if (pendingSeek === null) return;
      take.currentTime = pendingSeek * take.duration;
      pendingSeek = null;
    });
    document.addEventListener('visibilitychange', function () {
      if (document.hidden) stopTake();
    });

    player = {
      loaded: function () { return !!take.src; },

      stop: stopTake,
      progress: function () {
        var d = take.duration;
        return (d && isFinite(d)) ? Math.max(0, Math.min(1, take.currentTime / d)) : 0;
      },
      duration: function () {
        var d = take.duration;
        return (d && isFinite(d)) ? d : 0;
      },
      seek: function (p) {
        if (!take.src) return false;
        p = Math.max(0, Math.min(1, p));
        var d = take.duration;
        if (d && isFinite(d)) { take.currentTime = p * d; pendingSeek = null; }
        else { pendingSeek = p; }
        if (activeRow) activeRow.style.setProperty('--p', String(p));
        return true;
      }
    };
  }

  var curveSvg = document.querySelector('#page-about .about-curve');
  var curvePen = curveSvg && curveSvg.querySelector('.curve-pen');
  var curvePlay = curveSvg && curveSvg.querySelector('.curve-play');
  var curveMark = curveSvg && curveSvg.querySelector('.curve-mark');
  var curveTime = document.querySelector('#page-about .curve-time');
  if (curveSvg && curvePen && curvePlay && player) {
    var STEPS = 180;
    var penLength = curvePen.getTotalLength();
    var penPoints = [];
    for (var st = 0; st <= STEPS; st++) penPoints.push(curvePen.getPointAtLength(penLength * st / STEPS));

    function clock(seconds) {
      var s = Math.max(0, Math.round(seconds));
      return Math.floor(s / 60) + ':' + ('0' + (s % 60)).slice(-2);
    }
    function nearestIndex(clientX, clientY) {
      var m = curvePen.getScreenCTM();
      if (!m) return -1;
      var p = curveSvg.createSVGPoint();
      p.x = clientX; p.y = clientY;
      var local = p.matrixTransform(m.inverse());
      var best = 0, bestD = Infinity;
      for (var i = 0; i < penPoints.length; i++) {
        var dx = penPoints[i].x - local.x, dy = penPoints[i].y - local.y;
        var d2 = dx * dx + dy * dy;
        if (d2 < bestD) { bestD = d2; best = i; }
      }
      return best;
    }
    function showAt(i) {
      if (i < 0) return;
      var f = i / STEPS;
      var here = penPoints[i];
      var d = player.duration();

      if (!curveMark || !d) { hideMark(); return; }
      curveMark.setAttribute('cx', here.x);
      curveMark.setAttribute('cy', here.y);
      curveMark.classList.add('on');
      if (!curveTime) return;
      var m = curvePen.getScreenCTM();
      if (!m) return;
      var onScreen = here.matrixTransform(m);
      var hero = curveSvg.parentNode;
      var box = hero.getBoundingClientRect();
      curveTime.textContent = clock(f * d);
      curveTime.style.transform = 'translate(' + (onScreen.x - box.left + 16) + 'px,' + (onScreen.y - box.top - 9) + 'px)';
      curveTime.style.opacity = '0.85';
    }
    function hideMark() {
      if (curveMark) curveMark.classList.remove('on');
      if (curveTime) curveTime.style.opacity = '0';
    }
    curvePaint = function () { curvePlay.style.strokeDashoffset = String(1 - player.progress()); };
    curveSvg.addEventListener('pointermove', function (e) {
      if (!player.loaded()) return;
      showAt(nearestIndex(e.clientX, e.clientY));
    });
    curveSvg.addEventListener('pointerleave', hideMark);
    curveSvg.addEventListener('pointerdown', function (e) {
      if (!player.loaded()) return;
      var i = nearestIndex(e.clientX, e.clientY);
      if (i < 0) return;
      player.seek(i / STEPS);
      showAt(i);
      curvePaint();
    });
  }

  focusCard(-1, true);
  var here = document.querySelector('.page.active');
  currentPage = here ? here.id.replace('page-', '') : 'home';
  syncShell(currentPage);

  if (currentPage !== 'home') {
    document.body.classList.remove('page-enter');
    void document.body.offsetWidth;
    document.body.classList.add('page-enter');
  }

  var ENTER_MS = 3500;
  var arriving = document.body.classList.contains('is-entering');
  function arrived() {
    if (!arriving) return;
    arriving = false;
    document.body.classList.remove('is-entering');
    ['pointerdown', 'keydown', 'touchstart', 'wheel'].forEach(function (ev) {
      window.removeEventListener(ev, arrived);
    });
  }
  if (arriving) {

    if (REDUCED || document.hidden || (here && here.id !== 'page-home')) {
      arrived();
    } else {
      ['pointerdown', 'keydown', 'touchstart', 'wheel'].forEach(function (ev) {
        window.addEventListener(ev, arrived, { passive: true });
      });
      window.setTimeout(arrived, ENTER_MS);
    }
  }
})();
