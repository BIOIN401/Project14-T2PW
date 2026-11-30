/* W11: zoomable diagram viewer. Hand-written, no dependencies. The image is resized (not CSS-scaled), so an SVG
   is re-drawn crisp at every zoom; the port is an ordinary scroller, so panning, scrollbars and arrow keys are native.
   Markup: components.html `viewer`. Without this script the figure stays a plain image plus an "open original" link. */
(function () {
  "use strict";
  var MIN = 0.02, MAX = 16, STEP = 1.25;

  function setup(root) {
    var port = root.querySelector(".viewer__port"), img = root.querySelector(".viewer__img"), bar = root.querySelector(".viewer__bar");
    if (!port || !img || !bar) return;
    var label = root.querySelector("[data-zoom]"), fullBtn = root.querySelector('[data-act="full"]');
    var scale = 1, fitted = true, natW = 0, natH = 0, ptrs = new Map(), pinch = 0;

    function fitScale() {
      return Math.min(port.clientWidth / natW, port.clientHeight / natH, 1) || 1;
    }
    function apply(s) {
      scale = Math.max(MIN, Math.min(MAX, s));
      img.style.width = Math.round(natW * scale) + "px";
      img.style.height = Math.round(natH * scale) + "px";
      label.textContent = Math.round(scale * 100) + "%";
    }
    function fit() {
      fitted = true; apply(fitScale()); port.scrollLeft = port.scrollTop = 0;
    }
    function fitWidth() {  // the first view: as wide as the box, so labels are as large as the whole width allows
      fitted = false; apply(Math.min(port.clientWidth / natW, 1)); port.scrollLeft = port.scrollTop = 0;
    }
    // zoom to s keeping the diagram point under (px, py), port-relative, where it is
    function zoomAt(s, px, py) {
      var old = scale, cx = (port.scrollLeft + px - img.offsetLeft) / old, cy = (port.scrollTop + py - img.offsetTop) / old;
      fitted = false; apply(s);
      port.scrollLeft = cx * scale + img.offsetLeft - px;
      port.scrollTop = cy * scale + img.offsetTop - py;
    }
    function mid() { return [port.clientWidth / 2, port.clientHeight / 2]; }
    function by(f, px, py) { var m = mid(); zoomAt(scale * f, px == null ? m[0] : px, py == null ? m[1] : py); }

    function start() {
      natW = img.naturalWidth; natH = img.naturalHeight;
      if (!natW || !natH) return;  // not decodable: leave the plain figure
      root.classList.add("viewer--on"); bar.hidden = false;
      if (!document.fullscreenEnabled && fullBtn) fullBtn.hidden = true;
      fitWidth();
    }
    if (img.complete && img.naturalWidth) start(); else img.addEventListener("load", start, { once: true });

    bar.addEventListener("click", function (e) {
      var b = e.target.closest("button[data-act]"); if (!b) return;
      var a = b.getAttribute("data-act");
      if (a === "in") by(STEP); else if (a === "out") by(1 / STEP); else if (a === "fit") fit(); else if (a === "one") zoomAt(1, mid()[0], mid()[1]);
      else if (a === "full") { if (document.fullscreenElement) document.exitFullscreen(); else { var q = root.requestFullscreen(); if (q && q.catch) q.catch(function () {}); } }
    });
    document.addEventListener("fullscreenchange", function () {
      var on = document.fullscreenElement === root;
      if (fullBtn) { fullBtn.setAttribute("aria-pressed", on ? "true" : "false"); fullBtn.textContent = on ? "Exit full screen" : "Full screen"; }
      if (natW && fitted) fit();
    });
    window.addEventListener("resize", function () { if (natW && fitted) fit(); });

    port.addEventListener("wheel", function (e) {
      // plain wheel zooms only once the viewer has focus, so the page never gets stuck under the pointer
      if (!natW || !(e.ctrlKey || e.metaKey || document.activeElement === port || document.fullscreenElement === root)) return;
      e.preventDefault();
      var r = port.getBoundingClientRect();
      zoomAt(scale * Math.exp(-e.deltaY * (e.deltaMode === 1 ? 0.05 : 0.0015) * (e.ctrlKey ? 3 : 1)), e.clientX - r.left, e.clientY - r.top);
    }, { passive: false });

    port.addEventListener("keydown", function (e) {
      if (!natW || e.altKey || e.ctrlKey || e.metaKey) return;
      var k = e.key, d = 80, h = true;
      if (k === "+" || k === "=") by(STEP); else if (k === "-" || k === "_") by(1 / STEP); else if (k === "0") fit(); else if (k === "1") zoomAt(1, mid()[0], mid()[1]);
      else if (k === "ArrowLeft") port.scrollLeft -= d; else if (k === "ArrowRight") port.scrollLeft += d;
      else if (k === "ArrowUp") port.scrollTop -= d; else if (k === "ArrowDown") port.scrollTop += d;
      else h = false;
      if (h) e.preventDefault();
    });

    function span() { var a = Array.from(ptrs.values()); return Math.hypot(a[0].x - a[1].x, a[0].y - a[1].y); }
    port.addEventListener("pointerdown", function (e) {
      if (!natW || (e.pointerType === "mouse" && e.button !== 0)) return;
      ptrs.set(e.pointerId, { x: e.clientX, y: e.clientY });
      port.setPointerCapture(e.pointerId); port.classList.add("is-dragging");
      if (ptrs.size === 2) pinch = span();
    });
    port.addEventListener("pointermove", function (e) {
      var p = ptrs.get(e.pointerId); if (!p) return;
      if (ptrs.size === 2) {
        p.x = e.clientX; p.y = e.clientY;
        var s = span(), a = Array.from(ptrs.values()), r = port.getBoundingClientRect();
        if (pinch) zoomAt(scale * s / pinch, (a[0].x + a[1].x) / 2 - r.left, (a[0].y + a[1].y) / 2 - r.top);
        pinch = s;
      } else {
        port.scrollLeft -= e.clientX - p.x; port.scrollTop -= e.clientY - p.y;
        p.x = e.clientX; p.y = e.clientY;
      }
    });
    function up(e) { ptrs.delete(e.pointerId); pinch = 0; if (!ptrs.size) port.classList.remove("is-dragging"); }
    port.addEventListener("pointerup", up); port.addEventListener("pointercancel", up);
  }

  function init(scope) {
    (scope || document).querySelectorAll("[data-viewer]:not([data-ready])").forEach(function (el) {
      el.setAttribute("data-ready", ""); setup(el);
    });
  }
  init();
  document.addEventListener("htmx:load", function (e) { init(e.target); });  // the scoped-view panel arrives by HTMX
})();
