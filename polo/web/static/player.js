// The frame player: steps through the frames of one event.
//
// Markup comes from the `player` macro in templates/_macros.html. Each player
// exposes a small API on its root element as `element.poloPlayer`, and fires a
// "player:frame" event when the frame changes; label.js uses both.
(function () {
  "use strict";

  var PLAYBACK_FPS = 6; // frames are captured at 2 per second, so this is 3x speed

  function init(root) {
    if (root.poloPlayer) return;
    var frames = JSON.parse(root.dataset.frames || "[]");
    var img = root.querySelector("[data-img]");
    var scrub = root.querySelector("[data-scrub]");
    var api = { frames: frames, index: 0 };
    root.poloPlayer = api;
    if (!frames.length || !img) return;

    var clock = root.querySelector("[data-clock]");
    var pos = root.querySelector("[data-pos]");
    var flag = root.querySelector("[data-flag]");
    var spanBar = root.querySelector("[data-span]");
    var iconPlay = root.querySelector("[data-icon-play]");
    var iconPause = root.querySelector("[data-icon-pause]");
    var timer = null;
    var span = null;

    // Load the frames ahead of time so scrubbing does not flicker. One at a
    // time, in order: the Pi serves them from an SD card.
    var loaded = [];
    (function preload(i) {
      if (i >= frames.length || !document.body.contains(root)) return;
      var image = new Image();
      image.onload = image.onerror = function () { preload(i + 1); };
      image.src = frames[i].src;
      loaded.push(image);
    })(1);

    function drawSpan() {
      if (!spanBar) return;
      var last = frames[frames.length - 1].t || 1;
      if (!span || span[0] === null || span[1] === null) { spanBar.hidden = true; return; }
      spanBar.hidden = false;
      spanBar.style.left = (100 * span[0] / last) + "%";
      spanBar.style.width = Math.max(100 * (span[1] - span[0]) / last, 1) + "%";
    }

    api.show = function (i) {
      i = Math.max(0, Math.min(frames.length - 1, i));
      api.index = i;
      img.src = frames[i].src;
      if (scrub) scrub.value = i;
      if (clock) clock.textContent = frames[i].t.toFixed(1) + " s";
      if (pos) pos.textContent = (i + 1) + " / " + frames.length;
      if (flag) {
        flag.hidden = !(span && span[0] !== null && span[1] !== null &&
                        frames[i].t >= span[0] - 1e-6 && frames[i].t <= span[1] + 1e-6);
      }
      root.dispatchEvent(new CustomEvent("player:frame", { bubbles: true, detail: { index: i, t: frames[i].t } }));
    };
    api.time = function () { return frames[api.index].t; };
    api.setSpan = function (start, end) { span = [start, end]; drawSpan(); api.show(api.index); };
    api.pause = function () {
      if (timer) { clearInterval(timer); timer = null; }
      if (iconPlay) { iconPlay.hidden = false; iconPause.hidden = true; }
    };
    api.play = function () {
      if (timer) return;
      if (api.index >= frames.length - 1) api.show(0);
      if (iconPlay) { iconPlay.hidden = true; iconPause.hidden = false; }
      timer = setInterval(function () {
        if (!document.body.contains(root)) { clearInterval(timer); return; }
        if (api.index >= frames.length - 1) { api.pause(); return; }
        api.show(api.index + 1);
      }, 1000 / PLAYBACK_FPS);
    };
    api.toggle = function () { if (timer) api.pause(); else api.play(); };
    api.step = function (by) { api.pause(); api.show(api.index + by); };

    var on = function (selector, handler) {
      var el = root.querySelector(selector);
      if (el) el.addEventListener("click", handler);
    };
    on("[data-prev]", function () { api.step(-1); });
    on("[data-next]", function () { api.step(1); });
    on("[data-play]", function () { api.toggle(); });
    if (scrub) scrub.addEventListener("input", function () { api.pause(); api.show(parseInt(scrub.value, 10)); });

    if (root.dataset.spanStart !== undefined && root.dataset.spanEnd !== undefined) {
      span = [parseFloat(root.dataset.spanStart), parseFloat(root.dataset.spanEnd)];
    }
    drawSpan();
    api.show(0);
    if (root.hasAttribute("data-autoplay") &&
        !window.matchMedia("(prefers-reduced-motion: reduce)").matches) api.play();
  }

  function initAll(scope) {
    (scope || document).querySelectorAll("[data-player]").forEach(init);
  }

  // "All frames" grids: clicking a thumbnail jumps the player above it there.
  document.addEventListener("click", function (event) {
    var button = event.target.closest("[data-goto]");
    if (!button) return;
    var card = button.closest(".card");
    var root = card && card.querySelector("[data-player]");
    if (root && root.poloPlayer && root.poloPlayer.show) {
      root.poloPlayer.pause();
      root.poloPlayer.show(parseInt(button.dataset.goto, 10));
      root.scrollIntoView({ block: "nearest", behavior: "smooth" });
    }
  });

  // Keyboard, for the one player on the page marked data-keys.
  document.addEventListener("keydown", function (event) {
    if (event.altKey || event.ctrlKey || event.metaKey) return;
    var tag = (event.target.tagName || "").toLowerCase();
    if (tag === "textarea" || tag === "select" || (tag === "input" && event.target.type !== "range")) return;
    var root = document.querySelector("[data-player][data-keys]");
    var api = root && root.poloPlayer;
    if (!api || !api.show) return;
    if (event.key === "ArrowLeft") { api.step(-1); event.preventDefault(); }
    else if (event.key === "ArrowRight") { api.step(1); event.preventDefault(); }
    else if (event.key === " " && tag !== "button" && tag !== "a") { api.toggle(); event.preventDefault(); }
  });

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", function () { initAll(); });
  else initAll();
  document.addEventListener("htmx:afterSwap", function (event) { initAll(event.target.parentNode || document); });
  window.poloInitPlayers = initAll;
})();
