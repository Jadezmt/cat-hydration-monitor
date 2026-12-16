// Keyboard and span marking for the blind label page.
//
//   1-4    choose Drinking / Sniffing / Other / No cat (the last three save at once)
//   [ ]    mark the first / last drinking frame at the current frame
//   Enter  save a drinking label      Esc  cancel it
//   S      skip                       B    back to the last one labelled
//
// The server swaps in the next card after each save (HTMX), so everything
// here looks the form up afresh instead of holding on to elements.
(function () {
  "use strict";

  function form() { return document.querySelector("[data-label-form]"); }
  function playerOf(f) {
    var root = f.querySelector("[data-player]");
    return root && root.poloPlayer && root.poloPlayer.show ? root.poloPlayer : null;
  }
  function value(input) { return input.value === "" ? null : parseFloat(input.value); }

  function refresh(f) {
    var start = value(f.querySelector("[data-start]"));
    var end = value(f.querySelector("[data-end]"));
    f.querySelector("[data-start-out]").textContent = start === null ? "not marked" : start.toFixed(1) + " s";
    f.querySelector("[data-end-out]").textContent = end === null ? "not marked" : end.toFixed(1) + " s";
    var hint = f.querySelector("[data-span-hint]");
    var save = f.querySelector("[data-save]");
    var half = (start === null) !== (end === null);
    var backwards = start !== null && end !== null && end < start;
    save.disabled = half || backwards;
    hint.textContent = backwards ? "The last drinking frame is before the first one. Mark them again."
      : half ? "Mark the other end too, or cancel."
      : start === null ? "Without marks, only \"drinking\" is saved and the whole clip counts as the drink."
      : "Drinking for " + (end - start).toFixed(1) + " s. Press Enter to save.";
    var api = playerOf(f);
    if (api) api.setSpan(start, end);
  }

  function openDrinking(f) {
    f.querySelector("[data-span-panel]").hidden = false;
    f.querySelectorAll("[data-choice]").forEach(function (b) {
      b.classList.toggle("is-on", b.dataset.choice === "drinking");
    });
    refresh(f);
  }
  function closeDrinking(f) {
    f.querySelector("[data-span-panel]").hidden = true;
    f.querySelector("[data-start]").value = "";
    f.querySelector("[data-end]").value = "";
    f.querySelectorAll("[data-choice]").forEach(function (b) { b.classList.remove("is-on"); });
    var api = playerOf(f);
    if (api) api.setSpan(null, null);
  }
  function mark(f, which) {
    var api = playerOf(f);
    if (!api) return;
    api.pause();
    f.querySelector(which === "start" ? "[data-start]" : "[data-end]").value = api.time();
    refresh(f);
  }
  function drinkingOpen(f) { return !f.querySelector("[data-span-panel]").hidden; }

  document.addEventListener("click", function (event) {
    var f = form();
    if (!f) return;
    var choice = event.target.closest("[data-choice]");
    if (choice && choice.dataset.choice === "drinking") {
      event.preventDefault();             // drinking needs its span first; the others submit as they are
      openDrinking(f);
      return;
    }
    var marker = event.target.closest("[data-mark]");
    if (marker) { mark(f, marker.dataset.mark); return; }
    if (event.target.closest("[data-cancel]")) closeDrinking(f);
  });

  document.addEventListener("keydown", function (event) {
    var f = form();
    if (!f || event.altKey || event.ctrlKey || event.metaKey) return;
    var key = event.key.length === 1 ? event.key.toLowerCase() : event.key;
    var choices = { "1": "drinking", "2": "sniffing", "3": "other", "4": "no_cat" };
    if (choices[key]) {
      event.preventDefault();
      f.querySelector('[data-choice="' + choices[key] + '"]').click();
    } else if (key === "[" && drinkingOpen(f)) { event.preventDefault(); mark(f, "start"); }
    else if (key === "]" && drinkingOpen(f)) { event.preventDefault(); mark(f, "end"); }
    else if (key === "Enter" && drinkingOpen(f)) {
      event.preventDefault();
      var save = f.querySelector("[data-save]");
      if (!save.disabled) save.click();
    } else if (key === "Escape" && drinkingOpen(f)) { closeDrinking(f); }
    else if (key === "s") { var skip = f.querySelector("[data-skip]"); if (skip) { event.preventDefault(); skip.click(); } }
    else if (key === "b") { var back = f.querySelector("[data-back]"); if (back) { event.preventDefault(); back.click(); } }
  });

  // A card reopened with "Back" may already carry a drinking span: show it.
  function restore() {
    var f = form();
    if (f && f.querySelector("[data-start]").value !== "") openDrinking(f);
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", restore);
  else restore();
  document.addEventListener("htmx:afterSettle", restore);
})();
