// The Cameras page: "Copy" buttons next to the token and the commands.
// The site is served over plain http on the home network, where the
// clipboard API is not available, so this selects the text and uses the
// older copy command; if that fails too, the text is left selected for the
// person to copy by hand.
(function () {
  "use strict";

  document.addEventListener("click", function (event) {
    var button = event.target.closest && event.target.closest("[data-copy]");
    if (!button) return;
    var source = document.querySelector(button.getAttribute("data-copy"));
    if (!source) return;

    var range = document.createRange();
    range.selectNodeContents(source);
    var selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);

    var done = function (ok) {
      if (ok) selection.removeAllRanges();
      var label = button.getAttribute("data-label") || button.textContent;
      button.setAttribute("data-label", label);
      button.textContent = ok ? "Copied" : "Selected";
      setTimeout(function () { button.textContent = label; }, 2000);
    };

    if (navigator.clipboard && window.isSecureContext) {
      navigator.clipboard.writeText(source.textContent).then(
        function () { done(true); }, function () { done(false); });
      return;
    }
    var ok = false;
    try { ok = document.execCommand("copy"); } catch (e) { ok = false; }
    done(ok);
  });
})();
