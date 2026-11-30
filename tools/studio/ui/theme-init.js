/* Prevent flash of un-themed or wrong-language content under script-src 'self' CSP */
(() => {
  try {
    const saved = localStorage.getItem("omega-studio-color-scheme");
    if (saved === "light" || saved === "dark") {
      const m = document.querySelector('meta[name="color-scheme"]');
      if (m) m.setAttribute("content", saved);
    }
    const lang = localStorage.getItem("omega-studio-jargon-mode");
    document.documentElement.dataset.langMode = lang === "technical" ? "technical" : "plain";
  } catch (_) {
    document.documentElement.dataset.langMode = "plain";
  }
})();
