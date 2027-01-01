// Demo gallery: one floating tab per video. Without JavaScript every video stays visible.
document$.subscribe(function () {
  document.querySelectorAll(".avs-gallery").forEach(initGallery);
});

function initGallery(gallery) {
  const panels = Array.from(gallery.querySelectorAll(".avs-gallery__panel"));
  if (panels.length < 2 || gallery.dataset.galleryReady) return;
  gallery.dataset.galleryReady = "true";
  const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const bar = document.createElement("div");
  bar.className = "avs-gallery__tabs";
  bar.setAttribute("role", "tablist");
  bar.setAttribute("aria-label", gallery.dataset.label);
  const tabs = panels.map(function (panel) {
    const tab = document.createElement("button");
    tab.type = "button";
    tab.className = "avs-gallery__tab";
    tab.id = panel.id + "-tab";
    tab.textContent = panel.dataset.tab;
    tab.setAttribute("role", "tab");
    tab.setAttribute("aria-controls", panel.id);
    panel.setAttribute("role", "tabpanel");
    panel.setAttribute("aria-labelledby", tab.id);
    bar.appendChild(tab);
    return tab;
  });

  const select = function (chosen) {
    panels.forEach(function (panel, index) {
      const active = index === chosen;
      const video = panel.querySelector("video");
      panel.hidden = !active;
      tabs[index].setAttribute("aria-selected", String(active));
      tabs[index].tabIndex = active ? 0 : -1;
      if (!active) {
        video.pause();
      } else if (!still) {
        video.currentTime = 0;
        // A browser may refuse to play. The poster and the controls remain.
        video.play().catch(function () {});
      }
    });
    // Scroll only the tab bar, never the page.
    const tab = tabs[chosen];
    bar.scrollLeft = tab.offsetLeft - (bar.clientWidth - tab.offsetWidth) / 2;
  };

  tabs.forEach(function (tab, index) {
    tab.addEventListener("click", function () { select(index); });
    tab.addEventListener("keydown", function (event) {
      const last = tabs.length - 1;
      const next = {ArrowRight: index === last ? 0 : index + 1, ArrowLeft: index === 0 ? last : index - 1,
                    Home: 0, End: last}[event.key];
      if (next === undefined) return;
      event.preventDefault();
      select(next);
      tabs[next].focus();
    });
  });
  gallery.prepend(bar);
  const linked = panels.findIndex(function (panel) { return "#" + panel.id === window.location.hash; });
  select(Math.max(linked, 0));
}
