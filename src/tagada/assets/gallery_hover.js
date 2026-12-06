/* Gallery thumbnails, client-side.
 * 1. Hovering a thumbnail (data-lat/data-lon) moves the map's trace 1
 *    ("pic-marker") to its location.
 * 2. Lazy loading: Dash's html.Img has no `loading` prop, so `data-src` is
 *    promoted to `src` with loading="lazy" when the element appears. */
(function () {
  function mapDiv() {
    var el = document.getElementById("map");
    if (!el) return null;
    return el.classList.contains("js-plotly-plot")
      ? el : el.querySelector(".js-plotly-plot");
  }

  function setMarker(lat, lon) {
    var gd = mapDiv();
    if (!gd || !window.Plotly || !gd.data || gd.data.length < 2) return;
    window.Plotly.restyle(gd, { lat: [lat], lon: [lon] }, [1]);
  }

  document.addEventListener("mouseover", function (e) {
    var t = e.target;
    if (t.tagName === "IMG" && t.dataset && t.dataset.lat !== undefined) {
      setMarker([parseFloat(t.dataset.lat)], [parseFloat(t.dataset.lon)]);
    }
  });

  document.addEventListener("mouseout", function (e) {
    var t = e.target;
    if (t.tagName === "IMG" && t.dataset && t.dataset.lat !== undefined) {
      setMarker([], []);
    }
  });

  function promote(img) {
    var u = img.getAttribute("data-src");
    if (u && img.getAttribute("src") !== u) {
      img.loading = "lazy";      // must be set BEFORE src to defer the fetch
      img.decoding = "async";
      img.setAttribute("src", u);
    }
  }

  function scan(node) {
    if (node.nodeType !== 1) return;
    if (node.tagName === "IMG") promote(node);
    else if (node.querySelectorAll) {
      node.querySelectorAll("img[data-src]").forEach(promote);
    }
  }

  new MutationObserver(function (muts) {
    muts.forEach(function (m) {
      if (m.type === "attributes") {
        if (m.target.tagName === "IMG") promote(m.target);
      } else {
        m.addedNodes.forEach(scan);
      }
    });
  }).observe(document.documentElement, {
    childList: true, subtree: true, attributes: true,
    attributeFilter: ["data-src"]
  });
  scan(document.documentElement);
})();
