/* Patch frontier on map hover (trace 0). Ball patches are drawn here as
 * geodesic circles; collared Voronoi cells are requested from the server.
 * Must match inspector._geo_circle (72 points, closed, continuous lon). */
(function () {
  var R = 6371.0088;
  var lastKind = null;

  function mapDiv() {
    var el = document.getElementById("map");
    if (!el) return null;
    return el.classList.contains("js-plotly-plot")
      ? el : el.querySelector(".js-plotly-plot");
  }

  function geoCircle(lat0, lon0, rkm, n) {
    var d = rkm / R, la0 = lat0 * Math.PI / 180;
    var la = [], lo = [];
    for (var k = 0; k < n; k++) {
      var th = 2 * Math.PI * k / (n - 1);
      var a = Math.asin(Math.sin(la0) * Math.cos(d)
                        + Math.cos(la0) * Math.sin(d) * Math.cos(th));
      var dl = Math.atan2(Math.sin(th) * Math.sin(d) * Math.cos(la0),
                          Math.cos(d) - Math.sin(la0) * Math.sin(a));
      la.push(a * 180 / Math.PI);
      lo.push(lon0 + dl * 180 / Math.PI);
    }
    return [la, lo];
  }

  function setFrontier(update) {
    var gd = mapDiv();
    if (!gd || !window.Plotly || !gd.data || gd.data.length < 1) return;
    window.Plotly.restyle(gd, update, [0]);
  }

  window.tagadaGeoCircle = geoCircle;  // debug/test handle
  window.dash_clientside = Object.assign({}, window.dash_clientside);
  window.dash_clientside.tagada = Object.assign(
    {}, window.dash_clientside.tagada, {
      hoverFrontier: function (hov) {
        var nu = window.dash_clientside.no_update;
        var pt = hov && hov.points && hov.points[0];
        var cd = pt && pt.customdata;
        if (cd && cd[0] === "patch") {
          lastKind = cd[5] || "ball";
          if (lastKind === "ball" && cd[4] !== null && cd[4] !== undefined) {
            var c = geoCircle(+cd[2], +cd[3], +cd[4], 72);
            setFrontier({ lat: [c[0]], lon: [c[1]], mode: "lines" });
            return nu;
          }
          return { patch: cd[1], t: Date.now() };
        }
        setFrontier({ lat: [[]], lon: [[]] });
        if (lastKind !== null && lastKind !== "ball") {
          // supersede any in-flight member-points request (Dash drops the
          // older response) so a late answer cannot redraw a stale cell
          lastKind = null;
          return { patch: null, t: Date.now() };
        }
        return nu;
      }
    });
})();
