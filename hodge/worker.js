// Runs gap_weights.find_all_simples in Pyodide (Python compiled to WebAssembly),
// off the main thread so the page stays responsive during long searches.

const PYODIDE_URL = "https://cdn.jsdelivr.net/pyodide/v0.29.5/full/";
importScripts(PYODIDE_URL + "pyodide.js");

const RUNNER = `
import io, json, contextlib
import gap_weights

_buf = io.StringIO()
with contextlib.redirect_stdout(_buf):
    _summary = gap_weights.find_all_simples(hodgeNums=[int(h) for h in HODGE], weight=int(WEIGHT))

_rows = []
for _family, _cochars in _summary.items():
    for _hw, _res in _cochars:
        for _x in _res:
            _rows.append({
                "family": _family,
                "hw": [int(v) for v in _hw],
                "real_form": _x["real_form"],
                "b": [int(v) for v in _x["b"]],
                "b_bourbaki": [int(v) for v in _x.get("b_bourbaki", _x["b"])],
            })
json.dumps({"text": _buf.getvalue(), "results": _rows})
`;

const ready = (async () => {
  const pyodide = await loadPyodide({ indexURL: PYODIDE_URL });
  const src = await (await fetch("gap_weights.py", { cache: "no-cache" })).text();
  pyodide.FS.writeFile("/home/pyodide/gap_weights.py", src);
  pyodide.runPython("import sys; sys.path.insert(0, '/home/pyodide')");
  return pyodide;
})();

ready.then(
  () => postMessage({ type: "ready" }),
  (err) => postMessage({ type: "error", message: "Could not load Python: " + err })
);

onmessage = async (event) => {
  const { weight, hodge } = event.data;
  try {
    const pyodide = await ready;
    pyodide.globals.set("WEIGHT", weight);
    pyodide.globals.set("HODGE", pyodide.toPy(hodge));
    const t0 = performance.now();
    const json = pyodide.runPython(RUNNER);
    const seconds = (performance.now() - t0) / 1000;
    postMessage({ type: "result", seconds, ...JSON.parse(json) });
  } catch (err) {
    postMessage({ type: "error", message: String(err) });
  }
};
