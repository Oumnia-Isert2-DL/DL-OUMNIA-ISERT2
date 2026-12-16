import { useState } from "react";
import { Crosshair, Download } from "lucide-react";
import { Card, PageTitle } from "../components/UI";
import { MapView } from "../components/MapView";
import { fmt, go, sceneURL, shortNames, type Status } from "../data";
type Point = [number, number];
type Analysis = {
  observer: Point;
  radius: number;
  step: number;
  estimated: boolean;
  rays: number;
  evaluated: number;
  unevaluated: number;
  seconds: number;
  map: string;
  classes: { name: string; pixels: number; percent: number | null }[];
};
type Ray = {
  path: Point[];
  target: Point;
  encountered: number[];
  classification: string;
};
const legend = [
  "Potentially clear",
  "Vegetation-affected",
  "Building-obstructed",
  "Not evaluated",
];
const colors = ["#2ba970", "#efae3f", "#d74c4e", "#626f81"];
export function Los({ state }: { state: Status | null }) {
  return (
    <>
      <PageTitle
        title="Probable LoS — 2D Geometric Analysis"
        detail={
          state?.result
            ? state.image.filename +
              " · " +
              state.image.width +
              " × " +
              state.image.height +
              " px"
            : "Native-resolution semantic ray tracing"
        }
      />
      {state?.result && state.stage === "complete" ? (
        <Workspace key={state.image.id} state={state} />
      ) : (
        <div className="density-empty">
          <Crosshair />
          <h2>Segment an image to trace visibility</h2>
          <button className="primary" onClick={() => go("Segmentation")}>
            Open segmentation
          </button>
        </div>
      )}
    </>
  );
}
function Workspace({ state }: { state: Status }) {
  const { image: im } = state,
    base = sceneURL(im.id);
  const [result, R] = useState<Analysis | null>(null),
    [ray, P] = useState<Ray | null>(null),
    [origin, O] = useState<Point | null>(null),
    [radius, Q] = useState("128"),
    [step, S] = useState("8"),
    [opacity, A] = useState(0.65),
    [layer, L] = useState("Semantic mask"),
    [tool, T] = useState("Place observer"),
    [busy, B] = useState(false),
    [error, E] = useState(""),
    [resetKey, K] = useState(0);
  const valid =
    Number.isInteger(+radius) &&
    +radius >= 1 &&
    +radius <= 4096 &&
    Number.isInteger(+step) &&
    +step >= 1 &&
    +step <= 256;
  const query = (p: Point, r: number, s: number) =>
    new URLSearchParams({
      x: String(p[0]),
      y: String(p[1]),
      radius: String(r),
      step: String(s),
    }).toString();
  async function fetchData<T>(kind: string, params: string): Promise<T> {
    const response = await fetch(base + "/los/" + kind + "?" + params);
    const body = await response.json();
    if (!response.ok)
      throw Error(
        typeof body.detail === "string"
          ? body.detail
          : "Invalid analysis parameters.",
      );
    return body;
  }
  async function run(p: Point) {
    if (!valid || busy) return;
    B(true);
    E("");
    P(null);
    R(null);
    O(null);
    try {
      const a = await fetchData<Analysis>("view", query(p, +radius, +step));
      R(a);
      O(p);
      L("LoS overlay");
      T("Inspect target");
    } catch (e) {
      E((e as Error).message);
      T("Place observer");
    } finally {
      B(false);
    }
  }
  async function pick(x: number, y: number) {
    const p: Point = [Math.floor(x), Math.floor(y)];
    if (busy || x < 0 || y < 0 || x >= im.width || y >= im.height) return;
    if (tool === "Place observer" || !result) {
      await run(p);
      return;
    }
    B(true);
    E("");
    P(null);
    try {
      P(
        await fetchData<Ray>(
          "ray",
          query(result.observer, result.radius, result.step) +
            "&tx=" +
            p[0] +
            "&ty=" +
            p[1],
        ),
      );
    } catch (e) {
      E((e as Error).message);
    } finally {
      B(false);
    }
  }
  function invalidate() {
    R(null);
    P(null);
    E("");
    T("Place observer");
  }
  function reset() {
    invalidate();
    O(null);
    Q("128");
    S("8");
    A(0.65);
    L("Semantic mask");
    K(resetKey + 1);
  }
  const exportQuery = result
    ? query(result.observer, result.radius, result.step) + "&opacity=" + opacity
    : "";
  return (
    <>
      <div className="controls">
        <label>
          Map layer
          <select value={layer} onChange={(e) => L(e.target.value)}>
            {["Original RGB", "Semantic mask", "LoS overlay", "LoS map"].map(
              (v) => (
                <option key={v} disabled={v.startsWith("LoS") && !result}>
                  {v}
                </option>
              ),
            )}
          </select>
        </label>
        <label>
          Radius (px)
          <input
            type="number"
            min="1"
            max="4096"
            value={radius}
            disabled={busy}
            onChange={(e) => {
              Q(e.target.value);
              invalidate();
              L("Semantic mask");
            }}
          />
        </label>
        <label>
          Sampling step (px)
          <input
            type="number"
            min="1"
            max="256"
            value={step}
            disabled={busy}
            onChange={(e) => {
              S(e.target.value);
              invalidate();
              L("Semantic mask");
            }}
          />
        </label>
        <button
          disabled={busy || !origin || !valid}
          onClick={() => origin && run(origin)}
        >
          Recalculate
        </button>
        <button disabled={busy} onClick={reset}>
          Reset analysis
        </button>
      </div>
      {!valid && (
        <p role="alert">
          Use integer radius 1–4096 px and sampling step 1–256 px.
        </p>
      )}
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      <div className="geo-layout">
        <Card
          title="Visibility map"
          detail={
            busy
              ? "Tracing native pixels…"
              : tool === "Place observer"
                ? "Click a gray paved pixel to place or move the observer."
                : "Click a target inside the circle to trace its exact path."
          }
          tools={
            <div className="links">
              {["Place observer", "Inspect target"].map((t) => (
                <button
                  key={t}
                  aria-pressed={t === tool}
                  disabled={busy || (!result && t === "Inspect target")}
                  onClick={() => T(t)}
                >
                  {t}
                </button>
              ))}
            </div>
          }
        >
          <MapView
            key={resetKey}
            width={im.width}
            height={im.height}
            label="Interactive LoS map"
            select={pick}
          >
            <image
              className="pixel"
              href={
                layer === "Semantic mask"
                  ? base + "/exports/color?download=false"
                  : base + "/original"
              }
              width={im.width}
              height={im.height}
            />
            {result && layer.startsWith("LoS") && (
              <image
                className="pixel"
                href={result.map}
                width={im.width}
                height={im.height}
                opacity={layer === "LoS map" ? 1 : opacity}
              />
            )}
            {origin && (
              <>
                <circle
                  cx={origin[0] + 0.5}
                  cy={origin[1] + 0.5}
                  r={Number(radius) || 1}
                  stroke="white"
                  strokeDasharray="5 4"
                  fill="none"
                  vectorEffect="non-scaling-stroke"
                />
                <circle
                  cx={origin[0] + 0.5}
                  cy={origin[1] + 0.5}
                  r="3"
                  fill="#70dfff"
                  stroke="#092533"
                  vectorEffect="non-scaling-stroke"
                />
              </>
            )}
            {ray && origin && (
              <>
                <path
                  d={ray.path.map(([x, y]) => `M${x} ${y}h1v1h-1z`).join("")}
                  fill="white"
                />
                <line
                  x1={origin[0] + 0.5}
                  y1={origin[1] + 0.5}
                  x2={ray.target[0] + 0.5}
                  y2={ray.target[1] + 0.5}
                  stroke="#72dfff"
                  strokeWidth="1.5"
                  vectorEffect="non-scaling-stroke"
                />
                <circle
                  cx={ray.target[0] + 0.5}
                  cy={ray.target[1] + 0.5}
                  r="3"
                  fill="white"
                  stroke="#122738"
                />
              </>
            )}
          </MapView>
          <div className="controls small">
            <label>
              Overlay opacity
              <input
                type="range"
                min="0"
                max="1"
                step=".05"
                value={opacity}
                onChange={(e) => A(+e.target.value)}
              />
            </label>
          </div>
          <div className="los-legend">
            {legend.map((v, i) => (
              <span key={v}>
                <i style={{ background: colors[i] }} />
                {v}
              </span>
            ))}
          </div>
        </Card>
        <Card
          title="Ray analysis"
          detail={
            origin
              ? "Observer (" + origin.join(", ") + ")"
              : "Awaiting a paved observation point"
          }
        >
          {result && (
            <>
              <h3>
                {result.estimated ? "Estimated grid" : "Pixel-exact rays"}
              </h3>
              <p>
                {result.step} px sampling · {result.radius} px radius ·{" "}
                {(result.seconds * 1000).toFixed(1)} ms
              </p>
              <table>
                <thead>
                  <tr>
                    <th>Path class</th>
                    <th>Pixels</th>
                    <th>Share</th>
                  </tr>
                </thead>
                <tbody>
                  {result.classes.map((c) => (
                    <tr key={c.name}>
                      <td>{c.name}</td>
                      <td>{fmt(c.pixels)}</td>
                      <td>
                        {c.percent == null ? "—" : c.percent.toFixed(2) + "%"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <small>
                {fmt(result.evaluated)} evaluated pixels · {fmt(result.rays)}{" "}
                sampled targets
              </small>
            </>
          )}
          {ray && (
            <div className="ray-info">
              <h3>{ray.classification}</h3>
              <p>
                Exact ray to ({ray.target.join(", ")}) · {ray.path.length}{" "}
                touched pixels
              </p>
              <p>
                Encountered{" "}
                {ray.encountered.map((k) => shortNames[k]).join(", ")}
              </p>
            </div>
          )}
        </Card>
      </div>
      {result && (
        <Card title="Export analysis">
          <div className="links">
            {["map", "overlay", "csv", "json", "zip"].map((k) => (
              <a key={k} href={base + "/los/" + k + "?" + exportQuery} download>
                <Download size={14} />
                {k === "map"
                  ? "LoS PNG"
                  : k === "overlay"
                    ? "Overlay PNG"
                    : k.toUpperCase()}
              </a>
            ))}
          </div>
        </Card>
      )}
      <details className="card" open>
        <summary>Interpretation and references</summary>
        <p>
          Rays include touched corners and target pixels. A building blocks the
          path. Vegetation combines grass and trees. Sampled blocks estimate
          visibility between rays. Percentages use evaluated pixels inside the
          radius.
        </p>
        <p>
          RGB supplies no obstacle height, antenna or terrain elevation, or
          frequency-dependent propagation data. The map cannot establish 3D LoS,
          Fresnel clearance, signal strength, coverage, RSRP, SINR or measured
          attenuation.
        </p>
        <div className="links">
          <a href="https://www.itu.int/rec/R-REC-P.1410-6-202308-I/en">
            ITU-R P.1410-6 · Building blockage
          </a>
          <a href="https://www.itu.int/rec/R-REC-P.833-10-202109-I/en">
            ITU-R P.833-10 · Vegetation attenuation
          </a>
        </div>
      </details>
    </>
  );
}
