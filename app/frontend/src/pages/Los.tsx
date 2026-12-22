import { GeometryControls, useGeometry } from "../components/Geometry";
import { useEffect, useEffectEvent, useState } from "react";
import { Crosshair, Download } from "lucide-react";
import { Card, PageTitle } from "../components/UI";
import { MapView } from "../components/MapView";
import { fmt, go, sceneURL, type Status } from "../data";
type Point = [number, number];
type Analysis = {
  observer: Point;
  observer_base: "roof" | "ground";
  geometry: { building_height: number; receiver: number };
  effective_tx_m: number;
  radius: number;
  step: number;
  display_stride: number;
  rays: number;
  obstructed_fraction: number | null;
  clear_fraction: number | null;
  map: string;
};
type Ray = {
  path: Point[];
  target: Point;
  encountered: number[];
  classification: string;
  elevation?: {
    first_hit: {
      x: number;
      y: number;
      surface_m: number;
      ray_m: number;
    } | null;
  };
};
const legend = ["Clear", "Obstructed"];
const colors = ["#2ba970", "#d74c4e"];
export function Los({ state }: { state: Status | null }) {
  const { query } = useGeometry();
  return (
    <>
      <PageTitle
        title="Line of sight"
        detail={
          state?.result
            ? state.image.filename +
              " · " +
              state.image.width +
              " × " +
              state.image.height +
              " px"
            : undefined
        }
      />
      {state?.result && state.stage === "complete" ? (
        <>
          <p className="height-note">Height-aware · Assumed building heights</p>
          {!query && (
            <p className="error" role="alert">
              Enter each height above 0 and up to 1,000 m.
            </p>
          )}
          <Workspace state={state} geometry={query} />
        </>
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
function Workspace({ state, geometry }: { state: Status; geometry: string }) {
  const { settings } = useGeometry();
  const { image: im } = state,
    base = sceneURL(im.id);
  const [analysis, R] = useState<Analysis | null>(null),
    [inspection, P] = useState<Ray | null>(null),
    [usedGeometry, setUsedGeometry] = useState(""),
    [origin, O] = useState<Point | null>(null),
    [opacity, A] = useState(0.65),
    [layer, L] = useState("Semantic mask"),
    [tool, T] = useState("Place observer"),
    [busy, B] = useState(false),
    [error, E] = useState(""),
    [resetKey, K] = useState(0);
  // Keep the selected endpoints while editing, but never mix old results
  // or export links with a different set of heights.
  const result = geometry === usedGeometry ? analysis : null;
  const ray = result ? inspection : null;
  const query = (p: Point) =>
    new URLSearchParams({ x: String(p[0]), y: String(p[1]) }).toString() +
    "&" +
    geometry;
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
  const inspect = (observer: Point, target: Point) =>
    fetchData<Ray>(
      "ray",
      query(observer) + "&tx=" + target[0] + "&ty=" + target[1],
    );
  async function run(p: Point, target?: Point) {
    if (busy || !geometry) return;
    B(true);
    E("");
    P(null);
    R(null);
    try {
      const a = await fetchData<Analysis>("view", query(p));
      const updated = target ? await inspect(p, target) : null;
      setUsedGeometry(geometry);
      R(a);
      P(updated);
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
  // Changing the roof height also changes obstacles for a ground observer.
  // Wait for a valid, settled edit and keep the selected ray in sync.
  const buildingChanged =
    !!geometry &&
    !!analysis &&
    Number(settings.building_height) !== analysis.geometry.building_height;
  const refreshHeight = useEffectEvent(() => {
    if (origin && buildingChanged) void run(origin, inspection?.target);
  });
  useEffect(() => {
    if (busy || !buildingChanged) return;
    const timer = window.setTimeout(refreshHeight, 400);
    return () => window.clearTimeout(timer);
  }, [busy, buildingChanged, geometry]);

  async function pick(x: number, y: number) {
    const p: Point = [Math.floor(x), Math.floor(y)];
    if (busy || !geometry || x < 0 || y < 0 || x >= im.width || y >= im.height)
      return;
    if (tool === "Place observer" || !result) {
      await run(p, inspection?.target);
      return;
    }
    B(true);
    E("");
    P(null);
    try {
      P(await inspect(result.observer, p));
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
    A(0.65);
    L("Semantic mask");
    K(resetKey + 1);
  }
  const exportQuery = result
    ? query(result.observer) + "&opacity=" + opacity
    : "";
  return (
    <>
      <div className="controls vertical-settings">
        <GeometryControls />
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
        <button
          disabled={busy || !origin || !geometry}
          onClick={() => origin && run(origin, inspection?.target)}
        >
          Recalculate
        </button>
        <button disabled={busy} onClick={reset}>
          Reset analysis
        </button>
      </div>
      {geometry && analysis && !result && !buildingChanged && (
        <p role="status" className="height-note">
          Heights changed. Recalculate to update the map and selected ray.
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
              ? "Tracing rays…"
              : "Geometric visibility only · RF coverage unverified"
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
                aria-label="Visibility overlay"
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
              ? "Observer (" +
                origin.join(", ") +
                ")" +
                (result
                  ? result.observer_base === "roof"
                    ? " · Rooftop"
                    : " · Ground"
                  : "")
              : "Awaiting an observation point"
          }
        >
          {result && (
            <>
              <div className="ray-info">
                <p>
                  Tx: {Number(result.effective_tx_m.toPrecision(12))} m above
                  ground
                </p>
                <p>Rx: {result.geometry.receiver} m above ground</p>
              </div>
              <div className="ray-breakdown" aria-label="Sampled visibility">
                {result.rays ? (
                  <>
                    <p>
                      Clear rays ·{" "}
                      {((result.clear_fraction ?? 0) * 100).toFixed(1)}%
                    </p>
                    <p>
                      Obstructed rays ·{" "}
                      {((result.obstructed_fraction ?? 0) * 100).toFixed(1)}%
                    </p>
                    <small>
                      {fmt(result.rays)} sampled targets
                      {result.display_stride > 1 ? " · Approximate map" : ""}
                    </small>
                  </>
                ) : (
                  <p>No assessable targets.</p>
                )}
              </div>
            </>
          )}
          {ray && (
            <div className="ray-info">
              <h3>{ray.classification}</h3>
              {ray.elevation?.first_hit && (
                <p>
                  First obstruction ({ray.elevation.first_hit.x},{" "}
                  {ray.elevation.first_hit.y}) · Assumed height{" "}
                  {ray.elevation.first_hit.surface_m} m · Ray{" "}
                  {ray.elevation.first_hit.ray_m.toFixed(2)} m
                </p>
              )}
              <p>Exact ray to ({ray.target.join(", ")})</p>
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
    </>
  );
}
