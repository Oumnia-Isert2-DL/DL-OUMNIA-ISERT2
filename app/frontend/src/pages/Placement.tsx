import { GeometryControls, useGeometry } from "../components/Geometry";
import { useState } from "react";
import { Download, RadioTower } from "lucide-react";
import { api, go, sceneURL, type Status } from "../data";
import { Card, PageTitle } from "../components/UI";
import { MapView } from "../components/MapView";

type Site = {
  clear_rays: number;
  total_rays: number;
  obstructed_rays: number;
  unassessed_rays: number;
  obstructed_fraction: number;
  x: number;
  y: number;
  score: number;
  los_fraction: number;
};
type Result = {
  recommendation: Site | null;
  comparison_2d?: Site | null;
  geometry: { mode: string; source?: string };
  fallback_reason?: string;
  message: string | null;
  map: string | null;
  density_fraction: number;
};
const pct = (n: number) => (100 * n).toFixed(2) + "%";
const legend = [
  ["Clear", "#2ba970"],
  ["Obstructed", "#d74c4e"],
];

function AntennaMarker({
  site,
  left,
  top,
  right,
}: {
  site: Site;
  left: number;
  top: number;
  right: number;
}) {
  // Keep the tip on the exact pixel, even when the badge needs to flip or shift.
  const shift = Math.max(0, 24 - left) - Math.max(0, 24 - right);
  const below = top < 54;
  return (
    <g aria-label="Best rooftop antenna">
      <title>{`Recommended antenna (${site.x}, ${site.y})`}</title>
      <g transform={below ? "scale(1 -1)" : undefined}>
        <path
          className="antenna-pin"
          d={`M0 0 L${shift - 7} -11 h-5 a8 8 0 0 1 -8 -8 v-23 a8 8 0 0 1 8 -8 h24 a8 8 0 0 1 8 8 v23 a8 8 0 0 1 -8 8 h-5 Z`}
          stroke="white"
          strokeWidth="3"
          strokeLinejoin="round"
          fill="#095ce5"
        />
      </g>
      <RadioTower
        x={shift - 14}
        y={below ? 16.5 : -44.5}
        width={28}
        height={28}
        color="white"
      />
    </g>
  );
}

export function Placement({ state }: { state: Status | null }) {
  const vertical = !!state?.image.reference_available;
  const { query, valid } = useGeometry();
  return (
    <>
      <PageTitle
        title="Antenna placement"
        detail={
          state?.result
            ? state.image.filename +
              " · " +
              state.image.width +
              " × " +
              state.image.height +
              " px"
            : "Estimated 2D rooftop suitability"
        }
      />
      {state?.stage === "complete" && state.result ? (
        <>
          <GeometryControls reference={vertical} />
          {(!vertical || valid) && (
            <Workspace
              key={state.image.id + (vertical ? query : "")}
              state={state}
              geometry={vertical ? query : ""}
            />
          )}
        </>
      ) : (
        <div className="density-empty">
          <RadioTower />
          <h2>Segment an image to find a rooftop</h2>
          <button className="primary" onClick={() => go("Segmentation")}>
            Open segmentation
          </button>
        </div>
      )}
    </>
  );
}

function Workspace({ state, geometry }: { state: Status; geometry: string }) {
  const im = state.image,
    base = sceneURL(im.id);
  const [result, setResult] = useState<Result | null>(null);
  const [busy, setBusy] = useState(false),
    [error, setError] = useState("");
  const [showLos, setLos] = useState(true);
  const site = result?.recommendation;
  const suffix = "?" + (geometry || "mode=auto");
  const heightAware = result?.geometry.mode === "height";
  async function run() {
    setBusy(true);
    setError("");
    setResult(null);
    try {
      setResult(
        await api<Result>("scenes/" + im.id + "/placement/view" + suffix),
      );
      setLos(true);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }
  return (
    <div className="geo-layout rooftop">
      <Card
        title="Full-image line of sight"
        tools={
          site && (
            <label className="rooftop-toggle">
              <input
                type="checkbox"
                checked={showLos}
                onChange={(e) => setLos(e.target.checked)}
              />{" "}
              Show probable LoS
            </label>
          )
        }
      >
        <MapView
          width={im.width}
          height={im.height}
          key={site ? "placed" : "preview"}
          label="Rooftop placement map"
          marker={
            site
              ? {
                  x: site.x,
                  y: site.y,
                  render: (left, top, right) => (
                    <AntennaMarker
                      site={site}
                      left={left}
                      top={top}
                      right={right}
                    />
                  ),
                }
              : undefined
          }
        >
          <image
            href={base + "/original"}
            width={im.width}
            height={im.height}
          />
          {showLos && result?.map && (
            <image
              aria-label="Full-image probable LoS"
              href={result.map}
              width={im.width}
              height={im.height}
              opacity={0.5}
              className="pixel"
            />
          )}
        </MapView>
        {site && showLos && (
          <div className="los-legend">
            {legend.map(([label, color]) => (
              <span key={label}>
                <i style={{ background: color }} />
                {label}
              </span>
            ))}
          </div>
        )}
      </Card>
      <Card
        title="Rooftop recommendation"
        detail={
          result?.fallback_reason
            ? "2D fallback"
            : !result
              ? "Full-image analysis"
              : !heightAware
                ? "Estimated 2D geometry"
                : "Height-aware · ISPRS DSM + nDSM"
        }
      >
        <button className="primary" disabled={busy} onClick={run}>
          <RadioTower size={16} />
          {busy ? "Evaluating rooftops…" : "Run placement"}
        </button>
        {error && (
          <p role="alert" className="error">
            {error}
          </p>
        )}
        {result?.fallback_reason && (
          <p role="status">2D fallback · {result.fallback_reason}</p>
        )}
        {result?.message && <p role="status">{result.message}</p>}
        {site && (
          <>
            <div className="kpi-strip">
              <div>
                <small>Clear visibility</small>
                <strong>{pct(site.los_fraction)}</strong>
              </div>
              <div>
                <small>Weighted obstacle density</small>
                <strong>{pct(result.density_fraction)}</strong>
              </div>
              <div>
                <small>Suitability score</small>
                <strong>{site.score.toFixed(2)} / 100</strong>
              </div>
              <div>
                <small>Recommended position (x, y)</small>
                <strong>
                  ({site.x}, {site.y})
                </strong>
              </div>
            </div>
            <div className="ray-breakdown" aria-label="Placement ray breakdown">
              <p>
                Clear rays · {pct(site.los_fraction)}{" "}
                <span>{site.clear_rays}</span>
              </p>
              <p>
                Obstructed rays · {pct(site.obstructed_fraction)}{" "}
                <span>{site.obstructed_rays}</span>
              </p>
              <small>
                {site.clear_rays + site.obstructed_rays} assessed of{" "}
                {site.total_rays} outdoor targets
              </small>
            </div>
            {heightAware && (
              <>
                {result.comparison_2d && (
                  <table aria-label="Mode comparison">
                    <thead>
                      <tr>
                        <th>Mode</th>
                        <th>Visibility used</th>
                        <th>Score</th>
                      </tr>
                    </thead>
                    <tbody>
                      <tr>
                        <td>2D</td>
                        <td>{pct(result.comparison_2d.los_fraction)}</td>
                        <td>{result.comparison_2d.score.toFixed(2)}</td>
                      </tr>
                      <tr>
                        <td>Height-aware</td>
                        <td>{pct(site.los_fraction)}</td>
                        <td>{site.score.toFixed(2)}</td>
                      </tr>
                    </tbody>
                  </table>
                )}
              </>
            )}
            <div className="links">
              {["png", "csv", "json", "zip"].map((k) => (
                <a key={k} href={base + "/placement/" + k + suffix} download>
                  <Download size={14} />
                  {k.toUpperCase()}
                </a>
              ))}
            </div>
          </>
        )}
        <p>
          {heightAware
            ? "The initial host roof is ignored. Red requires a later intersection. This heuristic does not simulate diffraction or verify RF coverage."
            : "2D fallback uses building footprints only. Vegetation has no verified height. This is not RF coverage."}
        </p>
      </Card>
    </div>
  );
}
