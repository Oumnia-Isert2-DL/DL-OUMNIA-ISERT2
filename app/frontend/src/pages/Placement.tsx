import { useState } from "react";
import { Download, RadioTower } from "lucide-react";
import { api, go, sceneURL, type Status } from "../data";
import { Card, PageTitle } from "../components/UI";
import { MapView } from "../components/MapView";

type Site = {
  x: number;
  y: number;
  effective_tx_m: number;
  center_source: "paved_barycenter" | "image_center";
  distance_px: number;
  roof_clearance_px: number;
};
type Result = {
  recommendation: Site | null;
  message: string | null;
  map: string | null;
};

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
            : undefined
        }
      />
      {state?.stage === "complete" && state.result ? (
        <Workspace key={state.image.id} state={state} />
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

function Workspace({ state }: { state: Status }) {
  const im = state.image,
    base = sceneURL(im.id);
  const [result, setResult] = useState<Result | null>(null);
  const [busy, setBusy] = useState(false),
    [error, setError] = useState("");
  const site = result?.recommendation;
  async function run() {
    setBusy(true);
    setError("");
    setResult(null);
    try {
      setResult(await api<Result>("scenes/" + im.id + "/placement/view"));
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }
  return (
    <div className="geo-layout rooftop">
      <Card
        title="Estimated obstacle clearance"
        detail="Assumed roofs 15 m · Mount 10 m"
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
          {result?.map && (
            <image
              aria-label="Full-image obstacle clearance"
              href={result.map}
              width={im.width}
              height={im.height}
              opacity={0.5}
              className="pixel"
            />
          )}
        </MapView>
      </Card>
      <Card
        title="Rooftop recommendation"
        detail="Geometric recommendation · RF coverage unverified"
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
        {result?.message && <p role="status">{result.message}</p>}
        {site && (
          <>
            <div className="kpi-strip">
              <div>
                <small>Recommended position (x, y)</small>
                <strong>
                  ({site.x}, {site.y})
                </strong>
              </div>
              <div>
                <small>Effective antenna height</small>
                <strong>{site.effective_tx_m} m</strong>
              </div>
              <div>
                <small>
                  {site.center_source === "paved_barycenter"
                    ? "Distance to paved barycenter"
                    : "Distance to image center"}
                </small>
                <strong>{site.distance_px.toFixed(2)} px</strong>
              </div>
              <div>
                <small>Roof edge clearance</small>
                <strong>{site.roof_clearance_px.toFixed(2)} px</strong>
              </div>
            </div>
            <p className="height-note">
              {site.center_source === "paved_barycenter"
                ? "Paved pixels represent the service area."
                : "No paved pixels. Using the image center."}{" "}
              Green marks surfaces below the antenna.
            </p>
            <div className="links">
              {["png", "csv", "json", "zip"].map((k) => (
                <a key={k} href={base + "/placement/" + k} download>
                  <Download size={14} />
                  {k.toUpperCase()}
                </a>
              ))}
            </div>
          </>
        )}
      </Card>
    </div>
  );
}
