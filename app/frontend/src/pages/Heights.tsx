import { useEffect, useState } from "react";
import { Building2, Download } from "lucide-react";
import { api, go, sceneURL, type Status } from "../data";
import { Card, PageTitle } from "../components/UI";
import { MapView } from "../components/MapView";

type Building = {
  id: number;
  relative_index: number | null;
  length_px: number | null;
  quality: string;
  profiles: number;
  bounds: number[];
};
type Survey = {
  estimated: number;
  unresolved: number;
  direction_deg: number | null;
  maximum_px: number | null;
  buildings: Building[];
  roofs: string;
  shadows: string;
};
const indexLabel = (v: number | null) =>
  v == null ? "Not evaluable" : v.toFixed(1) + " / 100";
const legend = [
  ["< 25", "#2fc0c1"],
  ["25–<50", "#3f86ee"],
  ["50–<75", "#a178f2"],
  ["75–100", "#f4a346"],
  ["Not evaluable", "#94a3b8"],
  ["Detected shadow", "#fdcf4d"],
];

export function Heights({ state }: { state: Status | null }) {
  return (
    <>
      <PageTitle
        title="Building height estimation"
        detail={state?.image.filename ?? "Shadow geometry"}
      />
      {state?.stage === "complete" && state.result ? (
        <Workspace key={state.image.id} state={state} />
      ) : (
        <div className="density-empty">
          <Building2 />
          <h2>Segment an image to inspect buildings</h2>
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
    path = "scenes/" + im.id + "/heights/",
    base = sceneURL(im.id);
  const [data, setData] = useState<Survey | null>(null),
    [building, inspect] = useState<Building | null>(null);
  const [pending, setPending] = useState(true),
    [error, setError] = useState(""),
    [selection, setSelection] = useState("");
  const [layer, setLayer] = useState("Combined");
  const [attempt, retry] = useState(0);
  useEffect(() => {
    let live = true;
    setPending(true);
    setError("");
    inspect(null);
    setSelection("");
    setData(null);
    const id = window.setTimeout(() => {
      api<Survey>(path + "view")
        .then((r) => {
          if (live) setData(r);
        })
        .catch((e) => {
          if (live) setError(e.message);
        })
        .finally(() => {
          if (live) setPending(false);
        });
    }, 0);
    return () => {
      live = false;
      window.clearTimeout(id);
    };
  }, [path, attempt]);
  async function pick(x: number, y: number) {
    if (pending || !data || x < 0 || y < 0 || x >= im.width || y >= im.height)
      return;
    setPending(true);
    setError("");
    try {
      const row = await api<Building | null>(
        path + "inspect?x=" + Math.floor(x) + "&y=" + Math.floor(y),
      );
      inspect(row);
      setSelection(row ? "" : "Select a colored roof.");
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setPending(false);
    }
  }
  const selected = building?.bounds;
  return (
    <>
      <p className="height-note">
        Relative height index · Longest reliable shadow = 100. Compare roofs
        only within this image under common lighting and approximately flat
        terrain.
      </p>
      {pending && !data && <p role="status">Detecting building shadows…</p>}
      {data && !data.estimated && (
        <p role="status">
          Building height estimation unavailable — no reliable building shadows
          detected.
        </p>
      )}
      {error && <button onClick={() => retry(attempt + 1)}>Retry</button>}
      {error && <p role="alert">{error}</p>}
      {data && (
        <div className="kpi-strip">
          {[
            ["Evaluable buildings", data.estimated],
            ["Non-evaluable buildings", data.unresolved],
            [
              "Direction from right ↻",
              data.direction_deg == null
                ? "—"
                : data.direction_deg.toFixed(1) + "°",
            ],
            [
              "Longest shadow",
              data.maximum_px == null
                ? "—"
                : data.maximum_px.toFixed(1) + " px",
            ],
          ].map(([name, v]) => (
            <div key={name}>
              <small>{name}</small>
              <strong>{v}</strong>
            </div>
          ))}
        </div>
      )}
      <div className="geo-layout">
        <Card
          title="Relative height and shadow map"
          tools={
            <select
              aria-label="Height map layer"
              value={layer}
              onChange={(e) => setLayer(e.target.value)}
            >
              {[
                "Combined",
                "Original RGB",
                "Relative height index",
                "Detected shadows",
              ].map((v) => (
                <option key={v}>{v}</option>
              ))}
            </select>
          }
        >
          <MapView
            width={im.width}
            height={im.height}
            label="Building height map"
            select={pick}
          >
            <image
              href={base + "/original"}
              width={im.width}
              height={im.height}
            />
            {data && (layer === "Combined" || layer === "Detected shadows") && (
              <image
                aria-label="Detected shadow layer"
                href={data.shadows}
                className="pixel"
                width={im.width}
                height={im.height}
              />
            )}
            {data &&
              (layer === "Combined" || layer === "Relative height index") && (
                <image
                  aria-label="Building height layer"
                  href={data.roofs}
                  className="pixel"
                  width={im.width}
                  height={im.height}
                />
              )}
            {selected && layer !== "Original RGB" && (
              <rect
                x={selected[0]}
                y={selected[1]}
                width={selected[2] - selected[0]}
                height={selected[3] - selected[1]}
                stroke="white"
                strokeDasharray="5 4"
                fill="none"
                vectorEffect="non-scaling-stroke"
              />
            )}
          </MapView>
          {layer !== "Original RGB" && (
            <div className="los-legend">
              {legend
                .filter(
                  ([name]) =>
                    layer === "Combined" ||
                    (layer === "Detected shadows") ===
                      (name === "Detected shadow"),
                )
                .map(([name, color]) => (
                  <span key={name}>
                    <i style={{ background: color }} />
                    {name}
                  </span>
                ))}
            </div>
          )}
        </Card>
        <Card
          title="Building inspection"
          detail={
            pending ? "Analyzing…" : selection || "Select a roof on the map."
          }
        >
          {data && data.buildings.length > 0 && (
            <label>
              Building{" "}
              <select
                aria-label="Inspect building"
                value={building?.id ?? ""}
                onChange={(e) => {
                  inspect(data.buildings[+e.target.value - 1] ?? null);
                  setSelection("");
                }}
              >
                <option value="">Select…</option>
                {data.buildings.map((b) => (
                  <option key={b.id} value={b.id}>
                    #{b.id} · {indexLabel(b.relative_index)}
                  </option>
                ))}
              </select>
            </label>
          )}
          {building && (
            <>
              <h3>Building #{building.id}</h3>
              <p>
                Relative height index · {indexLabel(building.relative_index)}
              </p>
              <p>
                Shadow length ·{" "}
                {building.length_px == null
                  ? "Unknown"
                  : building.length_px.toFixed(2) + " px"}
              </p>
              <p>
                {building.quality} · {building.profiles} accepted profiles
              </p>
            </>
          )}
          {data && !data.buildings.length && (
            <p>No filtered buildings in this scene.</p>
          )}
          <p>
            Dark pavement can resemble shadow. Clipping, overlap and
            inconsistent measurements leave roofs unresolved.
          </p>
          {data && (
            <div className="links">
              {["png", "csv", "json", "zip"].map((k) => (
                <a key={k} href={base + "/heights/" + k} download>
                  <Download size={14} />
                  {k.toUpperCase()}
                </a>
              ))}
            </div>
          )}
        </Card>
      </div>
    </>
  );
}
