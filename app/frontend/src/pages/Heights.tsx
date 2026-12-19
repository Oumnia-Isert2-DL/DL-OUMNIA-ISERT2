import { useEffect, useState } from "react";
import { Building2, Download } from "lucide-react";
import { api, go, sceneURL, type Status } from "../data";
import { Card, PageTitle } from "../components/UI";
import { MapView } from "../components/MapView";

type Building = {
  id: number;
  relative_index: number;
  length_px: number;
  bounds: number[];
};
type Survey = {
  estimated: number;
  buildings: Building[];
  roofs: string;
  shadows: string;
};
const legend = [
  ["< 25", "#2fc0c1"],
  ["25–<50", "#3f86ee"],
  ["50–<75", "#a178f2"],
  ["75–100", "#f4a346"],
  ["Detected shadow", "#fdcf4d"],
];

export function Heights({ state }: { state: Status | null }) {
  return (
    <>
      <PageTitle
        title="Building height estimation"
        detail={state?.image.filename}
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
    [error, setError] = useState("");
  const [layer, setLayer] = useState("Combined");
  const [attempt, retry] = useState(0);
  useEffect(() => {
    let live = true;
    setPending(true);
    setError("");
    inspect(null);
    setData(null);
    const id = window.setTimeout(() => {
      api<Survey>(path + "view")
        .then((r) => {
          if (live) {
            setData(r);
            inspect(r.buildings[0] ?? null);
          }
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
      if (row) inspect(row);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setPending(false);
    }
  }
  const selected = building?.bounds;
  const available = !!data?.buildings.length;
  const exports = data && (
    <div className="links">
      {["png", "csv", "json", "zip"].map((k) => (
        <a key={k} href={base + "/heights/" + k} download>
          <Download size={14} />
          {k.toUpperCase()}
        </a>
      ))}
    </div>
  );
  return (
    <>
      {pending && !data && <p role="status">Detecting shadows…</p>}
      {error && (
        <p role="alert">
          {error} <button onClick={() => retry(attempt + 1)}>Retry</button>
        </p>
      )}
      <div className={"geo-layout" + (available ? "" : " single-map")}>
        <Card
          title={available ? "Relative height and shadows" : "Original image"}
          tools={
            available ? (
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
            ) : (
              exports
            )
          }
        >
          {data && !available && (
            <p role="status" className="shadow-empty">
              No reliable building shadows detected.
            </p>
          )}
          <MapView
            width={im.width}
            height={im.height}
            label="Building height map"
            select={available ? pick : undefined}
          >
            <image
              href={base + "/original"}
              width={im.width}
              height={im.height}
            />
            {available &&
              data &&
              (layer === "Combined" || layer === "Detected shadows") && (
                <image
                  aria-label="Detected shadow layer"
                  href={data.shadows}
                  className="pixel"
                  width={im.width}
                  height={im.height}
                />
              )}
            {available &&
              data &&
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
          {available && layer !== "Original RGB" && (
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
        {data && building && (
          <Card title="Building inspection" cls="building-info">
            <label>
              Building ID
              <select
                aria-label="Inspect building"
                value={building.id}
                onChange={(e) =>
                  inspect(
                    data.buildings.find(
                      (b) => b.id === Number(e.target.value),
                    ) ?? building,
                  )
                }
              >
                {data.buildings.map((b) => (
                  <option key={b.id} value={b.id}>
                    #{b.id}
                  </option>
                ))}
              </select>
            </label>
            <div className="kpi-strip">
              <div>
                <small>Relative height index</small>
                <strong>{building.relative_index.toFixed(1)} / 100</strong>
              </div>
              <div>
                <small>Shadow length</small>
                <strong>{building.length_px.toFixed(2)} px</strong>
              </div>
            </div>
            {exports}
          </Card>
        )}
      </div>
    </>
  );
}
