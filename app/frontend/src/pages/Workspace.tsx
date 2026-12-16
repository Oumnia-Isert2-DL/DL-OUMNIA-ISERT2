import { useEffect, useRef, useState } from "react";
import {
  ArrowRight,
  CheckCircle2,
  Download,
  FileImage,
  FolderOpen,
  ImagePlus,
  Layers3,
  LoaderCircle,
  Play,
  RotateCcw,
  ScanLine,
  UploadCloud,
} from "lucide-react";
import {
  api,
  go,
  fmt,
  sceneURL,
  shortNames,
  titles,
  type Health,
  type ImageInfo,
  type Science,
  type Status,
} from "../data";
import { Card, Legend, Notice, PageTitle } from "../components/UI";
import { Inspector } from "../components/Inspector";

const sessionKey = "studio.current.scene";
const downloads = [
  ["raw", "Class-index PNG"],
  ["color", "Color mask PNG"],
  ["overlay", "Overlay PNG"],
  ["csv", "Statistics CSV"],
  ["json", "Metadata JSON"],
  ["zip", "Download all (.zip)"],
];
export function Workspace({
  data,
  health,
  active,
  onScene,
}: {
  data: Science;
  health: Health;
  active: boolean;
  onScene: (s: Status | null) => void;
}) {
  const [state, set] = useState<Status | null>(null),
    [action, setAction] = useState(""),
    [err, setErr] = useState(""),
    [drop, hover] = useState(false);
  const [opacity, setOpacity] = useState(0.45),
    [visible, setVisible] = useState(7),
    [start, timer] = useState(0),
    [now, tick] = useState(0);
  const picker = useRef<HTMLInputElement>(null),
    poll = useRef(0);
  const running =
    !!state && ["queued", "predicting", "summarizing"].includes(state.stage);
  const busy = !!action || running;
  useEffect(() => {
    let live = true,
      revision = 0;
    async function refresh() {
      const ticket = ++revision;
      try {
        const active = await api<Status | null>("active");
        if (live && ticket === revision) {
          set(active);
          setErr("");
        }
      } catch (e) {
        if (live) setErr((e as Error).message);
      }
    }
    const changed = (e: StorageEvent) => {
      if (e.key === sessionKey) void refresh();
    };
    void refresh();
    window.addEventListener("focus", refresh);
    window.addEventListener("storage", changed);
    return () => {
      live = false;
      window.removeEventListener("focus", refresh);
      window.removeEventListener("storage", changed);
    };
  }, []);
  useEffect(() => {
    if (!running || !state) return;
    let closed = false;
    const id = state.image.id;
    async function check() {
      try {
        const s = await api<Status>("scenes/" + id);
        if (closed) return;
        set(s);
        tick(Date.now());
        if (!["error", "complete"].includes(s.stage))
          poll.current = window.setTimeout(check, 250);
      } catch (e) {
        if (!closed) {
          setErr(String(e));
          poll.current = window.setTimeout(check, 1500);
        }
      }
    }
    poll.current = window.setTimeout(check, 150);
    return () => {
      closed = true;
      clearTimeout(poll.current);
    };
  }, [running, state?.image.id]);
  useEffect(() => onScene(state), [state, onScene]);
  async function load(file?: File) {
    if (busy) return;
    setErr("");
    if (file && file.size > 12 * 1024 ** 2) {
      setErr("Maximum file size is 12 MiB.");
      return;
    }
    setAction("Validating image");
    try {
      const im = await api<ImageInfo>(
        file ? "scenes?filename=" + encodeURIComponent(file.name) : "demo",
        { method: "POST", body: file },
      );
      localStorage.setItem(sessionKey, im.id);
      set(await api<Status>("scenes/" + im.id));
      setOpacity(0.45);
      setVisible(7);
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setAction("");
      if (picker.current) picker.current.value = "";
    }
  }
  async function reset() {
    if (!state || busy) return;
    setAction("Resetting");
    try {
      await api("scenes/" + state.image.id, { method: "DELETE" });
      localStorage.removeItem(sessionKey);
      set(null);
      setErr("");
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setAction("");
    }
  }
  async function run() {
    if (!state || busy) return;
    setErr("");
    setAction("Starting");
    timer(Date.now());
    tick(Date.now());
    try {
      set(
        await api<Status>("scenes/" + state.image.id + "/run", {
          method: "POST",
        }),
      );
      localStorage.setItem(sessionKey, state.image.id + "-" + Date.now());
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setAction("");
    }
  }
  const im = state?.image,
    res = state?.result;
  const open = () => picker.current?.click();
  return (
    <>
      <PageTitle
        title={titles.Segmentation[0]}
        detail={titles.Segmentation[1]}
      />
      <input
        ref={picker}
        type="file"
        aria-label="Upload aerial image"
        accept=".png,.jpg,.jpeg"
        hidden
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) void load(f);
        }}
      />
      {err && (
        <div role="alert" className="error">
          {err}
        </div>
      )}
      {!im ? (
        <div className="columns workspace-empty">
          <Card
            title="Source image"
            detail="Choose a local aerial photograph to analyze."
          >
            <div
              className={"dropzone " + (drop ? "dragged" : "")}
              onDragOver={(e) => {
                e.preventDefault();
                hover(true);
              }}
              onDragLeave={() => hover(false)}
              onDrop={(e) => {
                e.preventDefault();
                hover(false);
                const f = e.dataTransfer.files[0];
                if (f) void load(f);
              }}
            >
              <div className="upload-icon">
                <UploadCloud />
              </div>
              <h2>Drop an aerial image here</h2>
              <p>PNG or JPEG · up to 12 MiB and 4 MP</p>
              <button className="primary" disabled={busy} onClick={open}>
                <FolderOpen size={16} />
                Choose image
              </button>
            </div>
          </Card>
          <Card
            title="Try a Potsdam image"
            detail="Run the model on a genuine training tile."
          >
            <img
              className="demo-img"
              src="/api/demo-image"
              alt="Potsdam aerial demo tile"
            />
            <div className="demo-info">
              <b>Scene {data.demo.scene}</b>
              <span className="mono">512 × 512 RGB</span>
            </div>
            <button disabled={busy} onClick={() => load()}>
              Use demo image <ArrowRight size={15} />
            </button>
          </Card>
        </div>
      ) : (
        <section className="card input-summary">
          <img
            src={sceneURL(im.id) + "/original"}
            alt="Original upload thumbnail"
          />
          <div>
            <small className="eyebrow">SOURCE IMAGE</small>
            <h3>{im.filename}</h3>
            <p>
              {im.width} × {im.height} px · {(im.bytes / 1024).toFixed(0)} KiB
            </p>
          </div>
          <div className="actions">
            <button disabled={busy} onClick={open}>
              <ImagePlus />
              Replace
            </button>
            <button
              className="icon-btn"
              disabled={busy}
              onClick={reset}
              aria-label="Reset workspace"
            >
              <RotateCcw />
            </button>
            <button
              className="primary"
              disabled={busy || !health.available}
              onClick={run}
            >
              <Play />
              {res ? "Run again" : "Run segmentation"}
            </button>
          </div>
        </section>
      )}
      {(action || running) && (
        <div role="status" className="progress">
          <LoaderCircle className="spin" size={18} />
          {action ||
            {
              queued: "Queued",
              predicting: "Predicting and stitching tiles",
              summarizing: "Computing class statistics",
            }[state!.stage as "queued"]}
          {running && (
            <>
              <progress value={state!.tiles_done} max={state!.tiles_total} />
              <span>
                {state!.tiles_done} / {state!.tiles_total} tiles{" "}
                {start > 0
                  ? " · " + Math.max(0, (now - start) / 1000).toFixed(1) + " s"
                  : ""}
              </span>
            </>
          )}
        </div>
      )}
      {state?.error && <p className="error">{state.error}</p>}
      {im && !res && (
        <Card
          title="Original image"
          detail="Native raster · preview fitted to the viewport"
        >
          <img
            className="original-preview"
            src={sceneURL(im.id) + "/original"}
            alt="Uploaded RGB preview"
          />
        </Card>
      )}
      {res && im && active && (
        <>
          <div className="success">
            <CheckCircle2 size={15} /> Segmentation complete{" "}
            <span>
              {res.seconds.toFixed(2)} s · {state?.tiles_total} tiles ·{" "}
              {res.device.toUpperCase()}
            </span>
          </div>
          <button
            className="primary density-action"
            onClick={() => go("Obstacle Density")}
          >
            Analyze Obstacle Density <ArrowRight size={16} />
          </button>
          <button
            className="primary density-action"
            onClick={() => go("Line of Sight")}
          >
            Analyze line of sight
          </button>
          <Inspector
            key={im.id}
            image={im}
            data={data}
            opacity={opacity}
            visible={visible}
            setOpacity={setOpacity}
            setVisible={setVisible}
          />
          <div className="columns">
            <Card
              title="Land-cover distribution"
              detail="Share of pixels assigned to each predicted class."
            >
              <div className="distribution">
                <div
                  className="donut"
                  style={{
                    background:
                      "conic-gradient(" +
                      res.classes
                        .map(
                          (_, i) =>
                            data.contract.target_colors[i] +
                            " " +
                            res.classes
                              .slice(0, i)
                              .reduce((s, k) => s + k.percent, 0) +
                            "% " +
                            res.classes
                              .slice(0, i + 1)
                              .reduce((s, k) => s + k.percent, 0) +
                            "%",
                        )
                        .join(",") +
                      ")",
                  }}
                >
                  <div>
                    <strong>{fmt(res.pixels)}</strong>
                    <small>PIXELS</small>
                  </div>
                </div>
                <div className="dist-list">
                  {res.classes.map((c) => (
                    <div key={c.id}>
                      <span>
                        {shortNames[c.id]} <b>{c.percent.toFixed(2)}%</b>
                      </span>
                      <div className="track">
                        <i
                          style={{
                            width: c.percent + "%",
                            background: data.contract.target_colors[c.id],
                          }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              </div>
              <table>
                <thead>
                  <tr>
                    <th>Class</th>
                    <th>Pixels</th>
                    <th>Share</th>
                  </tr>
                </thead>
                <tbody>
                  {res.classes.map((c) => (
                    <tr key={c.id}>
                      <td>{c.name}</td>
                      <td>{fmt(c.pixels)}</td>
                      <td>{c.percent.toFixed(2)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </Card>
            <Card
              title="Export results"
              detail={
                "Original resolution · " +
                im.width +
                " × " +
                im.height +
                " · model " +
                res.model
              }
            >
              <div className="export-list">
                {downloads.map(([k, label]) => (
                  <a
                    className={k === "zip" ? "primary" : ""}
                    key={k}
                    href={
                      sceneURL(im.id) +
                      "/exports/" +
                      k +
                      "?opacity=" +
                      opacity +
                      "&visible=" +
                      visible
                    }
                    download
                  >
                    <Download size={16} />
                    {label}
                  </a>
                ))}
              </div>
              <p className="muted">
                The overlay uses your visible classes and opacity. The raw and
                color masks include all predicted classes.
              </p>
            </Card>
          </div>
        </>
      )}
      {!im && (
        <Card title="Inference pipeline">
          <div className="steps">
            {[
              [FileImage, "Validate RGB"],
              [ScanLine, "Predict 128 × 128 tiles"],
              [LayersIcon, "Reconstruct mask"],
              [Download, "Export results"],
            ].map(([Icon, text]) => {
              const I = Icon as typeof FileImage;
              return (
                <div key={String(text)}>
                  <I size={18} />
                  <h3>{String(text)}</h3>
                </div>
              );
            })}
          </div>
          <Legend data={data} />
        </Card>
      )}
      <Notice>
        External-image results describe predicted land cover. Accuracy requires
        a matching annotation; RF coverage requires separate propagation
        modelling.
      </Notice>
    </>
  );
}
const LayersIcon = Layers3;
