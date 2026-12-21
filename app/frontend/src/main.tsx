import React, { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Activity,
  Blocks,
  ChartNoAxesCombined,
  ChevronRight,
  Cpu,
  Database,
  Grid2x2,
  Building2,
  ScanEye,
  RadioTower,
  Layers3,
  LayoutDashboard,
  PanelLeftClose,
  PanelLeftOpen,
  ScanLine,
} from "lucide-react";
import {
  api,
  fromHash,
  go,
  pages,
  type Health,
  type Science,
  type Status,
} from "./data";
import { GeometryProvider } from "./components/Geometry";
import { Heights } from "./pages/Heights";
import { Home } from "./pages/Home";
import { Placement } from "./pages/Placement";
import { Los } from "./pages/Los";
import { Workspace } from "./pages/Workspace";
import { Dataset } from "./pages/Dataset";
import { Density } from "./pages/Density";
import { Architecture } from "./pages/Architecture";
import { Analytics } from "./pages/Analytics";
import "@fontsource/inter/latin-400.css";
import "@fontsource/inter/latin-500.css";
import "@fontsource/inter/latin-600.css";
import "@fontsource/inter/latin-700.css";
import "@fontsource/ibm-plex-mono/latin-400.css";
import "./studio.css";
import "./analysis.css";

const icons = [
  LayoutDashboard,
  ScanLine,
  Grid2x2,
  Building2,
  ScanEye,
  RadioTower,
  Database,
  ChartNoAxesCombined,
  Blocks,
];
function App() {
  const [page, setPage] = useState(fromHash),
    [closed, setClosed] = useState(
      () => localStorage.getItem("studio-nav") === "closed",
    );
  const [data, setData] = useState<Science>(),
    [health, setHealth] = useState<Health>(),
    [error, setError] = useState("");
  const [attempt, retry] = useState(0);
  useEffect(() => {
    const fn = () => {
      setPage(fromHash());
      window.scrollTo(0, 0);
    };
    window.addEventListener("hashchange", fn);
    return () => window.removeEventListener("hashchange", fn);
  }, []);
  useEffect(() => {
    let live = true;
    setError("");
    Promise.all([api<Science>("science"), api<Health>("health")])
      .then(([d, h]) => {
        if (live) {
          setData(d);
          setHealth(h);
        }
      })
      .catch((e) => {
        if (live) setError(e.message);
      });
    return () => {
      live = false;
    };
  }, [attempt]);
  const [scene, setScene] = useState<Status | null>(null);
  const toggle = () => {
    setClosed(!closed);
    localStorage.setItem("studio-nav", closed ? "open" : "closed");
  };
  return (
    <div className={"shell " + (closed ? "collapsed" : "")}>
      <aside>
        <div className="brand">
          <div className="logo">
            <Layers3 />
          </div>
          <span>
            <b>5G Planning</b>
            <small>STUDIO</small>
          </span>
        </div>
        <div className="nav-label">WORKSPACE</div>
        <nav>
          {pages.map((p, i) => {
            const Icon = icons[i];
            return (
              <button
                title={p}
                key={p}
                className={p === page ? "selected" : ""}
                aria-current={p === page ? "page" : undefined}
                onClick={() => go(p)}
              >
                <Icon size={18} />
                <span>{p}</span>
              </button>
            );
          })}
        </nav>
        <div className="sidebar-foot">
          <div className="engine">
            <Cpu size={17} />
            <div>
              <b>Model status</b>
              <small>
                <i className={health?.available ? "dot" : "dot dim"} />
                {health?.available
                  ? "Ready"
                  : health
                    ? "Model unavailable"
                    : "Connecting"}
              </small>
            </div>
          </div>
          <button className="collapse" onClick={toggle} title="Toggle sidebar">
            {closed ? (
              <PanelLeftOpen size={17} />
            ) : (
              <PanelLeftClose size={17} />
            )}
            <span>Collapse sidebar</span>
          </button>
        </div>
      </aside>
      <div className="main">
        <header>
          <div className="crumb">
            <Layers3 size={16} /> Studio <ChevronRight size={13} />
            <b>{page}</b>
          </div>
          <div className="header-meta">
            <span>App {health?.app_version ?? "V3.0.3"}</span>
            <i />
            <span className="model-tag">
              <Activity size={13} /> Model {health?.model ?? "V2.1"}
            </span>
          </div>
        </header>
        <main>
          {error ? (
            <div role="alert" className="error">
              {error}{" "}
              <button onClick={() => retry(attempt + 1)}>Reconnect</button>
            </div>
          ) : !data || !health ? (
            <p className="notice">Connecting…</p>
          ) : (
            <>
              {health.error && <p className="error">{health.error}</p>}
              {page === "Home" && <Home />}
              <div hidden={page !== "Segmentation"}>
                <Workspace
                  data={data}
                  health={health}
                  onScene={setScene}
                  active={page === "Segmentation"}
                />
              </div>
              {page === "Dataset" && <Dataset data={data} />}{" "}
              {page === "Obstacle Density" && <Density state={scene} />}
              <GeometryProvider
                key={scene?.image.id ?? "empty"}
                reference={!!scene?.image.reference_available}
              >
                {page === "Building Height Estimation" && (
                  <Heights state={scene} />
                )}
                <div hidden={page !== "Antenna Placement"}>
                  <Placement
                    state={scene}
                    active={page === "Antenna Placement"}
                  />
                </div>
                {page === "Line of Sight" && <Los state={scene} />}
              </GeometryProvider>
              {page === "Analytics" && <Analytics data={data} />}{" "}
              {page === "Architecture" && <Architecture />}
            </>
          )}
        </main>
      </div>
    </div>
  );
}
createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
);
