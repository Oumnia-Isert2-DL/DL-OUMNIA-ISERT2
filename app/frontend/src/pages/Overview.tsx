import {
  ArrowRight,
  Box,
  Crosshair,
  Layers3,
  LocateFixed,
  MapPin,
  ScanLine,
  Target,
} from "lucide-react";
import {
  Comparison,
  Card,
  Metric,
  PageTitle,
  SourceLink,
} from "../components/UI";
import { fmt, go, pct, titles, type Science } from "../data";
export function Overview({ data }: { data: Science }) {
  const r = data.reports["v2.1"];
  return (
    <>
      <PageTitle
        title={titles.Overview[0]}
        detail="Model performance, benchmark evidence and live inference in one workspace."
      />
      <section className="hero">
        <div className="hero-map" />
        <div className="hero-shade" />
        <div className="hero-content">
          <span className="hero-kicker">
            <ScanLine size={15} /> AERIAL IMAGE ANALYSIS
          </span>
          <h2>
            Land-cover segmentation
            <br />
            for <em>5G planning.</em>
          </h2>
          <p>
            Map buildings, vegetation and paved surfaces from aerial imagery to
            describe the land cover around candidate radio sites.
          </p>
          <button className="primary" onClick={() => go("Segmentation")}>
            Open segmentation workspace <ArrowRight size={16} />
          </button>
        </div>
        <div className="hero-target" aria-hidden="true">
          <Crosshair />
        </div>
        <span className="geo">
          <MapPin size={13} /> Potsdam, Germany <b>/</b> Scene 5_12
        </span>
      </section>
      <div className="metrics">
        <Metric
          label="Test mean IoU"
          value={(r.miou * 100).toFixed(2)}
          suffix="%"
          detail={
            "+" +
            ((r.miou - data.reports.v1.miou) * 100).toFixed(2) +
            " pp over baseline"
          }
          icon={<Target />}
        />
        <Metric
          label="Pixel accuracy"
          value={(r.pixel_accuracy * 100).toFixed(2)}
          suffix="%"
          detail="Held-out Test partition"
          icon={<LocateFixed />}
        />
        <Metric
          label="Validation mIoU"
          value={(r.validation_miou * 100).toFixed(2)}
          suffix="%"
          detail={"Selected at epoch " + r.epoch}
          icon={<Layers3 />}
        />
        <Metric
          label="Model parameters"
          value={(data.parameters.total / 1e6).toFixed(2)}
          suffix="M"
          detail="VGG16-BN + U-Net"
          icon={<Box />}
        />
      </div>
      <div className="columns">
        <Card
          title="Benchmark comparison"
          detail="Intersection over union on held-out Potsdam scenes."
          tools={<SourceLink href="#analytics">Results</SourceLink>}
        >
          <Comparison data={data} />
        </Card>
        <Card
          title="Obstacle density"
          detail="Explore building and vegetation occupancy in a configurable grid."
        >
          <div className="overview-density">
            <div className="grid-preview" aria-hidden="true" />
            <div>
              <h3>Inspect a segmented scene</h3>
              <p>
                Compare zones, inspect class counts and export a density map.
              </p>
              <button onClick={() => go("Obstacle Density")}>
                Open density workspace <ArrowRight size={14} />
              </button>
            </div>
          </div>
        </Card>
      </div>
      <Card
        title="Evaluation scope"
        detail="Benchmark scores measure agreement with annotated Potsdam masks. External imagery has no measured accuracy."
      >
        <div className="facts">
          {[
            ["Training epochs", data.epochs],
            ["Selected checkpoint", "Epoch " + r.epoch],
            ["Original Test images", fmt(r.pairs)],
            ["Evaluated crops", fmt(r.crops)],
            ["Test mIoU", pct(r.miou, 4)],
            ["Test pixel accuracy", pct(r.pixel_accuracy, 4)],
            ["Validation mIoU", pct(r.validation_miou, 4)],
            ["Parameters", fmt(data.parameters.total)],
          ].map(([k, v]) => (
            <div key={k}>
              <small>{k}</small>
              <b>{v}</b>
            </div>
          ))}
        </div>
      </Card>
    </>
  );
}
