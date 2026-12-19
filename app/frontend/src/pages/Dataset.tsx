import { useState } from "react";
import { Box, Database as DbIcon, GitBranch, Maximize2 } from "lucide-react";
import { Card, Legend, Metric, PageTitle } from "../components/UI";
import { fmt, pct, type Science } from "../data";

const partNames: Record<string, string> = {
  train: "Training",
  val: "Validation",
  test: "Test",
  excluded: "Spatial buffer",
};
const partNotes: Record<string, string> = {
  train: "Weight optimization",
  val: "Monitoring and checkpoint selection",
  test: "Held-out quantitative evaluation",
  excluded: "Excluded from model development",
};
const partColors = ["#528bf1", "#69c1c3", "#b09ae0", "#65768e"];
export function Dataset({ data: d }: { data: Science }) {
  const [part, choose] = useState("train");
  const groups = Object.entries(d.partitions),
    total = groups.reduce((s, [, v]) => s + v.original_pairs, 0);
  return (
    <>
      <PageTitle title="Dataset" />
      <div className="dataset-banner">
        <div>
          <span className="eyebrow">ISPRS POTSDAM</span>
          <h2>Aerial imagery and labels</h2>
        </div>
      </div>
      <div className="metrics">
        <Metric label="Image-mask pairs" value={fmt(total)} icon={<DbIcon />} />
        <Metric label="Source tile" value="512 × 512" icon={<Maximize2 />} />
        <Metric label="Model patch" value="128 × 128" icon={<Box />} />
        <Metric
          label="Scene groups"
          value={String(groups.reduce((s, [, v]) => s + v.scene_count, 0))}
          icon={<GitBranch />}
        />
      </div>
      <div className="columns">
        <Card title="Scene-disjoint partition">
          <div className="stackbar">
            {groups.map(([k, v], i) => (
              <i
                key={k}
                style={{
                  width: pct(v.original_pairs / total),
                  background: partColors[i],
                }}
              />
            ))}
          </div>
          <table>
            <thead>
              <tr>
                <th>Partition</th>
                <th>Scenes</th>
                <th>Pairs</th>
              </tr>
            </thead>
            <tbody>
              {groups.map(([k, v], i) => (
                <tr key={k}>
                  <td>
                    <span
                      className="swatch"
                      style={{ background: partColors[i] }}
                    />
                    {partNames[k]}
                    <small>{partNotes[k]}</small>
                  </td>
                  <td>{v.scene_count}</td>
                  <td>{fmt(v.original_pairs)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Card>
        <Card title="Label contract">
          <div className="class-list">
            {[0, 1, 2, 255].map((id) => (
              <div key={id}>
                <b
                  className="class-id"
                  style={{
                    borderColor: d.contract.target_colors[id] || "#65768e",
                  }}
                >
                  {id}
                </b>
                <div>
                  <strong>{d.contract.target_classes[id] || "Ignore"}</strong>
                  <small>
                    {Object.entries(d.contract.target_mapping)
                      .filter(([, v]) => v === id)
                      .map(
                        ([k]) =>
                          k +
                          " " +
                          d.contract.raw_classes[k].replaceAll("_", " "),
                      )
                      .join(" · ")}
                    {id === 255 ? " · raw 0 / 255" : ""}
                  </small>
                </div>
              </div>
            ))}
          </div>
        </Card>
      </div>
      <Card
        title="Paired sample gallery"
        tools={
          <select
            aria-label="Sample partition"
            value={part}
            onChange={(e) => choose(e.target.value)}
          >
            {["train", "val", "test"].map((k) => (
              <option key={k} value={k}>
                {partNames[k]}
              </option>
            ))}
          </select>
        }
      >
        <img
          className="dataset-sample"
          src={"/api/dataset/" + part}
          alt={partNames[part] + " RGB, ground truth and overlay"}
        />
        <Legend data={d} />
      </Card>
    </>
  );
}
