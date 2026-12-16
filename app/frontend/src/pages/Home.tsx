import {
  ArrowUpRight,
  ScanLine,
  Grid2x2,
  ScanEye,
  ChartNoAxesCombined,
  Database,
  Blocks,
  RadioTower,
  Building2,
  GitCompareArrows,
  LockKeyhole,
} from "lucide-react";
import { go, type Page } from "../data";
const services = [
  ["Apply Segmentation", "Segmentation", ScanLine],
  ["Obstacle Density", "Obstacle Density", Grid2x2],
  ["Line of Sight", "Line of Sight", ScanEye],
  ["Analytics", "Analytics", ChartNoAxesCombined],
  ["Dataset", "Dataset", Database],
  ["Architecture", "Architecture", Blocks],
  ["Antenna Placement", null, RadioTower],
  ["Building Height Estimation", null, Building2],
  ["Architecture Comparison", null, GitCompareArrows],
] as const;
export function Home() {
  return (
    <section className="launcher" aria-label="Studio services">
      {services.map(([name, page, Icon], i) => (
        <button
          key={name}
          className={"service theme-" + i}
          disabled={!page}
          onClick={() => page && go(page as Page)}
        >
          <span className="launch-icon">
            <Icon size={36} strokeWidth={1.5} />
          </span>
          {page ? (
            <ArrowUpRight className="service-arrow" />
          ) : (
            <span className="service-arrow">
              <LockKeyhole size={12} /> Unavailable
            </span>
          )}
          <strong>{name}</strong>
        </button>
      ))}
    </section>
  );
}
