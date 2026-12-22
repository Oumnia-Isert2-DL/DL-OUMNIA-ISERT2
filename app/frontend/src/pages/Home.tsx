import {
  ArrowUpRight,
  ScanLine,
  Grid2x2,
  ScanEye,
  ChartNoAxesCombined,
  Blocks,
  RadioTower,
} from "lucide-react";
import { go } from "../data";
const services = [
  ["Apply Segmentation", "Segmentation", ScanLine],
  ["Obstacle Density", "Obstacle Density", Grid2x2],
  ["Line of Sight", "Line of Sight", ScanEye],
  ["Antenna Placement", "Antenna Placement", RadioTower],
  ["Analytics", "Analytics", ChartNoAxesCombined],
  ["Architecture", "Architecture", Blocks],
] as const;
export function Home() {
  return (
    <section className="launcher" aria-label="Studio services">
      {services.map(([name, page, Icon], i) => (
        <button
          key={name}
          className={"service theme-" + i}
          onClick={() => go(page)}
        >
          <span className="launch-icon">
            <Icon size={36} strokeWidth={1.5} />
          </span>
          <ArrowUpRight className="service-arrow" />
          <strong>{name}</strong>
        </button>
      ))}
    </section>
  );
}
