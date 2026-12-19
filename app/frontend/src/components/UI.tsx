import type { ReactNode } from "react";
import { ArrowUpRight, ScanLine } from "lucide-react";

import { pct, shortNames, type Science } from "../data";

export function Card({
  title,
  detail,
  tools,
  children,
  cls = "",
}: {
  title: string;
  detail?: string;
  tools?: ReactNode;
  children: ReactNode;
  cls?: string;
}) {
  return (
    <section className={"card " + cls}>
      <div className="card-head">
        <div>
          <h2>{title}</h2>
          {detail && <p>{detail}</p>}
        </div>
        {tools}
      </div>
      {children}
    </section>
  );
}
export function Legend({ data }: { data: Science }) {
  return (
    <div className="legend">
      {shortNames.map((n, i) => (
        <span key={n}>
          <i style={{ background: data.contract.target_colors[i] }} />
          {n}
        </span>
      ))}
    </div>
  );
}
export function Metric({
  label,
  value,
  suffix,
  detail,
  icon,
}: {
  label: string;
  value: string;
  suffix?: string;
  detail?: string;
  icon: ReactNode;
}) {
  return (
    <div className="metric">
      <div className="metric-head">
        {label}
        <span>{icon}</span>
      </div>
      <strong>
        {value}
        <small>{suffix}</small>
      </strong>
      {detail && <p>{detail}</p>}
    </div>
  );
}
export function Comparison({
  data,
  full = false,
}: {
  data: Science;
  full?: boolean;
}) {
  const a = data.reports.v1,
    b = data.reports["v2.1"];
  const rows: [string, number, number][] = [
    ["Mean IoU", a.miou, b.miou],
    ...data.contract.target_classes.map(
      (n, i) =>
        [shortNames[i], a.iou[n]!, b.iou[n]!] as [string, number, number],
    ),
  ];
  if (full) rows.push(["Pixel accuracy", a.pixel_accuracy, b.pixel_accuracy]);
  return (
    <>
      <div className="legend series">
        <span>
          <i className="base" />
          V1 baseline
        </span>
        <span>
          <i className="active" />
          V2.1 selected
        </span>
      </div>
      <div className="bench">
        {rows.map(([name, x, y]) => (
          <div className="bench-row" key={name}>
            <span>{name}</span>
            <div>
              {[x, y].map((v, i) => (
                <div key={i} className="bar-line">
                  <div
                    style={{ width: pct(v) }}
                    className={i ? "active" : "base"}
                  />
                  <b>{pct(v)}</b>
                </div>
              ))}
            </div>
          </div>
        ))}
      </div>
    </>
  );
}
export function SourceLink({
  children,
  href,
}: {
  children: ReactNode;
  href: string;
}) {
  return (
    <a className="link" href={href}>
      {children}
      <ArrowUpRight size={15} />
    </a>
  );
}
export function PageTitle({
  title,
  detail,
  children,
}: {
  title: string;
  detail?: string;
  children?: ReactNode;
}) {
  return (
    <div className="page-title">
      <div>
        <h1>{title}</h1>
        {detail && <p>{detail}</p>}
      </div>
      {children}
    </div>
  );
}
export function Notice({ children }: { children: ReactNode }) {
  return (
    <p className="notice">
      <ScanLine size={16} />
      <span>{children}</span>
    </p>
  );
}
