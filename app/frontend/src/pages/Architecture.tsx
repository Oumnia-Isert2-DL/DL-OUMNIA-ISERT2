import { useEffect, useState } from "react";
import { Card, PageTitle } from "../components/UI";
import { MapView } from "../components/MapView";
const diagrams = [
  ["architecture", "Model architecture"],
  ["workflow", "Segmentation workflow"],
  ["toolchain", "Development toolchain"],
];
export function Architecture() {
  const [index, choose] = useState(0),
    [dims, setDims] = useState<[number, number]>([1, 1]),
    [error, setError] = useState("");
  const [name] = diagrams[index],
    base = "/api/diagrams/" + name + "/";
  useEffect(() => {
    let live = true;
    setError("");
    const im = new Image();
    im.onload = () => {
      if (live) setDims([im.naturalWidth, im.naturalHeight]);
    };
    im.onerror = () => live && setError("Could not load the original diagram.");
    im.src = base + "svg";
    return () => {
      live = false;
    };
  }, [base]);
  return (
    <>
      <PageTitle title="Architecture" />
      <div className="tab-strip">
        {diagrams.map((d, i) => (
          <button
            aria-pressed={index === i}
            key={d[0]}
            onClick={() => choose(i)}
          >
            {d[1]}
          </button>
        ))}
      </div>
      <Card
        title={diagrams[index][1]}
        tools={
          <div className="links">
            {index < 2 && <a href={base + "xml?download=true"}>Original XML</a>}
            <a href={base + "svg?download=true"}>Download SVG</a>
          </div>
        }
      >
        {error && <p role="alert">{error}</p>}
        <MapView
          key={name}
          width={dims[0]}
          height={dims[1]}
          label={diagrams[index][1]}
        >
          <image href={base + "svg"} width={dims[0]} height={dims[1]} />
        </MapView>
      </Card>
    </>
  );
}
