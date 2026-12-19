// One-time render from the official diagrams.net viewer bundle, supplied as argv[2].
const { chromium } = require("playwright");
const fs = require("node:fs"),
  path = require("node:path");
(async () => {
  const browser = await chromium.launch({ channel: "msedge" });
  try {
    const page = await browser.newPage();
    await page.setContent('<div id="graph" style="position:relative"></div>');
    await page.addScriptTag({ path: path.resolve(process.argv[2]) });
    const root = path.resolve(__dirname, "../..");
    for (const [name, file] of [
      ["architecture", "VGGNET Architecture.xml"],
      ["workflow", "Segmentation_Workflow.drawio.xml"],
    ]) {
      const xml = fs.readFileSync(
        path.join(root, "docs/diagrams", file),
        "utf8",
      );
      const svg = await page.evaluate((xml) => {
        const model = mxUtils
          .parseXml(xml)
          .getElementsByTagName("mxGraphModel")[0];
        const graph = new Graph(document.getElementById("graph"));
        graph.setEnabled(false);
        new mxCodec(model.ownerDocument).decode(model, graph.getModel());
        graph.view.validate();
        const svg = graph.getSvg(
          model.getAttribute("background") || "#ffffff",
          1,
          12,
        );
        const result = new XMLSerializer().serializeToString(svg);
        graph.destroy();
        return result;
      }, xml);
      fs.writeFileSync(path.join(root, "app/assets", name + ".svg"), svg);
      console.log(name, svg.length);
    }
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
