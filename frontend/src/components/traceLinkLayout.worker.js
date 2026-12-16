import ELK from "elkjs/lib/elk.bundled.js";

const elk = new ELK();

self.onmessage = async ({ data: { id, nodes, edges } }) => {
  try {
    const graph = await elk.layout({
      id: "trace",
      layoutOptions: {
        "elk.algorithm": "layered",
        "elk.direction": "RIGHT",
        "elk.edgeRouting": "ORTHOGONAL",
        "elk.spacing.nodeNode": "86",
        "elk.spacing.componentComponent": "95",
        "elk.layered.spacing.nodeNodeBetweenLayers": "48",
        "elk.layered.spacing.edgeEdgeBetweenLayers": "24",
        "elk.layered.considerModelOrder.strategy": "NODES_AND_EDGES",
        "elk.edgeLabels.placement": "CENTER",
        "elk.aspectRatio": "2",
      },
      children: nodes,
      edges,
    });
    self.postMessage({ id, graph });
  } catch {
    self.postMessage({ id, error: "Could not lay out these relationships." });
  }
};
