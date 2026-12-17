import createPlotlyComponent from "react-plotly.js/factory";
import Plotly from "plotly.js-cartesian-dist-min";

// One browser-ready Plotly instance for every PhotonDesk chart. The maintained
// Cartesian distribution includes the trace families used here (scatter, bar,
// histogram, heatmap) without the full geo/3D bundle or Node-only module seams.

export const Plot = createPlotlyComponent(Plotly);
export { Plotly };
