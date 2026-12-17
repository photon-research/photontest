import { useEffect, type RefObject } from "react";
import { Plotly } from "@/plotly";

/** Resize every Plotly graph below a container when that container becomes visible or changes size. */
export function usePlotlyResize(containerRef: RefObject<HTMLElement | null>) {
  useEffect(() => {
    const container = containerRef.current;
    if (!container || typeof ResizeObserver === "undefined") return;

    let frame = 0;
    const resize = () => {
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(() => {
        if (container.getBoundingClientRect().width <= 0) return;
        container.querySelectorAll<HTMLElement>(".js-plotly-plot").forEach((graph) => {
          void Plotly.Plots.resize(graph as never);
        });
      });
    };
    const observer = new ResizeObserver(resize);
    observer.observe(container);
    window.addEventListener("resize", resize);
    resize();
    return () => {
      observer.disconnect();
      window.removeEventListener("resize", resize);
      cancelAnimationFrame(frame);
    };
  }, [containerRef]);
}
