import React, { useEffect, useRef } from "react";
import { createChart, ISeriesApi } from "lightweight-charts";
import type { Candle, TradeMarker } from "../types";

type Props = {
  candles: Candle[];
  markers: TradeMarker[];
};

const CandlestickChart: React.FC<Props> = ({ candles, markers }) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const seriesRef = useRef<ISeriesApi<"Candlestick"> | null>(null);
  const chartRef = useRef<ReturnType<typeof createChart> | null>(null);

  useEffect(() => {
    if (!containerRef.current) return;

    const chart = createChart(containerRef.current, {
      width: containerRef.current.clientWidth,
      height: 520,
      layout: { background: { color: "#0f1115" }, textColor: "#eaeefb" },
      grid: { horzLines: { color: "#1c2333" }, vertLines: { color: "#1c2333" } },
      timeScale: { rightOffset: 8, secondsVisible: false, borderColor: "#1c2333" },
      rightPriceScale: { borderColor: "#1c2333" }
    });

    const series = chart.addCandlestickSeries({
      upColor: "#16a34a",
      downColor: "#ef4444",
      wickUpColor: "#16a34a",
      wickDownColor: "#ef4444",
      borderVisible: false,
    });

    chartRef.current = chart;
    seriesRef.current = series;

    const handleResize = () => {
      if (!containerRef.current || !chartRef.current) return;
      chartRef.current.applyOptions({ width: containerRef.current.clientWidth });
    };
    window.addEventListener("resize", handleResize);

    return () => {
      window.removeEventListener("resize", handleResize);
      chart.remove();
      seriesRef.current = null;
      chartRef.current = null;
    };
  }, []);

  useEffect(() => {
    if (!seriesRef.current) return;
    seriesRef.current.setData(candles);
  }, [candles]);

  useEffect(() => {
    if (!seriesRef.current) return;
    seriesRef.current.setMarkers(
      markers.map((m) => ({
        time: m.time,
        position: m.position,
        color: m.color,
        shape: m.shape,
        text: m.text,
        size: 1
      }))
    );
  }, [markers]);

  return <div className="chart-wrap"><div ref={containerRef} /></div>;
};

export default CandlestickChart;
