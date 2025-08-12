export type Candle = {
  time: number;     // seconds (unix)
  open: number;
  high: number;
  low: number;
  close: number;
};

export type TradeMarker = {
  time: number;               // seconds (unix) where we plot
  position: "aboveBar" | "belowBar";
  color: string;
  shape: "arrowUp" | "arrowDown";
  text: string;
};

export type Timeframe = "5m" | "15m" | "1h" | "1d"; // UI options
