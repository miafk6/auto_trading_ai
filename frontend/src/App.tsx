import React, { useEffect, useMemo, useRef, useState } from "react";
import TickerSearch from "./components/TickerSearch";
import CandlestickChart from "./components/CandlestickChart";
import TradeControls from "./components/TradeControls";
import { fetchCandles, sendBuy, sendSell } from "./services/api";
import type { Candle, TradeMarker, Timeframe } from "./types";

const POLL_MS = 5000;

export default function App() {
  const [symbol, setSymbol] = useState("TSLA");
  const [timeframe, setTimeframe] = useState<Timeframe>("5m");
  const [candles, setCandles] = useState<Candle[]>([]);
  const [markers, setMarkers] = useState<TradeMarker[]>([]);
  const [loading, setLoading] = useState(false);
  const timerRef = useRef<number | null>(null);

  const lastCandle = useMemo(() => candles.at(-1), [candles]);

  const load = async (sym = symbol) => {
    try {
      setLoading(true);
      const data = await fetchCandles(sym);
      setCandles(data);
    } catch (e) {
      console.error(e);
    } finally {
      setLoading(false);
    }
  };

  // initial & symbol/timeframe change
  useEffect(() => {
    load(symbol);
  }, [symbol, timeframe]);

  // simple polling for “live-ish” updates
  useEffect(() => {
    if (timerRef.current) window.clearInterval(timerRef.current);
    timerRef.current = window.setInterval(() => load(symbol), POLL_MS);
    return () => {
      if (timerRef.current) window.clearInterval(timerRef.current);
      timerRef.current = null;
    };
  }, [symbol, timeframe]);

  const onBuy = async () => {
    try {
      await sendBuy(symbol);
      // add a marker at last candle
      if (lastCandle) {
        setMarkers((m) => [
          ...m,
          {
            time: lastCandle.time,
            position: "belowBar",
            color: "#16a34a",
            shape: "arrowUp",
            text: `BUY ${symbol}`
          }
        ]);
      }
    } catch (e) {
      console.error(e);
      alert("Buy failed. Check backend logs.");
    }
  };

  const onSell = async () => {
    try {
      await sendSell(symbol);
      if (lastCandle) {
        setMarkers((m) => [
          ...m,
          {
            time: lastCandle.time,
            position: "aboveBar",
            color: "#ef4444",
            shape: "arrowDown",
            text: `SELL ${symbol}`
          }
        ]);
      }
    } catch (e) {
      console.error(e);
      alert("Sell failed. Check backend logs.");
    }
  };

  return (
    <div className="app">
      <div className="toolbar">
        <TickerSearch value={symbol} onChange={setSymbol} />

        <div className="status">
          <div className="kv">Symbol: <b>{symbol}</b></div>
          <div className="kv">Timeframe:
            <select
              className="input"
              style={{ marginLeft: 8, width: 110 }}
              value={timeframe}
              onChange={(e) => setTimeframe(e.target.value as Timeframe)}
            >
              <option value="5m">5m</option>
              <option value="15m">15m</option>
              <option value="1h">1h</option>
              <option value="1d">1d</option>
            </select>
          </div>
          <div className="kv">{loading ? "Loading…" : "Live (polling)"}</div>
        </div>

        <TradeControls onBuy={onBuy} onSell={onSell} />
      </div>

      <CandlestickChart candles={candles} markers={markers} />
    </div>
  );
}
