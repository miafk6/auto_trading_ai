import axios from "axios";

const BASE_URL = import.meta.env.VITE_API_BASE ?? "http://localhost:8000";

export async function fetchCandles(symbol: string) {
  // expecting backend to return list of bars (with timestamp/open/high/low/close)
  const { data } = await axios.get(`${BASE_URL}/candles/${symbol}`);
  // normalize: backend returned pandas df → timestamp likely ms
  return data.map((bar: any) => ({
    time: Math.floor((bar.timestamp ?? bar.time ?? 0) / 1000),
    open: Number(bar.open),
    high: Number(bar.high),
    low: Number(bar.low),
    close: Number(bar.close),
  }));
}

export async function sendBuy(symbol: string) {
  const { data } = await axios.post(`${BASE_URL}/buy/${symbol}`);
  return data;
}

export async function sendSell(symbol: string) {
  const { data } = await axios.post(`${BASE_URL}/sell/${symbol}`);
  return data;
}
