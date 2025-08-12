import React from "react";

type Props = {
  onBuy: () => void;
  onSell: () => void;
};

const TradeControls: React.FC<Props> = ({ onBuy, onSell }) => {
  return (
    <div style={{ display: "flex", gap: 10 }}>
      <button className="btn buy" onClick={onBuy}>Buy</button>
      <button className="btn sell" onClick={onSell}>Sell</button>
    </div>
  );
};

export default TradeControls;
