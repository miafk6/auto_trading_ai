import React, { useState } from "react";

type Props = {
  value: string;
  onChange: (symbol: string) => void;
};

const TickerSearch: React.FC<Props> = ({ value, onChange }) => {
  const [local, setLocal] = useState(value);

  return (
    <input
      className="input"
      value={local}
      placeholder="Enter ticker (e.g., TSLA)"
      onChange={(e) => setLocal(e.target.value.toUpperCase())}
      onKeyDown={(e) => {
        if (e.key === "Enter" && local.trim()) {
          onChange(local.trim().toUpperCase());
        }
      }}
      onBlur={() => {
        if (local.trim()) onChange(local.trim().toUpperCase());
      }}
    />
  );
};

export default TickerSearch;
