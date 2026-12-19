"use client";

import { useEffect, useRef, useState } from "react";
import { Check, Copy } from "lucide-react";

export function CopyButton({ value, compact = false }: { value: string; compact?: boolean }) {
  const [status, setStatus] = useState<"idle" | "copied" | "failed">("idle");
  const timeout = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  useEffect(() => () => clearTimeout(timeout.current), []);

  async function copy() {
    clearTimeout(timeout.current);
    try {
      await navigator.clipboard.writeText(value);
      setStatus("copied");
    } catch {
      setStatus("failed");
    }
    timeout.current = setTimeout(() => setStatus("idle"), 2000);
  }

  return (
    <button type="button" className="copy-button" onClick={copy} aria-label="Copy command">
      {status === "copied" ? <Check size={15} /> : <Copy size={15} />}
      <span aria-live="polite" className={compact && status === "idle" ? "sr-only" : undefined}>
        {status === "copied" ? "Copied" : status === "failed" ? "Copy unavailable" : "Copy"}
      </span>
    </button>
  );
}

export function Command({ value }: { value: string }) {
  return <div className="command"><pre><code>{value}</code></pre><CopyButton value={value} compact /></div>;
}
