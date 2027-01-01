"use client";

import { useEffect, useState } from "react";
import { CheckIcon, CopyIcon } from "./icons";

export function CopyButton({ getText, label, showLabel }: { getText: () => string; label: string; showLabel?: boolean }) {
  const [state, setState] = useState<"idle" | "copied" | "failed">("idle");

  useEffect(() => {
    if (state === "idle") return;
    const timer = setTimeout(() => setState("idle"), 1800);
    return () => clearTimeout(timer);
  }, [state]);

  async function copy() {
    try {
      await navigator.clipboard.writeText(getText());
      setState("copied");
    } catch {
      setState("failed");
    }
  }

  const text = state === "copied" ? "Copied" : state === "failed" ? "Couldn't copy" : label;
  return (
    <button type="button" className="quiet-button" onClick={copy} aria-label={text} title={text}>
      {state === "copied" ? <CheckIcon /> : <CopyIcon />}
      {(showLabel || state === "failed") && <span>{text}</span>}
    </button>
  );
}
