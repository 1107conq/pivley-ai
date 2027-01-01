"use client";

import { useLayoutEffect, type RefObject } from "react";
import { MAX_MESSAGE_CHARS } from "@/lib/protocol";
import { SendIcon, StopIcon } from "./icons";

interface Props {
  value: string;
  busy: boolean;
  disabled: boolean;
  inputRef: RefObject<HTMLTextAreaElement | null>;
  onChange(value: string): void;
  onSend(): void;
  onStop(): void;
}

export function Composer({ value, busy, disabled, inputRef, onChange, onSend, onStop }: Props) {
  useLayoutEffect(() => {
    const input = inputRef.current;
    if (!input) return;
    input.style.height = "auto";
    input.style.height = `${input.scrollHeight}px`;
  }, [value, inputRef]);

  const tooLong = value.trim().length > MAX_MESSAGE_CHARS;
  const canSend = !busy && !disabled && !tooLong && value.trim() !== "";

  return (
    <form className="composer" onSubmit={(e) => { e.preventDefault(); if (canSend) onSend(); }}>
      <textarea
        ref={inputRef}
        rows={1}
        dir="auto"
        value={value}
        placeholder="Message Pivley"
        aria-label="Message Pivley"
        aria-describedby={tooLong ? "too-long" : undefined}
        onChange={(e) => onChange(e.target.value)}
        onKeyDown={(e) => {
          // On touch keyboards, Enter adds a line and the button sends.
          // While an input method is composing, Enter picks a character.
          if (e.key !== "Enter" || e.shiftKey || e.nativeEvent.isComposing) return;
          if (window.matchMedia("(pointer: coarse)").matches) return;
          e.preventDefault();
          if (canSend) onSend();
        }}
      />
      {busy ? (
        <button type="button" className="send" onClick={onStop} aria-label="Stop answering" title="Stop answering"><StopIcon /></button>
      ) : (
        <button type="submit" className="send" disabled={!canSend} aria-label="Send message" title="Send message"><SendIcon /></button>
      )}
      {tooLong && (
        <p id="too-long" className="composer-error" role="alert">
          Too long by {(value.trim().length - MAX_MESSAGE_CHARS).toLocaleString("en")} characters.
        </p>
      )}
    </form>
  );
}
