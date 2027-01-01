"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { MAX_HISTORY_MESSAGES, readEvents, type ChatMessage } from "./protocol";

export interface UiMessage extends ChatMessage {
  id: string;
  /** Shown under the message when the reply ended early. */
  notice?: string;
  failed?: boolean;
}

export interface Chat {
  id: string;
  title: string;
  updatedAt: number;
  messages: UiMessage[];
}

// Each chat has its own key, so two open tabs don't overwrite each other.
const PREFIX = "pivley:chat:";

function loadChats(): Chat[] {
  const chats: Chat[] = [];
  try {
    for (let i = 0; i < localStorage.length; i++) {
      const key = localStorage.key(i);
      if (!key?.startsWith(PREFIX)) continue;
      try {
        const chat = JSON.parse(localStorage.getItem(key)!) as Chat;
        if (chat?.id && Array.isArray(chat.messages)) chats.push(chat);
      } catch {
        // Skip a damaged entry and keep the rest.
      }
    }
  } catch {
    // Storage is blocked. Chats still work until the page closes.
  }
  return chats.sort((a, b) => b.updatedAt - a.updatedAt);
}

function saveChat(chat: Chat): boolean {
  try {
    localStorage.setItem(PREFIX + chat.id, JSON.stringify(chat));
    return true;
  } catch {
    return false;
  }
}

function titleFrom(text: string): string {
  const line = text.trim().split("\n")[0];
  return line.length > 60 ? line.slice(0, 57).trimEnd() + "..." : line;
}

export function useChats() {
  const [chats, setChats] = useState<Chat[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [busy, setBusy] = useState<ReadonlySet<string>>(new Set());
  const [ready, setReady] = useState(false);
  const [unsaved, setUnsaved] = useState(false);

  // The ref is the source of truth, so streaming callbacks never see old state.
  const latest = useRef<Chat[]>([]);
  const running = useRef(new Map<string, AbortController>());

  const commit = useCallback((next: Chat[]) => {
    latest.current = next;
    setChats(next);
  }, []);

  const save = useCallback((id: string) => {
    const chat = latest.current.find((c) => c.id === id);
    if (chat) setUnsaved(!saveChat(chat));
  }, []);

  useEffect(() => {
    commit(loadChats());
    setReady(true);
    const controllers = running.current;
    const saveRunning = () => controllers.forEach((_, id) => save(id));
    window.addEventListener("pagehide", saveRunning);
    return () => {
      window.removeEventListener("pagehide", saveRunning);
      controllers.forEach((c) => c.abort());
    };
  }, [commit, save]);

  const setMessages = useCallback(
    (id: string, change: (messages: UiMessage[]) => UiMessage[]) => {
      commit(latest.current.map((c) => (c.id === id ? { ...c, messages: change(c.messages) } : c)));
    },
    [commit],
  );

  /** Asks for a reply to whatever the chat currently ends with. */
  const requestReply = useCallback(
    async (chatId: string) => {
      const history = latest.current.find((c) => c.id === chatId)?.messages ?? [];
      const controller = new AbortController();
      running.current.set(chatId, controller);
      setBusy(new Set(running.current.keys()));
      save(chatId);

      const replyId = crypto.randomUUID();
      let text = "";
      let lastSave = Date.now();
      const show = (patch: Partial<UiMessage> = {}) => {
        const reply: UiMessage = { id: replyId, role: "assistant", content: text, ...patch };
        setMessages(chatId, (ms) => [...ms.filter((m) => m.id !== replyId), reply]);
      };

      try {
        const response = await fetch("/api/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          signal: controller.signal,
          body: JSON.stringify({
            messages: history
              .filter((m) => m.content.trim())
              .slice(-MAX_HISTORY_MESSAGES)
              .map(({ role, content }) => ({ role, content })),
          }),
        });
        if (!response.ok || !response.body) {
          const body = await response.json().catch(() => null);
          show({ failed: true, notice: body?.error ?? "Pivley couldn't answer. Try again." });
          return;
        }

        let ended = false;
        for await (const event of readEvents(response.body)) {
          if (event.type === "text") {
            text += event.text;
            show();
            if (Date.now() - lastSave > 2000) {
              lastSave = Date.now();
              save(chatId);
            }
            continue;
          }
          ended = true;
          if (event.type === "truncated") {
            show({ notice: "This answer reached the length limit. Ask Pivley to continue." });
          } else if (event.type === "refused") {
            text = "";
            show({ notice: "Pivley can't help with that request. Try asking in a different way." });
          } else if (event.type === "error") {
            show({ failed: true, notice: event.message });
          } else if (!latest.current.some((c) => c.messages.some((m) => m.id === replyId))) {
            show({ failed: true, notice: "Pivley sent back an empty answer. Try again." });
          }
        }
        if (!ended) show({ failed: true, notice: "The connection dropped before the answer finished." });
      } catch {
        if (controller.signal.aborted) show({ notice: "You stopped this answer." });
        else show({ failed: true, notice: "Pivley couldn't be reached. Check your connection, then try again." });
      } finally {
        if (running.current.get(chatId) === controller) running.current.delete(chatId);
        setBusy(new Set(running.current.keys()));
        save(chatId);
      }
    },
    [save, setMessages],
  );

  const send = useCallback(
    (text: string) => {
      const message: UiMessage = { id: crypto.randomUUID(), role: "user", content: text };
      const existing = latest.current.find((c) => c.id === activeId);
      if (existing && running.current.has(existing.id)) return;
      const chat: Chat = existing
        ? { ...existing, updatedAt: Date.now(), messages: [...existing.messages, message] }
        : { id: crypto.randomUUID(), title: titleFrom(text), updatedAt: Date.now(), messages: [message] };
      commit([chat, ...latest.current.filter((c) => c.id !== chat.id)]);
      setActiveId(chat.id);
      void requestReply(chat.id);
    },
    [activeId, commit, requestReply],
  );

  /** Replaces the last reply with a new one. */
  const retry = useCallback(() => {
    if (!activeId || running.current.has(activeId)) return;
    setMessages(activeId, (ms) => (ms.at(-1)?.role === "assistant" ? ms.slice(0, -1) : ms));
    void requestReply(activeId);
  }, [activeId, requestReply, setMessages]);

  const stop = useCallback(() => {
    if (activeId) running.current.get(activeId)?.abort();
  }, [activeId]);

  const remove = useCallback(
    (id: string) => {
      running.current.get(id)?.abort();
      commit(latest.current.filter((c) => c.id !== id));
      try {
        localStorage.removeItem(PREFIX + id);
      } catch {
        // Storage is blocked, so nothing was saved.
      }
      setActiveId((current) => (current === id ? null : current));
    },
    [commit],
  );

  return {
    chats,
    active: chats.find((c) => c.id === activeId) ?? null,
    busy,
    ready,
    unsaved,
    select: setActiveId,
    send,
    retry,
    stop,
    remove,
  };
}
