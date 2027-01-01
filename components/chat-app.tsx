"use client";

import { memo, useEffect, useLayoutEffect, useRef, useState } from "react";
import { useChats, type UiMessage } from "@/lib/use-chats";
import { Composer } from "./composer";
import { CopyButton } from "./copy-button";
import { DownIcon, Mark, MenuIcon, PlusIcon, RetryIcon, ThemeIcon, TrashIcon } from "./icons";
import { Markdown } from "./markdown";

const STARTERS = [
  { label: "Explain a topic", text: "Explain this to me in simple terms: " },
  { label: "Write a message", text: "Help me write a message to " },
  { label: "Fix some code", text: "Find the problem in this code and fix it:\n\n" },
  { label: "Make a plan", text: "Make me a step-by-step plan for " },
];

function toggleTheme() {
  const root = document.documentElement;
  const dark = root.dataset.theme
    ? root.dataset.theme === "dark"
    : window.matchMedia("(prefers-color-scheme: dark)").matches;
  root.dataset.theme = dark ? "light" : "dark";
  try {
    localStorage.setItem("pivley:theme", root.dataset.theme);
  } catch {
    // The choice lasts until the page closes.
  }
}

interface MessageProps {
  message: UiMessage;
  streaming: boolean;
  onRetry?: () => void;
}

const Message = memo(function Message({ message, streaming, onRetry }: MessageProps) {
  if (message.role === "user") {
    return (
      <article className="message from-user" aria-label="You">
        <p dir="auto">{message.content}</p>
      </article>
    );
  }
  return (
    <article className="message from-pivley" aria-label="Pivley">
      {message.content && <div className="prose" dir="auto"><Markdown text={message.content} /></div>}
      {message.notice && (
        <p className={message.failed ? "notice failed" : "notice"} role={message.failed ? "alert" : undefined}>{message.notice}</p>
      )}
      {!streaming && (
        <div className="message-actions">
          {message.content && <CopyButton getText={() => message.content} label="Copy answer" />}
          {onRetry && (
            <button type="button" className="quiet-button" onClick={onRetry}>
              <RetryIcon /><span>Try again</span>
            </button>
          )}
        </div>
      )}
    </article>
  );
});

export function ChatApp() {
  const { chats, active, busy, ready, unsaved, select, send, retry, stop, remove } = useChats();
  const [draft, setDraft] = useState("");
  const [menuOpen, setMenuOpen] = useState(false);
  const [narrow, setNarrow] = useState(false);
  const [atBottom, setAtBottom] = useState(true);
  const inputRef = useRef<HTMLTextAreaElement>(null);
  const scrollRef = useRef<HTMLDivElement>(null);
  const menuButtonRef = useRef<HTMLButtonElement>(null);
  const follow = useRef(true);

  const messages = active?.messages ?? [];
  const streaming = active ? busy.has(active.id) : false;
  const last = messages.at(-1);
  const waiting = streaming && last?.role === "user";

  useEffect(() => {
    const query = window.matchMedia("(max-width: 800px)");
    const update = () => setNarrow(query.matches);
    update();
    query.addEventListener("change", update);
    return () => query.removeEventListener("change", update);
  }, []);

  useEffect(() => {
    if (!menuOpen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      setMenuOpen(false);
      menuButtonRef.current?.focus();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [menuOpen]);

  // Follow the answer as it grows, unless the reader has scrolled up.
  useLayoutEffect(() => {
    const el = scrollRef.current;
    if (el && follow.current) el.scrollTop = el.scrollHeight;
  }, [messages, streaming]);

  useLayoutEffect(() => {
    follow.current = true;
    const el = scrollRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [active?.id]);

  function onScroll() {
    const el = scrollRef.current!;
    const near = el.scrollHeight - el.scrollTop - el.clientHeight < 60;
    follow.current = near;
    setAtBottom(near);
  }

  function open(id: string | null) {
    select(id);
    setMenuOpen(false);
    if (!narrow) inputRef.current?.focus();
  }

  function submit() {
    follow.current = true;
    send(draft.trim());
    setDraft("");
  }

  const composer = (
    <Composer
      value={draft}
      busy={streaming}
      disabled={!ready}
      inputRef={inputRef}
      onChange={setDraft}
      onSend={submit}
      onStop={stop}
    />
  );

  return (
    <div className="app">
      <aside id="chat-list" className={menuOpen ? "sidebar open" : "sidebar"} inert={narrow && !menuOpen}>
        <div className="brand"><Mark size={20} /><span>Pivley</span></div>
        <button type="button" className="new-chat" onClick={() => open(null)}><PlusIcon />New chat</button>
        <nav aria-label="Your chats">
          {ready && chats.length === 0 && <p className="sidebar-note">Your chats will show up here.</p>}
          <ul>
            {chats.map((chat) => (
              <li key={chat.id} className={chat.id === active?.id ? "current" : undefined}>
                <button type="button" dir="auto" className="chat-link" title={chat.title}
                  aria-current={chat.id === active?.id ? "page" : undefined} onClick={() => open(chat.id)}>
                  {chat.title}
                </button>
                <button type="button" className="delete" aria-label={`Delete chat: ${chat.title}`} title="Delete chat"
                  onClick={() => { if (window.confirm("Delete this chat? You can't undo this.")) remove(chat.id); }}>
                  <TrashIcon />
                </button>
              </li>
            ))}
          </ul>
        </nav>
        <p className="sidebar-note">
          {unsaved ? "This browser is blocking storage or is full, so new messages aren't being saved." : "Chats are saved in this browser only."}
        </p>
      </aside>
      {menuOpen && <div className="backdrop" onClick={() => setMenuOpen(false)} />}

      <main inert={narrow && menuOpen}>
        <header>
          <button ref={menuButtonRef} type="button" className="icon-button menu-button" aria-label="Open chat list"
            aria-expanded={menuOpen} aria-controls="chat-list" onClick={() => setMenuOpen(true)}><MenuIcon /></button>
          {active ? <h1 dir="auto">{active.title}</h1> : <span className="spacer" />}
          <button type="button" className="icon-button" aria-label="Switch between light and dark" title="Switch between light and dark"
            onClick={toggleTheme}><ThemeIcon /></button>
          <button type="button" className="icon-button menu-button" aria-label="New chat" onClick={() => open(null)}><PlusIcon /></button>
        </header>

        {active ? (
          <>
            <div className="scroll" ref={scrollRef} onScroll={onScroll}>
              <div className="thread">
                {messages.map((m) => (
                  <Message key={m.id} message={m} streaming={streaming && m === last}
                    onRetry={m === last && !streaming ? retry : undefined} />
                ))}
                {waiting && <div className="waiting" role="status"><Mark size={32} turning /><span className="sr-only">Pivley is thinking</span></div>}
                {!streaming && last?.role === "user" && (
                  <div className="message-actions">
                    <button type="button" className="quiet-button" onClick={retry}><RetryIcon /><span>Get an answer</span></button>
                  </div>
                )}
              </div>
            </div>
            <div className="dock">
              {!atBottom && (
                <button type="button" className="icon-button jump" aria-label="Jump to the latest message"
                  onClick={() => scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight })}><DownIcon /></button>
              )}
              {composer}
              <p className="fine-print">Pivley can make mistakes. Check anything important.</p>
            </div>
          </>
        ) : (
          <div className="welcome">
            <div className="welcome-inner">
              <Mark size={40} />
              <h1>Ask Pivley anything</h1>
              {composer}
              <div className="starters">
                {STARTERS.map((s) => (
                  <button key={s.label} type="button" onClick={() => {
                    setDraft(s.text);
                    inputRef.current?.focus();
                  }}>{s.label}</button>
                ))}
              </div>
              <p className="fine-print">Pivley can make mistakes. Check anything important.</p>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
