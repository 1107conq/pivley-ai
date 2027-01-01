"use client";

import { memo, useRef, type ComponentProps } from "react";
import ReactMarkdown from "react-markdown";
import rehypeHighlight from "rehype-highlight";
import rehypeKatex from "rehype-katex";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import { CopyButton } from "./copy-button";

type Props<T extends keyof React.JSX.IntrinsicElements> = ComponentProps<T> & { node?: unknown };

function CodeBlock({ node, children, ...props }: Props<"pre">) {
  const ref = useRef<HTMLPreElement>(null);
  const className = (children as { props?: { className?: string } } | null)?.props?.className ?? "";
  const language = /language-([\w+#-]+)/.exec(className)?.[1];
  return (
    <div className="code-block" dir="ltr">
      <div className="code-bar">
        <span>{language ?? "text"}</span>
        <CopyButton getText={() => ref.current?.textContent ?? ""} label="Copy code" showLabel />
      </div>
      <pre ref={ref} tabIndex={0} {...props}>{children}</pre>
    </div>
  );
}

const components = {
  pre: CodeBlock,
  a: ({ node, ...props }: Props<"a">) => <a {...props} target="_blank" rel="noopener noreferrer" />,
  // Link to images instead of loading them from addresses the model wrote.
  img: ({ src, alt }: Props<"img">) => (
    <a href={typeof src === "string" ? src : undefined} target="_blank" rel="noopener noreferrer">{alt || "Image"}</a>
  ),
  table: ({ node, ...props }: Props<"table">) => (
    <div className="table-scroll" tabIndex={0}><table {...props} /></div>
  ),
};

export const Markdown = memo(function Markdown({ text }: { text: string }) {
  return (
    <ReactMarkdown
      // Single dollar signs stay as text, so prices aren't read as math.
      remarkPlugins={[remarkGfm, [remarkMath, { singleDollarTextMath: false }]]}
      rehypePlugins={[rehypeKatex, rehypeHighlight]}
      components={components}
    >
      {text}
    </ReactMarkdown>
  );
});
