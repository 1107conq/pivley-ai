import type { Metadata, Viewport } from "next";
import { Bricolage_Grotesque, Instrument_Sans } from "next/font/google";
import type { ReactNode } from "react";
import "katex/dist/katex.min.css";
import "./globals.css";

const display = Bricolage_Grotesque({ subsets: ["latin"], variable: "--font-display" });
const body = Instrument_Sans({ subsets: ["latin"], variable: "--font-body" });

export const metadata: Metadata = {
  metadataBase: new URL("https://pivley.com"),
  title: "Pivley: AI chat",
  description: "Ask Pivley anything. An AI assistant for questions, writing, planning and code.",
  openGraph: { title: "Pivley", description: "Ask Pivley anything.", url: "/", siteName: "Pivley", type: "website" },
};

export const viewport: Viewport = {
  themeColor: [
    { media: "(prefers-color-scheme: light)", color: "#f5f7f8" },
    { media: "(prefers-color-scheme: dark)", color: "#11171c" },
  ],
};

// Runs before the first paint, so a saved theme doesn't flash the other one.
const applyTheme = `try{var t=localStorage.getItem("pivley:theme");if(t==="dark"||t==="light")document.documentElement.dataset.theme=t}catch(e){}`;

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en" className={`${display.variable} ${body.variable}`} suppressHydrationWarning>
      <head><script dangerouslySetInnerHTML={{ __html: applyTheme }} /></head>
      <body>{children}</body>
    </html>
  );
}
