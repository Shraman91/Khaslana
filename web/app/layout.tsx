import type { Metadata } from "next";
import "@fontsource-variable/geist";
import "@fontsource-variable/geist-mono";
import { themeBootstrap } from "../components/theme-preference";
import "./styles.css";

export const metadata: Metadata = {
  title: { default: "Khaslana — Your codebase, in focus", template: "%s · Khaslana" },
  description: "A local-first AI developer toolkit for searching, understanding, and improving your codebase.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en" suppressHydrationWarning>
      <head><script dangerouslySetInnerHTML={{ __html: themeBootstrap }} /></head>
      <body>{children}</body>
    </html>
  );
}
