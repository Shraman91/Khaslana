"use client";

import { useEffect, useState } from "react";
import { BookOpen, Boxes, Download, LayoutGrid, Search, Terminal } from "lucide-react";
import { Command } from "./copy";

const sections = [
  { id: "overview", label: "Overview", icon: LayoutGrid },
  { id: "install", label: "Installation", icon: Download },
  { id: "workflows", label: "Command library", icon: Terminal },
  { id: "architecture", label: "Architecture", icon: Boxes },
];

export function DashboardNav() {
  const [active, setActive] = useState("overview");
  useEffect(() => {
    function syncHash() {
      const section = location.hash.slice(1);
      setActive(sections.some(({ id }) => id === section) ? section : "overview");
    }
    syncHash();
    window.addEventListener("hashchange", syncHash);
    return () => window.removeEventListener("hashchange", syncHash);
  }, []);
  return <nav className="dash-nav" aria-label="Dashboard sections">
    {sections.map(({ id, label, icon: Icon }) => (
      <a key={id} href={`#${id}`} aria-current={active === id ? "location" : undefined}><Icon size={18} /> {label}</a>
    ))}
  </nav>;
}

export function InstallSteps() {
  const [shell, setShell] = useState<"unix" | "windows">("unix");
  const activation = shell === "windows" ? ".\\.venv\\Scripts\\Activate.ps1" : "source .venv/bin/activate";
  const install = `git clone https://github.com/Shraman91/Khaslana.git\ncd Khaslana\n${shell === "windows" ? "py -3" : "python3"} -m venv .venv\n${activation}\npython -m pip install -e .`;
  return (
    <div className="install-panel">
      <div className="install-tabs" role="group" aria-label="Choose your shell">
        <button type="button" aria-pressed={shell === "unix"} onClick={() => setShell("unix")}>macOS / Linux</button>
        <button type="button" aria-pressed={shell === "windows"} onClick={() => setShell("windows")}>Windows PowerShell</button>
      </div>
      <ol className="steps">
        <li><h3>Install the CLI</h3><p>Use Python 3.11 or later and Git to install from source.</p><Command value={install} /></li>
        <li><h3>Set up Ollama</h3><p>Install and start <a href="https://ollama.com/download">Ollama</a>, then pull the default model and check your setup.</p><Command value={"ollama pull llama3\nkhaslana doctor"} /></li>
        <li><h3>Index a project and ask a question</h3><p>From the root of the project you want to explore, run these commands.</p><Command value={'khaslana index .\nkhaslana ask "How is this project structured?"'} /></li>
      </ol>
      <div className="optional-install"><BookOpen size={19} /><div><h3>Optional extras</h3><p>From the Khaslana checkout, install the sandbox extra for Docker-backed fixes, or the embeddings extra for neural embeddings and ChromaDB.</p><Command value={'python -m pip install -e ".[sandbox]"\npython -m pip install -e ".[embeddings]"'} /></div></div>
    </div>
  );
}

const commands = [
  { category: "Explore", title: "Search the index", description: "Find source chunks and see how their scores were calculated.", value: 'khaslana search "authentication" --explain' },
  { category: "Explore", title: "Explain a file", description: "Ask the model to explain a file and its surrounding context.", value: "khaslana explain --deep src/khaslana/retrieval/indexer.py" },
  { category: "Explore", title: "Export a call graph", description: "Trace callers and callees and export their relationships as Mermaid.", value: "khaslana graph Indexer --format mermaid" },
  { category: "Review & fix", title: "Review staged changes", description: "Review a staged diff with context from the symbol index.", value: "khaslana review --staged" },
  { category: "Review & fix", title: "Try a sandboxed fix", description: "With Docker running, test a candidate fix against a targeted test command.", value: 'khaslana fix src/utils.py --test-cmd "pytest tests/test_utils.py"' },
  { category: "Maintain", title: "Watch for changes", description: "Run from a project root to keep its index current as files change.", value: "khaslana watch" },
  { category: "Maintain", title: "Inspect local memory", description: "See recent interactions stored for this project.", value: "khaslana memory list" },
];

export function CommandLibrary() {
  const [category, setCategory] = useState("All");
  const [query, setQuery] = useState("");
  const normalizedQuery = query.trim().toLowerCase();
  const visible = commands.filter((command) =>
    (category === "All" || command.category === category) &&
    `${command.title} ${command.description} ${command.value}`.toLowerCase().includes(normalizedQuery),
  );
  return (
    <>
      <div className="library-controls">
        <div className="install-tabs" role="group" aria-label="Filter commands">
          {["All", "Explore", "Review & fix", "Maintain"].map((option) => (
            <button type="button" key={option} aria-pressed={category === option} onClick={() => setCategory(option)}>{option}</button>
          ))}
        </div>
        <label className="library-search"><Search size={16} /><span className="sr-only">Search commands</span><input type="search" placeholder="Search commands" value={query} onChange={(event) => setQuery(event.target.value)} /></label>
      </div>
      <div className="library-grid">
        {visible.map(({ title, description, value }) => <article key={title} className="library-card"><h3>{title}</h3><p>{description}</p><Command value={value} /></article>)}
        {visible.length === 0 && <p className="empty-message" role="status">No commands match this search.</p>}
      </div>
    </>
  );
}
