import type { Metadata } from "next";
import Link from "next/link";
import { ArrowDown, ArrowLeft, ArrowRight, ArrowUpRight, Box, GitFork, Layers3, ScanSearch, ShieldCheck, Terminal } from "lucide-react";
import { Brand, repository } from "../../components/brand";
import { CommandLibrary, DashboardNav, InstallSteps } from "../../components/dashboard-controls";
import { EventHorizon } from "../../components/event-horizon";
import { ThemeToggle } from "../../components/theme";

export const metadata: Metadata = { title: "Dashboard" };

const capabilities = [
  { icon: ScanSearch, title: "Hybrid retrieval", description: "Search your repository using vector similarity and BM25 keyword ranking." },
  { icon: Layers3, title: "Code intelligence", description: "Explore definitions, references, and static call graphs from a local symbol index." },
  { icon: Box, title: "Sandboxed fixes", description: "Check candidate fixes in network-disabled Docker containers." },
];

export default function Dashboard() {
  return (
    <div className="dashboard">
      <aside className="dash-sidebar">
        <Brand />
        <DashboardNav />
        <div className="dash-sidebar-bottom">
          <a href={repository}><GitFork size={17} /> GitHub <ArrowUpRight size={14} /></a>
          <Link href="/"><ArrowLeft size={17} /> Back to landing</Link>
        </div>
      </aside>
      <main className="dash-main">
        <header className="dash-top">
          <span><Terminal size={17} /> Project dashboard</span>
          <div className="dash-top-actions">
            <a href={repository}><GitFork size={17} /> <span>Source code</span><ArrowUpRight size={14} /></a>
            <ThemeToggle />
          </div>
        </header>
        <div className="dash-content">
          <section id="overview" className="dash-section">
            <div className="dash-hero">
              <EventHorizon compact />
              <div className="eyebrow"><span className="signal" /> LOCAL-FIRST DEVELOPER TOOLKIT</div>
              <h1>Meet Khaslana<span>.</span></h1>
              <p>Index a repository, ask questions grounded in your code, and verify changes straight from your terminal.</p>
              <a className="button button-primary" href="#install">Get started <ArrowDown size={17} /></a>
            </div>
            <div className="capabilities">
              {capabilities.map(({ icon: Icon, title, description }) => <article key={title}><span className="feature-icon"><Icon size={20} /></span><h2>{title}</h2><p>{description}</p></article>)}
            </div>
          </section>
          <section id="install" className="dash-section">
            <div className="dash-heading"><h2>Installation</h2><p>Set up the CLI, connect a local model, and run your first query.</p></div>
            <InstallSteps />
          </section>
          <section id="workflows" className="dash-section">
            <div className="dash-heading"><h2>Command library</h2><p>Copy an example and adapt the paths and symbols to your project.</p></div>
            <CommandLibrary />
          </section>
          <section id="architecture" className="dash-section">
            <div className="dash-heading"><h2>Architecture</h2><p>How a repository question becomes an answer with source references.</p></div>
            <ol className="architecture-flow">
              <li><strong>Index</strong><span>Chunk files and store embeddings plus symbols locally.</span></li>
              <li><strong>Retrieve</strong><span>Rank relevant source chunks with keyword and vector search.</span></li>
              <li><strong>Answer</strong><span>Send the selected context through redaction to the model.</span></li>
            </ol>
            <div className="privacy-note"><ShieldCheck size={21} /><p><strong>Local by default.</strong> Ollama handles model requests by default. Cloud providers require opting in. Project data such as the index and interaction memory lives in <code>.khaslana/</code>.</p></div>
            <a className="text-link" href={`${repository}/blob/main/docs/ARCHITECTURE.md`}>Read the architecture docs <ArrowRight size={16} /></a>
          </section>
        </div>
      </main>
    </div>
  );
}
