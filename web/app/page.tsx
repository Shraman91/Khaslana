import Link from "next/link";
import { ArrowDown, ArrowRight, ArrowUpRight, Box, GitBranch, GitFork, ScanSearch, ShieldCheck, Terminal } from "lucide-react";
import { Brand, repository } from "../components/brand";
import { Demo } from "../components/demo";
import { EventHorizon } from "../components/event-horizon";
import { CreationArt } from "../components/creation-art";
import { ThemeToggle } from "../components/theme";

const features = [
  { icon: ScanSearch, title: "Find the code that matters", description: "Combine semantic search with exact identifier matches, then ask questions grounded in source files.", command: "khaslana search" },
  { icon: GitBranch, title: "Trace the relationships", description: "Follow callers and callees, explain a file, and review a diff with surrounding symbol context.", command: "khaslana graph" },
  { icon: Box, title: "Test a fix in isolation", description: "Run candidate fixes against your tests in an ephemeral Docker container before applying a change.", command: "khaslana fix" },
  { icon: ShieldCheck, title: "Run your model locally", description: "Use Ollama by default. Cloud providers are opt-in, and model requests pass through secret redaction.", command: "khaslana doctor" },
];

export default function Home() {
  return (
    <>
      <header className="site-header">
        <div className="site-nav wrap">
          <Brand />
          <nav aria-label="Main navigation">
            <a href="#features">Features</a>
            <a href="#demo">Terminal</a>
            <Link href="/dashboard#install">Quickstart</Link>
          </nav>
          <div className="nav-actions">
            <a className="github-link" href={repository} aria-label="Khaslana on GitHub"><GitFork size={19} /></a>
            <ThemeToggle />
            <Link className="button button-small" href="/dashboard">Dashboard <ArrowUpRight size={15} /></Link>
          </div>
        </div>
      </header>
      <main>
        <section className="hero">
          <div className="hero-grid" aria-hidden="true" />
          <div className="wrap hero-layout">
            <div className="hero-copy">
              <div className="eyebrow"><span className="signal" /> OPEN SOURCE · LOCAL FIRST</div>
              <h1>Your codebase,<br /><span className="kinetic-text">in focus.</span></h1>
              <p>Search smarter, read unfamiliar code, and test fixes in a sandbox. Khaslana brings a repository-aware AI toolkit to your terminal.</p>
              <div className="hero-actions">
                <Link href="/dashboard" className="button button-primary">Explore dashboard <ArrowRight size={18} /></Link>
                <a href="#demo" className="button button-ghost"><Terminal size={17} /> See it in action</a>
              </div>
            </div>
            <div className="hero-art">
              <EventHorizon />
            </div>
          </div>
          <div className="hero-meta wrap"><span><span className="signal" /> Ollama by default</span><span>Python 3.11+ <i /> MIT licensed</span><a href="#features">Explore features <ArrowDown size={14} /></a></div>
        </section>
        <section className="demo-section wrap" id="demo">
          <div className="section-heading">
            <p className="eyebrow"><Terminal size={15} /> TERMINAL</p>
            <h2>See Khaslana<br />in action.</h2>
            <p>Try examples of asking about a codebase, reviewing a diff, and verifying a fix.</p>
          </div>
          <Demo />
        </section>
        <section className="feature-section wrap" id="features">
          <div className="feature-intro">
            <div className="section-heading"><p className="eyebrow"><span className="signal" /> TOOLKIT</p><h2>From first question<br />to tested fix.</h2><p>Explore a repository, understand what a change touches, and check the result with your own tests.</p></div>
            <CreationArt />
          </div>
          <div className="feature-grid">
            {features.map(({ icon: Icon, title, description, command }) => (
              <article key={title} className="feature-card">
                <span className="feature-icon"><Icon size={23} /></span>
                <h3>{title}</h3><p>{description}</p><code><span>$</span> {command}</code>
              </article>
            ))}
          </div>
          <div className="landing-cta"><div><h2>Start with your own repo.</h2><p>Install the CLI and run your first indexed query.</p></div><Link href="/dashboard#install" className="button button-primary">Open quickstart <ArrowRight size={18} /></Link></div>
        </section>
      </main>
      <footer className="site-footer"><div className="wrap"><Brand /><span>Local-first AI developer toolkit</span><a href={repository}>GitHub <ArrowUpRight size={15} /></a></div></footer>
    </>
  );
}
