"use client";

import { useState } from "react";
import { CircleCheck, FileCode2, GitPullRequest, Search, Terminal, Wrench } from "lucide-react";
import { CopyButton } from "./copy";

const demos = [
  {
    title: "Ask", icon: Search, command: 'khaslana ask "How does indexing work?"',
    detail: "Retrieved repository context", files: ["retrieval/indexer.py", "retrieval/chunker.py"],
    response: "The indexer walks eligible files, splits their contents into chunks, and stores embeddings alongside file and line metadata.",
  },
  {
    title: "Review", icon: GitPullRequest, command: "khaslana review --staged",
    detail: "Inspected staged changes", files: ["retrieval/pipeline.py", "tests/test_retrieval.py"],
    response: "Review the ranking change alongside the retrieval tests and check which callers rely on the default ordering.",
  },
  {
    title: "Fix", icon: Wrench, command: 'khaslana fix src/utils.py --test-cmd "pytest tests/test_utils.py"',
    detail: "Candidate passed sandbox tests", files: ["src/utils.py", "tests/test_utils.py"],
    response: "Apply the verified fix to src/utils.py? [y/N]",
  },
];

export function Demo() {
  const [selected, setSelected] = useState(0);
  const demo = demos[selected];
  return (
    <div className="terminal-frame">
      <div className="terminal-bar">
        <div className="window-dots" aria-hidden="true"><i /><i /><i /></div>
        <span><Terminal size={14} /> khaslana / terminal</span>
        <span className="demo-label">DEMO</span>
      </div>
      <div className="demo-options" role="group" aria-label="Terminal examples">
        {demos.map(({ title, icon: Icon }, index) => (
          <button type="button" key={title} aria-pressed={selected === index} onClick={() => setSelected(index)}>
            <Icon size={15} /> {title}
          </button>
        ))}
      </div>
      <div key={demo.title} className="terminal-body" aria-live="polite">
        <div className="terminal-command"><code><b>$</b> {demo.command}</code><CopyButton value={demo.command} compact /></div>
        <p className="terminal-status"><CircleCheck size={15} /> {demo.detail}</p>
        <div className="terminal-files">{demo.files.map((file) => <span key={file}><FileCode2 size={13} />{file}</span>)}</div>
        <p className="terminal-response">{demo.response}<span className="cursor" aria-hidden="true" /></p>
      </div>
    </div>
  );
}
