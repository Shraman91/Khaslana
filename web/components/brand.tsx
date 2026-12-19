import Link from "next/link";

export const repository = "https://github.com/Shraman91/Khaslana";

export function Brand() {
  return (
    <Link href="/" className="brand">
      <span className="brand-mark" aria-hidden="true">&gt;_</span>
      Khaslana<span className="brand-period">.</span>
    </Link>
  );
}
