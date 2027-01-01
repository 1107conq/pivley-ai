import type { SVGProps } from "react";

function Icon({ children, ...props }: SVGProps<SVGSVGElement>) {
  return (
    <svg viewBox="0 0 20 20" width="20" height="20" fill="none" stroke="currentColor" strokeWidth="1.6"
      strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" {...props}>
      {children}
    </svg>
  );
}

export const MenuIcon = () => <Icon><path d="M3 6h14M3 10h14M3 14h9" /></Icon>;
export const PlusIcon = () => <Icon><path d="M10 4v12M4 10h12" /></Icon>;
export const TrashIcon = () => <Icon width="16" height="16"><path d="M4 6h12M8 6V4h4v2M6 6l.7 10h6.6L14 6" /></Icon>;
export const SendIcon = () => <Icon><path d="M10 16V4M5 9l5-5 5 5" /></Icon>;
export const StopIcon = () => <Icon><rect x="6" y="6" width="8" height="8" rx="1.5" fill="currentColor" /></Icon>;
export const CopyIcon = () => <Icon width="16" height="16"><rect x="7" y="7" width="9" height="9" rx="2" /><path d="M13 7V5a1 1 0 0 0-1-1H5a1 1 0 0 0-1 1v7a1 1 0 0 0 1 1h2" /></Icon>;
export const CheckIcon = () => <Icon width="16" height="16"><path d="m4 10.5 4 4 8-9" /></Icon>;
export const RetryIcon = () => <Icon width="16" height="16"><path d="M16 10a6 6 0 1 1-1.8-4.3M16 3v3.5h-3.5" /></Icon>;
export const ThemeIcon = () => <Icon><circle cx="10" cy="10" r="6.5" /><path d="M10 3.5v13a6.5 6.5 0 0 0 0-13Z" fill="currentColor" /></Icon>;
export const DownIcon = () => <Icon><path d="M10 4v12M5 11l5 5 5-5" /></Icon>;

/** The Pivley mark: an arm that swings around a fixed point. */
export function Mark({ size = 24, turning = false }: { size?: number; turning?: boolean }) {
  return (
    <svg viewBox={turning ? "0 0 32 32" : "11 3 18 18"} width={size} height={size} aria-hidden="true" className={turning ? "mark turning" : "mark"}>
      <path className="mark-arm" d="M16 16V3a13 13 0 0 1 13 13Z" />
      <circle className="mark-point" cx="16" cy="16" r="5" />
    </svg>
  );
}
