import type { ReactElement, ReactNode } from "react";
import { AlertCircle, AlertTriangle, CheckCircle2, Info } from "lucide-react";

export type BannerStatus = "error" | "warning" | "success" | "info";

export interface BannerProps {
  status?: BannerStatus;
  title: string;
  description?: ReactNode;
  endContent?: ReactNode;
  role?: string;
  container?: "div" | "section" | "aside";
  className?: string;
}

const BANNER_ICONS = {
  error: AlertCircle,
  warning: AlertTriangle,
  success: CheckCircle2,
  info: Info,
} as const;

export function Banner({
  status = "info",
  title,
  description,
  endContent,
  role,
  container = "div",
  className,
}: BannerProps): ReactElement {
  const Icon = BANNER_ICONS[status];
  const Container = container;
  const resolvedRole = role ?? (status === "error" ? "alert" : "status");

  return (
    <Container
      className={["ae-banner", `ae-banner--${status}`, className]
        .filter(Boolean)
        .join(" ")}
      role={resolvedRole}
    >
      <div className="ae-banner-main">
        <span className="ae-banner-icon" aria-hidden="true">
          <Icon size={18} strokeWidth={1.75} />
        </span>
        <div className="ae-banner-copy">
          <strong className="ae-banner-title">{title}</strong>
          {description ? (
            <p className="ae-banner-description">{description}</p>
          ) : null}
        </div>
      </div>
      {endContent ? <div className="ae-banner-actions">{endContent}</div> : null}
    </Container>
  );
}
