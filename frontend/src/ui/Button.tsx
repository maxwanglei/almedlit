import type {
  AnchorHTMLAttributes,
  ButtonHTMLAttributes,
  MouseEventHandler,
  ReactElement,
  ReactNode,
  Ref,
} from "react";

export type ButtonVariant =
  | "primary"
  | "secondary"
  | "ghost"
  | "destructive"
  | "solid";

export type ButtonSize = "sm" | "md" | "lg";

export interface ButtonProps
  extends Omit<ButtonHTMLAttributes<HTMLButtonElement>, "disabled" | "onClick"> {
  label?: string;
  variant?: ButtonVariant;
  size?: ButtonSize;
  icon?: ReactNode;
  chipIcon?: ReactNode;
  isIconOnly?: boolean;
  isDisabled?: boolean;
  disabled?: boolean;
  isLoading?: boolean;
  tooltip?: string;
  href?: string;
  onClick?: MouseEventHandler<HTMLButtonElement | HTMLAnchorElement>;
  ref?: Ref<HTMLButtonElement>;
}

export function Button({
  label,
  children,
  variant = "secondary",
  size = "md",
  icon,
  chipIcon,
  isIconOnly = false,
  isDisabled = false,
  disabled = false,
  isLoading = false,
  tooltip,
  type = "button",
  href,
  className,
  title,
  onClick,
  "aria-label": ariaLabel,
  ref,
  ...rest
}: ButtonProps): ReactElement {
  const effectiveVariant =
    variant === "primary" && !chipIcon ? "solid" : variant;
  const resolvedDisabled = Boolean(isDisabled || disabled || isLoading);
  const content = children ?? label;
  const classes = [
    "ae-btn",
    `ae-btn--${effectiveVariant}`,
    `ae-btn--${size}`,
    isIconOnly ? "ae-btn--icon" : null,
    className,
  ]
    .filter(Boolean)
    .join(" ");

  const inner = isIconOnly ? (
    isLoading ? (
      <span className="ae-btn-spinner" aria-hidden="true" />
    ) : (
      <span className="ae-btn-label" aria-hidden="true">
        {icon ?? content}
      </span>
    )
  ) : (
    <>
      {isLoading && !chipIcon ? (
        <span className="ae-btn-spinner" aria-hidden="true" />
      ) : icon ? (
        <span className="ae-btn-label" aria-hidden="true">
          {icon}
        </span>
      ) : null}
      {content !== undefined ? <span>{content}</span> : null}
      {chipIcon ? (
        <span className="ae-btn-chip" aria-hidden="true">
          {isLoading ? (
            <span className="ae-btn-spinner" aria-hidden="true" />
          ) : (
            chipIcon
          )}
        </span>
      ) : null}
    </>
  );

  if (href && !resolvedDisabled) {
    return (
      <a
        {...(rest as AnchorHTMLAttributes<HTMLAnchorElement>)}
        href={href}
        className={classes}
        aria-label={ariaLabel ?? (isIconOnly ? label : undefined)}
        title={title ?? tooltip ?? (isIconOnly ? label : undefined)}
        onClick={onClick}
      >
        {inner}
      </a>
    );
  }

  return (
    <button
      {...rest}
      ref={ref}
      type={type}
      className={classes}
      disabled={resolvedDisabled}
      aria-busy={isLoading || undefined}
      aria-label={ariaLabel ?? (isIconOnly ? label : undefined)}
      title={title ?? tooltip ?? (isIconOnly ? label : undefined)}
      onClick={onClick}
    >
      {inner}
    </button>
  );
}
