import type { ButtonHTMLAttributes, ReactElement, ReactNode, Ref } from "react";

import { Button, type ButtonSize, type ButtonVariant } from "./Button";

export interface IconButtonProps
  extends Omit<ButtonHTMLAttributes<HTMLButtonElement>, "children" | "disabled"> {
  label: string;
  icon: ReactNode;
  tooltip?: string;
  variant?: ButtonVariant;
  size?: ButtonSize;
  isDisabled?: boolean;
  disabled?: boolean;
  isLoading?: boolean;
  ref?: Ref<HTMLButtonElement>;
}

export function IconButton({
  label,
  icon,
  tooltip,
  variant = "ghost",
  size = "sm",
  isDisabled,
  disabled,
  isLoading,
  ref,
  ...rest
}: IconButtonProps): ReactElement {
  return (
    <Button
      {...rest}
      ref={ref}
      label={label}
      icon={icon}
      tooltip={tooltip ?? label}
      variant={variant}
      size={size}
      isIconOnly
      isDisabled={isDisabled}
      disabled={disabled}
      isLoading={isLoading}
    />
  );
}
