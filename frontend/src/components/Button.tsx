import type { ButtonHTMLAttributes, ReactNode } from 'react'
import type { LucideIcon } from 'lucide-react'
import { Loader2 } from 'lucide-react'
import { cn } from '@/lib/utils'

export type ButtonVariant = 'primary' | 'secondary' | 'ghost' | 'danger' | 'dark'
export type ButtonSize = 'sm' | 'md'

const BASE =
  'inline-flex items-center justify-center gap-2 rounded-xl font-semibold transition-colors duration-150 disabled:cursor-not-allowed disabled:opacity-55'

const VARIANTS: Record<ButtonVariant, string> = {
  primary:
    'bg-brand-600 text-white shadow-[0_1px_2px_rgba(8,17,31,0.12)] hover:bg-brand-700 active:bg-brand-800',
  secondary:
    'border border-line-strong bg-white text-ink-800 shadow-[0_1px_2px_rgba(8,17,31,0.04)] hover:bg-ink-50',
  ghost: 'text-ink-600 hover:bg-ink-50 hover:text-ink-900',
  danger: 'bg-[#be123c] text-white hover:bg-[#9f1239]',
  dark: 'bg-ink-900 text-white hover:bg-ink-800',
}

const SIZES: Record<ButtonSize, string> = {
  sm: 'h-9 px-3 text-[12.5px]',
  md: 'h-10 px-4 text-[13px]',
}

export function buttonStyles({
  variant = 'primary',
  size = 'md',
  className,
}: {
  variant?: ButtonVariant
  size?: ButtonSize
  className?: string
} = {}) {
  return cn(BASE, VARIANTS[variant], SIZES[size], className)
}

interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: ButtonVariant
  size?: ButtonSize
  loading?: boolean
  icon?: LucideIcon
  iconPosition?: 'left' | 'right'
  children: ReactNode
}

export function Button({
  variant = 'primary',
  size = 'md',
  loading = false,
  icon: Icon,
  iconPosition = 'left',
  className,
  children,
  disabled,
  ...props
}: ButtonProps) {
  return (
    <button
      className={buttonStyles({ variant, size, className })}
      disabled={disabled || loading}
      {...props}
    >
      {loading ? (
        <Loader2 size={15} className="animate-spin" aria-hidden="true" />
      ) : Icon && iconPosition === 'left' ? (
        <Icon size={15} aria-hidden="true" />
      ) : null}
      <span>{children}</span>
      {!loading && Icon && iconPosition === 'right' ? (
        <Icon size={15} aria-hidden="true" />
      ) : null}
    </button>
  )
}
