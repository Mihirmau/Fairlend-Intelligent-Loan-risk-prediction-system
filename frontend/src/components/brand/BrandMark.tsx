import { cn } from '@/lib/utils'

export function BrandMark({ size = 32, className }: { size?: number; className?: string }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 32 32"
      role="img"
      aria-label="FairLend"
      className={cn('shrink-0', className)}
    >
      <rect width="32" height="32" rx="9" fill="#12b18b" />
      <path d="M10 23V9h12v3.4h-8.2v2.9h7.2v3.4h-7.2V23H10Z" fill="#04120e" />
      <circle cx="23.4" cy="10.6" r="1.7" fill="#eafff8" />
    </svg>
  )
}
