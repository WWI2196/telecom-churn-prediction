import { cn } from "@/lib/utils"

interface HeaderProps extends React.HTMLAttributes<HTMLElement> {
  sticky?: boolean
}

export function Header({ className, sticky, children, ...props }: HeaderProps) {
  return (
    <header
      className={cn(
        "flex h-14 items-center justify-between gap-3 bg-background p-4 sm:h-16 md:gap-4",
        sticky && "sticky top-0 z-50 border-b",
        className
      )}
      {...props}
    >
      {children}
    </header>
  )
}
