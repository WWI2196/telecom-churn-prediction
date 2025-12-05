import { cn } from "@/lib/utils"

interface MainProps extends React.HTMLAttributes<HTMLElement> {
  fixed?: boolean
}

export function Main({ className, fixed, children, ...props }: MainProps) {
  return (
    <main
      className={cn(
        "peer-[.header-fixed]/header:mt-16",
        fixed && "fixed-main flex flex-grow flex-col overflow-hidden",
        className
      )}
      {...props}
    >
      {children}
    </main>
  )
}
