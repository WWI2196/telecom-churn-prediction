"use client"

import { useSyncExternalStore } from "react"

interface ClientOnlyProps {
  children: React.ReactNode
  fallback?: React.ReactNode
}

// Subscribe function that does nothing (we never update)
const subscribe = () => () => {}

export function ClientOnly({ children, fallback = null }: ClientOnlyProps) {
  // useSyncExternalStore properly handles SSR vs client rendering
  const isClient = useSyncExternalStore(
    subscribe,
    () => true,  // Client: always true
    () => false  // Server: always false
  )

  if (!isClient) {
    return fallback
  }

  return children
}
