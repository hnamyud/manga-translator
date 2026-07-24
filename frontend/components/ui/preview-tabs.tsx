"use client"

import * as React from "react"

import { Tabs, TabsList, TabsTrigger, TabsContent } from "@/components/ui/tabs"
import { WorkbenchMessage } from "@/components/ui/empty-state"
import { cn } from "@/lib/utils"

export type PreviewCategory = "input" | "intermediate" | "output"

export type PreviewOption = {
  key: string
  label: string
  path: string | null
  category: PreviewCategory
}

const categoryDotClass: Record<PreviewCategory, string> = {
  input: "bg-muted-foreground/50",
  intermediate: "bg-muted-foreground/30",
  output: "bg-chart-3",
}

export function PreviewTabs({
  options,
  imageUrlFn,
  emptyMessage = "Không có ảnh xem trước.",
  value,
  onValueChange,
}: {
  options: PreviewOption[]
  imageUrlFn: (path: string) => string
  emptyMessage?: string
  value?: string
  onValueChange?: (value: string) => void
}) {
  const valid = options.filter(
    (option): option is PreviewOption & { path: string } => Boolean(option.path)
  )
  const [internalActive, setInternalActive] = React.useState(valid[0]?.key)

  if (valid.length === 0) {
    return <WorkbenchMessage message={emptyMessage} />
  }

  const requestedActive = value ?? internalActive
  const active = valid.some((option) => option.key === requestedActive)
    ? requestedActive
    : valid[0].key

  function handleValueChange(nextValue: string) {
    if (value === undefined) {
      setInternalActive(nextValue)
    }
    onValueChange?.(nextValue)
  }

  return (
    <Tabs
      value={active}
      onValueChange={handleValueChange}
      className="h-full min-h-0 gap-0"
    >
      <div className="border-b border-border bg-card px-3 py-2">
        <TabsList variant="line">
          {valid.map((option) => (
            <TabsTrigger key={option.key} value={option.key}>
              <span
                className={cn(
                  "size-1.5 rounded-full",
                  categoryDotClass[option.category]
                )}
              />
              {option.label}
            </TabsTrigger>
          ))}
        </TabsList>
      </div>
      {valid.map((option) => (
        <TabsContent key={option.key} value={option.key} className="m-0 min-h-0 flex-1">
          <div className="flex h-full min-h-0 items-center justify-center bg-[radial-gradient(ellipse_at_center,color-mix(in_srgb,var(--muted)_40%,transparent)_0%,transparent_70%)] p-3">
            <img
              src={imageUrlFn(option.path)}
              alt={option.label}
              loading="lazy"
              className="max-h-full max-w-full rounded-md border border-border bg-background object-contain shadow-[var(--shadow-page)]"
            />
          </div>
        </TabsContent>
      ))}
    </Tabs>
  )
}
