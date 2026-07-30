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
          <ZoomableImage
            key={`${option.key}|${option.path}`}
            src={imageUrlFn(option.path)}
            alt={option.label}
          />
        </TabsContent>
      ))}
    </Tabs>
  )
}

// Zoom: con lăn tại con trỏ. Pan: kéo chuột trái. Double-click / nút = reset.
// ponytail: không pinch/minimap — thêm khi cần trackpad/tablet.
function ZoomableImage({ src, alt }: { src: string; alt: string }) {
  const containerRef = React.useRef<HTMLDivElement>(null)
  const [view, setView] = React.useState({ scale: 1, x: 0, y: 0 })
  const [dragging, setDragging] = React.useState(false)
  const dragRef = React.useRef<{
    startX: number
    startY: number
    baseX: number
    baseY: number
  } | null>(null)

  // wheel phải non-passive để preventDefault (React onWheel là passive)
  React.useEffect(() => {
    const el = containerRef.current
    if (!el) return
    function onWheel(e: WheelEvent) {
      e.preventDefault()
      setView((v) => {
        const scale = Math.min(8, Math.max(0.25, v.scale * Math.exp(-e.deltaY * 0.0015)))
        if (scale === v.scale) return v
        const rect = el!.getBoundingClientRect()
        const px = e.clientX - rect.left - rect.width / 2
        const py = e.clientY - rect.top - rect.height / 2
        const k = scale / v.scale
        return { scale, x: px - k * (px - v.x), y: py - k * (py - v.y) }
      })
    }
    el.addEventListener("wheel", onWheel, { passive: false })
    return () => el.removeEventListener("wheel", onWheel)
  }, [])

  // reset khi đổi ảnh: component được remount qua key ở nơi dùng
  const reset = () => setView({ scale: 1, x: 0, y: 0 })

  return (
    <div
      ref={containerRef}
      className="relative h-full min-h-0 w-full touch-none overflow-hidden bg-[radial-gradient(ellipse_at_center,color-mix(in_srgb,var(--muted)_40%,transparent)_0%,transparent_70%)]"
      onPointerDown={(e) => {
        if (e.button !== 0) return
        dragRef.current = { startX: e.clientX, startY: e.clientY, baseX: view.x, baseY: view.y }
        setDragging(true)
        e.currentTarget.setPointerCapture(e.pointerId)
      }}
      onPointerMove={(e) => {
        const d = dragRef.current
        if (!d) return
        setView((v) => ({
          ...v,
          x: d.baseX + e.clientX - d.startX,
          y: d.baseY + e.clientY - d.startY,
        }))
      }}
      onPointerUp={(e) => {
        dragRef.current = null
        setDragging(false)
        e.currentTarget.releasePointerCapture(e.pointerId)
      }}
      onPointerCancel={() => {
        dragRef.current = null
        setDragging(false)
      }}
      onDoubleClick={reset}
    >
      <img
        src={src}
        alt={alt}
        loading="lazy"
        draggable={false}
        className="absolute left-1/2 top-1/2 max-h-full max-w-full select-none rounded-md border border-border bg-background object-contain shadow-[var(--shadow-page)]"
        style={{
          transform: `translate(calc(-50% + ${view.x}px), calc(-50% + ${view.y}px)) scale(${view.scale})`,
          cursor: dragging ? "grabbing" : "grab",
        }}
      />
      {view.scale !== 1 || view.x !== 0 || view.y !== 0 ? (
        <button
          type="button"
          onClick={reset}
          className="absolute right-2 top-2 rounded border border-border bg-background/80 px-2 py-1 font-mono text-[10px] text-foreground backdrop-blur"
        >
          {Math.round(view.scale * 100)}% · reset
        </button>
      ) : null}
    </div>
  )
}
