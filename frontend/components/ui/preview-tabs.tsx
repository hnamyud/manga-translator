"use client"

import * as React from "react"

import { Tabs, TabsList, TabsTrigger, TabsContent } from "@/components/ui/tabs"
import { WorkbenchMessage } from "@/components/ui/empty-state"
import { cn } from "@/lib/utils"
import { useI18n } from "@/components/i18n-provider"
import { useArtworkHidden } from "@/lib/artwork-visibility"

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
  emptyMessage,
  value,
  defaultValue,
  onValueChange,
  onAspectChange,
  panDisabled = false,
  toolbarExtra,
  renderOverlay,
}: {
  options: PreviewOption[]
  imageUrlFn: (path: string) => string
  emptyMessage?: string
  value?: string
  defaultValue?: string
  onValueChange?: (value: string) => void
  /** Gọi với naturalWidth/naturalHeight của ảnh đang active khi load xong. */
  onAspectChange?: (ratio: number) => void
  panDisabled?: boolean
  toolbarExtra?: React.ReactNode
  renderOverlay?: (ctx: {
    natural: { w: number; h: number }
    scale: number
    activeKey: string
  }) => React.ReactNode
}) {
  const { t } = useI18n()
  const artworkHidden = useArtworkHidden()
  const resolvedEmptyMessage = emptyMessage ?? t("preview.empty")
  const valid = options.filter(
    (option): option is PreviewOption & { path: string } => Boolean(option.path)
  )
  const [internalActive, setInternalActive] = React.useState(
    defaultValue ?? valid[0]?.key
  )

  if (valid.length === 0) {
    return <WorkbenchMessage message={resolvedEmptyMessage} />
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
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border bg-card px-3 py-2">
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
        {toolbarExtra ? (
          <div className="flex flex-wrap items-center gap-1.5">{toolbarExtra}</div>
        ) : null}
      </div>
      {valid.map((option) => (
        <TabsContent key={option.key} value={option.key} className="m-0 min-h-0 flex-1">
          <ZoomableImage
            key={`${option.key}|${option.path}`}
            src={imageUrlFn(option.path)}
            alt={option.label}
            artworkHidden={artworkHidden}
            panDisabled={panDisabled}
            activeKey={option.key}
            renderOverlay={option.key === active ? renderOverlay : undefined}
            onNaturalLoad={
              option.key === active
                ? (w, h) => onAspectChange?.(w / h)
                : undefined
            }
          />
        </TabsContent>
      ))}
    </Tabs>
  )
}

function ZoomableImage({
  src,
  alt,
  onNaturalLoad,
  artworkHidden,
  panDisabled,
  activeKey,
  renderOverlay,
}: {
  src: string
  alt: string
  onNaturalLoad?: (w: number, h: number) => void
  artworkHidden: boolean
  panDisabled: boolean
  activeKey: string
  renderOverlay?: (ctx: {
    natural: { w: number; h: number }
    scale: number
    activeKey: string
  }) => React.ReactNode
}) {
  const { t } = useI18n()
  const containerRef = React.useRef<HTMLDivElement>(null)
  const [natural, setNatural] = React.useState<{ w: number; h: number } | null>(null)
  const [box, setBox] = React.useState({ w: 0, h: 0 })
  const [mode, setMode] = React.useState<"fit" | "actual">("fit")
  const [view, setView] = React.useState({ zoom: 1, x: 0, y: 0 })
  const [dragging, setDragging] = React.useState(false)
  const dragRef = React.useRef<{
    startX: number
    startY: number
    baseX: number
    baseY: number
  } | null>(null)

  React.useEffect(() => {
    const el = containerRef.current
    if (!el) return
    const ro = new ResizeObserver(() =>
      setBox({ w: el.clientWidth, h: el.clientHeight })
    )
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  const fitScale =
    natural && box.w > 0 && box.h > 0
      ? Math.min(box.w / natural.w, box.h / natural.h)
      : 1
  const scale = mode === "fit" ? fitScale * view.zoom : view.zoom

  React.useEffect(() => {
    const el = containerRef.current
    if (!el) return
    function onWheel(e: WheelEvent) {
      e.preventDefault()
      setView((v) => {
        const zoom = Math.min(16, Math.max(0.1, v.zoom * Math.exp(-e.deltaY * 0.0015)))
        if (zoom === v.zoom) return v
        const rect = el!.getBoundingClientRect()
        const px = e.clientX - rect.left - rect.width / 2
        const py = e.clientY - rect.top - rect.height / 2
        const k = zoom / v.zoom
        return { zoom, x: px - k * (px - v.x), y: py - k * (py - v.y) }
      })
    }
    el.addEventListener("wheel", onWheel, { passive: false })
    return () => el.removeEventListener("wheel", onWheel)
  }, [])

  const reset = () => {
    setMode("fit")
    setView({ zoom: 1, x: 0, y: 0 })
  }

  const dirty = view.zoom !== 1 || view.x !== 0 || view.y !== 0 || mode !== "fit"

  return (
    <div
      ref={containerRef}
      className="workbench-canvas relative h-full min-h-0 w-full touch-none overflow-hidden"
      onPointerDown={(e) => {
        const middleButton = e.button === 1
        if (panDisabled && !middleButton) return
        if (e.button !== 0 && !middleButton) return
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
        if (!dragRef.current) return
        dragRef.current = null
        setDragging(false)
        try {
          e.currentTarget.releasePointerCapture(e.pointerId)
        } catch {
          // ignore if not captured
        }
      }}
      onPointerCancel={() => {
        dragRef.current = null
        setDragging(false)
      }}
      onDoubleClick={panDisabled ? undefined : reset}
    >
      <div
        className="absolute left-1/2 top-1/2"
        style={{
          width: natural ? natural.w * scale : undefined,
          height: natural ? natural.h * scale : undefined,
          transform: `translate(calc(-50% + ${view.x}px), calc(-50% + ${view.y}px))`,
        }}
      >
        <img
          src={src}
          alt={alt}
          loading="lazy"
          draggable={false}
          onLoad={(e) => {
            const img = e.currentTarget
            setNatural({ w: img.naturalWidth, h: img.naturalHeight })
            onNaturalLoad?.(img.naturalWidth, img.naturalHeight)
          }}
          className={cn(
            "block h-full w-full select-none bg-background object-contain",
            "shadow-[0_8px_30px_rgb(0_0_0/0.5)]",
            artworkHidden && "invisible",
            !natural && "max-h-full max-w-full"
          )}
          style={{
            cursor: panDisabled ? "crosshair" : dragging ? "grabbing" : "grab",
          }}
        />
        {natural && renderOverlay && !artworkHidden
          ? renderOverlay({ natural, scale, activeKey })
          : null}
      </div>
      {artworkHidden ? (
        <div className="pointer-events-none absolute inset-0 z-10 grid place-items-center bg-background text-sm text-muted-foreground">
          {t("preview.artworkHidden")}
        </div>
      ) : null}
      <div className="absolute bottom-3 left-1/2 z-20 flex -translate-x-1/2 items-center gap-1 rounded-full border border-border bg-background/80 px-1.5 py-1 font-mono text-[10px] text-foreground shadow-lg backdrop-blur">
        <button
          type="button"
          onClick={() => {
            setMode("fit")
            setView({ zoom: 1, x: 0, y: 0 })
          }}
          className={cn(
            "rounded-full px-2 py-0.5",
            mode === "fit" ? "bg-muted text-foreground" : "text-muted-foreground hover:text-foreground"
          )}
        >
          Fit
        </button>
        <button
          type="button"
          onClick={() => {
            setMode("actual")
            setView((v) => ({ zoom: 1, x: v.x, y: v.y }))
          }}
          className={cn(
            "rounded-full px-2 py-0.5",
            mode === "actual" && view.zoom === 1
              ? "bg-muted text-foreground"
              : "text-muted-foreground hover:text-foreground"
          )}
        >
          100%
        </button>
        <span className="min-w-10 px-1 text-center text-muted-foreground">
          {Math.round(scale * 100)}%
        </span>
        <button
          type="button"
          onClick={reset}
          disabled={!dirty}
          className="rounded-full px-2 py-0.5 text-muted-foreground hover:text-foreground disabled:opacity-40"
        >
          Reset
        </button>
      </div>
    </div>
  )
}
