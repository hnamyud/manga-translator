"use client";

import * as React from "react";
import type { Region } from "@/lib/api-client";
import { cn } from "@/lib/utils";

export type OcrCanvasTool = "pan" | "edit" | "draw";

type Box = [number, number, number, number];

type DragState =
  | {
      kind: "draw";
      startX: number;
      startY: number;
      curX: number;
      curY: number;
    }
  | {
      kind: "move";
      regionId: string;
      startX: number;
      startY: number;
      originBox: Box;
      originTextBoxes: Box[];
      curBox: Box;
    }
  | {
      kind: "resize";
      regionId: string;
      handle: "nw" | "ne" | "sw" | "se";
      originBox: Box;
      curBox: Box;
    };

function toBox(raw: unknown): Box | null {
  if (!Array.isArray(raw) || raw.length !== 4) return null;
  const nums = raw.map((v) => Number(v));
  if (nums.some((v) => !Number.isFinite(v))) return null;
  return [Math.round(nums[0]), Math.round(nums[1]), Math.round(nums[2]), Math.round(nums[3])];
}

function clampBox(b: Box, w: number, h: number): Box {
  const x1 = Math.max(0, Math.min(w - 1, Math.min(b[0], b[2])));
  const y1 = Math.max(0, Math.min(h - 1, Math.min(b[1], b[3])));
  const x2 = Math.max(x1 + 4, Math.min(w, Math.max(b[0], b[2])));
  const y2 = Math.max(y1 + 4, Math.min(h, Math.max(b[1], b[3])));
  return [Math.round(x1), Math.round(y1), Math.round(x2), Math.round(y2)];
}

export function OcrBoxOverlay({
  regions,
  selectedId,
  multiSelectedIds,
  natural,
  scale,
  tool,
  onSelect,
  onToggleMultiSelect,
  onUpdateBox,
  onCreateBox,
}: {
  regions: Region[];
  selectedId: string | null;
  multiSelectedIds: string[];
  natural: { w: number; h: number };
  scale: number;
  tool: OcrCanvasTool;
  onSelect: (id: string) => void;
  onToggleMultiSelect: (id: string) => void;
  onUpdateBox: (id: string, bbox: Box, textBoxes: Box[]) => void;
  onCreateBox: (bbox: Box) => void;
}) {
  const [drag, setDrag] = React.useState<DragState | null>(null);

  if (tool === "pan") {
    return (
      <div className="pointer-events-none absolute inset-0 z-10">
        {regions.map((region) => {
          const box = toBox(region.bbox);
          if (!box) return null;
          const isSelected = String(region.id) === String(selectedId);
          return (
            <div
              key={region.id}
              className={cn(
                "absolute border",
                isSelected
                  ? "border-primary bg-primary/10"
                  : region.processing_state === "review"
                    ? "border-amber-500/80 bg-amber-500/10"
                    : "border-emerald-500/60 bg-emerald-500/5",
              )}
              style={{
                left: box[0] * scale,
                top: box[1] * scale,
                width: Math.max(4, (box[2] - box[0]) * scale),
                height: Math.max(4, (box[3] - box[1]) * scale),
              }}
            >
              <span className="absolute -top-4 left-0 rounded bg-background/85 px-1 font-mono text-[9px] text-foreground shadow-sm">
                {region.numeric_id ?? region.id}
              </span>
            </div>
          );
        })}
      </div>
    );
  }

  function toImagePoint(
    el: HTMLElement | null,
    clientX: number,
    clientY: number,
  ): { x: number; y: number } {
    const rect = el?.getBoundingClientRect();
    if (!rect || scale <= 0) return { x: 0, y: 0 };
    return {
      x: Math.max(0, Math.min(natural.w, (clientX - rect.left) / scale)),
      y: Math.max(0, Math.min(natural.h, (clientY - rect.top) / scale)),
    };
  }

  function handlePointerMove(e: React.PointerEvent<HTMLDivElement>) {
    if (!drag) return;
    const overlayEl = e.currentTarget.closest<HTMLElement>("[data-ocr-overlay]");
    const pt = toImagePoint(overlayEl, e.clientX, e.clientY);
    if (drag.kind === "draw") {
      setDrag({ ...drag, curX: pt.x, curY: pt.y });
    } else if (drag.kind === "move") {
      const dx = pt.x - drag.startX;
      const dy = pt.y - drag.startY;
      const bw = drag.originBox[2] - drag.originBox[0];
      const bh = drag.originBox[3] - drag.originBox[1];
      const x1 = Math.max(0, Math.min(natural.w - bw, drag.originBox[0] + dx));
      const y1 = Math.max(0, Math.min(natural.h - bh, drag.originBox[1] + dy));
      setDrag({
        ...drag,
        curBox: [Math.round(x1), Math.round(y1), Math.round(x1 + bw), Math.round(y1 + bh)],
      });
    } else if (drag.kind === "resize") {
      let [x1, y1, x2, y2] = drag.originBox;
      if (drag.handle.includes("w")) x1 = pt.x;
      if (drag.handle.includes("e")) x2 = pt.x;
      if (drag.handle.includes("n")) y1 = pt.y;
      if (drag.handle.includes("s")) y2 = pt.y;
      setDrag({ ...drag, curBox: clampBox([x1, y1, x2, y2], natural.w, natural.h) });
    }
  }

  function handlePointerUp() {
    if (!drag) return;
    if (drag.kind === "draw") {
      const box = clampBox([drag.startX, drag.startY, drag.curX, drag.curY], natural.w, natural.h);
      if (Math.abs(drag.curX - drag.startX) >= 12 && Math.abs(drag.curY - drag.startY) >= 12) {
        onCreateBox(box);
      }
    } else if (drag.kind === "move") {
      const dx = drag.curBox[0] - drag.originBox[0];
      const dy = drag.curBox[1] - drag.originBox[1];
      const shifted = drag.originTextBoxes.map((tb) =>
        clampBox([tb[0] + dx, tb[1] + dy, tb[2] + dx, tb[3] + dy], natural.w, natural.h),
      );
      if (dx !== 0 || dy !== 0) {
        onUpdateBox(drag.regionId, drag.curBox, shifted.length > 0 ? shifted : [drag.curBox]);
      }
    } else if (drag.kind === "resize") {
      if (
        drag.curBox[0] !== drag.originBox[0] ||
        drag.curBox[1] !== drag.originBox[1] ||
        drag.curBox[2] !== drag.originBox[2] ||
        drag.curBox[3] !== drag.originBox[3]
      ) {
        onUpdateBox(drag.regionId, drag.curBox, [drag.curBox]);
      }
    }
    setDrag(null);
  }

  function handleBoxPointerDown(
    e: React.PointerEvent<HTMLElement>,
    region: Region,
    rawBox: Box,
  ) {
    if (tool !== "edit" || e.button !== 0) return;
    e.stopPropagation();
    if (e.shiftKey) {
      onToggleMultiSelect(String(region.id));
      return;
    }
    onSelect(String(region.id));
    const overlayEl = e.currentTarget.closest<HTMLElement>("[data-ocr-overlay]");
    const pt = toImagePoint(overlayEl, e.clientX, e.clientY);
    const textBoxes = Array.isArray(region.text_boxes)
      ? region.text_boxes.map(toBox).filter((b): b is Box => b !== null)
      : [];
    setDrag({
      kind: "move",
      regionId: String(region.id),
      startX: pt.x,
      startY: pt.y,
      originBox: rawBox,
      originTextBoxes: textBoxes,
      curBox: rawBox,
    });
    overlayEl?.setPointerCapture(e.pointerId);
  }

  function handleResizePointerDown(
    e: React.PointerEvent<HTMLElement>,
    regionId: string,
    handle: "nw" | "ne" | "sw" | "se",
    rawBox: Box,
  ) {
    if (e.button !== 0) return;
    e.stopPropagation();
    const overlayEl = e.currentTarget.closest<HTMLElement>("[data-ocr-overlay]");
    setDrag({
      kind: "resize",
      regionId,
      handle,
      originBox: rawBox,
      curBox: rawBox,
    });
    overlayEl?.setPointerCapture(e.pointerId);
  }

  const drawPreview =
    drag?.kind === "draw"
      ? clampBox([drag.startX, drag.startY, drag.curX, drag.curY], natural.w, natural.h)
      : null;

  return (
    <div
      data-ocr-overlay="1"
      className={cn(
        "absolute inset-0 z-10 select-none",
        tool === "draw" ? "cursor-crosshair" : "cursor-default",
      )}
      onPointerDown={(e) => {
        if (e.button !== 0) return;
        e.stopPropagation();
        if (tool === "draw") {
          const pt = toImagePoint(e.currentTarget, e.clientX, e.clientY);
          setDrag({ kind: "draw", startX: pt.x, startY: pt.y, curX: pt.x, curY: pt.y });
          e.currentTarget.setPointerCapture(e.pointerId);
        }
      }}
      onPointerMove={handlePointerMove}
      onPointerUp={(e) => {
        if (!drag) return;
        e.stopPropagation();
        handlePointerUp();
        try {
          e.currentTarget.releasePointerCapture(e.pointerId);
        } catch {
          // ignore
        }
      }}
      onPointerCancel={() => setDrag(null)}
    >
      {regions.map((region) => {
        const rawBox = toBox(region.bbox);
        if (!rawBox) return null;
        const box =
          drag && (drag.kind === "move" || drag.kind === "resize") && drag.regionId === String(region.id)
            ? drag.curBox
            : rawBox;
        const isSelected = String(region.id) === String(selectedId);
        const isMulti = multiSelectedIds.includes(String(region.id));
        const handles: Array<"nw" | "ne" | "sw" | "se"> = ["nw", "ne", "sw", "se"];

        return (
          <div
            key={region.id}
            className={cn(
              "absolute border-2 transition-colors",
              isSelected
                ? "border-primary bg-primary/15"
                : isMulti
                  ? "border-sky-500 bg-sky-500/15"
                  : region.processing_state === "review"
                    ? "border-amber-500 bg-amber-500/10"
                    : "border-emerald-500/80 bg-emerald-500/10",
              tool === "edit" && "cursor-move",
            )}
            style={{
              left: box[0] * scale,
              top: box[1] * scale,
              width: Math.max(8, (box[2] - box[0]) * scale),
              height: Math.max(8, (box[3] - box[1]) * scale),
            }}
            onPointerDown={(e) => handleBoxPointerDown(e, region, rawBox)}
          >
            <span className="pointer-events-none absolute -top-5 left-0 whitespace-nowrap rounded bg-background/90 px-1 font-mono text-[10px] font-medium text-foreground shadow">
              {region.numeric_id ?? region.id}
            </span>
            {tool === "edit" && isSelected
              ? handles.map((handle) => (
                  <div
                    key={handle}
                    onPointerDown={(e) =>
                      handleResizePointerDown(e, String(region.id), handle, rawBox)
                    }
                    className={cn(
                      "absolute size-2.5 rounded-sm border border-background bg-primary",
                      handle === "nw" && "-left-1.5 -top-1.5 cursor-nwse-resize",
                      handle === "ne" && "-right-1.5 -top-1.5 cursor-nesw-resize",
                      handle === "sw" && "-bottom-1.5 -left-1.5 cursor-nesw-resize",
                      handle === "se" && "-bottom-1.5 -right-1.5 cursor-nwse-resize",
                    )}
                  />
                ))
              : null}
          </div>
        );
      })}
      {drawPreview ? (
        <div
          className="pointer-events-none absolute border-2 border-dashed border-primary bg-primary/20"
          style={{
            left: drawPreview[0] * scale,
            top: drawPreview[1] * scale,
            width: (drawPreview[2] - drawPreview[0]) * scale,
            height: (drawPreview[3] - drawPreview[1]) * scale,
          }}
        />
      ) : null}
    </div>
  );
}
