"use client";

import * as React from "react";

export type InpaintBrushTool = "pan" | "inpaint" | "restore";

export type InpaintMaskOverlayHandle = {
  exportPngBase64: () => string | null;
  clear: () => void;
  undoStroke: () => void;
  hasStrokes: () => boolean;
};

export const InpaintMaskOverlay = React.forwardRef<
  InpaintMaskOverlayHandle,
  {
    natural: { w: number; h: number };
    scale: number;
    tool: InpaintBrushTool;
    brushSize: number;
    onStrokeCountChange?: (count: number) => void;
  }
>(function InpaintMaskOverlay(
  { natural, scale, tool, brushSize, onStrokeCountChange },
  ref,
) {
  const canvasRef = React.useRef<HTMLCanvasElement>(null);
  const strokesRef = React.useRef<ImageData[]>([]);
  const drawingRef = React.useRef(false);
  const lastPtRef = React.useRef<{ x: number; y: number } | null>(null);
  const [strokeCount, setStrokeCount] = React.useState(0);

  const syncCount = React.useCallback(
    (next: number) => {
      setStrokeCount(next);
      onStrokeCountChange?.(next);
    },
    [onStrokeCountChange],
  );

  React.useEffect(() => {
    strokesRef.current = [];
    syncCount(0);
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext("2d");
    if (canvas && ctx) {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
    }
  }, [natural.w, natural.h, syncCount]);

  React.useImperativeHandle(ref, () => ({
    exportPngBase64() {
      const canvas = canvasRef.current;
      if (!canvas || strokesRef.current.length === 0) return null;
      return canvas.toDataURL("image/png");
    },
    clear() {
      const canvas = canvasRef.current;
      const ctx = canvas?.getContext("2d");
      if (canvas && ctx) {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
      }
      strokesRef.current = [];
      syncCount(0);
    },
    undoStroke() {
      const canvas = canvasRef.current;
      const ctx = canvas?.getContext("2d");
      if (!canvas || !ctx || strokesRef.current.length === 0) return;
      const prev = strokesRef.current.pop();
      if (prev) {
        ctx.putImageData(prev, 0, 0);
      }
      syncCount(strokesRef.current.length);
    },
    hasStrokes() {
      return strokeCount > 0;
    },
  }));

  function toImagePoint(clientX: number, clientY: number) {
    const canvas = canvasRef.current;
    if (!canvas || scale <= 0) return { x: 0, y: 0 };
    const rect = canvas.getBoundingClientRect();
    return {
      x: (clientX - rect.left) / scale,
      y: (clientY - rect.top) / scale,
    };
  }

  function paintLine(from: { x: number; y: number }, to: { x: number; y: number }) {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext("2d");
    if (!ctx) return;
    ctx.save();
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.lineWidth = brushSize;
    ctx.strokeStyle = tool === "restore" ? "rgba(16, 185, 129, 0.72)" : "rgba(244, 63, 94, 0.72)";
    ctx.fillStyle = ctx.strokeStyle;
    ctx.beginPath();
    ctx.moveTo(from.x, from.y);
    ctx.lineTo(to.x, to.y);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(to.x, to.y, brushSize / 2, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }

  return (
    <canvas
      ref={canvasRef}
      width={natural.w}
      height={natural.h}
      className={
        tool === "pan"
          ? "pointer-events-none absolute inset-0 z-10 h-full w-full"
          : "absolute inset-0 z-10 h-full w-full cursor-crosshair touch-none"
      }
      onPointerDown={(e) => {
        if (tool === "pan" || e.button !== 0) return;
        e.stopPropagation();
        const canvas = canvasRef.current;
        const ctx = canvas?.getContext("2d");
        if (!canvas || !ctx) return;
        strokesRef.current.push(ctx.getImageData(0, 0, canvas.width, canvas.height));
        syncCount(strokesRef.current.length);
        drawingRef.current = true;
        const pt = toImagePoint(e.clientX, e.clientY);
        lastPtRef.current = pt;
        paintLine(pt, pt);
        e.currentTarget.setPointerCapture(e.pointerId);
      }}
      onPointerMove={(e) => {
        if (!drawingRef.current || !lastPtRef.current) return;
        e.stopPropagation();
        const pt = toImagePoint(e.clientX, e.clientY);
        paintLine(lastPtRef.current, pt);
        lastPtRef.current = pt;
      }}
      onPointerUp={(e) => {
        if (!drawingRef.current) return;
        e.stopPropagation();
        drawingRef.current = false;
        lastPtRef.current = null;
        try {
          e.currentTarget.releasePointerCapture(e.pointerId);
        } catch {
          // ignore
        }
      }}
      onPointerCancel={() => {
        drawingRef.current = false;
        lastPtRef.current = null;
      }}
    />
  );
});
