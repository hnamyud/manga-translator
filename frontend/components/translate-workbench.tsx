"use client";

import { StageWorkbench } from "@/components/stage-workbench";
import { Textarea } from "@/components/ui/textarea";
import { imageUrl, PageResult, Provider, Style } from "@/lib/api-client";

type TranslateWorkbenchProps = {
  folderPath: string;
  selectedPage: PageResult | null;
  editsByPage: Record<number, Record<number, string>>;
  onEditBubble: (pageNumber: number, bubbleId: number, text: string) => void;
  provider: Provider;
  style: Style;
  modelName: string;
};

export function TranslateWorkbench({
  folderPath,
  selectedPage,
  editsByPage,
  onEditBubble,
  provider,
  style,
  modelName,
}: TranslateWorkbenchProps) {
  return (
    <StageWorkbench
      title="Quy trình Dịch"
      description="Xem ảnh final, đối chiếu hội thoại gốc và chỉnh sửa bản dịch cục bộ cho trang đang chọn."
      folderPath={folderPath}
      selectedPage={selectedPage}
    >
      {({ artifacts, loading, error }) => {
        if (loading) {
          return <WorkbenchMessage message="Đang tải dữ liệu dịch." />;
        }

        if (error) {
          return <WorkbenchMessage message={error} tone="error" />;
        }

        if (!selectedPage) {
          return <WorkbenchMessage message="Chọn trang trong tab Tệp tin." />;
        }

        return (
          <TranslateWorkbenchBody
            selectedPage={selectedPage}
            previewPath={artifacts?.final_image_path ?? selectedPage.image_path ?? null}
            editsByPage={editsByPage}
            onEditBubble={onEditBubble}
            provider={provider}
            style={style}
            modelName={modelName}
          />
        );
      }}
    </StageWorkbench>
  );
}

function TranslateWorkbenchBody({
  selectedPage,
  previewPath,
  editsByPage,
  onEditBubble,
  provider,
  style,
  modelName,
}: {
  selectedPage: PageResult;
  previewPath: string | null;
  editsByPage: Record<number, Record<number, string>>;
  onEditBubble: (pageNumber: number, bubbleId: number, text: string) => void;
  provider: Provider;
  style: Style;
  modelName: string;
}) {
  const bubbles = selectedPage.bubbles;

  return (
    <div className="grid h-full flex-1 gap-0 lg:grid-cols-[minmax(0,1.05fr)_minmax(360px,0.95fr)]">
      <div className="flex min-h-0 flex-col border-b border-border lg:border-b-0 lg:border-r">
        <div className="flex flex-wrap items-start justify-between gap-3 border-b border-border px-4 py-3">
          <div>
            <h2 className="font-mono text-xs uppercase tracking-tight text-foreground">Ban dich</h2>
            <p className="mt-1 text-xs text-muted-foreground">
              Provider `{provider}` · Style `{style}` · Model `{modelName || "-"}`
            </p>
          </div>
          <p className="max-w-xs text-right text-xs text-muted-foreground">
            Chinh sua chi luu local. Chua co save hoac rerender.
          </p>
        </div>

        <div className="flex min-h-0 flex-1 items-center justify-center bg-muted/20 p-4">
          {previewPath ? (
            <img
              src={imageUrl(previewPath)}
              alt={`Trang ${selectedPage.page}`}
              className="max-h-full w-full rounded border border-border bg-background object-contain"
            />
          ) : (
            <WorkbenchMessage message="Khong co anh final cho trang nay." />
          )}
        </div>
      </div>

      <div className="flex min-h-0 flex-col bg-card/20">
        <div className="flex items-center justify-between border-b border-border px-4 py-3">
          <div>
            <h2 className="font-mono text-xs uppercase tracking-tight text-foreground">Danh sach bubble</h2>
            <p className="mt-1 text-xs text-muted-foreground">{bubbles.length} bubble tu `selectedPage.bubbles`</p>
          </div>
          <span className="font-mono text-[10px] uppercase tracking-wider text-muted-foreground">
            Page {selectedPage.page}
          </span>
        </div>

        {bubbles.length === 0 ? (
          <WorkbenchMessage message="Trang nay chua co bubble de dich." />
        ) : (
          <div className="min-h-0 flex-1 overflow-auto p-4">
            <div className="space-y-4">
              {bubbles.map((bubble) => {
                const text = editsByPage[selectedPage.page]?.[bubble.id] ?? bubble.text_vi;

                return (
                  <section key={bubble.id} className="rounded-lg border border-border bg-background/70 p-4">
                    <div className="mb-3 flex items-center justify-between gap-3">
                      <span className="font-mono text-[11px] uppercase tracking-widest text-muted-foreground">
                        Bubble #{bubble.id}
                      </span>
                    </div>

                    <div className="space-y-3">
                      <div className="space-y-1">
                        <p className="font-mono text-[10px] uppercase tracking-wider text-muted-foreground">JP</p>
                        <p className="whitespace-pre-wrap text-sm leading-6 text-foreground">
                          {bubble.text_jp?.trim() || "-"}
                        </p>
                      </div>

                      <div className="space-y-1">
                        <p className="font-mono text-[10px] uppercase tracking-wider text-muted-foreground">VI</p>
                        <Textarea
                          aria-label={`Ban dich cho bubble ${bubble.id}`}
                          value={text}
                          onChange={(event) => onEditBubble(selectedPage.page, bubble.id, event.target.value)}
                          rows={Math.max(3, text.split("\n").length)}
                          className="min-h-24 resize-y bg-background text-sm leading-6"
                        />
                      </div>
                    </div>
                  </section>
                );
              })}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

function WorkbenchMessage({
  message,
  tone = "muted",
}: {
  message: string;
  tone?: "muted" | "error";
}) {
  return (
    <div className="flex flex-1 items-center justify-center p-8">
      <div className="rounded-lg border border-dashed border-border bg-card/40 px-8 py-10 text-center">
        <p className={tone === "error" ? "text-sm text-destructive" : "text-sm text-muted-foreground"}>
          {message}
        </p>
      </div>
    </div>
  );
}
