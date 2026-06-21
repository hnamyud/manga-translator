import { imageUrl } from "@/lib/api-client";
import { Card, CardContent } from "@/components/ui/card";

export function ResultGallery({ images }: { images: string[] }) {
  if (images.length === 0) {
    return (
      <div className="flex h-96 items-center justify-center rounded-lg border border-dashed text-sm text-muted-foreground">
        Ảnh đã dịch sẽ xuất hiện ở đây
      </div>
    );
  }

  return (
    <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
      {images.map((path) => (
        <Card key={path} className="overflow-hidden">
          <CardContent className="p-2">
            <img
              src={imageUrl(path)}
              alt={path.split(/[\\/]/).pop() ?? path}
              className="h-80 w-full rounded-md object-contain"
            />
          </CardContent>
        </Card>
      ))}
    </div>
  );
}
