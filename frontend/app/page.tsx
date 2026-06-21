import { Toaster } from "@/components/ui/sonner";
import { TranslationWorkspace } from "@/components/translation-workspace";

export default function Home() {
  return (
    <main className="min-h-screen bg-background p-6">
      <div className="mx-auto max-w-7xl space-y-6">
        <div>
          <h1 className="text-3xl font-bold tracking-tight">Manga Translator</h1>
          <p className="text-muted-foreground">OCR · Inpaint · Translate JP → VI · Render</p>
        </div>
        <TranslationWorkspace />
      </div>
      <Toaster />
    </main>
  );
}
