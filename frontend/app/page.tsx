import { Toaster } from "@/components/ui/sonner";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { SettingsPanel } from "@/components/settings-panel";
import { TranslationWorkspace } from "@/components/translation-workspace";

export default function Home() {
  return (
    <main className="min-h-screen bg-background p-6">
      <div className="mx-auto max-w-7xl space-y-6">
        <div>
          <h1 className="text-3xl font-bold tracking-tight">Manga Translator</h1>
          <p className="text-muted-foreground">OCR · Inpaint · Translate JP → VI · Render</p>
        </div>

        <Tabs defaultValue="translate">
          <TabsList>
            <TabsTrigger value="translate">Dịch</TabsTrigger>
            <TabsTrigger value="settings">Cài đặt</TabsTrigger>
          </TabsList>
          <TabsContent value="translate" className="mt-6">
            <TranslationWorkspace />
          </TabsContent>
          <TabsContent value="settings" className="mt-6">
            <SettingsPanel />
          </TabsContent>
        </Tabs>
      </div>
      <Toaster />
    </main>
  );
}
