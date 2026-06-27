import type { Metadata } from "next";
import { Geist_Mono, Inter } from "next/font/google";
import Script from "next/script";
import "./globals.css";
import { themeInitScript } from "@/lib/theme";
import { cn } from "@/lib/utils";

const inter = Inter({ subsets: ["latin"], variable: "--font-sans" });

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
});

export const metadata: Metadata = {
  title: "MangaPipeline",
  description: "Manga translation pipeline — OCR, inpaint, translate, render",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html
      lang="vi"
      suppressHydrationWarning
      className={cn(
        "h-full antialiased dark",
        geistMono.variable,
        inter.variable,
      )}
    >
      <Script id="theme-init" strategy="beforeInteractive">
        {themeInitScript}
      </Script>
      <body className="h-full flex flex-col font-sans">
        {children}
      </body>
    </html>
  );
}
