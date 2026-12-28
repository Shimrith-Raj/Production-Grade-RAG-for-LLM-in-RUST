import type { Metadata } from "next";
import { Inter, JetBrains_Mono } from "next/font/google";
import "./globals.css";

const inter = Inter({
  subsets: ["latin"],
  variable: "--font-inter",
});

const jetbrainsMono = JetBrains_Mono({
  subsets: ["latin"],
  variable: "--font-jetbrains-mono",
});

export const metadata: Metadata = {
  title: "VectorForge RAG — Pure Rust Hybrid RAG Studio",
  description:
    "Open-source production-grade Hybrid RAG Chatbot powered by Rust, Axum, Qdrant RRF, FastEmbed (BGE), BM25/TF-IDF, Adjacent Chunk Expansion, and BGE Cross-Encoder Reranking.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className={`${inter.variable} ${jetbrainsMono.variable} dark`}>
      <body className="font-sans antialiased bg-obsidian text-zinc-100 overflow-hidden">
        {children}
      </body>
    </html>
  );
}
