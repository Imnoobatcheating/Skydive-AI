import { defineConfig, type Plugin } from "vite";
import react from "@vitejs/plugin-react";

function externalizeReactPreamble(): Plugin {
  let preambleCode = "";
  return {
    name: "externalize-react-preamble",
    apply: "serve",
    configureServer(server) {
      server.middlewares.use("/@skydive-react-preamble.js", (_req, res) => {
        res.setHeader("Content-Type", "application/javascript; charset=utf-8");
        res.end(preambleCode);
      });
    },
    transformIndexHtml: {
      order: "post",
      handler(html) {
        return html.replace(
          /<script type="module">([\s\S]*?@react-refresh[\s\S]*?)<\/script>/,
          (_match, code: string) => {
            preambleCode = code.trim();
            return '<script type="module" src="/@skydive-react-preamble.js"></script>';
          }
        );
      },
    },
  };
}

export default defineConfig({
  plugins: [react(), externalizeReactPreamble()],
  base: "./",
  server: {
    host: "127.0.0.1",
    port: 5173,
    strictPort: true,
  },
});
