import { defineConfig, type ProxyOptions } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import { VitePWA } from "vite-plugin-pwa";
import path from "path";

const frontendPort = Number(process.env.PHOTONDESK_FRONTEND_PORT ?? 3201);
const frontendHost = process.env.PHOTONDESK_FRONTEND_HOST ?? "127.0.0.1";
const backendHost = process.env.PHOTONDESK_BACKEND_HOST ?? "127.0.0.1";
const backendPort = Number(process.env.PHOTONDESK_BACKEND_PORT ?? 3200);
const backendHttpTarget = `http://${backendHost}:${backendPort}`;
const backendWsTarget = `ws://${backendHost}:${backendPort}`;
const proxyCapability = process.env.PHOTONDESK_DEV_PROXY_CAPABILITY;
const configureCapability: ProxyOptions["configure"] = (proxy) => {
  if (!proxyCapability) return;
  proxy.on("proxyReq", (request) => {
    request.setHeader("X-PhotonDesk-Capability", proxyCapability);
  });
  proxy.on("proxyReqWs", (request) => {
    request.setHeader("X-PhotonDesk-Capability", proxyCapability);
  });
};
const backendProxy: Record<string, ProxyOptions> = {
  "/api": {
    target: backendHttpTarget,
    changeOrigin: true,
    configure: configureCapability,
  },
  "/ws": {
    target: backendWsTarget,
    ws: true,
    changeOrigin: true,
    configure: configureCapability,
  },
};

export default defineConfig({
  cacheDir: process.env.VITE_CACHE_DIR ?? "node_modules/.vite",
  plugins: [
    react(),
    tailwindcss(),
    VitePWA({
      registerType: "autoUpdate",
      injectRegister: false,
      workbox: {
        maximumFileSizeToCacheInBytes: 10 * 1024 * 1024,
        // The page itself always comes from the server: its answer sets the launch
        // cookie, so a cached page after a restart gets 403 from every call.
        globPatterns: ["**/*.{js,css,svg,png,ico,woff2}"],
        navigateFallback: null,
        // A new worker takes over at once, so one that still caches the page is gone after one load.
        skipWaiting: true,
        clientsClaim: true,
        runtimeCaching: [
          {
            urlPattern: /^\/api\//,
            handler: "NetworkOnly",
          },
        ],
      },
      manifest: {
        name: "PhotonDesk",
        short_name: "PhotonDesk",
        description: "Strategy backtesting workbench",
        theme_color: "#0f172a",
        background_color: "#0f172a",
        display: "standalone",
        start_url: "/",
        icons: [
          { src: "pwa-192x192.png", sizes: "192x192", type: "image/png" },
          { src: "pwa-512x512.png", sizes: "512x512", type: "image/png" },
          { src: "pwa-512x512.png", sizes: "512x512", type: "image/png", purpose: "maskable" },
        ],
      },
    }),
  ],
  resolve: {
    alias: {
      "@": path.resolve(__dirname, "src"),
    },
  },
  build: {
    outDir: "../backend/photondesk/static",
    emptyOutDir: true,
    rollupOptions: {
      output: {
        // Split large, independently-cacheable vendor libraries into their own
        // chunks so the main entry chunk stays small and heavy libs load on
        // demand (with the React.lazy splits in TabContent/ResultsPanel).
        manualChunks: {
          plotly: ["plotly.js-cartesian-dist-min", "react-plotly.js"],
          codemirror: [
            "codemirror",
            "@codemirror/view",
            "@codemirror/state",
            "@codemirror/language",
            "@codemirror/commands",
            "@codemirror/autocomplete",
            "@codemirror/search",
            "@codemirror/lint",
            "@codemirror/lang-json",
            "@codemirror/theme-one-dark",
          ],
          "lightweight-charts": ["lightweight-charts"],
          flexlayout: ["flexlayout-react"],
        },
      },
    },
  },
  server: {
    host: frontendHost,
    port: frontendPort,
    strictPort: true,
    // New script offers the ready scripts of the Python package (src/templates/rtsTemplate.ts).
    fs: { allow: [".", "../../photontest/quickstart"] },
    watch: {
      ignored: [
        "**/test-results/**",
        "**/playwright-report/**",
        "**/.tmp/**",
      ],
    },
    proxy: backendProxy,
  },
  preview: {
    host: frontendHost,
    port: frontendPort,
    strictPort: true,
    proxy: backendProxy,
  },
  test: {
    environment: "happy-dom",
    globals: true,
    setupFiles: ["./src/test/setup.ts"],
    pool: "threads",
    maxWorkers: 2,
    exclude: ["e2e/**", "node_modules/**"],
  },
});
