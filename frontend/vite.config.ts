import { fileURLToPath, URL } from 'node:url'
import { defineConfig } from 'vitest/config'
import vue from '@vitejs/plugin-vue'

export default defineConfig({
  plugins: [vue()],
  resolve: {
    alias: {
      '@': fileURLToPath(new URL('./src', import.meta.url)),
    },
  },
  server: {
    host: '127.0.0.1',
    port: 5173,
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
      },
      '/media': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
      },
      '/static': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
      },
      // Map tile proxy: browser → local dev server → Esri.
      // Some networks block direct browser requests to the tile host; routing
      // through the dev server avoids that while keeping the same imagery.
      '/tiles-esri': {
        target: 'https://server.arcgisonline.com',
        changeOrigin: true,
        rewrite: (p) => p.replace(/^\/tiles-esri/, '/ArcGIS/rest/services'),
      },
    },
  },
  test: {
    include: ['src/**/*.spec.ts'],
  },
})
