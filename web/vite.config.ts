import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  server: {
    host: '127.0.0.1',
    port: 5173,
    allowedHosts: true,
    proxy: {
      '/api': 'http://127.0.0.1:8780',
      '/download': 'http://127.0.0.1:8780',
      '/install': 'http://127.0.0.1:8780',
      '/ws': {
        target: 'ws://127.0.0.1:8780',
        ws: true,
      },
    },
  },
})
