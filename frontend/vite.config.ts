import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

const django = { target: process.env.AVOFORECAST_API_URL || 'http://127.0.0.1:8000', changeOrigin: true }
const proxy = { '/hello': django, '/api': django }

export default defineConfig({
  plugins: [react()],
  server: { proxy },
  preview: { proxy },
})
