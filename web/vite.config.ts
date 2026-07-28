import { defineConfig } from 'vite';
import { fileURLToPath } from 'node:url';

const contract = fileURLToPath(new URL('../contract/contract.ts', import.meta.url));

export default defineConfig({
  base: './',
  resolve: { alias: { '@contract': contract } },
  server: {
    fs: { allow: ['..'] },
    // tsc and vite build write in here, a reload would kill a headless run
    watch: { ignored: ['**/dist/**', '**/*.tsbuildinfo'] },
  },
  build: { target: 'es2022' },
});
