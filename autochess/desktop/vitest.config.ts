import { defineConfig } from "vitest/config";
import react from "@vitejs/plugin-react";

/**
 * 桌面端 UI 单测（Vitest + jsdom）。
 *
 * 只接管 src 下的 *.test.tsx —— 既有 utils/match.test.ts、services/contract.test.ts
 * 继续由 Node 原生 test runner 执行（见 package.json 的 test 脚本），互不干扰。
 */
export default defineConfig({
  plugins: [react()],
  test: {
    environment: "jsdom",
    include: ["src/**/*.test.tsx"],
    globals: false,
    clearMocks: true,
    restoreMocks: true,
    css: false,
  },
});
