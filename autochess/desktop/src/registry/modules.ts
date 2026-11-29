import type { ComponentType } from "react";

/**
 * registry/modules.ts - 可扩展页面与命令注册中心
 *
 * 后续新增业务页面或插件工具，只需调用 registerPage / registerCommand 注册即可，
 * 无需修改主布局框架、侧边栏或命令面板代码。
 */

export interface PageDefinition {
  id: string;
  label: string;
  icon: "home" | "strategy" | "report" | "settings" | "plugin";
  order: number;
  component: ComponentType;
}

export interface CommandDefinition {
  id: string;
  title: string;
  hint: string;
  action: () => void | Promise<void>;
}

const pages: PageDefinition[] = [];
const commands: CommandDefinition[] = [];

export function registerPage(def: PageDefinition): void {
  const idx = pages.findIndex((p) => p.id === def.id);
  if (idx >= 0) {
    pages[idx] = def;
  } else {
    pages.push(def);
  }
  pages.sort((a, b) => a.order - b.order);
}

export function getRegisteredPages(): PageDefinition[] {
  return pages;
}

export function registerCommand(def: CommandDefinition): void {
  const idx = commands.findIndex((c) => c.id === def.id);
  if (idx >= 0) {
    commands[idx] = def;
  } else {
    commands.push(def);
  }
}

export function getRegisteredCommands(): CommandDefinition[] {
  return commands;
}
