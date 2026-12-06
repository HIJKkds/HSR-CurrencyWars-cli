import type { ComponentType } from "react";
/** 可扩展页面与命令注册中心：新增页面/命令只需 registerPage / registerCommand */
export interface PageDefinition {
  id: string; label: string; icon: "home" | "strategy" | "studio" | "report" | "settings" | "plugin"; order: number; component: ComponentType;
}
export interface CommandDefinition { id: string; title: string; hint: string; action: () => void | Promise<void> }
const pages: PageDefinition[] = [], commands: CommandDefinition[] = [];
function upsert<T extends { id: string }>(list: T[], def: T): void {
  const idx = list.findIndex((item) => item.id === def.id);
  if (idx >= 0) list[idx] = def;
  else list.push(def);
}
export function registerPage(def: PageDefinition): void { upsert(pages, def); pages.sort((a, b) => a.order - b.order); }
export function getRegisteredPages(): PageDefinition[] { return pages; }
export function registerCommand(def: CommandDefinition): void { upsert(commands, def); }
export function getRegisteredCommands(): CommandDefinition[] { return commands; }
