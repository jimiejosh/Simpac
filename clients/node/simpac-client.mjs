/**
 * Zero-dependency Node.js (18+) ESM client for Simpac.
 *
 * Drives any standalone `simpac` binary (Linux/macOS/Windows) or `python -m simpac`
 * over the hardened NDJSON stdio MCP protocol.
 */

import { spawn } from "node:child_process";
import readline from "node:readline";

export class SimpacClient {
  /**
   * @param {string} dbPath Path to `.simpac` database file (or `:memory:`)
   * @param {{ binary?: string, argsPrefix?: string[] }} [options]
   */
  constructor(dbPath = "simpac.simpac", options = {}) {
    const binary = options.binary || "simpac";
    const prefix = options.argsPrefix || [];
    this._proc = spawn(binary, [...prefix, "mcp", dbPath], {
      stdio: ["pipe", "pipe", "pipe"],
    });
    this._nextId = 1;
    this._pending = new Map();
    this._stderr = "";
    this._initialized = false;

    this._proc.stderr.on("data", (chunk) => {
      this._stderr += chunk.toString("utf8");
    });

    const rl = readline.createInterface({ input: this._proc.stdout });
    rl.on("line", (line) => {
      const trimmed = line.trim();
      if (!trimmed) return;
      let msg;
      try {
        msg = JSON.parse(trimmed);
      } catch {
        return;
      }
      if (msg.id !== undefined && this._pending.has(msg.id)) {
        const { resolve, reject } = this._pending.get(msg.id);
        this._pending.delete(msg.id);
        if (msg.error) {
          reject(new Error(msg.error.message || "Simpac JSON-RPC error"));
        } else {
          resolve(msg.result);
        }
      }
    });

    this._proc.on("exit", (code) => {
      for (const { reject } of this._pending.values()) {
        reject(new Error(`Simpac process exited with code ${code}: ${this._stderr}`));
      }
      this._pending.clear();
    });
  }

  _send(method, params = {}, isNotification = false) {
    if (isNotification) {
      this._proc.stdin.write(JSON.stringify({ jsonrpc: "2.0", method, params }) + "\n");
      return Promise.resolve(null);
    }
    const id = this._nextId++;
    return new Promise((resolve, reject) => {
      this._pending.set(id, { resolve, reject });
      this._proc.stdin.write(JSON.stringify({ jsonrpc: "2.0", id, method, params }) + "\n");
    });
  }

  async init() {
    if (this._initialized) return;
    await this._send("initialize", { protocolVersion: "2025-03-26" });
    await this._send("notifications/initialized", {}, true);
    this._initialized = true;
  }

  async _callTool(name, args = {}) {
    await this.init();
    const res = await this._send("tools/call", { name, arguments: args });
    const text = res?.content?.[0]?.text ?? "";
    if (res?.isError) {
      throw new Error(text || `Simpac tool '${name}' failed`);
    }
    return JSON.parse(text);
  }

  async recall(query, opts = {}) {
    return this._callTool("memory_recall", { query, ...opts });
  }

  async record(text, opts = {}) {
    return this._callTool("memory_record", { text, ...opts });
  }

  async supersede(oldId, newText, opts = {}) {
    return this._callTool("memory_supersede", { old_id: oldId, new_text: newText, ...opts });
  }

  async status(scope) {
    return this._callTool("memory_status", scope ? { scope } : {});
  }

  close() {
    if (this._proc && !this._proc.killed) {
      this._proc.stdin.end();
      this._proc.kill();
    }
  }
}
