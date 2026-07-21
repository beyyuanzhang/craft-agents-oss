/**
 * Task tool — ephemeral subagent execution.
 *
 * Spawns a short-lived Pi agent session with full coding tools, runs the
 * given prompt through a multi-turn agent loop, and returns the final
 * assistant output. The subagent session is in-memory only (no persistence)
 * and is discarded after completion.
 */

import { Type } from '@sinclair/typebox';
import type { AgentToolResult, AgentSessionEvent } from '@earendil-works/pi-coding-agent';
import type { ToolDefinition } from '@earendil-works/pi-coding-agent';
import {
  createAgentSession,
  SessionManager as PiSessionManager,
  createReadToolDefinition,
  createBashToolDefinition,
  createEditToolDefinition,
  createWriteToolDefinition,
  createGrepToolDefinition,
  createFindToolDefinition,
  createLsToolDefinition,
} from '@earendil-works/pi-coding-agent';
import type { CreateAgentSessionOptions } from '@earendil-works/pi-coding-agent';

const schema = Type.Object({
  prompt: Type.String({
    description: 'Instructions for the subagent. Be specific — the subagent has no conversation history.',
  }),
  model: Type.Optional(
    Type.String({
      description: 'Model ID override for the subagent (e.g. "claude-sonnet-4-20250514"). Defaults to the current session model.',
    }),
  ),
  allowedTools: Type.Optional(
    Type.Array(Type.String(), {
      description: 'Restrict which tools the subagent can use (e.g. ["read", "grep", "find"]). Defaults to all coding tools.',
    }),
  ),
});

type Schema = typeof schema;

export interface TaskToolDeps {
  /** Resolved working directory for the subagent. */
  cwd: string;
  /** Auth storage from the parent session. */
  authStorage: any;
  /** Model registry from the parent session. */
  modelRegistry: any;
  /** Resolve a model ID to a Pi model object. Return undefined to use default. */
  resolveModel?: (modelId: string) => any;
  /** Optional system prompt for the subagent. */
  systemPrompt?: string;
}

const ALL_CODING_TOOLS = ['read', 'bash', 'edit', 'write', 'grep', 'find', 'ls'];

function makeCodingTools(cwd: string, allowed?: string[]): any[] {
  const all: Record<string, () => any> = {
    read: () => createReadToolDefinition(cwd),
    bash: () => createBashToolDefinition(cwd),
    edit: () => createEditToolDefinition(cwd),
    write: () => createWriteToolDefinition(cwd),
    grep: () => createGrepToolDefinition(cwd),
    find: () => createFindToolDefinition(cwd),
    ls: () => createLsToolDefinition(cwd),
  };
  const names = allowed?.length ? allowed.filter((n) => n in all) : ALL_CODING_TOOLS;
  return names.map((n) => all[n]());
}

function result(text: string, isError = false): AgentToolResult<{ isError?: boolean }> {
  return {
    content: [{ type: 'text', text }],
    details: { isError },
  };
}

export function createTaskTool(deps: TaskToolDeps): ToolDefinition<Schema> {
  return {
    name: 'subagent',
    label: 'Subagent',
    description:
      'Launch an ephemeral subagent to handle a focused subtask. The subagent runs autonomously through multiple turns with coding tools (read, bash, edit, write, grep, find, ls), then returns its final output. Use for parallel research, code analysis, refactoring subtasks, or any work that benefits from isolated context. Multiple task calls in one turn run in parallel.',
    promptSnippet:
      'Use subagent to delegate focused subtasks to an ephemeral subagent. The subagent runs autonomously with coding tools and returns its result. Supports optional model override and tool restrictions. Multiple subagent calls in one turn execute in parallel.',
    parameters: schema,

    async execute(toolCallId, params, signal): Promise<AgentToolResult<{ isError?: boolean }>> {
      const { prompt, model, allowedTools } = params;

      if (!prompt || typeof prompt !== 'string' || !prompt.trim()) {
        return result('Error: prompt is required and must be a non-empty string.', true);
      }

      try {
        // Build coding tools for the subagent
        const codingTools = makeCodingTools(deps.cwd, allowedTools);
        const toolNames = codingTools.map((t: any) => t.name);

        // Build session options — in-memory only, no persistence
        const sessionOptions: CreateAgentSessionOptions = {
          cwd: deps.cwd,
          authStorage: deps.authStorage,
          modelRegistry: deps.modelRegistry,
          customTools: codingTools,
          tools: toolNames,
          sessionManager: PiSessionManager.inMemory(),
        };

        // Resolve model if specified
        if (model && deps.resolveModel) {
          const piModel = deps.resolveModel(model);
          if (piModel) {
            sessionOptions.model = piModel;
          }
        }

        const { session } = await createAgentSession(sessionOptions);

        // Set model explicitly (SDK may ignore options.model for some session types)
        if (model && deps.resolveModel) {
          const piModel = deps.resolveModel(model);
          if (piModel) {
            try {
              await session.setModel(piModel);
            } catch {
              // Non-fatal — proceed with default model
            }
          }
        }

        // Apply system prompt if provided
        if (deps.systemPrompt) {
          try {
            // Dynamic import to avoid circular deps — same pattern as queryLlm
            const { applySystemPromptOverride } = await import('../system-prompt-override.ts');
            applySystemPromptOverride(session, deps.systemPrompt);
          } catch {
            // Non-fatal
          }
        }

        // Collect the final assistant response
        let finalText = '';
        let lastError = '';
        let turnCount = 0;

        let completionResolve: () => void;
        const completionPromise = new Promise<void>((resolve) => {
          completionResolve = resolve;
        });

        const unsub = session.subscribe((event: AgentSessionEvent) => {
          if (event.type === 'message_end') {
            const msg = event.message as {
              role?: string;
              content?: string | Array<{ type: string; text?: string }>;
              stopReason?: string;
              errorMessage?: string;
            };
            if (msg.role !== 'assistant') return;

            turnCount++;

            if (msg.stopReason === 'error' && msg.errorMessage) {
              lastError = msg.errorMessage;
            }

            // Keep the latest assistant text (final turn = final answer)
            if (typeof msg.content === 'string') {
              finalText = msg.content;
            } else if (Array.isArray(msg.content)) {
              const text = msg.content
                .filter((c) => c.type === 'text' && c.text)
                .map((c) => c.text!)
                .join('');
              if (text) finalText = text;
            }
          }

          if (event.type === 'agent_end') {
            completionResolve();
          }
        });

        try {
          // Abort support: if the parent cancels, stop the subagent
          if (signal) {
            signal.addEventListener('abort', () => {
              try { session.abort(); } catch { /* best effort */ }
              completionResolve();
            }, { once: true });
          }

          await session.prompt(prompt);
          await completionPromise;
        } finally {
          unsub();
        }

        if (lastError && !finalText) {
          return result(`Subagent error after ${turnCount} turn(s): ${lastError}`, true);
        }

        const summary = finalText || '(subagent produced no text output)';
        const meta = `[subagent completed in ${turnCount} turn(s)]\n\n`;
        return result(meta + summary);
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        return result(`Failed to run subagent: ${msg}`, true);
      }
    },
  };
}
